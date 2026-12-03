#!/usr/bin/env python
"""
inference_mitigated.py
======================
MITIGATED-mode inference for the ReCAT ViT-CIFAR-10 accelerator.

Parallel to `inference_fast.py`, but every crossbar VMM is routed through the
MITIGATED engine (`mitigated_simulator.py`), which applies the surveyed
non-ideality mitigations (IR-drop compensation + AFM/CAFM, cell redundancy,
sensitivity-aware remapping, zero-weight SAF mapping, time-aware retention
scaling) on top of the *identical* FAST non-ideality physics.

The baseline FAST pipeline (`inference_fast.py`, `fast_simulator.py`) is left
completely untouched — this is a separate, selectable evaluation mode so the
two can be compared side-by-side.

The model loader, weight extraction, digital LayerNorm/softmax, patch
extraction, and data loading are all re-used verbatim from `inference_fast.py`
so the ONLY difference between the two pipelines is the crossbar engine.

Usage (inside the WSL venv):
  python inference_mitigated.py --num_images 500 --rline 3.0 --gamma 0.3
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import numpy as np

from mitigated_simulator import (
    MitigatedConfig, mitigated_tiled_vmm, mitigated_crossbar_vmm,
)
# Re-use ALL baseline helpers verbatim (model load, digital ops, data).
import inference_fast as IF
from fast_simulator import afm, adc_quantize


# ───────────────────────────────────────────────────────────────────────────
# Mitigated forward pass — structurally identical to IF.fast_forward, but with
# mitigated_tiled_vmm / mitigated_crossbar_vmm in place of the FAST engine.
# ───────────────────────────────────────────────────────────────────────────

def _mit_block(tokens, blk, P, cfg, rng, acfg):
    """One TransformerEncoderBlock through the MITIGATED engine: multi-head MSA
    then FFN(GELU), each projection/MatMul a mitigated crossbar VMM."""
    B, N, D = tokens.shape
    H, hd = blk["num_heads"], blk["head_dim"]

    h = IF.layernorm(tokens, blk["ln1"])
    hf = h.reshape(B * N, D)
    q = IF.wage_activation(mitigated_tiled_vmm(hf, blk["Wq"], cfg, rng), P).reshape(B, N, H, hd)
    k = IF.wage_activation(mitigated_tiled_vmm(hf, blk["Wk"], cfg, rng), P).reshape(B, N, H, hd)
    v = IF.wage_activation(mitigated_tiled_vmm(hf, blk["Wv"], cfg, rng), P).reshape(B, N, H, hd)

    ctx = np.zeros((B, N, H, hd))
    for s in range(B):
        for hh in range(H):
            qs, ks, vs = q[s, :, hh], k[s, :, hh], v[s, :, hh]
            logits = mitigated_crossbar_vmm(qs, ks.T, acfg, rng) / blk["scale"]
            logits = adc_quantize(logits, acfg)
            aw = IF.softmax(logits, axis=-1)
            ctx[s, :, hh] = mitigated_crossbar_vmm(aw, vs, acfg, rng)

    ctx = ctx.reshape(B, N, D)
    out = IF.wage_activation(mitigated_tiled_vmm(ctx.reshape(B * N, D), blk["Wo"], cfg, rng),
                             P).reshape(B, N, D)
    tokens = tokens + out

    h = IF.layernorm(tokens, blk["ln2"])
    hf = h.reshape(B * N, D)
    hid = IF.wage_activation(mitigated_tiled_vmm(hf, blk["fc1"], cfg, rng), P)
    hid = afm(hid, cfg, fn="gelu")
    ff = IF.wage_activation(mitigated_tiled_vmm(hid, blk["fc2"], cfg, rng), P).reshape(B, N, D)
    return tokens + ff


def mitigated_forward(imgs, P, cfg: MitigatedConfig, rng):
    """Run the depth-6, 6-head ViT forward with MITIGATED crossbar VMMs."""
    B = imgs.shape[0]
    N, D = P["seq_len"], P["d_model"]

    patches = IF.extract_patches(imgs, P["patch_size"])
    xf = patches.reshape(B * N, -1)
    emb = IF.wage_activation(mitigated_tiled_vmm(xf, P["patch_W"], cfg, rng), P).reshape(B, N, D)
    tokens = IF.layernorm(emb, P["patch_ln"])
    tokens = tokens + P["pos_embed"]

    import copy as _copy
    acfg = cfg
    if cfg.ir_drop and not getattr(cfg, "ir_drop_attn", False):
        acfg = _copy.copy(cfg); acfg.ir_drop = False

    for blk in P["blocks"]:
        tokens = _mit_block(tokens, blk, P, cfg, rng, acfg)

    tokens = IF.layernorm(tokens, P["ln_out"])
    pooled = tokens.mean(axis=1)
    logits = mitigated_tiled_vmm(pooled, P["head_W"], cfg, rng)
    return logits


# ───────────────────────────────────────────────────────────────────────────
# Driver
# ───────────────────────────────────────────────────────────────────────────

def run_mitigated_inference(cfg: MitigatedConfig, P, num_images=500,
                            batch_size=100, seed=1234):
    """Run MITIGATED-mode inference over a subset; return accuracy (%)."""
    rng = np.random.default_rng(seed)
    correct = total = 0
    for imgs, tgt in IF._get_test_images(num_images, batch_size):
        logits = mitigated_forward(imgs, P, cfg, rng)
        pred = logits.argmax(axis=1)
        correct += int((pred == tgt).sum())
        total += len(tgt)
    return 100.0 * correct / max(total, 1)


def build_cfg(args):
    cfg = MitigatedConfig(
        Rline=args.rline, gamma=args.gamma, p_sa0=args.p_sa0, p_sa1=args.p_sa1,
        ret_t=args.ret_t, ret_v=args.ret_v, NB=args.nb_adc, nb_weight=args.nb_weight,
        cafm_Vc=(None if args.cafm_Vc is None else args.cafm_Vc),
        ir_drop=bool(args.ir_drop),
        retention_model=args.retention_model, ret_Ea=args.ret_Ea, ret_T=args.ret_T,
        # mitigation switches
        mit_enable=bool(args.mit_enable),
        redundancy=args.redundancy,
        sens_remap=bool(args.sens_remap),
        saf_zero_map=bool(args.saf_zero_map),
        ret_compensate=bool(args.ret_compensate),
        ir_calibrate=bool(args.ir_calibrate),
        afm_auto=bool(args.afm_auto),
        afm_slope=args.afm_slope,
    )
    cfg.levels = (2 ** args.nb_weight) if args.nb_weight > 0 else None
    return cfg


def main():
    ap = argparse.ArgumentParser(description="MITIGATED-mode ReCAT ViT-CIFAR-10 inference")
    ap.add_argument("--model_path", type=str, default=None)
    ap.add_argument("--num_images", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--rline",      type=float, default=1.0)
    ap.add_argument("--gamma",      type=float, default=0.0)
    ap.add_argument("--p_sa0",      type=float, default=0.0)
    ap.add_argument("--p_sa1",      type=float, default=0.0)
    ap.add_argument("--ret_t",      type=float, default=0.0)
    ap.add_argument("--ret_v",      type=float, default=0.0)
    ap.add_argument("--retention_model", choices=["physics", "powerlaw"], default="physics")
    ap.add_argument("--ret_Ea",     type=float, default=1.2)
    ap.add_argument("--ret_T",      type=float, default=300.0)
    ap.add_argument("--nb_adc",     type=int,   default=8)
    ap.add_argument("--nb_weight",  type=int,   default=0)
    ap.add_argument("--cafm_Vc",    type=float, default=None)
    ap.add_argument("--ir_drop",    type=int,   default=1)
    # mitigation toggles
    ap.add_argument("--mit_enable",     type=int, default=1)
    ap.add_argument("--redundancy",     type=int, default=3)
    ap.add_argument("--sens_remap",     type=int, default=1)
    ap.add_argument("--saf_zero_map",   type=int, default=1)
    ap.add_argument("--ret_compensate", type=int, default=1)
    ap.add_argument("--ir_calibrate",   type=int, default=1)
    ap.add_argument("--afm_auto",       type=int, default=1)
    ap.add_argument("--afm_slope",      type=float, default=0.10)
    args = ap.parse_args()

    mp = args.model_path or IF.find_checkpoint()
    _, P = IF.load_vit(mp)
    cfg = build_cfg(args)
    acc = run_mitigated_inference(cfg, P, args.num_images, args.batch_size)
    print(f"\nMITIGATED-mode inference [Rline={cfg.Rline} γ={cfg.gamma} "
          f"SA0={cfg.p_sa0} SA1={cfg.p_sa1} ret(t={cfg.ret_t},T={cfg.ret_T}) "
          f"NB={cfg.NB} wbits={cfg.nb_weight} | R={cfg.redundancy} "
          f"remap={cfg.sens_remap} safmap={cfg.saf_zero_map} "
          f"retcomp={cfg.ret_compensate} ircal={cfg.ir_calibrate}]")
    print(f"  Accuracy on {args.num_images} CIFAR-10 test images: {acc:.2f}%")


if __name__ == "__main__":
    main()
