#!/usr/bin/env python
"""
inference_fast.py
=================
FAST-mode inference for the ReCAT ViT-CIFAR-10 accelerator.

Runs the trained ViT forward pass with every crossbar VMM routed through the
FAST memristor-crossbar engine (fast_simulator.py), so the inference incorporates
all FAST non-idealities — IR-drop (MNA), retention drift, D2D variation, SAF,
finite conductance levels, and AD/DA precision — plus the AFM/CAFM activation
modulation.  The existing NeuroSim/ReCAT inference path is untouched; this is a
parallel, selectable evaluation mode.

The crossbar layers replaced by FAST VMMs:
  PatchEmbed, Q/K/V projections, Q·Kᵀ, A·V, output projection, FFN1/FFN2, head.
LayerNorm and softmax are digital (computed in float); the FFN ReLU is the
CAFM/AFM target (Eqs 3–4).

Usage (inside the WSL venv):
  python inference_fast.py --num_images 500 --rline 1.0 --gamma 0.0 \
      --p_sa1 0.0 --nb_adc 8 --nb_weight 2
Returns the FAST-mode CIFAR-10 accuracy.  Every FAST knob is exposed on the CLI
and also callable programmatically via run_fast_inference(cfg, ...) for the sweeps.
"""

import argparse
import os
import sys
import tempfile

try:                                  # UTF-8 console on Windows (γ, ×, Kᵀ)
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import numpy as np
import torch

from fast_simulator import (
    FastConfig, tiled_vmm, crossbar_vmm, afm, adc_quantize,
)

CKPT_DEFAULT = None   # resolved by find_checkpoint() if not given


# ───────────────────────────────────────────────────────────────────────────
# Model loading + weight extraction
# ───────────────────────────────────────────────────────────────────────────

def find_checkpoint():
    """Locate the trained CIFAR-10 ReCAT ViT checkpoint (best-*.pth).

    Prefers the Stage D fully-8-bit-quantised run (error_quant=hw_row), which is
    the deployable model; falls back to any CIFAR-10 checkpoint.  Searches ONLY
    log/transformer_cifar10 — the legacy MNIST checkpoints in log/transformer
    have a 49→64 patch stem incompatible with the 3-channel CIFAR-10 stem."""
    import glob
    for pat in ("log/transformer_cifar10/**/error_quant=hw_row/**/best-*.pth",
                "log/transformer_cifar10/**/subArray=64/**/best-*.pth",
                "log/transformer_cifar10/**/best-*.pth"):
        cands = glob.glob(pat, recursive=True)
        if cands:
            break
    if not cands:
        return None
    # Highest epoch number among the matched set.
    def ep(p):
        b = os.path.basename(p)
        try: return int(b.replace("best-", "").replace(".pth", ""))
        except ValueError: return -1
    return max(cands, key=ep)


def _ln_params(ln):
    """Extract LayerNorm (weight, bias, eps) as numpy."""
    return (ln.weight.detach().cpu().numpy(),
            ln.bias.detach().cpu().numpy(),
            float(ln.eps))


def load_vit(model_path):
    """Build the ReCAT ViT, load the checkpoint, and pull out all parameters.

    The Stage D deployable model is a DEPTH-6, 6-HEAD network trained with the
    fully-8-bit recipe (wl_weight=8, init_bits=16, scale-aware weights, hw_row
    error quant).  Weights must be extracted through the SAME quantiser the
    forward path used, so this matches the training recipe exactly:
      * build with wl_weight=8 so QLinear.scale is the init_bits=16 value (1.0),
      * enable scale-aware weight quantisation so Q_w reproduces the deployed
        integer codes,
    then walk EVERY encoder block (the encoder is an nn.Sequential of `depth`
    TransformerEncoderBlocks), collecting per-block parameters."""
    import types
    from utee import wage_initializer, wage_quantizer
    # Match the Stage D init/quant recipe before the model is built.
    wage_initializer.INIT_BITS_OVERRIDE = 16
    wage_quantizer.SCALE_AWARE_W = True
    from models.ViT_CIFAR import cifar_vit
    a = types.SimpleNamespace(
        wl_weight=8, wl_activate=8, wl_error=8, wl_grad=8, cellBit=2, subArray=64,
        ADCprecision=8, onoffratio=10.0, inference=1, vari=0.0, t=0.0, v=0.0,
        detect=0, target=0.0, arch='recat', mapping='recat', cuda=False)
    model = cifar_vit(args=a)
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)
        print(f"Loaded checkpoint: {model_path}")
    else:
        print("WARNING: no checkpoint — random weights.")
    model.eval()

    def W(qlin):
        """Effective deployed weight, transposed to (in, out) for tiled_vmm.

        QLinear's forward value is  Q_w(weight*scale, wl_weight)  and the output
        is divided by scale, so the value the layer effectively multiplies is
        Q_w(weight*scale, wl_weight) / scale.  With the Stage D recipe scale=1.0,
        but the *scale//scale is kept general.  Q_w honours SCALE_AWARE_W, so the
        per-tensor scaled grid used in training is reproduced here."""
        s = qlin.scale
        w = wage_quantizer.Q_w(qlin.weight.data * s, qlin.wl_weight) / s
        return w.detach().cpu().numpy().T.astype(np.float64)

    # Per-block parameters (one dict per TransformerEncoderBlock).
    blocks = []
    for blk in model.encoder:
        at, ff = blk.attn, blk.ffn
        blocks.append({
            "ln1": _ln_params(blk.norm1),
            "ln2": _ln_params(blk.norm2),
            "Wq": W(at.proj_q), "Wk": W(at.proj_k), "Wv": W(at.proj_v),
            "Wo": W(at.proj_o),
            "scale": float(at.matmul1.scale),
            "lut_bits": at.softmax.lut_bits,
            "num_heads": at.num_heads, "head_dim": at.head_dim,
            "fc1": W(ff.fc1), "fc2": W(ff.fc2),
        })

    P = {
        "patch_W":  W(model.patch_embed.proj),
        "patch_ln": _ln_params(model.patch_embed.norm),
        "pos_embed": model.pos_embed.detach().cpu().numpy().astype(np.float64),
        "blocks": blocks,
        "ln_out": _ln_params(model.norm_out),
        "head_W": W(model.head),
        "patch_size": model.patch_embed.patch_size,
        "d_model": model.d_model, "seq_len": model.seq_len,
        "depth": len(blocks),
        "num_heads": model.num_heads,
        "wl_activate": model.encoder[0].attn.proj_q.wl_activate,
        "wl_error":    model.encoder[0].attn.proj_q.wl_error,
    }
    return model, P


def wage_activation(x_np, P):
    """Apply QLinear's output activation quantization (WAGEQuantizer_f) so the
    FAST static-linear outputs match the deployed model's activation path."""
    from utee import wage_quantizer
    t = torch.tensor(x_np, dtype=torch.float32)
    y = wage_quantizer.WAGEQuantizer_f(t, P["wl_activate"], P["wl_error"])
    return y.detach().cpu().numpy().astype(np.float64)


# ───────────────────────────────────────────────────────────────────────────
# Digital helper ops (LayerNorm, softmax) — done in float, like the SU/NU
# ───────────────────────────────────────────────────────────────────────────

def layernorm(x, params):
    w, b, eps = params
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-9)


def extract_patches(imgs, p):
    """imgs (B,C,H,W) → (B, num_patches, C*p*p), matching PatchEmbeddingRGB.

    The model uses x.unfold(2,p,p).unfold(3,p,p) then permute(0,2,3,1,4,5),
    which tiles non-overlapping p×p windows starting at 0,p,2p,… and flattens
    each patch as (C,p,p) → C·p·p features (all channels of one spatial patch
    together).  Any remainder rows/cols are DROPPED (CIFAR-10 32→4 windows of
    8 covers the image exactly, so nothing is dropped).  We replicate that by
    cropping to nh*p × nw*p before reshaping.
    """
    B, C, H, Wd = imgs.shape
    nh, nw = H // p, Wd // p
    x = imgs[:, :, :nh * p, :nw * p]            # crop remainder, like unfold
    x = x.reshape(B, C, nh, p, nw, p)
    x = x.transpose(0, 2, 4, 1, 3, 5)          # B,nh,nw,C,p,p
    return x.reshape(B, nh * nw, C * p * p)


# ───────────────────────────────────────────────────────────────────────────
# FAST forward pass
# ───────────────────────────────────────────────────────────────────────────

def _encoder_block(tokens, blk, P, cfg, rng, acfg):
    """One TransformerEncoderBlock: pre-LN → multi-head MSA → +res → pre-LN →
    FFN(GELU) → +res.  Every projection/MatMul is a FAST crossbar VMM."""
    B, N, D = tokens.shape
    H, hd = blk["num_heads"], blk["head_dim"]

    # --- Attention sub-layer ---
    h = layernorm(tokens, blk["ln1"])
    hf = h.reshape(B * N, D)
    # Single d_model→d_model projections (one crossbar each), then split to heads.
    q = wage_activation(tiled_vmm(hf, blk["Wq"], cfg, rng), P).reshape(B, N, H, hd)
    k = wage_activation(tiled_vmm(hf, blk["Wk"], cfg, rng), P).reshape(B, N, H, hd)
    v = wage_activation(tiled_vmm(hf, blk["Wv"], cfg, rng), P).reshape(B, N, H, hd)

    ctx = np.zeros((B, N, H, hd))
    for s in range(B):
        for hh in range(H):                       # per-head dynamic crossbars
            qs, ks, vs = q[s, :, hh], k[s, :, hh], v[s, :, hh]     # (N,hd)
            logits = crossbar_vmm(qs, ks.T, acfg, rng) / blk["scale"]   # (N,N)
            logits = adc_quantize(logits, acfg)
            aw = softmax(logits, axis=-1)                               # (N,N)
            ctx[s, :, hh] = crossbar_vmm(aw, vs, acfg, rng)             # (N,hd)

    ctx = ctx.reshape(B, N, D)                    # merge heads → d_model
    out = wage_activation(tiled_vmm(ctx.reshape(B * N, D), blk["Wo"], cfg, rng),
                          P).reshape(B, N, D)
    tokens = tokens + out

    # --- FFN sub-layer (GELU is the CAFM/AFM target) ---
    h = layernorm(tokens, blk["ln2"])
    hf = h.reshape(B * N, D)
    hid = wage_activation(tiled_vmm(hf, blk["fc1"], cfg, rng), P)
    hid = afm(hid, cfg, fn="gelu")                                   # GELU / CAFM
    ff = wage_activation(tiled_vmm(hid, blk["fc2"], cfg, rng), P).reshape(B, N, D)
    return tokens + ff


def fast_forward(imgs, P, cfg: FastConfig, rng):
    """Run the depth-6, 6-head ViT forward with FAST crossbar VMMs.

    imgs: (B,3,32,32) numpy.  Every matrix-matrix product — patch embed, the
    per-block Q/K/V/O projections, the per-head Q·Kᵀ and A·V, FFN1/FFN2, and the
    head — is routed through the FAST memristor engine."""
    B = imgs.shape[0]
    N, D = P["seq_len"], P["d_model"]

    # --- Patch embedding (crossbar) + LayerNorm + positional embedding ---
    patches = extract_patches(imgs, P["patch_size"])          # (B,N,C·p·p)
    xf = patches.reshape(B * N, -1)
    emb = wage_activation(tiled_vmm(xf, P["patch_W"], cfg, rng), P).reshape(B, N, D)
    tokens = layernorm(emb, P["patch_ln"])
    tokens = tokens + P["pos_embed"]              # learnable position embedding

    # Dynamic (per-sample) attention crossbars: MNA IR-drop on them is the runtime
    # bottleneck, so ir_drop_attn=False routes them through the fast G·V path (the
    # paper's IR-drop study targets the static weight arrays); retention/variation/
    # SAF still apply.
    import copy as _copy
    acfg = cfg
    if cfg.ir_drop and not getattr(cfg, "ir_drop_attn", False):
        acfg = _copy.copy(cfg); acfg.ir_drop = False

    # --- Encoder: `depth` blocks in sequence ---
    for blk in P["blocks"]:
        tokens = _encoder_block(tokens, blk, P, cfg, rng, acfg)

    # --- Head ---
    tokens = layernorm(tokens, P["ln_out"])
    pooled = tokens.mean(axis=1)                                     # (B,D)
    logits = tiled_vmm(pooled, P["head_W"], cfg, rng)                # (B,10)
    return logits


# ───────────────────────────────────────────────────────────────────────────
# Driver
# ───────────────────────────────────────────────────────────────────────────

_DATA_CACHE = {}


def _get_test_images(num_images, batch_size=200):
    """Return a list of (imgs_np, targets_np) batches from the CIFAR-10 test set."""
    key = (num_images, batch_size)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    from cifar.dataset import get_cifar10
    dr = os.path.join(tempfile.gettempdir(), 'public_dataset', 'pytorch')
    _, test = get_cifar10(batch_size=batch_size, num_workers=0, data_root=dr)
    batches, seen = [], 0
    for d, t in test:
        if seen >= num_images:
            break
        d = d.numpy(); t = t.numpy()
        take = min(batch_size, num_images - seen)
        batches.append((d[:take], t[:take]))
        seen += take
    _DATA_CACHE[key] = batches
    return batches


def run_fast_inference(cfg: FastConfig, P, num_images=500, batch_size=100, seed=1234):
    """Run FAST-mode inference over a subset; return accuracy (%)."""
    rng = np.random.default_rng(seed)
    correct = total = 0
    for imgs, tgt in _get_test_images(num_images, batch_size):
        logits = fast_forward(imgs, P, cfg, rng)
        pred = logits.argmax(axis=1)
        correct += int((pred == tgt).sum())
        total += len(tgt)
    return 100.0 * correct / max(total, 1)


def build_cfg(args):
    cfg = FastConfig(
        Rline=args.rline, gamma=args.gamma, p_sa0=args.p_sa0, p_sa1=args.p_sa1,
        ret_t=args.ret_t, ret_v=args.ret_v, NB=args.nb_adc, nb_weight=args.nb_weight,
        afm_B=args.cafm_B, cafm_Vc=(None if args.cafm_Vc is None else args.cafm_Vc),
        ir_drop=bool(args.ir_drop),
        retention_model=args.retention_model, ret_Ea=args.ret_Ea, ret_T=args.ret_T,
    )
    cfg.levels = (2 ** args.nb_weight) if args.nb_weight > 0 else None
    return cfg


def main():
    ap = argparse.ArgumentParser(description="FAST-mode ReCAT ViT-CIFAR-10 inference")
    ap.add_argument("--model_path", type=str, default=None)
    ap.add_argument("--num_images", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--rline",      type=float, default=1.0)
    ap.add_argument("--gamma",      type=float, default=0.0)
    ap.add_argument("--p_sa0",      type=float, default=0.0)
    ap.add_argument("--p_sa1",      type=float, default=0.0)
    ap.add_argument("--ret_t",      type=float, default=0.0,
                    help="retention time [s] (0 = no drift)")
    ap.add_argument("--ret_v",      type=float, default=0.0,
                    help="empirical power-law drift coeff (retention_model=powerlaw)")
    ap.add_argument("--retention_model", choices=["physics", "powerlaw"],
                    default="physics",
                    help="physics: Arrhenius oxygen-vacancy relaxation (default); "
                         "powerlaw: paper's empirical G=G0(t/t0)^v")
    ap.add_argument("--ret_Ea",     type=float, default=0.9,
                    help="retention activation energy [eV] (physics model)")
    ap.add_argument("--ret_T",      type=float, default=300.0,
                    help="device temperature [K] (physics model)")
    ap.add_argument("--nb_adc",     type=int,   default=8)
    ap.add_argument("--nb_weight",  type=int,   default=0,
                    help="finite conductance-level study: signed weight bits "
                         "(2^nb_weight symmetric levels). 0 = faithful mapping of "
                         "the already-quantised deployed weights (default).")
    ap.add_argument("--cafm_B",     type=float, default=1.0)
    ap.add_argument("--cafm_Vc",    type=float, default=None)
    ap.add_argument("--ir_drop",    type=int,   default=1)
    args = ap.parse_args()

    mp = args.model_path or find_checkpoint()
    _, P = load_vit(mp)
    cfg = build_cfg(args)
    acc = run_fast_inference(cfg, P, args.num_images, args.batch_size)
    print(f"\nFAST-mode inference [Rline={cfg.Rline} γ={cfg.gamma} "
          f"SA0={cfg.p_sa0} SA1={cfg.p_sa1} ret(t={cfg.ret_t},v={cfg.ret_v}) "
          f"NB={cfg.NB} wbits={cfg.nb_weight} CAFM_Vc={cfg.cafm_Vc}]")
    print(f"  Accuracy on {args.num_images} CIFAR-10 test images: {acc:.2f}%")


if __name__ == "__main__":
    main()
