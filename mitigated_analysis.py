#!/usr/bin/env python
"""
mitigated_analysis.py
=====================
Comparison analysis for the MITIGATED ReCAT ViT-CIFAR-10 pipeline.

Re-runs the SAME non-ideality parameter sweeps as `fast_analysis.py`, but for
EACH sweep point evaluates BOTH the untouched FAST baseline and the mitigated
pipeline, overlaying the two curves so the accuracy improvement is immediately
visible.  All figures are written to a SEPARATE folder,
`sweep_results_mitigated/figures/`, mirroring the baseline `sweep_results/`
layout — nothing in the baseline results is overwritten.

Individual figures (unchanged names, restyled — big fonts, thick lines, no grid):
  mit_cafm_accuracy.png / mit_variation_accuracy.png /
  mit_variation_random_gamma.png / mit_retention_accuracy.png /
  mit_saf_accuracy.png / mit_adda_precision.png / mit_ronoff_accuracy.png /
  mit_summary_bar.png

Combined superset (NEW):
  mit_combined.png              all baseline-vs-mitigated panels in one
                                A4-embeddable figure, labelled (a), (b), ...

Run inside the WSL venv:
  python mitigated_analysis.py                       # all comparison figures
  python mitigated_analysis.py --only cafm variation # a subset
"""

import argparse
import os
import string
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import numpy as np
import plot_style as S               # global publication style + A4 helpers
import matplotlib.pyplot as plt

from fast_simulator import FastConfig, retention_time_constant
from mitigated_simulator import MitigatedConfig
import inference_fast as IF
import inference_mitigated as IM

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.environ.get("MIT_FIGS",
                      os.path.join(ROOT, "sweep_results_mitigated", "figures"))
os.makedirs(FIGS, exist_ok=True)

# Subset sizes (kept modest — every point runs TWO inferences).
N_FAST = 300        # ir_drop=False sweeps
N_MNA  = 36         # ir_drop=True (MNA) panels: Config B de-snapped resolution

_MODEL = {"P": None}
_DATA  = {}         # cache of computed series, keyed by analysis name

BASE_C = "#d62728"     # baseline — saturated red (replaces faded tab:red)
MIT_C  = "#2ca02c"     # mitigated — prominent green (replaces tab:green)
FILL_C = "#2ca02c"     # fill-between colour (same hue, controlled by alpha)


def get_P():
    if _MODEL["P"] is None:
        _, P = IF.load_vit(IF.find_checkpoint())
        _MODEL["P"] = P
    return _MODEL["P"]


# ── Config builders ────────────────────────────────────────────────────────

def base_cfg(ir_drop=False, **kw):
    cfg = FastConfig(ir_drop=ir_drop, Rline=1.0, gamma=0.0, p_sa0=0.0, p_sa1=0.0,
                     ret_t=0.0, NB=8, nb_weight=0)
    for k, v in kw.items():
        setattr(cfg, k, v)
    cfg.levels = (2 ** cfg.nb_weight) if cfg.nb_weight > 0 else None
    return cfg


def mit_cfg(ir_drop=False, **kw):
    cfg = MitigatedConfig(ir_drop=ir_drop, Rline=1.0, gamma=0.0, p_sa0=0.0,
                          p_sa1=0.0, ret_t=0.0, NB=8, nb_weight=0,
                          mit_enable=True, redundancy=3, sens_remap=True,
                          saf_zero_map=True, ret_compensate=True,
                          ir_calibrate=True, afm_auto=True)
    for k, v in kw.items():
        setattr(cfg, k, v)
    cfg.levels = (2 ** cfg.nb_weight) if cfg.nb_weight > 0 else None
    return cfg


def acc_base(cfg, n):
    return IF.run_fast_inference(cfg, get_P(), num_images=n, batch_size=min(150, n))


def acc_mit(cfg, n):
    return IM.run_mitigated_inference(cfg, get_P(), num_images=n, batch_size=min(150, n))


def _save(fig, name):
    S.save_individual(fig, os.path.join(FIGS, name))
    print(f"  wrote sweep_results_mitigated/figures/{name}")


def _overlay(ax, xs, base, mit, xlabel, logx=False):
    ax.plot(xs, base, "o-", color=BASE_C, lw=2.8, ms=8, markeredgewidth=1.2,
            label="Baseline FAST")
    ax.plot(xs, mit,  "s-", color=MIT_C,  lw=2.8, ms=8, markeredgewidth=1.2,
            label="Mitigated")
    ax.fill_between(xs, base, mit, where=[m >= b for m, b in zip(mit, base)],
                    color=FILL_C, alpha=0.18, interpolate=True)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
    ax.legend()


# ═══════════════════════════════════════════════════════════════════════════
# IR-drop
# ═══════════════════════════════════════════════════════════════════════════

def plot_cafm():
    print("[mit CAFM] accuracy vs line resistance")
    rlines = [0.1, 2.0, 8.0]              # Config B (was 6 -> 3)
    b, m = [], []
    for rl in rlines:
        cb = base_cfg(ir_drop=True, Rline=rl); cb.ir_drop_attn = False
        cm = mit_cfg(ir_drop=True, Rline=rl); cm.ir_drop_attn = False
        ab = acc_base(cb, N_MNA); am = acc_mit(cm, N_MNA)
        b.append(ab); m.append(am)
        print(f"    Rline={rl} Ω  base={ab:.2f}%  mit={am:.2f}%")
    _DATA["cafm"] = (rlines, b, m)
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_cafm(ax); ax.set_title("IR-drop mitigation (IR-cal + remap)")
    _save(fig, "mit_cafm_accuracy.png")
    return ("IR-drop\n(Rline=8Ω)", b[rlines.index(8.0)], m[rlines.index(8.0)])


def draw_cafm(ax):
    rlines, b, m = _DATA["cafm"]
    _overlay(ax, rlines, b, m, "Line resistance (Ω)")
    ax.set_ylim(0, 102)   # full percentage range, minimal top margin


# ═══════════════════════════════════════════════════════════════════════════
# D2D variation (uniform)
# ═══════════════════════════════════════════════════════════════════════════

def plot_variation():
    print("[mit variation] accuracy vs uniform γ")
    gammas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    b, m = [], []
    for g in gammas:
        ab = acc_base(base_cfg(ir_drop=False, gamma=g), N_FAST)
        am = acc_mit(mit_cfg(ir_drop=False, gamma=g), N_FAST)
        b.append(ab); m.append(am)
        print(f"    γ={g:.2f}  base={ab:.2f}%  mit={am:.2f}%")
    _DATA["variation"] = (gammas, b, m)
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_variation(ax); ax.set_title("D2D mitigation: cell redundancy (σ→σ/√R)")
    _save(fig, "mit_variation_accuracy.png")
    return ("D2D\n(γ=0.3)", b[gammas.index(0.3)], m[gammas.index(0.3)])


def draw_variation(ax):
    gammas, b, m = _DATA["variation"]
    _overlay(ax, gammas, b, m, "D2D variation factor γ")
    ax.axvline(0.4, ls="--", color="gray", alpha=0.7, lw=2.0)


# ═══════════════════════════════════════════════════════════════════════════
# D2D variation (random per-cell)
# ═══════════════════════════════════════════════════════════════════════════

def plot_variation_random():
    print("[mit variation_random] accuracy vs random per-cell γ")
    means = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    b, m = [], []
    for gbar in means:
        cb = base_cfg(ir_drop=False); cb.gamma_random = True
        cb.gamma_lo = 0.0; cb.gamma_hi = 2 * gbar
        cm = mit_cfg(ir_drop=False); cm.gamma_random = True
        cm.gamma_lo = 0.0; cm.gamma_hi = 2 * gbar
        ab = acc_base(cb, N_FAST); am = acc_mit(cm, N_FAST)
        b.append(ab); m.append(am)
        print(f"    γ̄={gbar:.2f}  base={ab:.2f}%  mit={am:.2f}%")
    _DATA["variation_random"] = (means, b, m)
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_variation_random(ax); ax.set_title("Random-γ mitigation: redundancy")
    _save(fig, "mit_variation_random_gamma.png")
    return ("Random γ\n(γ̄=0.15)", b[means.index(0.15)], m[means.index(0.15)])


def draw_variation_random(ax):
    means, b, m = _DATA["variation_random"]
    _overlay(ax, means, b, m, "Mean per-cell γ̄")


# ═══════════════════════════════════════════════════════════════════════════
# Retention
# ═══════════════════════════════════════════════════════════════════════════

def plot_retention():
    print("[mit retention] accuracy vs retention time (85 °C)")
    times = [0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    T = 358.15
    b, m = [], []
    for t in times:
        cb = base_cfg(ir_drop=False, ret_t=t); cb.retention_model = "physics"; cb.ret_T = T
        cm = mit_cfg(ir_drop=False, ret_t=t);  cm.retention_model = "physics"; cm.ret_T = T
        ab = acc_base(cb, N_FAST); am = acc_mit(cm, N_FAST)
        b.append(ab); m.append(am)
        print(f"    t={t:>9.0f}s  base={ab:.2f}%  mit={am:.2f}%")
    _DATA["retention"] = (times, b, m)
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_retention(ax); ax.set_title("Retention mitigation: time-aware scaling (85 °C)")
    _save(fig, "mit_retention_accuracy.png")
    return ("Retention\n(1e4 s,85°C)", b[times.index(1e4)], m[times.index(1e4)])


def draw_retention(ax):
    times, b, m = _DATA["retention"]
    xs = [max(t, 0.5) for t in times]
    ax.plot(xs, b, "o-", color=BASE_C, lw=2.8, ms=8, markeredgewidth=1.2,
            label="Baseline FAST")
    ax.plot(xs, m, "s-", color=MIT_C,  lw=2.8, ms=8, markeredgewidth=1.2,
            label="Mitigated")
    ax.fill_between(xs, b, m, color=FILL_C, alpha=0.18)
    ax.set_xscale("log"); ax.set_xlabel("Retention time (s)")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend()


# ═══════════════════════════════════════════════════════════════════════════
# SAF
# ═══════════════════════════════════════════════════════════════════════════

def plot_saf():
    print("[mit SAF] accuracy vs SA0 / SA1 proportion")
    props = [0.0, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12]
    b0, m0, b1, m1 = [], [], [], []
    for p in props:
        b0.append(acc_base(base_cfg(ir_drop=False, p_sa0=p), N_FAST))
        m0.append(acc_mit(mit_cfg(ir_drop=False, p_sa0=p), N_FAST))
        b1.append(acc_base(base_cfg(ir_drop=False, p_sa1=p), N_FAST))
        m1.append(acc_mit(mit_cfg(ir_drop=False, p_sa1=p), N_FAST))
        print(f"    p={p:.2f}  SA1 base={b1[-1]:.1f}% mit={m1[-1]:.1f}%")
    _DATA["saf"] = (props, b0, m0, b1, m1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    draw_saf(ax[0], which="sa0"); ax[0].set_title("SA0 (→Gmin)")
    draw_saf(ax[1], which="sa1"); ax[1].set_title("SA1 (→Gmax): zero-weight map")
    fig.suptitle("SAF mitigation: zero-weight fault mapping")
    _save(fig, "mit_saf_accuracy.png")
    return ("SAF SA1\n(6%)", b1[props.index(0.06)], m1[props.index(0.06)])


def draw_saf(ax, which="sa1"):
    props, b0, m0, b1, m1 = _DATA["saf"]
    xs = [p * 100 for p in props]
    base, mit = (b1, m1) if which == "sa1" else (b0, m0)
    ax.plot(xs, base, "o-", color=BASE_C, lw=2.8, ms=8, markeredgewidth=1.2,
            label="Baseline")
    ax.plot(xs, mit,  "s-", color=MIT_C,  lw=2.8, ms=8, markeredgewidth=1.2,
            label="Mitigated")
    ax.fill_between(xs, base, mit, where=[a >= c for a, c in zip(mit, base)],
                    color=FILL_C, alpha=0.18, interpolate=True)
    ax.set_xlabel("Stuck-at-fault proportion (%)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()


# ═══════════════════════════════════════════════════════════════════════════
# On/off ratio
# ═══════════════════════════════════════════════════════════════════════════

def plot_ronoff():
    print("[mit ronoff] accuracy vs on/off ratio (Rline=3 Ω)")
    Gmax = 100e-6
    ratios = [2, 10, 100]                 # Config B (was 6 -> 3)
    rl = 3.0
    b, m = [], []
    for r in ratios:
        cb = base_cfg(ir_drop=True, Rline=rl, Gmax=Gmax, Gmin=Gmax / r); cb.ir_drop_attn = False
        cm = mit_cfg(ir_drop=True, Rline=rl, Gmax=Gmax, Gmin=Gmax / r); cm.ir_drop_attn = False
        ab = acc_base(cb, N_MNA); am = acc_mit(cm, N_MNA)
        b.append(ab); m.append(am)
        print(f"    ratio={r:>4d}×  base={ab:.2f}%  mit={am:.2f}%")
    _DATA["ronoff"] = (ratios, b, m)
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_ronoff(ax); ax.set_title("On/off-ratio mitigation under IR-drop (Rline=3 Ω)")
    _save(fig, "mit_ronoff_accuracy.png")
    return ("On/off\n(10×,3Ω)", b[ratios.index(10)], m[ratios.index(10)])


def draw_ronoff(ax):
    ratios, b, m = _DATA["ronoff"]
    _overlay(ax, ratios, b, m, "On/off ratio (Roff/Ron)", logx=True)
    ax.set_ylim(0, 102)   # full percentage range, minimal top margin


# ═══════════════════════════════════════════════════════════════════════════
# AD/DA precision heatmaps
# ═══════════════════════════════════════════════════════════════════════════

def plot_adda():
    print("[mit adda] accuracy vs weight × AD/DA precision")
    wbits = [2, 3, 4, 6]
    abits = [2, 3, 4, 6]
    gb = np.zeros((len(wbits), len(abits)))
    gm = np.zeros((len(wbits), len(abits)))
    for i, wb in enumerate(wbits):
        for j, ab in enumerate(abits):
            gb[i, j] = acc_base(base_cfg(ir_drop=False, nb_weight=wb, NB=ab), N_FAST)
            gm[i, j] = acc_mit(mit_cfg(ir_drop=False, nb_weight=wb, NB=ab), N_FAST)
        print(f"    wbits={wb} done")
    _DATA["adda"] = (wbits, abits, gb, gm)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    _adda_panel(ax[0], gb, "Baseline", 0)
    _adda_panel(ax[1], gm, "Mitigated", 1)
    _adda_panel(ax[2], gm - gb, "Δ (mit − base)", 2)
    fig.suptitle("Weight × AD/DA precision: baseline vs mitigated")
    _save(fig, "mit_adda_precision.png")


def _adda_panel(ax, g, ttl, k):
    wbits, abits, _, _ = _DATA["adda"]
    cmap = "viridis" if k < 2 else "RdYlGn"
    vmin, vmax = (0, 100) if k < 2 else (-20, 20)
    im = ax.imshow(g, cmap=cmap, origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(abits))); ax.set_xticklabels(abits)
    ax.set_yticks(range(len(wbits))); ax.set_yticklabels(wbits)
    ax.set_xlabel("AD/DA precision (bit)"); ax.set_ylabel("Weight precision (bit)")
    ax.set_title(ttl)
    for i in range(len(wbits)):
        for j in range(len(abits)):
            ax.text(j, i, f"{g[i,j]:.0f}", ha="center", va="center",
                    color="white" if (k < 2 and g[i, j] < 55) else "black",
                    fontsize=10, fontweight="bold")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im


def draw_adda_delta(ax):
    wbits, abits, gb, gm = _DATA["adda"]
    _adda_panel(ax, gm - gb, "Δ accuracy (mit − base)", 2)


# ═══════════════════════════════════════════════════════════════════════════
# Summary bar
# ═══════════════════════════════════════════════════════════════════════════

def plot_summary(points):
    print("[mit summary] baseline-vs-mitigated bar chart")
    _DATA["summary"] = points
    fig, ax = plt.subplots(figsize=(11, 5.4))
    draw_summary(ax); ax.set_title("Mitigation gain per non-ideality")
    _save(fig, "mit_summary_bar.png")


def draw_summary(ax):
    points = _DATA["summary"]
    labels = [p[0] for p in points]
    base = [p[1] for p in points]
    mit  = [p[2] for p in points]
    x = np.arange(len(labels)); w = 0.38
    bars_b = ax.bar(x - w / 2, base, w, label="Baseline FAST", color=BASE_C,
                    edgecolor="black", linewidth=0.8)
    bars_m = ax.bar(x + w / 2, mit,  w, label="Mitigated",     color=MIT_C,
                    edgecolor="black", linewidth=0.8)
    for bars in (bars_b, bars_m):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{b.get_height():.0f}", ha="center", fontsize=9,
                    fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend()


# ═══════════════════════════════════════════════════════════════════════════
# Combined landscape figure — matches mit_combined_reference.png exactly
# ═══════════════════════════════════════════════════════════════════════════
#
# Reference: 7500×3333 px @ 300 dpi = 25×11.11 in, ratio 2.2502:1 (landscape).
# We scale to 22×9.78 in, preserving the exact 2.25:1 aspect ratio.
# Layout: 2 rows × 3 columns
#   Row 0: a) IR-drop  |  b) D2D uniform γ  |  c) Random per-cell γ
#   Row 1: d) Retention  |  e) SAF (2 sub-panels SA0+SA1)  |  f) On/off ratio
# Panels NOT in reference (adda, summary) are excluded from combined figure.
# No titles, no suptitle — only panel letters + axis labels + legends.

_COMB_W   = 22.0
_COMB_H   = 22.0 / 2.25    # ≈ 9.78 in  (preserves 2.25:1 landscape ratio)
_COMB_DPI = 300

# Fonts ≥1.5× reference visible sizes
_TICK_FS  = 16
_LABEL_FS = 18
_LEG_FS   = 13
_PAN_FS   = 22
_LW_C     = 2.8
_MS_C     = 8


def plot_combined():
    """
    Landscape combined figure exactly matching mit_combined_reference.png.
    Called automatically at the end of the run.
    Skips gracefully if any panel data is missing.
    """
    needed = {"cafm", "variation", "variation_random", "retention", "saf", "ronoff"}
    if not (needed & set(_DATA.keys())):
        print("  (combined) no cached data — nothing to combine")
        return

    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    fig = plt.figure(figsize=(_COMB_W, _COMB_H))
    gs  = GridSpec(2, 3, figure=fig,
                   left=0.07, right=0.97,
                   top=0.93, bottom=0.11,
                   wspace=0.40, hspace=0.52)

    def _pl(ax, letter):
        """Bold panel letter outside top-left of axes."""
        ax.text(-0.15, 1.06, f"{letter})",
                transform=ax.transAxes,
                fontsize=_PAN_FS, fontweight="bold",
                va="bottom", ha="left", clip_on=False)

    def _sf(ax):
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=_TICK_FS)
        for sp in ax.spines.values():
            sp.set_linewidth(1.3)

    def _leg(ax, **kw):
        kw.setdefault("fontsize",      _LEG_FS)
        kw.setdefault("handlelength",  0.9)
        kw.setdefault("handletextpad", 0.4)
        kw.setdefault("labelspacing",  0.22)
        kw.setdefault("borderpad",     0.35)
        kw.setdefault("framealpha",    0.92)
        kw.setdefault("edgecolor",     "0.4")
        ax.legend(**kw)

    def _ov(ax, xs, base, mit, xlabel, logx=False):
        """Overlay baseline vs mitigated with a filled improvement band."""
        ax.plot(xs, base, "o-", color=BASE_C, lw=_LW_C, ms=_MS_C,
                markeredgewidth=1.2, label="Baseline FAST")
        ax.plot(xs, mit,  "s-", color=MIT_C,  lw=_LW_C, ms=_MS_C,
                markeredgewidth=1.2, label="Mitigated")
        ax.fill_between(xs, base, mit,
                        where=[m >= b for m, b in zip(mit, base)],
                        color=FILL_C, alpha=0.18, interpolate=True)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel,       fontsize=_LABEL_FS, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
        ax.set_ylim(0, 102)
        _sf(ax)

    # ── Panel a: IR-drop (line resistance sweep) ─────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    if "cafm" in _DATA:
        rlines, b, m = _DATA["cafm"]
        _ov(ax_a, rlines, b, m, "Line resistance (Ω)")
        # Both curves start high, decline: upper-right of axes is open
        _leg(ax_a, loc="upper right")
        _pl(ax_a, "a")
    else:
        ax_a.axis("off")

    # ── Panel b: D2D uniform variation γ ────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    if "variation" in _DATA:
        gammas, b, m = _DATA["variation"]
        _ov(ax_b, gammas, b, m, "D2D variation factor γ")
        ax_b.axvline(0.4, ls="--", color="#1a1a1a", lw=2.2, alpha=0.85)
        _leg(ax_b, loc="upper right")
        _pl(ax_b, "b")
    else:
        ax_b.axis("off")

    # ── Panel c: Random per-cell γ ───────────────────────────────────────────
    ax_c = fig.add_subplot(gs[0, 2])
    if "variation_random" in _DATA:
        means, b, m = _DATA["variation_random"]
        _ov(ax_c, means, b, m, "Mean per-cell γ̄")
        _leg(ax_c, loc="upper right")
        _pl(ax_c, "c")
    else:
        ax_c.axis("off")

    # ── Panel d: Retention (log-time sweep, 85°C) ────────────────────────────
    ax_d = fig.add_subplot(gs[1, 0])
    if "retention" in _DATA:
        times, b, m = _DATA["retention"]
        xs = [max(t, 0.5) for t in times]
        ax_d.plot(xs, b, "o-", color=BASE_C, lw=_LW_C, ms=_MS_C,
                  markeredgewidth=1.2, label="Baseline FAST")
        ax_d.plot(xs, m, "s-", color=MIT_C,  lw=_LW_C, ms=_MS_C,
                  markeredgewidth=1.2, label="Mitigated")
        ax_d.fill_between(xs, b, m, color=FILL_C, alpha=0.18)
        ax_d.set_xscale("log")
        ax_d.set_xlabel("Retention time (s)", fontsize=_LABEL_FS, fontweight="bold")
        ax_d.set_ylabel("Accuracy (%)",        fontsize=_LABEL_FS, fontweight="bold")
        ax_d.set_ylim(0, 100)
        _leg(ax_d, loc="upper right")
        _sf(ax_d); _pl(ax_d, "d")
    else:
        ax_d.axis("off")

    # ── Panel e: SAF — two sub-panels (SA0 and SA1) inside one grid cell ─────
    if "saf" in _DATA:
        sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.48)
        ax_e0 = fig.add_subplot(sub[0, 0])
        ax_e1 = fig.add_subplot(sub[0, 1])
        props, b0, m0, b1, m1 = _DATA["saf"]
        xs = [p * 100 for p in props]
        # Reduce font sizes slightly to fit in the sub-panel
        tf, lf, lf2 = _TICK_FS - 2, _LABEL_FS - 2, _LEG_FS - 2
        for ax_sub, base, mit, stitle in [
            (ax_e0, b0, m0, "SA0 (→Gmin)"),
            (ax_e1, b1, m1, "SA1 (→Gmax)"),
        ]:
            ax_sub.plot(xs, base, "o-", color=BASE_C, lw=_LW_C - 0.4,
                        ms=_MS_C - 1, markeredgewidth=1.0, label="Baseline")
            ax_sub.plot(xs, mit,  "s-", color=MIT_C,  lw=_LW_C - 0.4,
                        ms=_MS_C - 1, markeredgewidth=1.0, label="Mitigated")
            ax_sub.fill_between(
                xs, base, mit,
                where=[a >= c for a, c in zip(mit, base)],
                color=FILL_C, alpha=0.18, interpolate=True,
            )
            # sub-panel title identifies SA type (kept per reference layout)
            ax_sub.set_title(stitle, fontsize=lf, fontweight="bold", pad=4)
            ax_sub.set_xlabel("SAF proportion (%)", fontsize=lf, fontweight="bold")
            ax_sub.set_ylabel("Accuracy (%)",        fontsize=lf, fontweight="bold")
            ax_sub.set_ylim(0, 100)
            ax_sub.legend(fontsize=lf2, loc="upper right",
                          handlelength=0.8, labelspacing=0.20,
                          borderpad=0.30, framealpha=0.92, edgecolor="0.4")
            ax_sub.grid(False)
            ax_sub.tick_params(axis="both", labelsize=tf)
            for sp in ax_sub.spines.values():
                sp.set_linewidth(1.3)
        _pl(ax_e0, "e")
    else:
        fig.add_subplot(gs[1, 1]).axis("off")

    # ── Panel f: On/off ratio under IR-drop ─────────────────────────────────
    ax_f = fig.add_subplot(gs[1, 2])
    if "ronoff" in _DATA:
        ratios, b, m = _DATA["ronoff"]
        _ov(ax_f, ratios, b, m, "On/off ratio (Roff/Ron)", logx=True)
        # Both curves start low at ratio=2 and rise → upper-left is open
        _leg(ax_f, loc="upper left")
        _pl(ax_f, "f")
    else:
        ax_f.axis("off")

    fig.savefig(
        os.path.join(FIGS, "mit_combined.png"),
        dpi=_COMB_DPI, bbox_inches="tight", pad_inches=0.06,
    )
    plt.close(fig)
    print("  wrote sweep_results_mitigated/figures/mit_combined.png")


# ───────────────────────────────────────────────────────────────────────────

ALL = {
    "cafm":             plot_cafm,
    "variation":        plot_variation,
    "variation_random": plot_variation_random,
    "retention":        plot_retention,
    "saf":              plot_saf,
    "ronoff":           plot_ronoff,
    "adda":             plot_adda,
}


def main():
    global N_FAST, N_MNA
    ap = argparse.ArgumentParser(description="Mitigated vs baseline comparison analysis")
    ap.add_argument("--only", nargs="*", choices=list(ALL.keys()) + ["summary"])
    ap.add_argument("--no-combined", action="store_true",
                    help="skip the combined A4 superset figure")
    ap.add_argument("--n_fast", type=int, default=N_FAST)
    ap.add_argument("--n_mna",  type=int, default=N_MNA)
    ap.add_argument("--resume", action="store_true",
                    help="skip panels already completed in the on-disk cache")
    args = ap.parse_args()
    N_FAST, N_MNA = args.n_fast, args.n_mna

    import pickle
    ap_resume = args.resume
    chosen = args.only or (list(ALL.keys()) + ["summary"])
    print(f"Mitigated analysis — plots: {', '.join(chosen)}  "
          f"(N_FAST={N_FAST}, N_MNA={N_MNA})", flush=True)

    # Resumable cache: persist _DATA, completed-panel set and the summary points
    # so an interrupted run resumes instead of restarting.
    cache = os.path.join(FIGS, "_mit_cache.pkl")
    done, summary_points = set(), []
    if ap_resume and os.path.exists(cache):
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        _DATA.update(blob.get("data", {})); done = set(blob.get("done", []))
        summary_points = blob.get("summary", [])
        print(f"[resume] loaded {len(done)} panels: {sorted(done)}", flush=True)

    for name in chosen:
        if name == "summary" or name in done:
            if name in done:
                print(f"[skip] {name} (cached)", flush=True)
            continue
        print(f"[run ] {name}", flush=True)
        ret = ALL[name]()
        if ret is not None:
            summary_points.append(ret)
        done.add(name)
        with open(cache, "wb") as f:
            pickle.dump({"data": _DATA, "done": done, "summary": summary_points}, f)
    if "summary" in chosen and summary_points:
        plot_summary(summary_points)
    if not args.no_combined:
        plot_combined()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
