#!/usr/bin/env python
"""
fast_analysis.py
================
Analysis of memristor non-ideal effects on the ReCAT ViT-CIFAR-10 accelerator,
reproducing the figures of the FAST paper (Jiang et al. 2025, s11432-024-4240-x)
— but for the ViT transformer (not the paper's LeNet-5) on CIFAR-10.

Individual figures (unchanged names, restyled — big fonts, thick lines, no grid)
are written to sweep_results/figures/, and a combined A4-embeddable superset of
ALL FAST panels is written to sweep_results/figures/fast_combined.png with panels
labelled (a), (b), ...  Each expensive sweep is computed once and reused for both
the individual figure and the superset (data is cached in _DATA).

Run inside the WSL venv:
  source .venv/bin/activate && python fast_analysis.py            # all figures
  python fast_analysis.py --only variation saf                    # a subset
"""

import argparse
import copy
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

from fast_simulator import (
    FastConfig, crossbar_vmm, weights_to_conductance, apply_retention,
    apply_saf, _solve_crossbar, dac_quantize, cell_voltage_distribution,
    random_conductance_array, retention_time_constant,
)
import inference_fast as IF

ROOT = os.path.dirname(os.path.abspath(__file__))
# Output routing overridable (FAST_FIGS) so the same script serves the MNIST and
# CIFAR-10 result sets; the CIFAR driver points it at manuscript_figures_CIFAR/.
FIGS = os.environ.get("FAST_FIGS", os.path.join(ROOT, "sweep_results", "figures"))
os.makedirs(FIGS, exist_ok=True)

# Subset sizes (images) — conductance sweeps are cheap; MNA sweeps are pricier.
N_FAST = 500        # ir_drop=False sweeps
N_MNA  = 36         # ir_drop=True (MNA) panels: Config B de-snapped resolution

_MODEL = {"P": None}
_DATA  = {}         # cache of computed series, keyed by analysis name


def get_P():
    if _MODEL["P"] is None:
        _, P = IF.load_vit(IF.find_checkpoint())
        _MODEL["P"] = P
    return _MODEL["P"]


def clean_cfg(ir_drop=False, **kw):
    """A clean operating point; sweeps perturb one knob from here."""
    cfg = FastConfig(ir_drop=ir_drop, Rline=1.0, gamma=0.0, p_sa0=0.0, p_sa1=0.0,
                     ret_t=0.0, ret_v=0.0, NB=8, nb_weight=8)
    for k, v in kw.items():
        setattr(cfg, k, v)
    cfg.levels = 2 ** cfg.nb_weight
    return cfg


def acc(cfg, n):
    return IF.run_fast_inference(cfg, get_P(), num_images=n, batch_size=min(150, n))


def _save(fig, name):
    S.save_individual(fig, os.path.join(FIGS, name))
    print(f"  wrote sweep_results/figures/{name}")


# ═══════════════════════════════════════════════════════════════════════════
# Each analysis provides compute+draw helpers so the individual figure and the
# combined superset share one computation.  draw_*() render a single axis from
# the cached _DATA and are used by the superset.
# ═══════════════════════════════════════════════════════════════════════════

# ── Fig 6a — IR-drop voltage maps ───────────────────────────────────────────

def plot_irdrop_voltage():
    print("[Fig 6a] IR-drop voltage maps")
    M = N = 64
    rng = np.random.default_rng(0)
    G = rng.uniform(20e-6, 100e-6, size=(M, N))
    cfg = FastConfig(Rline=2.0, NB=0)
    Vin = np.full((M, 1), cfg.Vref)
    _, a, b = _solve_crossbar(G, Vin, cfg)
    a = a[:, :, 0] / cfg.Vref
    b = b[:, :, 0] / cfg.Vref
    _DATA["irdrop_voltage"] = (a, b, cfg.Rline)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    im0 = ax[0].imshow(a, cmap="viridis", aspect="auto")
    ax[0].set_title("Top electrode (input side)")
    ax[0].set_xlabel("Column"); ax[0].set_ylabel("Row"); fig.colorbar(im0, ax=ax[0])
    im1 = ax[1].imshow(b, cmap="magma", aspect="auto")
    ax[1].set_title("Bottom electrode (output side)")
    ax[1].set_xlabel("Column"); ax[1].set_ylabel("Row"); fig.colorbar(im1, ax=ax[1])
    fig.suptitle(f"IR-drop voltage distribution, {M}×{N} crossbar, Rline={cfg.Rline} Ω")
    _save(fig, "fast_irdrop_voltage.png")


def draw_irdrop_voltage(ax):
    a, b, rl = _DATA["irdrop_voltage"]
    im = ax.imshow(a, cmap="viridis", aspect="auto")
    ax.set_xlabel("Column"); ax.set_ylabel("Row")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ── Fig 6b,c — Ron/Roff cell-voltage distribution ───────────────────────────

def plot_irdrop_distribution():
    print("[Fig 6b,c] Ron/Roff-variation normalized cell-voltage distribution")
    M = N = 64
    rng = np.random.default_rng(1)
    rlines = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
    ratios = {"ratio 5×": (10e3, 50e3), "ratio 10×": (10e3, 100e3),
              "ratio 50×": (10e3, 500e3), "ratio 100×": (10e3, 1.0e6)}
    ranges = {"1–10 kΩ": (1e3, 10e3), "10–100 kΩ": (10e3, 100e3),
              "100k–1 MΩ": (100e3, 1.0e6)}

    def summarise(devices):
        stats, dists = {}, {}
        for name, (Ron, Roff) in devices.items():
            Gmin, Gmax = 1.0 / Roff, 1.0 / Ron
            G = random_conductance_array((M, N), Ron, Roff, rng)
            means, stds, last = [], [], None
            for rl in rlines:
                cfg = FastConfig(Rline=rl, NB=0, Gmin=Gmin, Gmax=Gmax)
                vcell = cell_voltage_distribution(G, cfg)
                means.append(vcell.mean()); stds.append(vcell.std())
                last = vcell.ravel()
            stats[name] = (np.array(means), np.array(stds)); dists[name] = last
        return stats, dists

    stats_b, dist_b = summarise(ratios)
    stats_c, dist_c = summarise(ranges)
    _DATA["irdrop_dist"] = (rlines, stats_b, dist_b, stats_c, dist_c)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6))
    for name, (m, s) in stats_b.items():
        ax[0, 0].errorbar(rlines, m, yerr=s, marker="o", capsize=4, label=name)
    ax[0, 0].set_title("(b) Different on/off ratios")
    ax[0, 0].set_xlabel("Line resistance (Ω)")
    ax[0, 0].set_ylabel("Norm. cell voltage"); ax[0, 0].legend(fontsize=9)
    for name, d in dist_b.items():
        ax[0, 1].hist(d, bins=40, alpha=0.55, density=True, label=name)
    ax[0, 1].set_title(f"(b) Distribution @ Rline={rlines[-1]:.0f} Ω")
    ax[0, 1].set_xlabel("Norm. cell voltage"); ax[0, 1].set_ylabel("Density")
    ax[0, 1].legend(fontsize=9)
    for name, (m, s) in stats_c.items():
        ax[1, 0].errorbar(rlines, m, yerr=s, marker="s", capsize=4, label=name)
    ax[1, 0].set_title("(c) Different resistance ranges")
    ax[1, 0].set_xlabel("Line resistance (Ω)")
    ax[1, 0].set_ylabel("Norm. cell voltage"); ax[1, 0].legend(fontsize=9)
    for name, d in dist_c.items():
        ax[1, 1].hist(d, bins=40, alpha=0.55, density=True, label=name)
    ax[1, 1].set_title(f"(c) Distribution @ Rline={rlines[-1]:.0f} Ω")
    ax[1, 1].set_xlabel("Norm. cell voltage"); ax[1, 1].set_ylabel("Density")
    ax[1, 1].legend(fontsize=9)
    fig.suptitle("IR-drop normalized cell-voltage distribution vs on/off ratio & range")
    _save(fig, "fast_irdrop_distribution.png")
    for tag, st in (("ratios", stats_b), ("ranges", stats_c)):
        for name, (m, s) in st.items():
            print(f"    [{tag}] {name:12s}  Vnorm@Rline={rlines[-1]:.0f}Ω = "
                  f"{m[-1]:.3f} ± {s[-1]:.3f}")


def draw_irdrop_distribution(ax):
    rlines, stats_b, _, _, _ = _DATA["irdrop_dist"]
    for name, (m, s) in stats_b.items():
        ax.errorbar(rlines, m, yerr=s, marker="o", capsize=4, label=name)
    ax.set_xlabel("Line resistance (Ω)"); ax.set_ylabel("Norm. cell voltage")
    ax.legend(fontsize=8)


# ── Ron/Roff accuracy sweep ─────────────────────────────────────────────────

def plot_ronoff_accuracy():
    print("[Ron/Roff] accuracy vs on/off ratio (Gmax/Gmin), MNA IR-drop")
    Gmax = 100e-6
    ratios = [2, 10, 100]                 # Config B (was 7 -> 3)
    rlines = [1.0, 3.0, 5.0]
    series = {}
    for rl in rlines:
        accs = []
        for r in ratios:
            cfg = clean_cfg(ir_drop=True, Rline=rl, Gmax=Gmax, Gmin=Gmax / r)
            cfg.ir_drop_attn = False
            a = acc(cfg, N_MNA); accs.append(a)
            print(f"    Rline={rl:.0f}Ω  ratio={r:>4d}×  acc={a:.2f}%")
        series[rl] = accs
    _DATA["ronoff_acc"] = (ratios, series)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_ronoff_accuracy(ax)
    ax.set_title("Accuracy vs device on/off ratio under IR-drop")
    _save(fig, "fast_ronoff_accuracy.png")


def draw_ronoff_accuracy(ax):
    ratios, series = _DATA["ronoff_acc"]
    colors = ["tab:blue", "tab:orange", "tab:red"]
    for (rl, accs), col in zip(series.items(), colors):
        ax.plot(ratios, accs, "o-", color=col, label=f"Rline={rl:.0f} Ω")
    ax.set_xscale("log")
    ax.set_xlabel("On/off ratio (Roff/Ron)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102); ax.legend()   # full percentage range, minimal top margin


# ── Fig 7a — retention conductance levels ───────────────────────────────────

def plot_retention_levels():
    print("[Fig 7a] retention of 16 conductance levels (physics model, 85 °C)")
    T = 358.15
    cfg = FastConfig(retention_model="physics", ret_T=T)
    tau = retention_time_constant(cfg)
    levels = np.linspace(cfg.Gmin, cfg.Gmax, 16)
    times = np.logspace(0, 7, 60)
    decay = np.exp(-(times / tau) ** cfg.ret_beta)
    _DATA["retention_levels"] = (times, levels, decay, cfg.Gmin, tau)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    draw_retention_levels(ax)
    ax.set_title("Retention of 16 levels — Arrhenius oxygen-vacancy relaxation")
    _save(fig, "fast_retention_levels.png")


def draw_retention_levels(ax):
    times, levels, decay, Gmin, tau = _DATA["retention_levels"]
    for G0 in levels:
        ax.plot(times, (Gmin + (G0 - Gmin) * decay) * 1e6, lw=2.0)
    ax.axvline(tau, ls="--", color="gray", alpha=0.8, lw=2.0,
               label=f"τ(85 °C)≈{tau:.0e} s")
    ax.set_xscale("log")
    ax.set_xlabel("Retention time (s)"); ax.set_ylabel("Conductance (µS)")
    ax.legend()


# ── Fig 7b — retention accuracy ─────────────────────────────────────────────

def plot_retention_accuracy():
    print("[Fig 7b] accuracy vs retention time (physics model, two temperatures)")
    times = [0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    series = {}
    for T in (358.15, 398.15):
        accs = []
        for t in times:
            cfg = clean_cfg(ir_drop=False, ret_t=t)
            cfg.retention_model = "physics"; cfg.ret_T = T
            a = acc(cfg, N_FAST); accs.append(a)
            print(f"    T={T-273.15:.0f}°C t={t:>9.0f}s  acc={a:.2f}%")
        tau = retention_time_constant(FastConfig(retention_model="physics", ret_T=T))
        series[T] = (accs, tau)
    _DATA["retention"] = (times, series)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_retention_accuracy(ax)
    ax.set_title("ViT-CIFAR-10 accuracy vs retention (Arrhenius model)")
    _save(fig, "fast_retention_accuracy.png")


def draw_retention_accuracy(ax):
    times, series = _DATA["retention"]
    colors = {358.15: "tab:blue", 398.15: "tab:red"}
    for T, (accs, tau) in series.items():
        ax.plot([max(t, 0.5) for t in times], accs, "o-", color=colors[T],
                label=f"{T-273.15:.0f} °C")
    ax.set_xscale("log"); ax.set_xlabel("Retention time (s)")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend()


# ── Fig 7c — variation accuracy ─────────────────────────────────────────────

def plot_variation_accuracy():
    print("[Fig 7c] accuracy vs D2D variation γ")
    gammas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    accs = []
    for g in gammas:
        a = acc(clean_cfg(ir_drop=False, gamma=g), N_FAST); accs.append(a)
        print(f"    γ={g:.2f}  acc={a:.2f}%")
    _DATA["variation"] = (gammas, accs)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_variation_accuracy(ax)
    ax.set_title("Accuracy decreasing as variation γ increases")
    _save(fig, "fast_variation_accuracy.png")


def draw_variation_accuracy(ax):
    gammas, accs = _DATA["variation"]
    ax.plot(gammas, accs, "s-", color="tab:red")
    ax.axvline(0.4, ls="--", color="gray", alpha=0.8, lw=2.0, label="γ=0.4 knee")
    ax.set_xlabel("D2D variation factor γ"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()


# ── Fig 7c-bis — uniform vs random γ ────────────────────────────────────────

def plot_variation_random_gamma():
    print("[Fig 7c-bis] accuracy: uniform γ vs random per-cell γ")
    means = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    acc_uniform, acc_random = [], []
    for gbar in means:
        au = acc(clean_cfg(ir_drop=False, gamma=gbar), N_FAST)
        cr = clean_cfg(ir_drop=False, gamma=0.0)
        cr.gamma_random = True; cr.gamma_lo = 0.0; cr.gamma_hi = 2.0 * gbar
        ar = acc(cr, N_FAST)
        acc_uniform.append(au); acc_random.append(ar)
        print(f"    γ̄={gbar:.2f}  uniform={au:.2f}%  random={ar:.2f}%")
    cfix = clean_cfg(ir_drop=False, gamma=0.0)
    cfix.gamma_random = True; cfix.gamma_lo, cfix.gamma_hi = 0.05, 0.25
    a_fix = acc(cfix, N_FAST)
    _DATA["variation_random"] = (means, acc_uniform, acc_random, a_fix)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_variation_random_gamma(ax)
    ax.set_title("D2D variation: uniform vs random per-cell γ")
    _save(fig, "fast_variation_random_gamma.png")


def draw_variation_random_gamma(ax):
    means, acc_uniform, acc_random, a_fix = _DATA["variation_random"]
    ax.plot(means, acc_uniform, "s-", color="#d62728", lw=2.8, ms=8,
            markeredgewidth=1.2, label="uniform γ")
    ax.plot(means, acc_random,  "o-", color="#1f77b4", lw=2.8, ms=8,
            markeredgewidth=1.2, label="random γ∼U[0,2γ̄]")
    ax.axhline(a_fix, ls=":", color="#ff7f0e", lw=2.6,
               label=f"γ∈[0.05,0.25]: {a_fix:.0f}%")
    ax.set_xlabel("Mean per-cell γ̄"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend(fontsize=8)


# ── Fig 8a — SAF ΔG ─────────────────────────────────────────────────────────

def plot_saf_deltaG():
    print("[Fig 8a] ΔG under 5% SA0 + 5% SA1")
    P = get_P()
    W = P["blocks"][0]["fc1"][:64, :64]   # first encoder block's FFN1 (multi-block P)
    cfg = FastConfig()
    Gpos, _ = weights_to_conductance(W / (np.abs(W).max() + 1e-9), cfg)
    rng = np.random.default_rng(3)
    _, dG = apply_saf(Gpos, FastConfig(p_sa0=0.05, p_sa1=0.05), rng)
    _DATA["saf_deltaG"] = dG

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    im = ax[0].imshow(dG * 1e6, cmap="coolwarm", aspect="auto")
    ax[0].set_title("ΔG = G_ideal − G_SAF (µS)")
    ax[0].set_xlabel("Column"); ax[0].set_ylabel("Row"); fig.colorbar(im, ax=ax[0])
    ax[1].hist((dG * 1e6).ravel(), bins=40, color="tab:purple", alpha=0.85)
    ax[1].set_title("ΔG distribution"); ax[1].set_xlabel("ΔG (µS)")
    ax[1].set_ylabel("Count")
    fig.suptitle("Conductance change of a crossbar under 5% SA0 + 5% SA1")
    _save(fig, "fast_saf_deltaG.png")


def draw_saf_deltaG(ax):
    dG = _DATA["saf_deltaG"]
    ax.hist((dG * 1e6).ravel(), bins=40, color="tab:purple", alpha=0.85)
    ax.set_xlabel("ΔG (µS)"); ax.set_ylabel("Count")


# ── Fig 8b — SAF accuracy ───────────────────────────────────────────────────

def plot_saf_accuracy():
    print("[Fig 8b] accuracy vs SAF proportion")
    props = [0.0, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12]
    acc_sa0, acc_sa1 = [], []
    for p in props:
        acc_sa0.append(acc(clean_cfg(ir_drop=False, p_sa0=p), N_FAST))
        acc_sa1.append(acc(clean_cfg(ir_drop=False, p_sa1=p), N_FAST))
        print(f"    p={p:.2f}  SA0={acc_sa0[-1]:.2f}%  SA1={acc_sa1[-1]:.2f}%")
    _DATA["saf"] = (props, acc_sa0, acc_sa1)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_saf_accuracy(ax)
    ax.set_title("Accuracy vs SAF proportion (SA1 impact > SA0)")
    _save(fig, "fast_saf_accuracy.png")


def draw_saf_accuracy(ax):
    props, acc_sa0, acc_sa1 = _DATA["saf"]
    xs = [p * 100 for p in props]
    ax.plot(xs, acc_sa0, "o-", label="SA0 (→Gmin)", color="tab:green")
    ax.plot(xs, acc_sa1, "s-", label="SA1 (→Gmax)", color="tab:orange")
    ax.set_xlabel("Stuck-at-fault proportion (%)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()


# ── Fig 9a — throughput rows ────────────────────────────────────────────────

def plot_throughput_rows():
    print("[Fig 9a] accuracy vs array rows (IR-drop), w/ & w/o AFM")
    rows = [64, 128, 256]                 # Config B (was 6 -> 3)
    acc_no, acc_afm = [], []
    for r in rows:
        rl = 1.0 * (r / 64.0)
        c0 = clean_cfg(ir_drop=True, Rline=rl); c0.ir_drop_attn = False
        c1 = clean_cfg(ir_drop=True, Rline=rl, afm_B=1.0 + 0.10 * rl); c1.ir_drop_attn = False
        acc_no.append(acc(c0, N_MNA)); acc_afm.append(acc(c1, N_MNA))
        print(f"    rows={r}  w/o AFM={acc_no[-1]:.2f}%  w/ AFM={acc_afm[-1]:.2f}%")
    _DATA["throughput"] = (rows, acc_no, acc_afm)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_throughput_rows(ax)
    ax.set_title("Accuracy vs array rows under IR-drop (AFM recovery)")
    _save(fig, "fast_throughput_rows.png")


def draw_throughput_rows(ax):
    rows, acc_no, acc_afm = _DATA["throughput"]
    ax.plot(rows, acc_no, "o-", label="w/o AFM", color="tab:red")
    ax.plot(rows, acc_afm, "s-", label="w/ AFM", color="tab:blue")
    ax.axhline(90, ls="--", color="gray", alpha=0.7, lw=2.0, label="90% line")
    ax.set_xlabel("Crossbar rows"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()


# ── Fig 9b — AD/DA precision heatmap ────────────────────────────────────────

def plot_adda_precision():
    print("[Fig 9b] accuracy vs weight × AD/DA precision")
    wbits = [2, 3, 4, 6, 8]
    abits = [2, 3, 4, 6, 8]
    grid = np.zeros((len(wbits), len(abits)))
    for i, wb in enumerate(wbits):
        for j, ab in enumerate(abits):
            grid[i, j] = acc(clean_cfg(ir_drop=False, nb_weight=wb, NB=ab), N_FAST)
        print(f"    wbits={wb}: " + " ".join(f"{grid[i,j]:.0f}" for j in range(len(abits))))
    _DATA["adda"] = (wbits, abits, grid)

    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    im = draw_adda_precision(ax)
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    ax.set_title("Accuracy vs weight & AD/DA precision")
    _save(fig, "fast_adda_precision.png")


def draw_adda_precision(ax):
    wbits, abits, grid = _DATA["adda"]
    im = ax.imshow(grid, cmap="viridis", origin="lower", aspect="auto",
                   vmin=0, vmax=100)
    ax.set_xticks(range(len(abits))); ax.set_xticklabels(abits)
    ax.set_yticks(range(len(wbits))); ax.set_yticklabels(wbits)
    ax.set_xlabel("AD/DA precision (bit)"); ax.set_ylabel("Weight precision (bit)")
    for i in range(len(wbits)):
        for j in range(len(abits)):
            ax.text(j, i, f"{grid[i,j]:.0f}", ha="center", va="center",
                    color="white" if grid[i, j] < 60 else "black",
                    fontsize=10, fontweight="bold")
    return im


# ── Fig 11 — CAFM accuracy ──────────────────────────────────────────────────

def plot_cafm_accuracy():
    print("[Fig 11] accuracy vs line resistance, w/ & w/o CAFM")
    rlines = [0.1, 2.0, 8.0]              # Config B (was 6 -> 3)
    acc_no, acc_cafm = [], []
    for rl in rlines:
        c0 = clean_cfg(ir_drop=True, Rline=rl); c0.ir_drop_attn = False
        c1 = clean_cfg(ir_drop=True, Rline=rl, afm_B=1.0 + 0.10 * rl); c1.ir_drop_attn = False
        acc_no.append(acc(c0, N_MNA)); acc_cafm.append(acc(c1, N_MNA))
        print(f"    Rline={rl} Ω  w/o CAFM={acc_no[-1]:.2f}%  w/ CAFM={acc_cafm[-1]:.2f}%")
    _DATA["cafm"] = (rlines, acc_no, acc_cafm)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_cafm_accuracy(ax)
    ax.set_title("Accuracy vs line resistance (CAFM recovers IR-drop)")
    _save(fig, "fast_cafm_accuracy.png")


def draw_cafm_accuracy(ax):
    rlines, acc_no, acc_cafm = _DATA["cafm"]
    ax.plot(rlines, acc_no,   "o-", label="w/o CAFM", color="#d62728",
            lw=2.8, ms=8, markeredgewidth=1.2)
    ax.plot(rlines, acc_cafm, "s-", label="w/ CAFM",  color="#1f77b4",
            lw=2.8, ms=8, markeredgewidth=1.2)
    ax.set_xlabel("Line resistance (Ω)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()


# ═══════════════════════════════════════════════════════════════════════════
# Combined landscape figure — matches fast_combined_reference.png exactly
# ═══════════════════════════════════════════════════════════════════════════
#
# Reference: 6000×3080 px @ 300 dpi = 20.0×10.27 in, ratio 1.9481:1.
# We use the same 20.0 in width (reference DPI 300 → same print size).
# Layout: 3 rows × 3 columns, width_ratios=[2,1,1]
#   Col 0 (double-wide): a) IR-drop voltage heatmaps  (2 side-by-side imshow)
#                        b) Cell-V vs on/off ratio     (line + histogram)
#                        c) Cell-V vs R range          (line + histogram)
#   Col 1: d) Accuracy vs on/off ratio
#           e) Retention — 16 conductance levels
#           f) Accuracy vs retention time
#   Col 2: g) Accuracy vs variation γ
#           h) Uniform vs random per-cell γ
#           j) Accuracy vs SAF proportion
# Panels NOT present in reference (throughput, adda, saf_deltaG, cafm) are
# excluded from the combined figure.
# No titles anywhere — only panel letters + axis labels + legends.

_COMB_W   = 20.0
_COMB_H   = 20.0 / 1.9481   # ≈ 10.27 in  (preserves 1.9481:1 landscape ratio)
_COMB_DPI = 300

# Font sizes: ≥1.5× reference visible sizes (~10pt ticks, ~12pt labels, ~8pt legend)
_TICK_FS  = 16    # 1.5× ~10pt ticks
_LABEL_FS = 18    # 1.5× ~12pt axis labels
_LEG_FS   = 13    # 1.5× ~8-9pt legend (compact enough for the crowded panels)
_PAN_FS   = 22    # bold panel letters a) b) …
_LW       = 2.8   # line width
_MS       = 8     # marker size
_CAP      = 5     # errorbar cap size

# Prominent saturated colour palette — no faded/light colours
_C = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def _plf(ax, letter):
    """Bold panel letter outside top-left corner of axes."""
    ax.text(-0.15, 1.05, f"{letter})",
            transform=ax.transAxes,
            fontsize=_PAN_FS, fontweight="bold",
            va="bottom", ha="left", clip_on=False)


def _sf(ax):
    """Shared axis style: grid off, bold spines, tick font size."""
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=_TICK_FS)
    for sp in ax.spines.values():
        sp.set_linewidth(1.3)


def _leg(ax, **kw):
    """Compact legend with shared defaults."""
    kw.setdefault("fontsize",      _LEG_FS)
    kw.setdefault("handlelength",  0.9)
    kw.setdefault("handletextpad", 0.4)
    kw.setdefault("labelspacing",  0.22)
    kw.setdefault("borderpad",     0.35)
    kw.setdefault("framealpha",    0.92)
    kw.setdefault("edgecolor",     "0.4")
    ax.legend(**kw)


def plot_combined():
    """
    Landscape combined figure exactly matching fast_combined_reference.png.
    Called automatically after all (or a subset of) analyses run.
    Gracefully skips panels whose data was not computed.
    """
    needed = {"irdrop_voltage", "irdrop_dist", "ronoff_acc",
              "retention_levels", "retention", "variation",
              "variation_random", "saf"}
    if not (needed & set(_DATA.keys())):
        print("  (combined) no cached data — nothing to combine")
        return

    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    fig = plt.figure(figsize=(_COMB_W, _COMB_H))
    gs  = GridSpec(3, 3, figure=fig,
                   width_ratios=[2, 1, 1],
                   left=0.07, right=0.97,
                   top=0.96, bottom=0.10,
                   wspace=0.45, hspace=0.55)

    # ── Panel a: IR-drop voltage maps (top & bottom electrode) ──────────────
    if "irdrop_voltage" in _DATA:
        sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.55)
        ax_a0 = fig.add_subplot(sub[0, 0])
        ax_a1 = fig.add_subplot(sub[0, 1])
        a_map, b_map, rl = _DATA["irdrop_voltage"]
        im0 = ax_a0.imshow(a_map, cmap="viridis", aspect="auto")
        ax_a0.set_xlabel("Column", fontsize=_LABEL_FS, fontweight="bold")
        ax_a0.set_ylabel("Row",    fontsize=_LABEL_FS, fontweight="bold")
        cb0 = fig.colorbar(im0, ax=ax_a0, fraction=0.046, pad=0.04)
        cb0.ax.tick_params(labelsize=_TICK_FS - 2)
        _sf(ax_a0)
        im1 = ax_a1.imshow(b_map, cmap="magma", aspect="auto")
        ax_a1.set_xlabel("Column", fontsize=_LABEL_FS, fontweight="bold")
        ax_a1.set_ylabel("Row",    fontsize=_LABEL_FS, fontweight="bold")
        cb1 = fig.colorbar(im1, ax=ax_a1, fraction=0.046, pad=0.04)
        cb1.ax.tick_params(labelsize=_TICK_FS - 2)
        _sf(ax_a1)
        _plf(ax_a0, "a")
    else:
        fig.add_subplot(gs[0, 0]).axis("off")

    # ── Panels b & c: cell-voltage distribution vs on/off ratio & R range ───
    if "irdrop_dist" in _DATA:
        rlines, stats_b, dist_b, stats_c, dist_c = _DATA["irdrop_dist"]

        # Panel b — on/off ratios
        sub_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.55)
        ax_b0 = fig.add_subplot(sub_b[0, 0])
        ax_b1 = fig.add_subplot(sub_b[0, 1])
        for (name, (m, s)), col in zip(stats_b.items(), _C):
            ax_b0.errorbar(rlines, m, yerr=s, marker="o", lw=_LW,
                           capsize=_CAP, color=col, label=name)
        ax_b0.set_xlabel("Line resistance (Ω)", fontsize=_LABEL_FS, fontweight="bold")
        ax_b0.set_ylabel("Norm. cell voltage",   fontsize=_LABEL_FS, fontweight="bold")
        _leg(ax_b0, loc="lower left")
        _sf(ax_b0); _plf(ax_b0, "b")

        for (name, d), col in zip(dist_b.items(), _C):
            ax_b1.hist(d, bins=35, alpha=0.78, density=True, label=name,
                       color=col, histtype="stepfilled", edgecolor="none")
        ax_b1.set_xlabel("Norm. cell voltage", fontsize=_LABEL_FS, fontweight="bold")
        ax_b1.set_ylabel("Density",             fontsize=_LABEL_FS, fontweight="bold")
        _leg(ax_b1, loc="upper left")
        _sf(ax_b1)

        # Panel c — resistance ranges
        sub_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 0], wspace=0.55)
        ax_c0 = fig.add_subplot(sub_c[0, 0])
        ax_c1 = fig.add_subplot(sub_c[0, 1])
        range_cols = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for (name, (m, s)), col in zip(stats_c.items(), range_cols):
            ax_c0.errorbar(rlines, m, yerr=s, marker="s", lw=_LW,
                           capsize=_CAP, color=col, label=name)
        ax_c0.set_xlabel("Line resistance (Ω)", fontsize=_LABEL_FS, fontweight="bold")
        ax_c0.set_ylabel("Norm. cell voltage",   fontsize=_LABEL_FS, fontweight="bold")
        _leg(ax_c0, loc="lower left")
        _sf(ax_c0); _plf(ax_c0, "c")

        for (name, d), col in zip(dist_c.items(), range_cols):
            ax_c1.hist(d, bins=35, alpha=0.78, density=True, label=name,
                       color=col, histtype="stepfilled", edgecolor="none")
        ax_c1.set_xlabel("Norm. cell voltage", fontsize=_LABEL_FS, fontweight="bold")
        ax_c1.set_ylabel("Density",             fontsize=_LABEL_FS, fontweight="bold")
        _leg(ax_c1, loc="upper left")
        _sf(ax_c1)
    else:
        for r in (1, 2):
            fig.add_subplot(gs[r, 0]).axis("off")

    # ── Panel d: Accuracy vs on/off ratio (3 Rline values) ──────────────────
    ax_d = fig.add_subplot(gs[0, 1])
    if "ronoff_acc" in _DATA:
        ratios, series = _DATA["ronoff_acc"]
        for (rl, accs), col in zip(series.items(), _C):
            ax_d.plot(ratios, accs, "o-", color=col, lw=_LW, ms=_MS,
                      markeredgewidth=1.2, label=f"Rline={rl:.0f} Ω")
        ax_d.set_xscale("log")
        ax_d.set_xlabel("On/off ratio (Roff/Ron)", fontsize=_LABEL_FS, fontweight="bold")
        ax_d.set_ylabel("Accuracy (%)",             fontsize=_LABEL_FS, fontweight="bold")
        ax_d.set_ylim(0, 100)
        # Curves rise from low ratio → upper-left clear; user wants lower-right
        _leg(ax_d, loc="lower right")
        _sf(ax_d); _plf(ax_d, "d")
    else:
        ax_d.axis("off")

    # ── Panel e: Retention — 16 conductance levels ───────────────────────────
    ax_e = fig.add_subplot(gs[1, 1])
    if "retention_levels" in _DATA:
        times, levels, decay, Gmin, tau = _DATA["retention_levels"]
        cmap_e = plt.cm.plasma
        for ki, G0 in enumerate(levels):
            ax_e.plot(times,
                      (Gmin + (G0 - Gmin) * decay) * 1e6,
                      lw=2.0, color=cmap_e(ki / (len(levels) - 1)))
        ax_e.axvline(tau, ls="--", color="#1a1a1a", lw=2.2,
                     label=f"τ(85°C)≈{tau:.0e} s")
        ax_e.set_xscale("log")
        ax_e.set_xlabel("Retention time (s)", fontsize=_LABEL_FS, fontweight="bold")
        ax_e.set_ylabel("Conductance (µS)",    fontsize=_LABEL_FS, fontweight="bold")
        # Lines decay toward Gmin → upper-right (large t, high G) is open
        _leg(ax_e, loc="upper right")
        _sf(ax_e); _plf(ax_e, "e")
    else:
        ax_e.axis("off")

    # ── Panel f: Accuracy vs retention time ─────────────────────────────────
    ax_f = fig.add_subplot(gs[2, 1])
    if "retention" in _DATA:
        times, series = _DATA["retention"]
        T_cols = {358.15: "#d62728", 398.15: "#1f77b4"}
        for T, (accs, tau) in series.items():
            ax_f.plot([max(t, 0.5) for t in times], accs,
                      "o-", lw=_LW, ms=_MS, markeredgewidth=1.2,
                      color=T_cols[T], label=f"{T - 273.15:.0f} °C")
        ax_f.set_xscale("log")
        ax_f.set_xlabel("Retention time (s)", fontsize=_LABEL_FS, fontweight="bold")
        ax_f.set_ylabel("Accuracy (%)",        fontsize=_LABEL_FS, fontweight="bold")
        ax_f.set_ylim(0, 100)
        # Both curves start high and decline → upper-right is open
        _leg(ax_f, loc="upper right")
        _sf(ax_f); _plf(ax_f, "f")
    else:
        ax_f.axis("off")

    # ── Panel g: Accuracy vs variation γ ────────────────────────────────────
    ax_g = fig.add_subplot(gs[0, 2])
    if "variation" in _DATA:
        gammas, accs = _DATA["variation"]
        ax_g.plot(gammas, accs, "s-", color="#d62728", lw=_LW, ms=_MS,
                  markeredgewidth=1.2)
        ax_g.axvline(0.4, ls="--", color="#1a1a1a", lw=2.2, label="γ=0.4 knee")
        ax_g.set_xlabel("D2D variation factor γ", fontsize=_LABEL_FS, fontweight="bold")
        ax_g.set_ylabel("Accuracy (%)",            fontsize=_LABEL_FS, fontweight="bold")
        ax_g.set_ylim(0, 100)
        # Knee line is in mid-range; upper-right (large γ, high acc) is open
        _leg(ax_g, loc="upper right")
        _sf(ax_g); _plf(ax_g, "g")
    else:
        ax_g.axis("off")

    # ── Panel h: Uniform vs random per-cell γ ───────────────────────────────
    ax_h = fig.add_subplot(gs[1, 2])
    if "variation_random" in _DATA:
        means, acc_uniform, acc_random, a_fix = _DATA["variation_random"]
        ax_h.plot(means, acc_uniform, "s-", color="#d62728", lw=_LW, ms=_MS,
                  markeredgewidth=1.2, label="Uniform γ")
        ax_h.plot(means, acc_random, "o-", color="#1f77b4", lw=_LW, ms=_MS,
                  markeredgewidth=1.2, label="Random γ∼U[0,2γ̄]")
        # Replace tab:green (faded) with saturated orange for the reference line
        ax_h.axhline(a_fix, ls=":", color="#ff7f0e", lw=2.6,
                     label=f"γ∈[0.05,0.25]: {a_fix:.0f}%")
        ax_h.set_xlabel("Mean per-cell γ̄", fontsize=_LABEL_FS, fontweight="bold")
        ax_h.set_ylabel("Accuracy (%)",     fontsize=_LABEL_FS, fontweight="bold")
        ax_h.set_ylim(0, 100)
        # Both declining curves → upper-right is open
        _leg(ax_h, loc="upper right")
        _sf(ax_h); _plf(ax_h, "h")
    else:
        ax_h.axis("off")

    # ── Panel j: Accuracy vs SAF proportion ─────────────────────────────────
    ax_j = fig.add_subplot(gs[2, 2])
    if "saf" in _DATA:
        props, acc_sa0, acc_sa1 = _DATA["saf"]
        xs = [p * 100 for p in props]
        ax_j.plot(xs, acc_sa0, "o-", label="SA0 (→Gmin)", color="#2ca02c",
                  lw=_LW, ms=_MS, markeredgewidth=1.2)
        ax_j.plot(xs, acc_sa1, "s-", label="SA1 (→Gmax)", color="#ff7f0e",
                  lw=_LW, ms=_MS, markeredgewidth=1.2)
        ax_j.set_xlabel("Stuck-at-fault proportion (%)", fontsize=_LABEL_FS,
                        fontweight="bold")
        ax_j.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
        ax_j.set_ylim(0, 100)
        # Both curves decline from p=0 → upper-right (high p, high acc) is open
        _leg(ax_j, loc="upper right")
        _sf(ax_j); _plf(ax_j, "j")
    else:
        ax_j.axis("off")

    fig.savefig(
        os.path.join(FIGS, "fast_combined.png"),
        dpi=_COMB_DPI, bbox_inches="tight", pad_inches=0.06,
    )
    plt.close(fig)
    print("  wrote sweep_results/figures/fast_combined.png")


# ───────────────────────────────────────────────────────────────────────────

ALL = {
    "irdrop_voltage":   plot_irdrop_voltage,
    "irdrop_dist":      plot_irdrop_distribution,
    "ronoff_acc":       plot_ronoff_accuracy,
    "retention_levels": plot_retention_levels,
    "retention":        plot_retention_accuracy,
    "variation":        plot_variation_accuracy,
    "variation_random": plot_variation_random_gamma,
    "saf_deltaG":       plot_saf_deltaG,
    "saf":              plot_saf_accuracy,
    "throughput":       plot_throughput_rows,
    "adda":             plot_adda_precision,
    "cafm":             plot_cafm_accuracy,
}


def main():
    global N_FAST, N_MNA, _DATA
    import pickle
    ap = argparse.ArgumentParser(description="FAST non-ideality analysis for ReCAT ViT-CIFAR-10")
    ap.add_argument("--only", nargs="*", choices=list(ALL.keys()),
                    help="run only these plots (default: all)")
    ap.add_argument("--no-combined", action="store_true",
                    help="skip the combined A4 superset figure")
    ap.add_argument("--n_fast", type=int, default=N_FAST)
    ap.add_argument("--n_mna",  type=int, default=N_MNA)
    ap.add_argument("--resume", action="store_true",
                    help="skip panels already completed in the on-disk cache "
                         "(resilience against interruption / power loss)")
    args = ap.parse_args()
    N_FAST, N_MNA = args.n_fast, args.n_mna

    # Resumable cache: {"data": _DATA, "done": set(panel names)}.  Each completed
    # panel is persisted so an interrupted run resumes instead of restarting.
    cache = os.path.join(FIGS, "_fast_cache.pkl")
    done = set()
    if args.resume and os.path.exists(cache):
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        _DATA.update(blob.get("data", {})); done = set(blob.get("done", []))
        print(f"[resume] loaded {len(done)} completed panels: {sorted(done)}", flush=True)

    chosen = args.only or list(ALL.keys())
    print(f"FAST analysis — plots: {', '.join(chosen)}  (N_FAST={N_FAST}, N_MNA={N_MNA})", flush=True)
    for name in chosen:
        if name in done:
            print(f"[skip] {name} (cached)", flush=True); continue
        print(f"[run ] {name}", flush=True)
        ALL[name]()
        done.add(name)
        with open(cache, "wb") as f:
            pickle.dump({"data": _DATA, "done": done}, f)
    if not args.no_combined:
        plot_combined()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
