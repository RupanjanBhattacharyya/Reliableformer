#!/usr/bin/env python
"""
plot_sweep.py
=============
Tier-1 device-parameter sweep figures.

Individual figures: <param>_performance.png, <param>_area.png
Combined:          sweep_combined.png

Combined layout exactly matches manuscript_figures/sweep_combined_reference.png:
  - 4 rows (one per swept parameter) x 5 columns (equal widths, landscape)
  - Col 0: accuracy  |  Col 1: latency & energy  |  Col 2: TOPS/W
  - Col 3: chip area total  |  Col 4: area breakdown
  - Row 0: ADC precision   -> panel letters a) (cols 0-2)  b) (cols 3-4)
  - Row 1: Cell precision  -> c) d)
  - Row 2: On/off ratio    -> e) f)
  - Row 3: Variation sigma -> g) only cols 0-2 (cols 3-4 hidden; area invariant)
  - Aspect ratio: 1.3825:1 (landscape) matching reference 4200x3038 px
  - No plot titles, no suptitle.
  - Only panel letters a)-g), axis labels, and compact non-overlapping legends.
"""
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _safe(v, default=0.0):
    """Convert to float, treating None/NaN/Inf as *default*."""
    try:
        f = float(v)
        return default if (not math.isfinite(f)) else f
    except (TypeError, ValueError):
        return default

ROOT    = os.path.dirname(os.path.abspath(__file__))
# Output routing is overridable so the same script serves the MNIST and CIFAR-10
# result sets: set SWEEP_RES_DIR in the environment (the CIFAR-10 driver points
# it at sweep_results_CIFAR/).
RES_DIR = os.environ.get("SWEEP_RES_DIR", os.path.join(ROOT, "sweep_results"))
RESULTS = os.path.join(RES_DIR, "results.csv")
FIGS    = os.path.join(RES_DIR, "figures")

XLABEL = {
    "onoffratio":   "On/off ratio (Roff/Ron)",
    "ADCprecision": "ADC precision (bits)",
    "cellBit":      "Cell precision (bits)",
    "vari":         "Conductance variation σ",
}
# Order matching top-to-bottom rows in the reference
PARAMS = ["ADCprecision", "cellBit", "onoffratio", "vari"]
LOGX   = {"onoffratio"}

AREA_KEYS = [
    ("Area_ADC_um2",   "ADC"),
    ("Area_IC_um2",    "Interconnect"),
    ("Area_Accum_um2", "Accumulation"),
    ("Area_Other_um2", "Other"),
    ("Area_WG_um2",    "Wgt-grad"),
]
AREA_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

# ── Combined figure constants ─────────────────────────────────────────────
# Reference: 4200x3038 px @ 300dpi = 14.0x10.13 in, ratio 1.3825:1 (landscape).
# Scale 1.5x for higher resolution, preserving exact aspect ratio.
COMB_W   = 21.0             # inches  (1.5x reference 14 in)
COMB_H   = 21.0 / 1.3825   # = 15.19 in  (preserves 1.3825:1 landscape ratio)
COMB_DPI = 300

# Font sizes: >=1.5x the reference actual fonts (~10pt ticks, ~12pt labels, ~8pt legend)
TICK_FS   = 15    # 1.5x ~10pt
LABEL_FS  = 18    # 1.5x ~12pt
LEGEND_FS = 12    # 1.5x ~8pt  (small enough to sit inside compact panels)
PANEL_FS  = 21    # bold a) b) panel letters
LW        = 2.6   # line width
MS        = 7     # marker size
BAR_EW    = 0.7   # bar edge width


def load():
    with open(RESULTS) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "sweep_param":
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass
    return rows


def by_param(rows, p):
    return sorted(
        (r for r in rows if r["sweep_param"] == p),
        key=lambda r: r["value"],
    )


def _style_ax(ax, p, fs_tick, fs_label):
    """Apply x-label, optional log scale, tick sizes. No title."""
    ax.set_xlabel(XLABEL[p], fontsize=fs_label, fontweight="bold")
    if p in LOGX:
        ax.set_xscale("log")
    ax.tick_params(axis="both", labelsize=fs_tick)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)


def _panel_letter(ax, letter, fs=PANEL_FS):
    """Bold panel letter outside axes at top-left (clip_on=False)."""
    ax.text(
        -0.18, 1.05, f"{letter})",
        transform=ax.transAxes,
        fontsize=fs, fontweight="bold",
        va="bottom", ha="left", clip_on=False,
    )


# ── Atomic draw functions (shared by individual & combined) ──────────────────

def draw_accuracy(ax, pts, p, fs_tick=TICK_FS, fs_label=LABEL_FS):
    x = [r["value"] for r in pts]
    ax.plot(x, [_safe(r["accuracy_pct"]) for r in pts],
            "o-", color="#1f77b4", lw=LW, ms=MS, markeredgewidth=1.2)
    ax.set_ylabel("Accuracy (%)", fontsize=fs_label, fontweight="bold")
    _style_ax(ax, p, fs_tick, fs_label)


def draw_latency_energy(ax, pts, p,
                        fs_tick=TICK_FS, fs_label=LABEL_FS,
                        fs_legend=LEGEND_FS):
    """Twin y-axis: latency (red, left) / energy (green, right).
    Compact legend at upper-left where both curves start low -> open space."""
    x   = [r["value"]            for r in pts]
    lat = [_safe(r["L_forward_s"]) for r in pts]
    en  = [_safe(r["E_forward_J"]) for r in pts]
    ax2 = ax.twinx()
    l1, = ax.plot(x, lat, "s-",  color="#d62728", lw=LW, ms=MS,
                  markeredgewidth=1.2, label="Latency")
    l2, = ax2.plot(x, en, "^--", color="#2ca02c", lw=LW, ms=MS,
                   markeredgewidth=1.2, label="Energy")
    ax.set_ylabel("Latency (s)", fontsize=fs_label, fontweight="bold",
                  color="#d62728")
    ax2.set_ylabel("Energy (J)", fontsize=fs_label, fontweight="bold",
                   color="#2ca02c")
    ax.tick_params(axis="y", labelsize=fs_tick, colors="#d62728")
    ax2.tick_params(axis="y", labelsize=fs_tick, colors="#2ca02c")
    ax2.grid(False)
    _style_ax(ax, p, fs_tick, fs_label)
    # Both curves rise left-to-right -> upper-left is the most open corner
    ax.legend(
        handles=[l1, l2],
        fontsize=fs_legend, loc="upper left",
        handlelength=0.8, handletextpad=0.3,
        labelspacing=0.20, borderpad=0.30,
        framealpha=0.90, edgecolor="0.4",
    )
    return ax2


def draw_tops_w(ax, pts, p, fs_tick=TICK_FS, fs_label=LABEL_FS):
    x = [r["value"] for r in pts]
    ax.plot(x, [_safe(r["TOPS_per_W"]) for r in pts],
            "D-", color="#9467bd", lw=LW, ms=MS, markeredgewidth=1.2)
    ax.set_ylabel("TOPS/W", fontsize=fs_label, fontweight="bold")
    _style_ax(ax, p, fs_tick, fs_label)


def draw_area_total(ax, pts, p, fs_tick=TICK_FS, fs_label=LABEL_FS):
    x = [r["value"] for r in pts]
    ax.plot(x, [_safe(r["ChipArea_um2"]) / 1e6 for r in pts],
            "o-", color="#1a1a1a", lw=LW, ms=MS, markeredgewidth=1.2)
    ax.set_ylabel("Chip area (Mµm²)", fontsize=fs_label, fontweight="bold")
    _style_ax(ax, p, fs_tick, fs_label)


def draw_area_breakdown(ax, pts, p,
                        fs_tick=TICK_FS, fs_label=LABEL_FS,
                        fs_legend=LEGEND_FS):
    """Stacked bars. Y-limit extended 42% above max bar so the 5-item
    legend fits at upper-left without overlapping any bar.
    (Bars grow left-to-right -> leftmost bars are shortest -> upper-left clear.)"""
    x      = [r["value"] for r in pts]
    labels = [f"{v:g}" for v in x]
    bottom = [0.0] * len(x)
    totals = [0.0] * len(x)
    for (key, lab), col in zip(AREA_KEYS, AREA_COLORS):
        vals = [_safe(r.get(key, 0.0)) / 1e6 for r in pts]
        ax.bar(labels, vals, bottom=bottom, label=lab,
               color=col, edgecolor="black", linewidth=BAR_EW)
        bottom = [b + v for b, v in zip(bottom, vals)]
        totals = [t + v for t, v in zip(totals, vals)]
    ymax = max(totals) if totals and max(totals) > 0 else 1.0
    ax.set_ylim(0, ymax * 1.42)   # 42% headroom for 5-item legend
    ax.set_ylabel("Area (Mµm²)", fontsize=fs_label, fontweight="bold")
    ax.set_xlabel(XLABEL[p],     fontsize=fs_label, fontweight="bold")
    ax.tick_params(axis="both",  labelsize=fs_tick)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)
    ax.legend(
        fontsize=fs_legend, loc="upper left",
        handlelength=0.8, handletextpad=0.3,
        labelspacing=0.18, borderpad=0.30,
        ncol=1, framealpha=0.90, edgecolor="0.4",
    )


# ── Individual figures ───────────────────────────────────────────────────────

def plot_param(rows, p):
    pts = by_param(rows, p)
    if not pts:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    draw_accuracy(axes[0],       pts, p)
    draw_latency_energy(axes[1], pts, p)
    draw_tops_w(axes[2],         pts, p)
    fig.savefig(os.path.join(FIGS, f"{p}_performance.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {p}_performance.png")
    if p == "vari":
        return
    fig2, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    draw_area_total(a0, pts, p)
    draw_area_breakdown(a1, pts, p)
    fig2.savefig(os.path.join(FIGS, f"{p}_area.png"),
                 dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  wrote {p}_area.png")


def plot_pareto(rows):
    PC = {"ADCprecision": "#ff7f0e", "cellBit": "#2ca02c",
          "onoffratio":   "#1f77b4", "vari":    "#d62728"}
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    for p, c in PC.items():
        pts = by_param(rows, p)
        if pts:
            ax.scatter([r["E_forward_J"] for r in pts],
                       [r["accuracy_pct"] for r in pts],
                       c=c, label=p, s=70, edgecolors="k", linewidths=0.8, zorder=3)
    ax.set_xlabel("Forward energy (J)")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=10)
    fig.savefig(os.path.join(FIGS, "pareto_accuracy_vs_energy.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote pareto_accuracy_vs_energy.png")


# ── Combined figure ──────────────────────────────────────────────────────────

def plot_combined(rows):
    """
    4 rows x 5 equal columns, landscape 1.3825:1, matching reference.

    Column assignment:
      0 = Inference accuracy (blue o-line)
      1 = Latency & energy   (red s / green ^ twin y-axis)
      2 = TOPS/W             (purple D-line)
      3 = Chip area total    (black o-line)
      4 = Area breakdown     (stacked bars, 5 components)

    Row -> param mapping:
      0  ADCprecision  (panel a) for cols 0-2,  b) for cols 3-4)
      1  cellBit       (c) d))
      2  onoffratio    (e) f))
      3  vari          (g) cols 0-2 only; cols 3,4 hidden)

    No titles. No suptitle. Compact legends inside axes. Grids off.
    """
    data = {p: by_param(rows, p) for p in PARAMS}

    fig, axes = plt.subplots(
        4, 5,
        figsize=(COMB_W, COMB_H),
        constrained_layout=True,
    )
    try:
        fig.get_layout_engine().set(
            w_pad=0.04, h_pad=0.06,
            wspace=0.04, hspace=0.06,
        )
    except Exception:
        pass

    # (param, has_area, perf_letter, area_letter)
    ROW_CFG = [
        ("ADCprecision", True,  "a", "b"),
        ("cellBit",      True,  "c", "d"),
        ("onoffratio",   True,  "e", "f"),
        ("vari",         False, "g", None),
    ]

    for ri, (param, has_area, pl, al) in enumerate(ROW_CFG):
        pts = data[param]
        axr = axes[ri]    # array of 5 axes for this row

        # Cols 0-2: performance sub-panels (all params)
        draw_accuracy(axr[0],       pts, param, TICK_FS, LABEL_FS)
        draw_latency_energy(axr[1], pts, param, TICK_FS, LABEL_FS, LEGEND_FS)
        draw_tops_w(axr[2],         pts, param, TICK_FS, LABEL_FS)
        _panel_letter(axr[0], pl)

        # Cols 3-4: area sub-panels (not for vari)
        if has_area:
            draw_area_total(axr[3],     pts, param, TICK_FS, LABEL_FS)
            draw_area_breakdown(axr[4], pts, param, TICK_FS, LABEL_FS, LEGEND_FS)
            _panel_letter(axr[3], al)
        else:
            # Variation: area is invariant -> hide the two area columns
            axr[3].set_visible(False)
            axr[4].set_visible(False)

    fig.savefig(
        os.path.join(FIGS, "sweep_combined.png"),
        dpi=COMB_DPI,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)
    print("  wrote sweep_results/figures/sweep_combined.png")


def main():
    os.makedirs(FIGS, exist_ok=True)
    rows = load()
    for p in PARAMS:
        plot_param(rows, p)
    plot_pareto(rows)
    plot_combined(rows)
    print(f"Figures written to {FIGS}")


if __name__ == "__main__":
    main()
