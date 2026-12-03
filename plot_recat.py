#!/usr/bin/env python
"""
plot_recat.py — Render four ReCAT comparison figures + combined superset.
Combined matches manuscript_figures/recat_combined.png: 2x2 grouped bars,
no combined title, per-axes titles, bold panel letters a)-d), prominent colours,
legends inside plot area. Higher resolution/dimensions than the reference.
"""
import csv, os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT    = os.path.dirname(os.path.abspath(__file__))
# Output routing is overridable so the same script serves the MNIST and CIFAR-10
# result sets: set RECAT_RESULTS / RECAT_FIGS in the environment (the CIFAR-10
# driver points them at sweep_results_CIFAR/).
RESULTS = os.environ.get("RECAT_RESULTS", os.path.join(ROOT, "recat_results.csv"))
FIGS    = os.environ.get("RECAT_FIGS",    os.path.join(ROOT, "sweep_results", "figures"))

STAGE_ORDER = ["QKV_proj", "Q·Kᵀ", "A·V", "Out_proj", "FFN", "Overall"]
BAR_COLORS  = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

TICK_FS=20; LABEL_FS=22; LEGEND_FS=16; TITLE_FS=19; PANEL_FS=24
LW_REF=1.5; BAR_EW=0.9
# Reference: 7500x3333 px @ 300dpi = 25x11.11 in, ratio 2.2502:1 (landscape).
# Scale to 22x9.78 in, preserving exact 2.25:1 landscape aspect ratio.
COMB_W=22.0; COMB_H=22.0/2.25; COMB_DPI=300

def load():
    res = {}
    with open(RESULTS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            group, config = r["group"], r["config"]
            lat, en = float(r["latency_s"]), float(r["energy_J"])
            if group.endswith(":stage"):
                g = group[:-len(":stage")]
                name, stage = config.split("|", 1)
                res.setdefault(g,{}).setdefault(name,{}).setdefault("stages",{})[stage]=(lat,en)
            else:
                res.setdefault(group,{}).setdefault(config,{})["overall"]=(lat,en)
    return res

def _series(res_group, config, metric_idx):
    entry = res_group[config]
    vals  = []
    for s in STAGE_ORDER:
        if s == "Overall":
            vals.append(entry["overall"][metric_idx])
        else:
            vals.append(entry.get("stages",{}).get(s,(0.0,0.0))[metric_idx])
    return vals

def draw_grouped(ax, res_group, order, norm_config, metric_idx, mode,
                 ylabel, axes_title, panel_letter, legend=True):
    norm   = _series(res_group, norm_config, metric_idx)
    n_bars = len(order)
    width  = 0.75 / n_bars
    x      = range(len(STAGE_ORDER))
    for bi, cfg in enumerate(order):
        vals = _series(res_group, cfg, metric_idx)
        bars = []
        for gi in range(len(STAGE_ORDER)):
            nv, cv = norm[gi], vals[gi]
            if cv<=0 or nv<=0: bars.append(0.0)
            elif mode=="speedup": bars.append(nv/cv)
            else:                 bars.append(cv/nv)
        offs = [xi+(bi-(n_bars-1)/2)*width for xi in x]
        ax.bar(offs, bars, width, label=cfg,
               color=BAR_COLORS[bi%len(BAR_COLORS)],
               edgecolor="black", linewidth=BAR_EW)
    ax.axhline(1.0, color="black", linewidth=LW_REF, linestyle="--", alpha=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(STAGE_ORDER, fontsize=TICK_FS, rotation=15, ha="right")
    ax.tick_params(axis="y", labelsize=TICK_FS)
    ax.set_ylabel(ylabel,    fontsize=LABEL_FS, fontweight="bold")
    ax.set_title(axes_title, fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.grid(False)
    for sp in ax.spines.values(): sp.set_linewidth(1.4)
    ax.text(-0.10, 1.04, f"{panel_letter})", transform=ax.transAxes,
            fontsize=PANEL_FS, fontweight="bold", va="bottom", ha="left", clip_on=False)
    if legend:
        ax.legend(fontsize=LEGEND_FS, loc="upper right",
                  framealpha=0.92, edgecolor="0.4", borderpad=0.45,
                  handlelength=0.9, handletextpad=0.35,
                  labelspacing=0.22, ncol=2)

def _specs(res):
    return [
        dict(group=res["architecture"],
             order=["Baseline","ReBert","ReTransformer","ReCAT"],
             norm_config="Baseline", metric_idx=0, mode="speedup",
             ylabel="Speedup (x, vs Baseline)",
             axes_title="Architecture speedup (norm. Baseline)",
             panel_letter="a", fname="recat_arch_speedup.png"),
        dict(group=res["architecture"],
             order=["Baseline","ReBert","ReTransformer","ReCAT"],
             norm_config="ReCAT", metric_idx=1, mode="ratio",
             ylabel="Energy (x, vs ReCAT)",
             axes_title="Architecture energy (norm. ReCAT)",
             panel_letter="b", fname="recat_arch_energy.png"),
        dict(group=res["technique"],
             order=["Baseline","ADC sharing","Cascaded arrays","ReCAT"],
             norm_config="Baseline", metric_idx=0, mode="speedup",
             ylabel="Speedup (x, vs Baseline)",
             axes_title="Individual-technique speedup (norm. Baseline)",
             panel_letter="c", fname="recat_tech_ablation.png"),
        dict(group=res["mapping"],
             order=["Baseline","ReCAT_w/PRIME","ReCAT_w/ISAAC","ReCAT"],
             norm_config="Baseline", metric_idx=0, mode="speedup",
             ylabel="Speedup (x, vs Baseline)",
             axes_title="Data-mapping scheme speedup (norm. Baseline)",
             panel_letter="d", fname="recat_mapping_scheme.png"),
    ]

def plot_individual(spec):
    fig, ax = plt.subplots(figsize=(11,5.0), constrained_layout=True)
    draw_grouped(ax, spec["group"], spec["order"], spec["norm_config"],
                 spec["metric_idx"], spec["mode"],
                 spec["ylabel"], spec["axes_title"], spec["panel_letter"])
    fig.savefig(os.path.join(FIGS, spec["fname"]), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote sweep_results/figures/{spec['fname']}")

def plot_combined(specs):
    fig, axes = plt.subplots(2, 2, figsize=(COMB_W, COMB_H), constrained_layout=True)
    try:
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.12, wspace=0.06, hspace=0.06)
    except Exception:
        pass
    for spec, (r,c) in zip(specs, [(0,0),(0,1),(1,0),(1,1)]):
        draw_grouped(axes[r][c], spec["group"], spec["order"], spec["norm_config"],
                     spec["metric_idx"], spec["mode"],
                     spec["ylabel"], spec["axes_title"], spec["panel_letter"], legend=True)
    fig.savefig(os.path.join(FIGS,"recat_combined.png"),
                dpi=COMB_DPI, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("  wrote sweep_results/figures/recat_combined.png")

def main():
    if not os.path.exists(RESULTS):
        raise SystemExit(f"{RESULTS} not found -- run recat_arch_model.py first.")
    os.makedirs(FIGS, exist_ok=True)
    res   = load()
    specs = _specs(res)
    for spec in specs: plot_individual(spec)
    plot_combined(specs)

if __name__ == "__main__":
    main()
