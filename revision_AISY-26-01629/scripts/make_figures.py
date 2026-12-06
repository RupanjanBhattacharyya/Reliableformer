#!/usr/bin/env python
"""Figures of the revised manuscript, drawn from the revision results only.
Called by make_outputs.py --figs."""
import math
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RED, GREEN, BLUE, GREY, ORANGE, PURPLE = "#C0392B", "#2E7D32", "#1F5A96", "#6B6B6B", "#C98A00", "#6A3D9A"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.7,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
W2 = 7.1   # double-column width, inches


def panel(ax, letter):
    ax.text(-0.17, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def wilson(p, n=10000, z=1.96):
    p = p / 100.0
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


class D:
    def __init__(self, C):
        self.C = C

    def get(self, lab):
        return self.C.get(lab)

    def series(self, labs):
        """mean, lower err, upper err (Wilson for deterministic, SD otherwise)."""
        m, lo, hi = [], [], []
        for l in labs:
            r = self.C.get(l)
            if r is None:
                m.append(np.nan); lo.append(0); hi.append(0); continue
            m.append(r["mean"])
            if len(r["seeds"]) > 1:
                lo.append(r["std"]); hi.append(r["std"])
            else:
                lo.append(r["mean"] - r["wilson_lo"]); hi.append(r["wilson_hi"] - r["mean"])
        return np.array(m), np.array([lo, hi])


def eb(ax, x, d, labs, **kw):
    y, e = d.series(labs)
    ok = ~np.isnan(y)
    if ok.any():
        ax.errorbar(np.asarray(x)[ok], y[ok], yerr=e[:, ok], capsize=2, **kw)
    return y


def safticks(ax):
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.5, 1, 2, 4, 9]); ax.set_xticklabels(["0.5", "1", "2", "4", "9"])


def save(fig, IMG, name):
    fig.savefig(os.path.join(IMG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(IMG, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# ───────────────────────────────────────────────────────────── Figure: sweep
def fig_sweep(SW, T1, NS, IMG, NUM):
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.3))
    bits = [2, 3, 4, 5, 6, 7, 8]
    acc = []
    for b in bits:
        acc.append(SW.get(("ADCprecision", str(b))) if b not in (5, 8) else
                   (SW.get(("baseline", "nominal")) if b == 5 else 85.39))
    acc = np.array([np.nan if a is None else a for a in acc])
    err = np.array([[a - wilson(a)[0] for a in acc], [wilson(a)[1] - a for a in acc]])
    ax = axs[0, 0]
    ax.errorbar(bits, acc, yerr=err, color=BLUE, marker="o", capsize=2)
    ax.set_xlabel("ADC precision (bit)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
    panel(ax, "a")
    ax = axs[0, 1]
    E = [NS.get(f"adc{b}_cell2_onoff10", {}).get("chip", {}).get("energy_pJ", np.nan) * 1e-6 for b in bits]
    L = [NS.get(f"adc{b}_cell2_onoff10", {}).get("chip", {}).get("latency_ns", np.nan) * 1e-6 for b in bits]
    ax.plot(bits, E, "o-", color=RED, label="energy")
    ax.set_xlabel("ADC precision (bit)"); ax.set_ylabel("Energy per image ($\\mu$J)", color=RED)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(bits, L, "s--", color=GREY, label="latency")
    ax2.set_ylabel("Latency per image (ms)", color=GREY)
    panel(ax, "b")
    ax = axs[0, 2]
    comps = [("area_adc_um2", "ADC", RED), ("area_ic_um2", "interconnect", ORANGE),
             ("area_accum_um2", "accumulation", PURPLE), ("area_other_um2", "other periphery", GREY),
             ("area_array_um2", "arrays", BLUE)]
    bottom = np.zeros(len(bits))
    for k, name, col in comps:
        v = np.array([NS.get(f"adc{b}_cell2_onoff10", {}).get("chip", {}).get(k, np.nan) * 1e-6 for b in bits])
        ax.bar(bits, v, bottom=bottom, color=col, label=name, width=0.7)
        bottom = bottom + np.nan_to_num(v)
    ax.set_xlabel("ADC precision (bit)"); ax.set_ylabel("Chip area (mm$^2$)")
    ax.set_ylim(0, np.nanmax(bottom) * 1.55 if np.isfinite(np.nanmax(bottom)) else 1)
    ax.legend(loc="upper left", fontsize=5.5, ncol=2)
    panel(ax, "c")
    ax = axs[1, 0]
    nom = NS.get("adc5_cell2_onoff10")
    if nom:
        ch = nom["chip"]
        parts = [("ADC", ch["adc_pJ"], RED), ("interconnect", ch["ic_pJ"], ORANGE),
                 ("accumulation", ch["accum_pJ"], PURPLE), ("arrays", ch["array_pJ"], BLUE),
                 ("buffers", ch["buffer_pJ"], GREY), ("leakage", ch["leak_pJ"], "#999999")]
        wr = float(NUM.get("wr.EnJ", "nan")) * 1e3 if NUM.get("wr.EnJ") not in (None, "--") else 0
        dg = float(NUM.get("dig.EnJ", "0")) * 1e3
        parts += [("buffer writes*", wr, "#E59866"), ("digital units*", dg, GREEN)]
        names = [p[0] for p in parts]; vals = np.array([p[1] for p in parts]) * 1e-6
        ax.barh(range(len(parts)), vals, color=[p[2] for p in parts])
        ax.set_yticks(range(len(parts))); ax.set_yticklabels(names); ax.invert_yaxis()
        ax.set_xlabel("Energy per image ($\\mu$J), 5-bit ADC")
    panel(ax, "d")
    ax = axs[1, 1]
    sig = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    ms, ss = [], []
    for s_ in sig:
        if s_ == 0:
            xs = [SW.get(("baseline", "nominal"))]
        else:
            xs = [T1[f"vari{s_}_s{k}"]["acc"] for k in range(5) if f"vari{s_}_s{k}" in T1]
            o = SW.get(("vari", f"{s_}"))
            if o is not None:
                xs.append(o)
        ms.append(np.mean(xs)); ss.append(np.std(xs, ddof=1) if len(xs) > 1 else 0)
    ax.errorbar(sig, ms, yerr=ss, color=RED, marker="s", capsize=2)
    ax.set_xlabel("Conductance variation $\\sigma$"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
    panel(ax, "e")
    ax = axs[1, 2]
    cats = ["1 b", "2 b", "2", "10", "100"]
    accs = [SW.get(("cellBit", "1")), SW.get(("cellBit", "2")), SW.get(("onoffratio", "2.0")),
            SW.get(("onoffratio", "10.0")), SW.get(("onoffratio", "100.0"))]
    tags = ["adc5_cell1_onoff10", "adc5_cell2_onoff10", "adc5_cell2_onoff2", "adc5_cell2_onoff10",
            "adc5_cell2_onoff100"]
    en = [NS.get(t, {}).get("chip", {}).get("energy_pJ", np.nan) * 1e-6 for t in tags]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, [np.nan if a is None else a for a in accs], 0.36, color=BLUE, label="accuracy")
    ax.set_ylabel("Accuracy (%)", color=BLUE); ax.set_ylim(0, 100)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_xlabel("Cell precision $|$ on/off ratio")
    ax.axvline(1.5, color=GREY, lw=0.6, ls=":")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.bar(x + 0.18, en, 0.36, color=RED, label="energy")
    ax2.set_ylabel("Energy per image ($\\mu$J)", color=RED)
    panel(ax, "f")
    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save(fig, IMG, "fig_sweep")


# ───────────────────────────────────────────────────────────── Figure: array physics
def fig_fast(d, IMG, ROOT):
    fig, axs = plt.subplots(3, 3, figsize=(W2, 6.2))
    cache = os.path.join(ROOT, "manuscript_figures_CIFAR", "_fast_cache.pkl")
    data = pickle.load(open(cache, "rb"))["data"] if os.path.exists(cache) else {}
    ax = axs[0, 0]
    if "irdrop_voltage" in data:
        a, b, rl = data["irdrop_voltage"]
        im = ax.imshow(a, cmap="viridis", aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="$V/V_{\\mathrm{ref}}$")
        ax.set_xlabel("Column"); ax.set_ylabel("Row")
    panel(ax, "a")
    ax = axs[0, 1]
    if "irdrop_dist" in data:
        rlines, stats_b = data["irdrop_dist"][0], data["irdrop_dist"][1]
        for name, (m_, s_) in stats_b.items():
            ax.errorbar(rlines, m_, yerr=s_, marker="o", capsize=2, label=name)
        ax.set_xlabel("Line resistance ($\\Omega$)"); ax.set_ylabel("Normalized cell voltage")
        ax.legend(fontsize=5.5)
    panel(ax, "b")
    ax = axs[0, 2]
    if "retention_levels" in data:
        times, levels, decay, Gmin, tau = data["retention_levels"]
        for G0 in levels:
            ax.plot(times, (Gmin + (G0 - Gmin) * decay) * 1e6, lw=0.8)
        ax.axvline(tau, ls="--", color=GREY, lw=0.8)
        ax.set_xscale("log"); ax.set_xlabel("Time at 85 °C (s)"); ax.set_ylabel("Conductance ($\\mu$S)")
    panel(ax, "c")
    ax = axs[1, 0]
    rl = [0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
    eb(ax, rl, d, [f"ir/base/R{r}" for r in rl], color=RED, marker="o", label="baseline")
    eb(ax, rl, d, [f"ir/mit/R{r}" for r in rl], color=GREEN, marker="s", label="mitigated")
    ax.set_xlabel("Line resistance ($\\Omega$)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(40, 90); ax.legend()
    panel(ax, "d")
    ax = axs[1, 1]
    rs = [2, 5, 10, 100]
    for R_, col in ((1.0, BLUE), (3.0, ORANGE), (5.0, RED)):
        eb(ax, rs, d, [f"onoff/base/R{R_}/r{r}" for r in rs], color=col, marker="o", label=f"{R_:g} $\\Omega$")
        eb(ax, rs, d, [f"onoff/mit/R{R_}/r{r}" for r in rs], color=col, marker="s", ls="--")
    ax.set_xscale("log"); ax.set_xlabel("On/off ratio ($G_{\\max}/G_{\\min}$)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(40, 90)
    from matplotlib.lines import Line2D
    h, _ = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=1.0), Line2D([], [], color="0.3", lw=1.0, ls="--")]
    ax.legend(h, ["1 $\\Omega$", "3 $\\Omega$", "5 $\\Omega$", "baseline", "mitigated"],
              loc="lower right", fontsize=5.5, handlelength=1.6, labelspacing=0.25,
              borderaxespad=0.2)
    panel(ax, "e")
    ax = axs[1, 2]
    ts = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    for tag, col in (("85C", RED), ("125C", PURPLE)):
        eb(ax, ts, d, [f"ret/base/{tag}/t{t:.0e}" for t in ts], color=col, marker="o", label=f"{tag[:-1]} °C base")
        eb(ax, ts, d, [f"ret/mit/{tag}/t{t:.0e}" for t in ts], color=col, marker="s", ls="--", label=f"{tag[:-1]} °C mit.")
    ax.set_xscale("log"); ax.set_xlabel("Retention time (s)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.legend(loc="upper center", ncol=2, fontsize=5.5, handlelength=1.6, columnspacing=0.8,
              labelspacing=0.25, borderaxespad=0.1)
    panel(ax, "f")
    ax = axs[2, 0]
    g = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
    eb(ax, g, d, [f"d2d/base/g{x}" for x in g], color=RED, marker="o", label="uniform $\\gamma$")
    gb = [0.1, 0.15, 0.2, 0.3]
    eb(ax, gb, d, [f"d2drand/base/g{x}" for x in gb], color=ORANGE, marker="^", label="random, mean $\\bar\\gamma$")
    eb(ax, g, d, [f"d2d/mit/g{x}" for x in g], color=GREEN, marker="s", ls="--", label="uniform, $R=3$")
    ax.set_xlabel("Variation $\\gamma$"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.legend(loc="upper right", fontsize=5.5, handlelength=1.6, labelspacing=0.25,
              borderaxespad=0.1)
    panel(ax, "g")
    ax = axs[2, 1]
    p = [0.005, 0.01, 0.02, 0.04, 0.09]
    eb(ax, np.array(p) * 100, d, [f"saf/base/sa0/{x}" for x in p], color=BLUE, marker="o", label="SA0")
    eb(ax, np.array(p) * 100, d, [f"saf/base/sa1/{x}" for x in p], color=RED, marker="o", label="SA1")
    eb(ax, np.array(p) * 100, d, [f"saf/mit/sa0/{x}" for x in p], color=BLUE, marker="s", ls="--", label="SA0 mit.")
    eb(ax, np.array(p) * 100, d, [f"saf/mit/sa1/{x}" for x in p], color=RED, marker="s", ls="--", label="SA1 mit.")
    ax.set_xscale("log"); ax.set_xlabel("Fault proportion (%)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 90)
    safticks(ax); ax.legend()
    panel(ax, "h")
    ax = axs[2, 2]
    wb = [2, 3, 4, 6, 8]; ab = [2, 3, 4, 6, 8]
    grid = np.array([[d.get(f"adda/base/w{w}/a{a}")["mean"] if d.get(f"adda/base/w{w}/a{a}") else np.nan
                      for a in ab] for w in wb])
    im = ax.imshow(grid, origin="lower", cmap="viridis", vmin=0, vmax=90, aspect="auto")
    for i in range(len(wb)):
        for j in range(len(ab)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if grid[i, j] < 60 else "black")
    ax.set_xticks(range(len(ab))); ax.set_xticklabels(ab); ax.set_yticks(range(len(wb))); ax.set_yticklabels(wb)
    ax.set_xlabel("AD/DA precision (bit)"); ax.set_ylabel("Weight levels (bit)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Accuracy (%)")
    panel(ax, "i")
    fig.tight_layout(w_pad=1.4, h_pad=1.0)
    save(fig, IMG, "fig_fast")


# ───────────────────────────────────────────────────────────── Figure: stochastic retention + sensitivity
def fig_stochret(d, IMG):
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.5), gridspec_kw=dict(hspace=0.45, wspace=0.25))
    axs = axs.flatten()
    
    # Reduce tick label sizes for all axes
    for ax in axs:
        ax.tick_params(labelsize=5.5)
        ax.xaxis.label.set_size(6.5)
        ax.yaxis.label.set_size(6.5)
    
    # Panel a: Stochastic retention vs time at 85°C
    ax = axs[0]
    ts = [1e3, 1e4, 1e5, 1e6]
    # Deterministic (sigma_Ea=0): base and mit
    eb(ax, ts, d, [f"ret/base/85C/t{t:.0e}" for t in ts], color=GREY, marker="o", mfc="white", mew=0.8, ms=3,
       label=r"$\sigma_{E_a}=0$ base", ls="-", lw=0.8)
    eb(ax, ts, d, [f"ret/mit/85C/t{t:.0e}" for t in ts], color=GREY, marker="o", mfc="grey", mew=0.8, ms=3,
       label=r"$\sigma_{E_a}=0$ mit.", ls="--", lw=0.8)
    # Stochastic: base (open markers) and mit (filled markers)
    markers_base = ["o", "s", "^"]
    markers_mit = ["o", "s", "^"]
    for idx, (s_, col) in enumerate(((0.03, BLUE), (0.05, ORANGE), (0.1, RED))):
        eb(ax, ts, d, [f"stochret/base/s{s_}/t{t:.0e}" for t in ts], color=col, 
           marker=markers_base[idx], mfc="white", mew=0.8, ms=3,
           label=f"{s_:g} eV base", ls="-", lw=0.8)
        eb(ax, ts, d, [f"stochret/mit/s{s_}/t{t:.0e}" for t in ts], color=col, 
           marker=markers_mit[idx], mfc=col, mew=0.8, ms=3,
           label=f"{s_:g} eV mit.", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("Time at 85 °C (s)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 90)
    ax.legend(fontsize=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=0.5, handletextpad=0.2, handlelength=1.2, frameon=False)
    panel(ax, "a")
    
    # Panel b: Sensitivity to Ea at 1e5 and 1e6 s
    ax = axs[1]
    Ea = [1.0, 1.1, 1.2, 1.4, 1.55]
    for t_idx, (t, col) in enumerate(((1e5, BLUE), (1e6, RED))):
        eb(ax, Ea, d, [f"sensEa/base/Ea{e}/t{t:.0e}" for e in Ea], color=col, marker="o", mfc="white", mew=0.8, ms=3,
           label=f"{t:.0e} s base".replace("e+0", "e"), ls="-", lw=0.8)
        eb(ax, Ea, d, [f"sensEa/mit/Ea{e}/t{t:.0e}" for e in Ea], color=col, marker="s", mfc=col, mew=0.8, ms=3,
           label=f"{t:.0e} s mit.".replace("e+0", "e"), ls="--", lw=0.8)
    for e_ in (1.09, 1.55):
        ax.axvline(e_, color=GREY, ls=":", lw=0.6)
    ax.set_xlabel("$E_a$ (eV)"); ax.set_ylim(0, 90); ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=0.5, handletextpad=0.2, handlelength=1.2, frameon=False)
    panel(ax, "b")
    
    # Panel c: Sensitivity to temperature (1 year retention)
    ax = axs[2]
    T = [27, 57, 85, 125]
    eb(ax, T, d, [f"sensT/base/T{t}C/1yr" for t in T], color=RED, marker="o", mfc="white", mew=0.8, ms=3,
       label="baseline", ls="-", lw=0.8)
    eb(ax, T, d, [f"sensT/mit/T{t}C/1yr" for t in T], color=GREEN, marker="s", mfc=GREEN, mew=0.8, ms=3,
       label="mitigated", ls="--", lw=0.8)
    ax.set_xlabel("Temperature (°C), 1 year"); ax.set_ylim(0, 90); ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.5, handletextpad=0.2, handlelength=1.2, frameon=False)
    panel(ax, "c")
    
    # Panel d: Conductance window sensitivity under IR-drop
    ax = axs[3]
    tags = ["1-10uS", "2-20uS", "20-100uS"]
    x = np.arange(3)
    for k, (rl, col) in enumerate(((1.0, BLUE), (5.0, RED))):
        y, e = d.series([f"sensG/base/{t}/R{rl}" for t in tags])
        ax.bar(x + (k - 0.5) * 0.3, y, 0.3, color=col, label=f"{rl:g} $\\Omega$", yerr=e, capsize=1.5, edgecolor="white", linewidth=0.2)
    ax.set_xticks(x); ax.set_xticklabels(["1–10", "2–20", "20–100"]); ax.set_xlabel("Window ($\\mu$S)")
    ax.set_ylim(0, 90); ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.5, handletextpad=0.2, handlelength=1.2, frameon=False)
    panel(ax, "d")
    
    # Panel e: Crossbar size sensitivity under IR-drop
    ax = axs[4]
    for C_, col in ((32, BLUE), (64, ORANGE), (128, RED)):
        rl = [1.0, 3.0, 5.0]
        eb(ax, rl, d, [f"sensC/base/C{C_}/R{r}" for r in rl], color=col, marker="o", mfc="white", mew=0.8, ms=3,
           label=f"{C_}$\\times${C_}", ls="-", lw=0.8)
    ax.set_xlabel("Line resistance ($\\Omega$)"); ax.set_ylim(0, 90); ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.5, handletextpad=0.2, handlelength=1.2, frameon=False)
    panel(ax, "e")
    
    # Panel f: leave empty
    ax = axs[5]
    ax.axis("off")
    panel(ax, "f")
    
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    save(fig, IMG, "fig_stochret")


# ───────────────────────────────────────────────────────────── Figure: redundancy trade-off
def fig_tradeoff(d, NS, IMG, NUM):
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.82, 2.2))
    R = [1, 2, 3, 4, 5]
    ax = axs[0]
    y = eb(ax, R, d, [f"tradeoff/d2d_g0.3/R{r}" for r in R], color=GREEN, marker="s", label="accuracy")
    b = d.get("d2d/base/g0.3")
    if b:
        ax.axhline(b["mean"], color=RED, ls="--", lw=0.9, label="baseline $R=1$")
    ax.set_xlabel("Replicas $R$"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 90)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    a3 = NUM.get("r3.Apct"); e3 = NUM.get("r3.Epct")
    if a3 not in (None, "--") and e3 not in (None, "--"):
        a3, e3 = float(a3), float(e3)
        ax2.plot(R, [(r - 1) / 2 * a3 for r in R], "^-", color=BLUE, label="area")
        ax2.plot(R, [(r - 1) / 2 * e3 for r in R], "v--", color=PURPLE, label="energy")
    ax2.set_ylabel("Overhead vs $R=1$ (%)", color=BLUE)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=5.5, loc="upper left")
    panel(ax, "a")
    ax = axs[1]
    labs = ["tradeoff/sa1_0.02/R1_nozeromap"] + [f"tradeoff/sa1_0.02/R{r}" for r in R]
    names = ["none", "map", "map\n$R$=2", "map\n$R$=3", "map\n$R$=4", "map\n$R$=5"]
    y, e = d.series(labs)
    ax.bar(range(len(labs)), y, yerr=e, color=[RED] + [GREEN] * 5, capsize=2)
    b = d.get("saf/base/sa1/0.02")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(names); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 90)
    panel(ax, "b")
    fig.tight_layout(w_pad=1.5)
    save(fig, IMG, "fig_tradeoff")


# ───────────────────────────────────────────────────────────── Figure: baseline vs mitigated
def fig_mit(d, IMG):
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.9))
    def pair(ax, x, base, mit, xl, logx=False, letter=""):
        yb = eb(ax, x, d, base, color=RED, marker="o", label="baseline")
        ym = eb(ax, x, d, mit, color=GREEN, marker="s", label="mitigated")
        ok = ~(np.isnan(yb) | np.isnan(ym))
        if ok.any():
            ax.fill_between(np.asarray(x)[ok], yb[ok], ym[ok], color=GREEN, alpha=0.15, lw=0)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xl); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 92)
        panel(ax, letter)
    rl = [0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
    pair(axs[0, 0], rl, [f"ir/base/R{r}" for r in rl], [f"ir/mit/R{r}" for r in rl], "Line resistance ($\\Omega$)", letter="a")
    axs[0, 0].legend()
    g = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
    pair(axs[0, 1], g, [f"d2d/base/g{x}" for x in g], [f"d2d/mit/g{x}" for x in g], "D2D variation $\\gamma$", letter="b")
    gb = [0.1, 0.15, 0.2, 0.3]
    pair(axs[0, 2], gb, [f"d2drand/base/g{x}" for x in gb], [f"d2drand/mit/g{x}" for x in gb], "Mean per-cell $\\bar\\gamma$", letter="c")
    ts = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    pair(axs[1, 0], ts, [f"ret/base/85C/t{t:.0e}" for t in ts], [f"ret/mit/85C/t{t:.0e}" for t in ts], "Time at 85 °C (s)", True, "d")
    ax = axs[1, 1]
    p = np.array([0.005, 0.01, 0.02, 0.04, 0.09])
    for typ, col in (("sa0", BLUE), ("sa1", RED)):
        yb = eb(ax, p * 100, d, [f"saf/base/{typ}/{x}" for x in p], color=col, marker="o", label=f"{typ.upper()} base")
        ym = eb(ax, p * 100, d, [f"saf/mit/{typ}/{x}" for x in p], color=col, marker="s", ls="--", label=f"{typ.upper()} mit.")
    ax.set_xscale("log"); ax.set_xlabel("Fault proportion (%)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 92)
    safticks(ax); ax.legend(fontsize=5.5); panel(ax, "e")
    rs = [2, 5, 10, 100]
    pair(axs[1, 2], rs, [f"onoff/base/R3.0/r{r}" for r in rs], [f"onoff/mit/R3.0/r{r}" for r in rs], "On/off ratio at 3 $\\Omega$", True, "f")
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, IMG, "fig_mit")


# ───────────────────────────────────────────────────────────── Figure: factorial
def fig_fact(d, IMG, fact):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(width_ratios=[1.2, 1, 1.2]))
    names = ["NB", "IR", "D2D", "RET", "SAF"]
    pretty = ["ADC 8→5 b", "IR 5 Ω", "D2D 0.15", "Ret. 1e5 s", "SAF 1+1%"]
    ax = axs[0]
    if fact:
        x = np.arange(5)
        for k, (pipe, col) in enumerate((("base", RED), ("mit", GREEN))):
            if pipe in fact:
                ax.bar(x + (k - 0.5) * 0.38, [fact[pipe]["eff"][n] for n in names], 0.38, color=col,
                       label="baseline" if pipe == "base" else "mitigated")
        ax.set_xticks(x); ax.set_xticklabels(pretty, rotation=30, ha="right")
        ax.axhline(0, color="black", lw=0.6); ax.set_ylabel("Main effect (points)"); ax.legend()
    panel(ax, "a")
    ax = axs[1]
    if fact and "base" in fact:
        M = np.full((5, 5), np.nan)
        for i in range(5):
            for j in range(i + 1, 5):
                M[i, j] = fact["base"]["eff"][f"{names[i]}x{names[j]}"]
                if "mit" in fact:
                    M[j, i] = fact["mit"]["eff"][f"{names[i]}x{names[j]}"]
        lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
        for i in range(5):
            for j in range(5):
                if i != j:
                    ax.text(j, i, f"{(round(float(M[i, j]), 1) + 0.0):.1f}", ha="center", va="center", fontsize=5.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(pretty, rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(5)); ax.set_yticklabels(pretty, fontsize=6)
        ax.text(1.0, 1.02, "upper: baseline, lower: mitigated", transform=ax.transAxes, ha="right", fontsize=5.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Interaction (points)")
    panel(ax, "b")
    ax = axs[2]
    offs = ["none", "redundancy", "sens_remap", "saf_zero_map", "ret_compensate", "ir_calibrate"]
    pretty2 = ["all on", "no redundancy", "no row remap", "no SA1 map", "no retention\nscaling", "no IR gain"]
    y, e = d.series([f"loo2/{o}" for o in offs])
    base = d.get("loo2/base")
    ax.barh(range(len(offs)), y, xerr=e, color=[GREEN] + [GREY] * 5, capsize=2)
    if base:
        ax.axvline(base["mean"], color=RED, ls="--", lw=0.9, label="no mitigation")
        ax.legend(fontsize=5.5, loc="center right", bbox_to_anchor=(0.98, 0.3),
                  handlelength=2.0, handletextpad=0.8, borderpad=0.6, labelspacing=0.8)
    ax.set_yticks(range(len(offs))); ax.set_yticklabels(pretty2, fontsize=6); ax.invert_yaxis()
    ax.set_xlabel("Accuracy, stress corner (%)"); ax.set_xlim(0, 45)
    panel(ax, "c")
    fig.tight_layout(w_pad=1.0)
    save(fig, IMG, "fig_fact")


def main(C, T1, NS, NUM, IMG, SW=None, fact=None, ROOT=None):
    d = D(C)
    os.makedirs(IMG, exist_ok=True)
    fig_sweep(SW or {}, T1, NS, IMG, NUM)
    fig_fast(d, IMG, ROOT)
    fig_stochret(d, IMG)
    fig_tradeoff(d, NS, IMG, NUM)
    fig_mit(d, IMG)
    fig_fact(d, IMG, fact)
    fig_toc(d, IMG)


# ───────────────────────────────────────────────────────────── Table of Contents graphic (110 x 20 mm)
def fig_toc(d, IMG):
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(110 / 25.4, 20 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 110); ax.set_ylim(0, 20); ax.axis("off")
    # crossbar with faulty cells
    for i in range(5):
        ax.plot([4.5, 16.5], [4 + 2.6 * i] * 2, color="#8a97a8", lw=0.6)
        ax.plot([4.5 + 3 * i] * 2, [4, 14.4], color="#8a97a8", lw=0.6)
    for i in range(5):
        for j in range(5):
            bad = (i, j) in ((1, 1), (2, 2), (3, 3))
            ax.plot(4.5 + 3 * j, 4 + 2.6 * i, "o", ms=2.2 if bad else 1.4, color="#C0392B" if bad else "#1b2a3a")
    ax.text(10.5, 17.2, "Memristor crossbar", ha="center", fontsize=4.8, fontweight="bold")
    ax.text(10.5, 1.2, "device non-idealities", ha="center", fontsize=4.2, color="#C0392B", style="italic")
    ax.annotate("", xy=(23, 9.2), xytext=(18.5, 9.2), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#1b2a3a"))
    box = FancyBboxPatch((24, 2.2), 45, 15.2, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#f2f5fa", ec="#2E8B8B", lw=0.8)
    ax.add_patch(box)
    ax.text(46.5, 15.2, "Reliableformer simulation framework", ha="center", fontsize=5.0, fontweight="bold")
    cols = ["#7fb0de", "#4a86c5", "#2160a8", "#0d3c6e"]
    for k, (lab, x) in enumerate(zip(["Device", "Array", "Circuit", "Network"], [25.5, 36.4, 47.3, 58.2])):
        ax.add_patch(FancyBboxPatch((x, 6.0), 9.6, 6.2, boxstyle="round,pad=0.2,rounding_size=0.8", fc=cols[k], ec="none"))
        ax.text(x + 4.8, 9.1, lab, ha="center", va="center", fontsize=4.4, color="white", fontweight="bold")
    ax.text(46.5, 3.4, "accuracy, energy, and lifetime from device to network", ha="center", fontsize=3.7, style="italic")
    ax.annotate("", xy=(77, 9.2), xytext=(71, 9.2), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#1b2a3a"))
    b, m = d.get("ir/base/R8.0"), d.get("ir/mit/R8.0")
    if b and m:
        h = lambda a: 11.0 * a / 100
        ax.bar([81, 87], [h(b["mean"]), h(m["mean"])], width=4.2, bottom=3.0, color=["#C0392B", "#2E7D32"])
        ax.text(81, 3.4 + h(b["mean"]), f"{b['mean']:.0f}%", ha="center", fontsize=4.3, color="#C0392B", fontweight="bold")
        ax.text(87, 3.4 + h(m["mean"]), f"{m['mean']:.0f}%", ha="center", fontsize=4.3, color="#2E7D32", fontweight="bold")
        ax.text(81, 1.4, "baseline", ha="center", fontsize=3.6); ax.text(87, 1.4, "mitigated", ha="center", fontsize=3.6)
        ax.text(84, 17.2, "Accuracy, 8 $\\Omega$ IR-drop", ha="center", fontsize=4.4, fontweight="bold")
    ax.text(101, 9.2, "eight design\nprinciples for\nreliable crossbar\ntransformers", ha="center", va="center", fontsize=4.2)
    fig.savefig(os.path.join(IMG, "toc_graphic.pdf"))
    fig.savefig(os.path.join(IMG, "toc_graphic.png"), dpi=600)
    plt.close(fig)
