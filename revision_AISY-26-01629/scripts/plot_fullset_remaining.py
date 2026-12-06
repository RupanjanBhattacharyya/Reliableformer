#!/usr/bin/env python
"""Individual full-test-set (10,000 images) replacements for the remaining main-text
panels that the initial submission evaluated on 150 to 500 images, drawn with the
original plotting code (layout, fonts, colors, line widths, markers, legends, axis
limits) of fast_analysis.py, mitigated_analysis.py, and _make_tradeoff_fig.py:

  Fig 5f, 5g, 5h, 5i -> fast_combined.png panels (GridSpec cells of the 20 x 10.27 in figure)
  Fig 6a             -> fast_adda_precision.png   (stand-alone 7.6 x 5.6 in figure)
  Fig 10a, 10b       -> mit_tradeoff.png          (stand-alone 11 x 4.2 in figure)
  Fig 11b, 11c, 11d, 11e -> mit_combined.png panels (GridSpec cells of the 22 x 9.78 in figure)
  Fig 12 (3 heatmaps)-> mit_adda_precision.png    (stand-alone 15 x 4.8 in figure)

Combined-figure panels are rendered inside the full original canvas, cropped to the
panel's own bounding box (with and without the panel letter), and rescaled so that
the axes frame has the pixel size it has in the published combined image.  The
stand-alone figures are regenerated whole and also cropped into their panels.
Data: results/fullset_remaining.jsonl (scripts/fullset_remaining.py).
Output: figures/fullset_panels/."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.abspath(os.path.join(HERE, "..", ".."))  # repository root
sys.path.insert(0, TP)
import numpy as np
import plot_style as S                       # original global style (rcParams)
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.transforms import Bbox

RES = os.path.abspath(os.path.join(HERE, "..", "results", "fullset_remaining.jsonl"))
OUT = os.path.abspath(os.path.join(HERE, "..", "figures", "fullset_panels"))
os.makedirs(OUT, exist_ok=True)
R = {}
for l in open(RES):
    r = json.loads(l); R[r["label"]] = r["mean"]


def A(label):
    return R[label]


DPI = 300
# fast_analysis.py / mitigated_analysis.py combined-figure constants
_TICK_FS, _LABEL_FS, _LEG_FS, _PAN_FS = 16, 18, 13, 22
_LW, _MS = 2.8, 8
BASE_C, MIT_C, FILL_C = "#d62728", "#2ca02c", "#2ca02c"

# axes-frame size (px) of each panel in the published combined images (spine outer
# edges), so the crops drop in 1:1
TARGET = {"Fig5f": (1042, 650), "Fig5g": (1043, 650), "Fig5h": (1043, 650),
          "Fig5i": (1043, 650), "Fig11b": (1444, 883), "Fig11c": (1443, 883),
          "Fig11d": (1444, 883), "Fig11e": (584, 883)}


def _sf(ax):
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=_TICK_FS)
    for sp in ax.spines.values():
        sp.set_linewidth(1.3)


def _leg(ax, **kw):
    kw.setdefault("fontsize", _LEG_FS); kw.setdefault("handlelength", 0.9)
    kw.setdefault("handletextpad", 0.4); kw.setdefault("labelspacing", 0.22)
    kw.setdefault("borderpad", 0.35); kw.setdefault("framealpha", 0.92)
    kw.setdefault("edgecolor", "0.4")
    ax.legend(**kw)


def _crop_save(fig, axes, letter, stem):
    """Save the panel (one or more axes) cropped to its tight bbox, with and without
    the letter, rescaled so the first axes frame matches TARGET[stem]."""
    from PIL import Image
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = Bbox.union([a.get_tightbbox(rend) for a in axes])
    bb = Bbox.from_extents(bb.x0 - 6, bb.y0 - 6, bb.x1 + 6, bb.y1 + 6)
    bb_in = bb.transformed(fig.dpi_scale_trans.inverted())
    ext = axes[0].get_window_extent(rend)
    k = TARGET[stem][0] / ext.width
    for suf, vis in (("", True), ("_noletter", False)):
        letter.set_visible(vis)
        p = os.path.join(OUT, f"{stem}_fullset{suf}.png")
        fig.savefig(p, dpi=DPI, bbox_inches=bb_in, pad_inches=0)
        im = Image.open(p)
        if abs(k - 1) > 0.002:
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        im.save(p, dpi=(DPI, DPI))
    letter.set_visible(True)
    plt.close(fig)
    return round(k, 4)


# ================================================================ Fig 5 (fast_combined)
def _fast_fig():
    fig = plt.figure(figsize=(20.0, 20.0 / 1.9481))
    gs = GridSpec(3, 3, figure=fig, width_ratios=[2, 1, 1], left=0.07, right=0.97,
                  top=0.96, bottom=0.10, wspace=0.45, hspace=0.55)
    return fig, gs


def _plf(ax, letter):
    return ax.text(-0.15, 1.05, f"{letter})", transform=ax.transAxes, fontsize=_PAN_FS,
                   fontweight="bold", va="bottom", ha="left", clip_on=False)


def fig5f():
    fig, gs = _fast_fig(); ax = fig.add_subplot(gs[2, 1])
    times = [0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    for tag, col, lab in (("85C", "#d62728", "85 °C"), ("125C", "#1f77b4", "125 °C")):
        accs = [A(f"ret/base/{tag}/t{t:.0e}") for t in times]
        ax.plot([max(t, 0.5) for t in times], accs, "o-", lw=_LW, ms=_MS,
                markeredgewidth=1.2, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Retention time (s)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 100)
    _leg(ax, loc="upper right"); _sf(ax)
    return _crop_save(fig, [ax], _plf(ax, "f"), "Fig5f")


def fig5g():
    fig, gs = _fast_fig(); ax = fig.add_subplot(gs[0, 2])
    gammas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    ax.plot(gammas, [A(f"d2d/base/g{g}") for g in gammas], "s-", color="#d62728", lw=_LW,
            ms=_MS, markeredgewidth=1.2)
    ax.axvline(0.4, ls="--", color="#1a1a1a", lw=2.2, label="γ=0.4 knee")
    ax.set_xlabel("D2D variation factor γ", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 100)
    _leg(ax, loc="upper right"); _sf(ax)
    return _crop_save(fig, [ax], _plf(ax, "g"), "Fig5g")


def fig5h():
    fig, gs = _fast_fig(); ax = fig.add_subplot(gs[1, 2])
    means = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    a_fix = A("d2drand/base/fixed0.05-0.25")
    ax.plot(means, [A(f"d2d/base/g{g}") for g in means], "s-", color="#d62728", lw=_LW,
            ms=_MS, markeredgewidth=1.2, label="Uniform γ")
    ax.plot(means, [A(f"d2drand/base/g{g}") for g in means], "o-", color="#1f77b4", lw=_LW,
            ms=_MS, markeredgewidth=1.2, label="Random γ∼U[0,2γ̄]")
    ax.axhline(a_fix, ls=":", color="#ff7f0e", lw=2.6, label=f"γ∈[0.05,0.25]: {a_fix:.0f}%")
    ax.set_xlabel("Mean per-cell γ̄", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 100)
    _leg(ax, loc="upper right"); _sf(ax)
    return _crop_save(fig, [ax], _plf(ax, "h"), "Fig5h")


def fig5i():
    fig, gs = _fast_fig(); ax = fig.add_subplot(gs[2, 2])
    props = [0.0, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12]
    xs = [p * 100 for p in props]
    ax.plot(xs, [A(f"saf/base/sa0/{p}") for p in props], "o-", label="SA0 (→Gmin)",
            color="#2ca02c", lw=_LW, ms=_MS, markeredgewidth=1.2)
    ax.plot(xs, [A(f"saf/base/sa1/{p}") for p in props], "s-", label="SA1 (→Gmax)",
            color="#ff7f0e", lw=_LW, ms=_MS, markeredgewidth=1.2)
    ax.set_xlabel("Stuck-at-fault proportion (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 100)
    _leg(ax, loc="center right"); _sf(ax)   # clear of the curves at 10,000 images
    return _crop_save(fig, [ax], _plf(ax, "i"), "Fig5i")


# ================================================================ Fig 11 (mit_combined)
def _mit_fig():
    fig = plt.figure(figsize=(22.0, 22.0 / 2.25))
    gs = GridSpec(2, 3, figure=fig, left=0.07, right=0.97, top=0.93, bottom=0.11,
                  wspace=0.40, hspace=0.52)
    return fig, gs


def _pl(ax, letter):
    return ax.text(-0.15, 1.06, f"{letter})", transform=ax.transAxes, fontsize=_PAN_FS,
                   fontweight="bold", va="bottom", ha="left", clip_on=False)


def _ov(ax, xs, base, mit, xlabel, logx=False):
    ax.plot(xs, base, "o-", color=BASE_C, lw=_LW, ms=_MS, markeredgewidth=1.2,
            label="Baseline FAST")
    ax.plot(xs, mit, "s-", color=MIT_C, lw=_LW, ms=_MS, markeredgewidth=1.2,
            label="Mitigated")
    ax.fill_between(xs, base, mit, where=[m >= b for m, b in zip(mit, base)],
                    color=FILL_C, alpha=0.18, interpolate=True)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 102)
    _sf(ax)


def fig11b():
    fig, gs = _mit_fig(); ax = fig.add_subplot(gs[0, 1])
    g = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    _ov(ax, g, [A(f"d2d/base/g{x}") for x in g], [A(f"d2d/mit/g{x}") for x in g],
        "D2D variation factor γ")
    ax.axvline(0.4, ls="--", color="#1a1a1a", lw=2.2, alpha=0.85)
    _leg(ax, loc="upper right")
    return _crop_save(fig, [ax], _pl(ax, "b"), "Fig11b")


def fig11c():
    fig, gs = _mit_fig(); ax = fig.add_subplot(gs[0, 2])
    m = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    _ov(ax, m, [A(f"d2drand/base/g{x}") for x in m], [A(f"d2drand/mit/g{x}") for x in m],
        "Mean per-cell γ̄")
    _leg(ax, loc="upper right")
    return _crop_save(fig, [ax], _pl(ax, "c"), "Fig11c")


def fig11d():
    fig, gs = _mit_fig(); ax = fig.add_subplot(gs[1, 0])
    times = [0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    b = [A(f"ret/base/85C/t{t:.0e}") for t in times]
    m = [A(f"ret/mit/85C/t{t:.0e}") for t in times]
    xs = [max(t, 0.5) for t in times]
    ax.plot(xs, b, "o-", color=BASE_C, lw=_LW, ms=_MS, markeredgewidth=1.2, label="Baseline FAST")
    ax.plot(xs, m, "s-", color=MIT_C, lw=_LW, ms=_MS, markeredgewidth=1.2, label="Mitigated")
    ax.fill_between(xs, b, m, color=FILL_C, alpha=0.18)
    ax.set_xscale("log")
    ax.set_xlabel("Retention time (s)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 100)
    _leg(ax, loc="lower left"); _sf(ax)    # clear of the 83% plateau
    return _crop_save(fig, [ax], _pl(ax, "d"), "Fig11d")


def fig11e():
    fig, gs = _mit_fig()
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.48)
    ax0, ax1 = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    props = [0.0, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12]
    xs = [p * 100 for p in props]
    tf, lf, lf2 = _TICK_FS - 2, _LABEL_FS - 2, _LEG_FS - 2
    for ax, kind, stitle in ((ax0, "sa0", "SA0 (→Gmin)"), (ax1, "sa1", "SA1 (→Gmax)")):
        base = [A(f"saf/base/{kind}/{p}") for p in props]
        mit = [A(f"saf/mit/{kind}/{p}") for p in props]
        ax.plot(xs, base, "o-", color=BASE_C, lw=_LW - 0.4, ms=_MS - 1, markeredgewidth=1.0,
                label="Baseline")
        ax.plot(xs, mit, "s-", color=MIT_C, lw=_LW - 0.4, ms=_MS - 1, markeredgewidth=1.0,
                label="Mitigated")
        ax.fill_between(xs, base, mit, where=[a >= c for a, c in zip(mit, base)],
                        color=FILL_C, alpha=0.18, interpolate=True)
        ax.set_title(stitle, fontsize=lf, fontweight="bold", pad=4)
        ax.set_xlabel("SAF proportion (%)", fontsize=lf, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=lf, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=lf2, loc="upper right", handlelength=0.8, labelspacing=0.20,
                  borderpad=0.30, framealpha=0.92, edgecolor="0.4")
        ax.grid(False); ax.tick_params(axis="both", labelsize=tf)
        for sp in ax.spines.values():
            sp.set_linewidth(1.3)
    return _crop_save(fig, [ax0, ax1], _pl(ax0, "e"), "Fig11e")


# ================================================================ Fig 6a (stand-alone)
def fig6a():
    wbits = abits = [2, 3, 4, 6, 8]
    grid = np.array([[A(f"adda/base/w{w}/a{a}") for a in abits] for w in wbits])
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    im = ax.imshow(grid, cmap="viridis", origin="lower", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(abits))); ax.set_xticklabels(abits)
    ax.set_yticks(range(len(wbits))); ax.set_yticklabels(wbits)
    ax.set_xlabel("AD/DA precision (bit)"); ax.set_ylabel("Weight precision (bit)")
    for i in range(len(wbits)):
        for j in range(len(abits)):
            ax.text(j, i, f"{grid[i,j]:.0f}", ha="center", va="center",
                    color="white" if grid[i, j] < 60 else "black", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    ax.set_title("Accuracy vs weight & AD/DA precision")
    S.save_individual(fig, os.path.join(OUT, "Fig6a_fast_adda_precision_fullset.png"))


# ================================================================ Fig 12 (stand-alone)
def fig12():
    from PIL import Image
    wbits = abits = [2, 3, 4, 6]
    gb = np.array([[A(f"adda/base/w{w}/a{a}") for a in abits] for w in wbits])
    gm = np.array([[A(f"adda/mit/w{w}/a{a}") for a in abits] for w in wbits])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, g, ttl, k in ((axs[0], gb, "Baseline", 0), (axs[1], gm, "Mitigated", 1),
                          (axs[2], gm - gb, "Δ (mit − base)", 2)):
        cmap = "viridis" if k < 2 else "RdYlGn"
        vmin, vmax = (0, 100) if k < 2 else (-20, 20)
        im = ax.imshow(g, cmap=cmap, origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(abits))); ax.set_xticklabels(abits)
        ax.set_yticks(range(len(wbits))); ax.set_yticklabels(wbits)
        ax.set_xlabel("AD/DA precision (bit)"); ax.set_ylabel("Weight precision (bit)")
        ax.set_title(ttl)
        for i in range(len(wbits)):
            for j in range(len(abits)):
                v = g[i, j] + 0.0
                ax.text(j, i, f"{v:.0f}" if abs(v) >= 0.5 else "0", ha="center", va="center",
                        color="white" if (k < 2 and g[i, j] < 55) else "black",
                        fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Weight × AD/DA precision: baseline vs mitigated")
    fig.tight_layout()
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    full = os.path.join(OUT, "Fig12_mit_adda_precision_fullset.png")
    fig.savefig(full)
    # individual heatmaps (axes + colorbar), cut from the same figure
    names = ("baseline", "mitigated", "difference")
    cbs = [a for a in fig.axes if a not in axs]
    for ax, cb, nm in zip(axs, cbs, names):
        bb = Bbox.union([ax.get_tightbbox(rend), cb.get_tightbbox(rend)])
        bb = Bbox.from_extents(bb.x0 - 6, bb.y0 - 6, bb.x1 + 6, bb.y1 + 6)
        fig.savefig(os.path.join(OUT, f"Fig12_{nm}_fullset.png"),
                    bbox_inches=bb.transformed(fig.dpi_scale_trans.inverted()), pad_inches=0)
    plt.close(fig)


# ================================================================ Fig 10 (stand-alone)
def fig10():
    """_make_tradeoff_fig.py, unchanged apart from the data source (default style)."""
    import matplotlib
    with matplotlib.rc_context(matplotlib.rcParamsDefault):
        matplotlib.use("Agg")
        ARR_FRAC = 0.28
        Rs = [1, 2, 3, 4, 5]
        acc = [A(f"tradeoff/d2d_g0.3/R{R}") for R in Rs]
        base = A("d2d/base/g0.3")
        area = [1.0 + (R - 1) * ARR_FRAC for R in Rs]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]; ax.plot(Rs, acc, 'o-', color='#1b7837', lw=2, ms=7, label='Mitigated accuracy')
        ax.axhline(base, ls='--', color='#b2182b', lw=1.5,
                   label=f"Baseline (R=1, no redundancy) {base:.0f}%")
        ax.set_xlabel('Cell redundancy $R$ (replicas/weight)')
        ax.set_ylabel('CIFAR-10 accuracy (%)', color='#1b7837')
        ax.set_xticks(Rs); ax.set_ylim(0, 90); ax.tick_params(axis='y', labelcolor='#1b7837')
        ax2 = ax.twinx(); ax2.plot(Rs, [100 * (a - 1) for a in area], 's--', color='#2166ac', lw=1.6, ms=6)
        ax2.set_ylabel('Chip-area overhead (%) $\\approx(R{-}1)\\times28\\%$', color='#2166ac')
        ax2.tick_params(axis='y', labelcolor='#2166ac'); ax2.set_ylim(0, 120)
        ax.legend(loc='lower right', fontsize=8)
        ax.annotate('chosen $R{=}3$', xy=(3, acc[2]), xytext=(3.1, 20), fontsize=8,
                    arrowprops=dict(arrowstyle='->', color='gray'))
        ax = axes[1]
        xs = ['baseline', 'zero-map\n(R=1, free)', 'zero-map\n+R=3', 'zero-map\n+R=5']
        ys = [A("saf/base/sa1/0.02"), A("tradeoff/sa1_0.02/R1"), A("tradeoff/sa1_0.02/R3"),
              A("tradeoff/sa1_0.02/R5")]
        cols = ['#b2182b', '#8073ac', '#1b7837', '#08519c']
        ax.bar(range(4), ys, color=cols)
        for i, y in enumerate(ys):
            ax.text(i, y + 1, f'{y:.0f}%', ha='center', fontsize=9)
        ax.set_xticks(range(4)); ax.set_xticklabels(xs, fontsize=8)
        ax.set_ylabel('CIFAR-10 accuracy (%)'); ax.set_ylim(0, 90)
        axes[0].set_title("(a) D2D variation ($\\gamma=0.3$): accuracy vs redundancy cost")
        axes[1].set_title("(b) SAF SA1=2%: free zero-map vs paid redundancy")
        plt.tight_layout()
        tmp = os.path.join(OUT, "_Fig10_render.png")
        fig.savefig(tmp, dpi=200, bbox_inches='tight')
        plt.close(fig)
    _substitute_fig10(tmp)


def _frame(a, x0, x1, y0, y1, thr=90):
    """Outer spine edges of the axes frame near the rough rectangle (x0, x1, y0, y1)."""
    m = a < thr
    h, w = y1 - y0, x1 - x0
    col = lambda x: m[y0 + h // 5:y1 - h // 5, x].mean() > 0.95
    row = lambda y: m[y, x0 + w // 5:x1 - w // 5].mean() > 0.95
    L = [x for x in range(max(x0 - 15, 0), x0 + 15) if col(x)]
    R_ = [x for x in range(x1 - 15, min(x1 + 15, m.shape[1])) if col(x)]
    T = [y for y in range(max(y0 - 15, 0), y0 + 15) if row(y)]
    B = [y for y in range(y1 - 15, min(y1 + 15, m.shape[0])) if row(y)]
    return min(L), min(T), max(R_), max(B)


def _substitute_fig10(render):
    """Paste the axes regions of the new render into the published mit_tradeoff.png
    (which carries bold a)/b) letters instead of titles), frame on frame."""
    from PIL import Image
    src = os.path.join(HERE, "..", "manuscript_updated", "images", "mit_tradeoff.png")
    if not os.path.exists(src):      # code release
        src = os.path.join(HERE, "..", "figures", "published", "mit_tradeoff.png")
    pub = Image.open(src).convert("RGB")
    new = Image.open(render).convert("RGB")
    P, N = np.asarray(pub.convert("L")), np.asarray(new.convert("L"))
    out = pub.copy()
    # rough frames (published) and the column split between the panels
    rough = [(115, 1015, 68, 703), (1258, 2160, 68, 703)]
    split = [(0, 1150), (1150, pub.width)]
    for (x0, x1, y0, y1), (c0, c1) in zip(rough, split):
        fp = _frame(P, x0, x1, y0, y1)
        w5 = (x1 - x0) // 5                                      # top spine in the render
        dy = int(np.argmax((N[:, x0 + w5:x1 - w5] < 90).mean(axis=1) > 0.95))
        fn = _frame(N, x0, x1, dy + 5, dy + 5 + (y1 - y0))
        assert (fn[2] - fn[0], fn[3] - fn[1]) == (fp[2] - fp[0], fp[3] - fp[1]), (fp, fn)
        ox, oy = fn[0] - fp[0], fn[1] - fp[1]
        top = fp[1] - 10                                         # keep the letters above
        box = (c0 + ox, top + oy, min(c1 + ox, new.width), min(pub.height + oy, new.height))
        patch = new.crop(box)
        out.paste(Image.new("RGB", (c1 - c0, pub.height - top), "white"), (c0, top))
        out.paste(patch, (c0, top))
        # above the frame, inside its width, keep the published (blank) strip, so that
        # no descender of the render's title leaks in
        strip = (fp[0] + 3, top, fp[2] - 2, fp[1])
        out.paste(pub.crop(strip), strip[:2])
    out.save(os.path.join(OUT, "Fig10_mit_tradeoff_fullset.png"), dpi=(200, 200))
    # individual panels, cut from the substituted figure
    out.crop((0, 0, 1150, pub.height)).save(os.path.join(OUT, "Fig10a_fullset.png"), dpi=(200, 200))
    out.crop((1150, 0, pub.width, pub.height)).save(os.path.join(OUT, "Fig10b_fullset.png"), dpi=(200, 200))
    os.remove(render)


FNS = {"5f": fig5f, "5g": fig5g, "5h": fig5h, "5i": fig5i, "6a": fig6a, "10": fig10,
       "11b": fig11b, "11c": fig11c, "11d": fig11d, "11e": fig11e, "12": fig12}

if __name__ == "__main__":
    for w in sys.argv[1:] or list(FNS):
        print(w, FNS[w]())
