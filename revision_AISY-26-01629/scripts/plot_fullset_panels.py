#!/usr/bin/env python
"""Individual full-test-set (10,000 images) replacements for the main-text panels
that the initial submission evaluated on 36 images.

Each panel is drawn in exactly the layout, fonts, colors, line widths, markers,
legend placement, and axis limits of the original figure code
(fast_analysis.py / mitigated_analysis.py, plot_combined() and plot_*()):

  Fig 5d  -> fast_combined.png panel d   (GridSpec cell of the 20 x 10.27 in figure)
  Fig 6b  -> fast_throughput_rows.png    (stand-alone 8 x 5 in figure, with title)
  Fig 6c  -> fast_cafm_accuracy.png      (stand-alone 8 x 5 in figure, with title)
  Fig 11a -> mit_combined.png panel a    (GridSpec cell of the 22 x 9.78 in figure)
  Fig 11f -> mit_combined.png panel f

Combined-figure panels are rendered inside the full original canvas (so the axes
size and aspect ratio are identical) and then cropped to the panel's own bounding
box, with and without the panel letter.  Output: figures/fullset_panels/."""
import json, os, sys
TP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
sys.path.insert(0, TP)
import plot_style as S                       # original global style (rcParams)
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results", "fullset_36img_panels.jsonl"))
OUT = os.path.abspath(os.path.join(HERE, "..", "figures", "fullset_panels"))
os.makedirs(OUT, exist_ok=True)

R = {}
for l in open(RES):
    r = json.loads(l); R[r["label"]] = r["mean"]

def A(label):
    return R[label]

# ---------------------------------------------------------------- shared constants
_TICK_FS, _LABEL_FS, _LEG_FS, _PAN_FS = 16, 18, 13, 22
_LW, _MS = 2.8, 8
_C = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
BASE_C, MIT_C, FILL_C = "#d62728", "#2ca02c", "#2ca02c"
DPI = 300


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


# axes-frame size (px) of each panel as it appears in the published combined image,
# measured from the spines; used to rescale the crop so it drops in 1:1
TARGET = {"Fig5d_ronoff_accuracy_fullset": (1042, 650),
          "Fig11a_mit_irdrop_fullset": (1443, 883),
          "Fig11f_mit_ronoff_fullset": (1443, 883)}


def _rescale(path, frame_px, stem):
    from PIL import Image
    tw, th = TARGET[stem]
    k = tw / frame_px[0]
    im = Image.open(path)
    if abs(k - 1) > 0.002:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    im.save(path, dpi=(DPI, DPI))
    return k


def _crop_save(fig, ax, letter_artist, stem):
    """Save the panel cropped to its tight bbox, with and without the letter."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = ax.get_tightbbox(rend)                      # includes letter, labels, legend
    bb = Bbox.from_extents(bb.x0 - 6, bb.y0 - 6, bb.x1 + 6, bb.y1 + 6)
    bb_in = bb.transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=DPI, bbox_inches=bb_in, pad_inches=0)
    letter_artist.set_visible(False)
    fig.savefig(os.path.join(OUT, stem + "_noletter.png"), dpi=DPI, bbox_inches=bb_in,
                pad_inches=0)
    letter_artist.set_visible(True)
    ext = ax.get_window_extent(rend)                 # axes frame, pixels at DPI
    plt.close(fig)
    frame = (ext.width, ext.height)
    k = 1.0
    for suf in ("", "_noletter"):
        k = _rescale(os.path.join(OUT, stem + suf + ".png"), frame, stem)
    return frame, round(k, 4)


# ---------------------------------------------------------------- Fig 5d
def fig5d():
    fig = plt.figure(figsize=(20.0, 20.0 / 1.9481))
    gs = GridSpec(3, 3, figure=fig, width_ratios=[2, 1, 1], left=0.07, right=0.97,
                  top=0.96, bottom=0.10, wspace=0.45, hspace=0.55)
    ax = fig.add_subplot(gs[0, 1])
    ratios = [2, 5, 10, 20, 50, 100, 200]
    for rl, col in zip((1.0, 3.0, 5.0), _C):
        accs = [A(f"onoff/base/R{rl}/r{r}") for r in ratios]
        ax.plot(ratios, accs, "o-", color=col, lw=_LW, ms=_MS, markeredgewidth=1.2,
                label=f"Rline={rl:.0f} Ω")
    ax.set_xscale("log")
    ax.set_xlabel("On/off ratio (Roff/Ron)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=_LABEL_FS, fontweight="bold")
    ax.set_ylim(0, 100)
    _leg(ax, loc="lower right"); _sf(ax)
    t = ax.text(-0.15, 1.05, "d)", transform=ax.transAxes, fontsize=_PAN_FS,
                fontweight="bold", va="bottom", ha="left", clip_on=False)
    return _crop_save(fig, ax, t, "Fig5d_ronoff_accuracy_fullset")


# ---------------------------------------------------------------- Fig 11a, 11f
def _mit_fig():
    fig = plt.figure(figsize=(22.0, 22.0 / 2.25))
    gs = GridSpec(2, 3, figure=fig, left=0.07, right=0.97, top=0.93, bottom=0.11,
                  wspace=0.40, hspace=0.52)
    return fig, gs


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


def _mletter(ax, letter):
    return ax.text(-0.15, 1.06, f"{letter})", transform=ax.transAxes, fontsize=_PAN_FS,
                   fontweight="bold", va="bottom", ha="left", clip_on=False)


def fig11a():
    fig, gs = _mit_fig()
    ax = fig.add_subplot(gs[0, 0])
    rl = [0.1, 1.0, 2.0, 3.0, 5.0, 8.0]
    _ov(ax, rl, [A(f"gain/base/R{x}/B1.0") for x in rl], [A(f"ir/mit/R{x}") for x in rl],
        "Line resistance (Ω)")
    _leg(ax, loc="upper right")
    return _crop_save(fig, ax, _mletter(ax, "a"), "Fig11a_mit_irdrop_fullset")


def fig11f():
    fig, gs = _mit_fig()
    ax = fig.add_subplot(gs[1, 2])
    ratios = [2, 5, 10, 20, 50, 100]
    _ov(ax, ratios, [A(f"onoff/base/R3.0/r{r}") for r in ratios],
        [A(f"onoff/mit/R3.0/r{r}") for r in ratios], "On/off ratio (Roff/Ron)", logx=True)
    _leg(ax, loc="upper left")
    return _crop_save(fig, ax, _mletter(ax, "f"), "Fig11f_mit_ronoff_fullset")


# ---------------------------------------------------------------- Fig 6b, 6c (stand-alone)
def _B(rl):
    return round(1.0 + 0.10 * rl, 4)


def fig6b(title="Accuracy vs array rows under IR-drop (AFM recovery)", stem="Fig6b_fast_throughput_rows_fullset"):
    rows = [64, 96, 128, 160, 208, 256]
    rl = [r / 64.0 for r in rows]
    no = [A(f"gain/base/R{x}/B1.0") for x in rl]
    afm = [A(f"gain/base/R{x}/B{_B(x)}") for x in rl]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rows, no, "o-", label="w/o AFM", color="tab:red")
    ax.plot(rows, afm, "s-", label="w/ AFM", color="tab:blue")
    ax.axhline(90, ls="--", color="gray", alpha=0.7, lw=2.0, label="90% line")
    ax.set_xlabel("Crossbar rows"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()
    ax.set_title(title)
    S.save_individual(fig, os.path.join(OUT, stem + ".png"))


def fig6c(title="Accuracy vs line resistance (CAFM recovers IR-drop)", stem="Fig6c_fast_cafm_accuracy_fullset"):
    rl = [0.1, 1.0, 2.0, 3.0, 5.0, 8.0]
    no = [A(f"gain/base/R{x}/B1.0") for x in rl]
    cafm = [A(f"gain/base/R{x}/B{_B(x)}") for x in rl]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rl, no, "o-", label="w/o CAFM", color="#d62728", lw=2.8, ms=8,
            markeredgewidth=1.2)
    ax.plot(rl, cafm, "s-", label="w/ CAFM", color="#1f77b4", lw=2.8, ms=8,
            markeredgewidth=1.2)
    ax.set_xlabel("Line resistance (Ω)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.legend()
    ax.set_title(title)
    S.save_individual(fig, os.path.join(OUT, stem + ".png"))


if __name__ == "__main__":
    fns = {"5d": fig5d, "6b": fig6b, "6c": fig6c, "11a": fig11a, "11f": fig11f,
           "6b_neutral": lambda: fig6b("Accuracy vs array rows under IR-drop (AFM gain)",
                                       "Fig6b_fast_throughput_rows_fullset_neutraltitle"),
           "6c_neutral": lambda: fig6c("Accuracy vs line resistance (CAFM gain)",
                                       "Fig6c_fast_cafm_accuracy_fullset_neutraltitle")}
    which = sys.argv[1:] or list(fns)
    for w in which:
        out = fns[w]()
        print(w, "axes frame px:", out)
