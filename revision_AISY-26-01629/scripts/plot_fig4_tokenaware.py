#!/usr/bin/env python
"""Figure 4 (cascaded datapath comparison) with the token-aware NeuroSim primitives.

The published figure (recat_combined.png) was drawn by plot_recat.py from the ratios of
the initial one-token description (recat_results.csv), without panel titles. This script
redraws it from results/recat_token_aware/recat_results.csv with the same drawing
function (plot_recat.draw_grouped) in the same format:

  * the figure has the pixel size of the published one (6595 x 2909 at 300 dpi), and the
    four axes are placed at the frame positions measured in the published image, so
    every panel keeps its position, size, fonts, legend, and letter;
  * the same construction applied to the original data reproduces the published figure
    (checked below; the residual is glyph anti-aliasing of the axis labels).

Outputs (figures/fullset_panels/): Fig4_recat_combined_tokenaware.png (full figure) and
Fig4{a,b,c,d}_tokenaware.png (individual panels).
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TP)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.axes
from matplotlib.transforms import Bbox
from PIL import Image
import plot_recat as PR

PAN = os.path.abspath(os.path.join(HERE, "..", "figures", "fullset_panels"))
PUB = os.path.join(HERE, "..", "manuscript_updated", "images", "recat_combined.png")
if not os.path.exists(PUB):          # code release
    PUB = os.path.join(HERE, "..", "figures", "published", "recat_combined.png")
NEW = os.path.join(HERE, "..", "results", "recat_token_aware", "recat_results.csv")
OLD = os.path.join(TP, "recat_results.csv")
W, H, DPI = 6595, 2909, 300
# axes boxes (left, top, right, bottom) in pixels: centers of the published spines
FRAMES = [(312.5, 162.5, 3198.5, 1202.0), (3687.5, 162.5, 6573.5, 1202.0),
          (312.5, 1637.0, 3198.5, 2676.5), (3687.5, 1637.0, 6573.5, 2676.5)]
LETTER_XY = (0.0, 1.04)              # panel letter at the left edge of the frame


def render(csv_path, out):
    PR.RESULTS = csv_path
    specs = PR._specs(PR.load())
    ot, st = matplotlib.axes.Axes.text, matplotlib.axes.Axes.set_title

    def text(self, x, y, s, *a, **k):    # published letters sit at the frame edge
        if isinstance(s, str) and len(s) == 2 and s.endswith(")"):
            x, y = LETTER_XY
        return ot(self, x, y, s, *a, **k)
    matplotlib.axes.Axes.text = text
    matplotlib.axes.Axes.set_title = lambda self, *a, **k: None   # published: no titles
    try:
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        axes = []
        for spec, (x0, y0, x1, y1) in zip(specs, FRAMES):
            ax = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])
            PR.draw_grouped(ax, spec["group"], spec["order"], spec["norm_config"],
                            spec["metric_idx"], spec["mode"], spec["ylabel"],
                            spec["axes_title"], spec["panel_letter"], legend=True)
            axes.append(ax)
        fig.savefig(out, dpi=DPI)
        fig.canvas.draw()
        ren = fig.canvas.get_renderer()
        boxes = [ax.get_tightbbox(ren) for ax in axes]
        plt.close(fig)
    finally:
        matplotlib.axes.Axes.text, matplotlib.axes.Axes.set_title = ot, st
    return boxes


def main():
    os.makedirs(PAN, exist_ok=True)
    pub = np.asarray(Image.open(PUB).convert("L")).astype(int)
    tmp = os.path.join(PAN, "_Fig4_original_render.png")
    render(OLD, tmp)
    o = np.asarray(Image.open(tmp).convert("L")).astype(int)
    os.remove(tmp)
    inner = [(int(y0) + 10, int(y1) - 10, int(x0) + 10, int(x1) - 10) for x0, y0, x1, y1 in FRAMES]
    d_in = np.mean([(np.abs(o[a:b, c:e] - pub[a:b, c:e]) > 40).mean() for a, b, c, e in inner])
    print(f"original data in the frozen layout: size {o.shape[::-1]}, "
          f"plot areas differ from the published figure in {100 * d_in:.2f}% of pixels, "
          f"whole figure in {100 * (np.abs(o - pub) > 40).mean():.2f}%")
    out = os.path.join(PAN, "Fig4_recat_combined_tokenaware.png")
    boxes = render(NEW, out)
    full = Image.open(out)
    for letter, bb in zip("abcd", boxes):
        box = (max(0, int(bb.x0) - 6), max(0, int(H - bb.y1) - 6),
               min(W, int(bb.x1) + 7), min(H, int(H - bb.y0) + 7))
        full.crop(box).save(os.path.join(PAN, f"Fig4{letter}_tokenaware.png"), dpi=(DPI, DPI))
    print("wrote", out, full.size)


if __name__ == "__main__":
    main()
