#!/usr/bin/env python
"""Substitute the individual full-test-set panels (figures/fullset_panels/) into the
published multi-panel figures, frame on frame.

  Figure 5  : fast_combined_fullset_aligned.png (panel d already replaced)
              + panels f, g, h, i            -> fast_combined_fullset_all.png
  Figure 11 : mit_combined_fullset_aligned.png (panels a, f already replaced)
              + panels b, c, d, e            -> mit_combined_fullset_all.png

Each panel crop is placed so that the outer edges of its axes frame coincide with
those of the panel it replaces (measured from the spines of the published image).
Figures 6a, 10, and 12 are regenerated whole by plot_fullset_remaining.py."""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PAN = os.path.abspath(os.path.join(HERE, "..", "figures", "fullset_panels"))
# published base figures: the manuscript image folder, or figures/published in the code release
IMG = os.path.abspath(os.path.join(HERE, "..", "manuscript_updated", "images"))
OUTDIR = IMG
if not os.path.isdir(IMG):
    IMG, OUTDIR = os.path.abspath(os.path.join(HERE, "..", "figures", "published")), PAN

# outer top-left corner of the axes frame in the published figures (spine edges)
FAST = {"Fig5f": (2984, 2141), "Fig5g": (4645, 138), "Fig5h": (4645, 1139),
        "Fig5i": (4645, 2141)}
MIT = {"Fig11b": (2257, 369), "Fig11c": (4273, 369), "Fig11d": (241, 1705),
       "Fig11e": (2257, 1705)}


def frame(im, left_part=1.0, thr=90):
    """Outer edges (left, top, right, bottom) of the (first) axes frame in a crop."""
    a = np.asarray(im.convert("L")) < thr
    h, w = a.shape
    xs = slice(int(0.20 * w * left_part), int(0.80 * w * left_part))
    rows = np.where(a[:, xs].mean(axis=1) > 0.9)[0]
    top, bot = rows.min(), rows.max()
    hh = bot - top
    cols = np.where(a[top + hh // 5:bot - hh // 5, :int(w * left_part)].mean(axis=0) > 0.9)[0]
    return cols.min(), top, cols.max(), bot


# regions kept from the published image: the x-label of Figure 5i, which runs into the
# right edge and was finished by hand there (the label text is unchanged)
KEEP = {"Fig5i": (4400, 2885, 5730, 2992)}


def compose(base, panels, out):
    im = Image.open(os.path.join(IMG, base)).convert("RGB")
    pub = im.copy()
    for stem, (fx, fy) in panels.items():
        crop = Image.open(os.path.join(PAN, f"{stem}_fullset.png")).convert("RGB")
        l, t, r, b = frame(crop, 0.5 if stem == "Fig11e" else 1.0)
        x, y = fx - l, fy - t
        im.paste(Image.new("RGB", crop.size, "white"), (x, y))
        im.paste(crop, (x, y))
        if stem in KEEP:
            im.paste(pub.crop(KEEP[stem]), KEEP[stem][:2])
        print(f"{stem}: frame in crop ({l},{t})-({r},{b}), pasted at ({x},{y})")
    im.save(os.path.join(OUTDIR, out), dpi=(300, 300))


if __name__ == "__main__":
    compose("fast_combined_fullset_aligned.png", FAST, "fast_combined_fullset_all.png")
    compose("mit_combined_fullset_aligned.png", MIT, "mit_combined_fullset_all.png")
