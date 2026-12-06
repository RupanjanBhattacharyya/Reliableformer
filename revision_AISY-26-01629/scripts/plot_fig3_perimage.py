#!/usr/bin/env python
"""Figure 3 (Tier-1 device-parameter sweep) with per-image costs.

The published figure (sweep_combined.png) was drawn by plot_sweep.py from
sweep_results_CIFAR/results.csv. Its accuracy panels are measured on all 10,000 test
images and are kept. Its latency, energy, TOPS/W, and area panels hold the per-epoch
values of the initial one-token description (corrections 1 and 2 of SI Section S6).
This script redraws those cost panels with the per-image values of the token-aware
NeuroSim runs (results/neurosim_token_aware/adc{a}_cell{c}_onoff{o}/result.json),
with the same plotting code and at the same axes positions:

  1. the original figure is laid out from the original data, which reproduces the
     published sweep_combined.png pixel for pixel (checked below);
  2. the new figure is drawn from the per-image data into the frozen axes positions
     of step 1 and saved with the same bounding box, so the unchanged accuracy panels
     are pixel-identical and every cost panel sits exactly where it was.

The macro-model has no device-variation input, so the cost of row (g) equals the
nominal point at every sigma. The inference chip has no weight-gradient unit, so the
fifth area component is the cell arrays.

Outputs (figures/fullset_panels/):
  Fig3_sweep_combined_perimage.png       full figure, same size as the original
  Fig3{a,c,e,g}_latency_energy_perimage.png, Fig3{a,c,e,g}_topsw_perimage.png,
  Fig3{b,d,f}_chiparea_perimage.png, Fig3{b,d,f}_area_breakdown_perimage.png
"""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TP)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from PIL import Image, ImageChops
import plot_sweep as PS

NS = os.path.abspath(os.path.join(HERE, "..", "results", "neurosim_token_aware"))
PAN = os.path.abspath(os.path.join(HERE, "..", "figures", "fullset_panels"))
PUB = os.path.join(HERE, "..", "manuscript_updated", "images", "sweep_combined.png")
if not os.path.exists(PUB):          # code release
    PUB = os.path.join(HERE, "..", "figures", "published", "sweep_combined.png")
CSV = os.path.join(TP, "sweep_results_CIFAR", "results.csv")
ROW_CFG = [("ADCprecision", True, "a", "b"), ("cellBit", True, "c", "d"),
           ("onoffratio", True, "e", "f"), ("vari", False, "g", None)]


def load_rows():
    PS.RESULTS = CSV
    return PS.load()


def run_name(r):
    p, v = r["sweep_param"], r["value"]
    adc, cell, onoff = 5, 2, 10
    if p == "ADCprecision":
        adc = int(v)
    elif p == "cellBit":
        cell = int(v)
    elif p == "onoffratio":
        onoff = v
    return f"adc{adc}_cell{cell}_onoff{onoff:g}"


def per_image(rows):
    out = []
    for r in rows:
        r = dict(r)
        c = json.load(open(os.path.join(NS, run_name(r), "result.json")))["chip"]
        r["L_forward_s"] = c["latency_ns"] * 1e-6          # ms per image
        r["E_forward_J"] = c["energy_pJ"] * 1e-6           # uJ per image
        r["TOPS_per_W"] = c["tops_w"]
        r["ChipArea_um2"] = c["area_um2"]
        r["Area_ADC_um2"] = c["area_adc_um2"]
        r["Area_IC_um2"] = c["area_ic_um2"]
        r["Area_Accum_um2"] = c["area_accum_um2"]
        r["Area_Other_um2"] = c["area_other_um2"]
        r["Area_WG_um2"] = c["area_array_um2"]              # fifth component: arrays
        out.append(r)
    return out


def build(rows, perimage):
    """plot_sweep.plot_combined without saving; returns (fig, axes, twins)."""
    data = {p: PS.by_param(rows, p) for p in PS.PARAMS}
    fig, axes = plt.subplots(4, 5, figsize=(PS.COMB_W, PS.COMB_H), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.04, hspace=0.06)
    twins = {}
    for ri, (param, has_area, pl, al) in enumerate(ROW_CFG):
        pts, axr = data[param], axes[ri]
        PS.draw_accuracy(axr[0], pts, param, PS.TICK_FS, PS.LABEL_FS)
        twins[ri] = PS.draw_latency_energy(axr[1], pts, param, PS.TICK_FS, PS.LABEL_FS, PS.LEGEND_FS)
        PS.draw_tops_w(axr[2], pts, param, PS.TICK_FS, PS.LABEL_FS)
        PS._panel_letter(axr[0], pl)
        if has_area:
            PS.draw_area_total(axr[3], pts, param, PS.TICK_FS, PS.LABEL_FS)
            PS.draw_area_breakdown(axr[4], pts, param, PS.TICK_FS, PS.LABEL_FS, PS.LEGEND_FS)
            PS._panel_letter(axr[3], al)
        else:
            axr[3].set_visible(False); axr[4].set_visible(False)
        if perimage:
            kw = dict(fontsize=PS.LABEL_FS, fontweight="bold")
            axr[1].set_ylabel("Latency (ms)", color="#d62728", **kw)
            twins[ri].set_ylabel("Energy (µJ)", color="#2ca02c", **kw)
            if has_area:
                axr[3].set_ylabel("Chip area (mm²)", **kw)
                axr[4].set_ylabel("Area (mm²)", **kw)
            # legends moved off the per-image data: in (c) both curves start at the upper
            # left, in (d) the 1-bit bar is the tallest, in (f) all bars are equal
            if param == "cellBit":
                axr[1].get_legend().set_loc("upper right")
                axr[4].get_legend().set_loc("upper right")
            if param == "onoffratio":
                axr[4].set_ylim(0, axr[4].get_ylim()[1] * 1.45)
    return fig, axes, twins


def main():
    rows = load_rows()
    PS.AREA_KEYS = list(PS.AREA_KEYS)
    # 1. original layout (reproduces the published figure)
    fo, axo, _ = build(rows, False)
    fo.set_dpi(PS.COMB_DPI)              # lay out at the output resolution, as savefig does
    fo.canvas.draw()
    ren = fo.canvas.get_renderer()
    bb = fo.get_tightbbox(ren).padded(0.06)
    pos = [a.get_position().frozen() for a in fo.axes]
    fo.set_layout_engine("none")          # keep the layout just computed
    tmp = os.path.join(PAN, "_Fig3_original_render.png")
    fo.savefig(tmp, dpi=PS.COMB_DPI, bbox_inches=bb)
    plt.close(fo)
    a, b = Image.open(tmp).convert("RGB"), Image.open(PUB).convert("RGB")
    same = a.size == b.size and ImageChops.difference(a, b).getbbox() is None
    print("original layout reproduces the published figure:", same)
    if not same:
        print("  differing region:", ImageChops.difference(a, b).getbbox())
    os.remove(tmp)
    # 2. per-image costs in the frozen positions
    PS.AREA_KEYS[-1] = ("Area_WG_um2", "Arrays")
    fn, axn, twn = build(per_image(rows), True)
    fn.set_dpi(PS.COMB_DPI)
    fn.set_layout_engine("none")
    for ax, p in zip(fn.axes, pos):
        ax.set_position(p)
    out = os.path.join(PAN, "Fig3_sweep_combined_perimage.png")
    fn.savefig(out, dpi=PS.COMB_DPI, bbox_inches=bb)
    new = Image.open(out).convert("RGB")
    print("size", new.size, "original", b.size)
    # individual cost panels, cropped at their full extent (axes + labels + twin)
    fn.canvas.draw()
    ren = fn.canvas.get_renderer()
    H = new.size[1]
    def crop(axs, name):
        ext = Bbox.union([x.get_tightbbox(ren) for x in axs])
        x0 = (ext.x0 / fn.dpi - bb.x0) * PS.COMB_DPI; x1 = (ext.x1 / fn.dpi - bb.x0) * PS.COMB_DPI
        y0 = (bb.y1 - ext.y1 / fn.dpi) * PS.COMB_DPI; y1 = (bb.y1 - ext.y0 / fn.dpi) * PS.COMB_DPI
        box = (max(0, int(x0) - 6), max(0, int(y0) - 6), min(new.size[0], int(x1) + 7), min(H, int(y1) + 7))
        new.crop(box).save(os.path.join(PAN, name), dpi=(300, 300))
    for ri, (param, has_area, pl, al) in enumerate(ROW_CFG):
        crop([axn[ri][1], twn[ri]], f"Fig3{pl}_latency_energy_perimage.png")
        crop([axn[ri][2]], f"Fig3{pl}_topsw_perimage.png")
        if has_area:
            crop([axn[ri][3]], f"Fig3{al}_chiparea_perimage.png")
            crop([axn[ri][4]], f"Fig3{al}_area_breakdown_perimage.png")
    plt.close(fn)
    # the accuracy column (left of the first latency panel) must be unchanged
    acc_w = int(new.size[0] * 0.19)
    d = ImageChops.difference(new.crop((0, 0, acc_w, H)), b.crop((0, 0, acc_w, H))).getbbox()
    print("accuracy column unchanged:", d is None)


if __name__ == "__main__":
    main()
