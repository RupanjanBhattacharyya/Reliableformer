#!/usr/bin/env python
"""
plot_style.py
=============
Shared publication-quality plotting style + helpers for the memristor-transformer
figure scripts (plot_sweep.py, plot_recat.py, fast_analysis.py,
mitigated_analysis.py).

Design goals (applied globally via rcParams):
  • Big, prominent fonts and bold axis labels/titles.
  • Thicker, more prominent lines and markers.
  • Grids turned OFF.
  • High print resolution (300 dpi).
  • Layouts that never let labels/text/graphics overlap (constrained_layout +
    generous padding + concise labels).

Superset figures are sized to embed on an A4 research-paper page: the horizontal
width `A4_W` fits A4 (210 mm ≈ 8.27 in) with sensible manuscript side margins,
and the height is kept within a single A4 text column.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── A4 embedding geometry (inches) ──────────────────────────────────────────
# A4 = 8.27 x 11.69 in.  With ~13 mm (0.5 in) side margins the usable text width
# is ~7.2 in; superset heights stay within the ~9.7 in usable page height.
A4_W      = 7.16          # superset figure width (fits A4 with margins)
A4_H_FULL = 9.30          # near-full-page superset height
PANEL_LETTER_SIZE = 15    # bold "(a)" panel-tag font size


def apply_style():
    """Apply the global publication style.  Call once at import time."""
    mpl.rcParams.update({
        # resolution
        "figure.dpi":        300,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "savefig.pad_inches": 0.05,
        # fonts — big and prominent
        "font.size":         13,
        "axes.titlesize":    13.5,
        "axes.titleweight":  "bold",
        "axes.labelsize":    12.5,
        "axes.labelweight":  "bold",
        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "legend.fontsize":   10.5,
        "figure.titlesize":  16,
        "figure.titleweight": "bold",
        # thicker, more prominent lines + markers
        "lines.linewidth":   2.6,
        "lines.markersize":  8,
        "lines.markeredgewidth": 1.2,
        "axes.linewidth":    1.3,
        "patch.linewidth":   1.0,
        # grids OFF
        "axes.grid":         False,
        # spacing
        "axes.titlepad":     8.0,
        "axes.labelpad":     4.0,
        "legend.frameon":    True,
        "legend.framealpha": 0.9,
        "legend.borderpad":  0.4,
    })


def new_superset(nrows, ncols, width=A4_W, height=A4_H_FULL, suptitle=None):
    """Create a constrained-layout superset figure + GridSpec-backed axes grid.

    Returns (fig, axes2d) where axes2d[r][c] is an Axes.  constrained_layout
    guarantees the panels, labels, titles and suptitle never overlap.  Explicit
    small padding + generous inter-panel spacing keeps decorations legible even
    on dense grids at A4 width.
    """
    fig = plt.figure(figsize=(width, height), layout="constrained")
    try:
        fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06,
                                    wspace=0.06, hspace=0.06)
    except Exception:
        pass
    gs = fig.add_gridspec(nrows, ncols)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(ncols)]
            for r in range(nrows)]
    if suptitle:
        fig.suptitle(suptitle)
    return fig, axes


def panel(ax, letter, title):
    """Give a subplot a bold, overlap-free alphabetical panel label + title.

    The letter is prepended to the (concise) title as "(a) Title", which is
    prominent and can never collide with a neighbouring panel.
    """
    ax.set_title(f"({letter}) {title}")


def letter_tag(ax, letter):
    """Bold standalone '(a)' tag at the top-left corner of an axes.

    Used for image/heatmap panels where a title prefix is not ideal.  Placed
    just inside the axes with a subtle white background so it never overlaps the
    data or neighbouring panels.
    """
    ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes,
            fontsize=PANEL_LETTER_SIZE, fontweight="bold",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.18", fc="white",
                      ec="0.4", lw=0.8, alpha=0.85))


def save_individual(fig, path):
    """Save a stand-alone (per-panel) figure with tight layout."""
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(path)
    plt.close(fig)


def save_superset(fig, path):
    """Save a constrained-layout superset figure at its exact A4 figsize.

    We pass bbox_inches=None (overriding the global 'tight' default) so the
    saved canvas stays exactly the width requested for A4 embedding, and so it
    does not fight the constrained-layout engine.
    """
    fig.savefig(path, bbox_inches=None, pad_inches=0.02)
    plt.close(fig)


# Apply immediately on import so any script that imports us is styled.
apply_style()
