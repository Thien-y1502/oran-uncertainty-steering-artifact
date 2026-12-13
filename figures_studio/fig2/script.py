"""Generate Top-Journal Graphic-Rich Figure 2 for 32_J49_ORAN_Traffic_Steering.

V4 IEEE-readable large typography: contrasts the 70-D matched additive control (top bypass)
against the rank-8 SVD bilinear core with l2 normalization, Hadamard cross-node, plotted
sigmoid gate curve, and 78-D ridge predictor. Zero silent fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import OI, apply_style, export_figure


def rbox(ax, x, y, w, h, fc="white", ec=OI["slate"], lw=1.25, r=0.10, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=OI["slate"], lw=1.65, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1.0,
            zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def draw_svd_matrix(ax, x0, y0, w=0.46, h=0.48, ec=OI["blue"], zorder=5):
    """Mini singular-vector matrix glyph."""
    rbox(ax, x0, y0, w, h, fc=OI["blue_bg"], ec=ec, lw=1.05, r=0.03, zorder=zorder)
    for k in range(1, 3):
        ax.plot([x0 + k * w / 3, x0 + k * w / 3], [y0, y0 + h], color=ec, lw=0.75, alpha=0.65, zorder=zorder + 0.1)
    ax.plot([x0, x0 + w], [y0 + h / 2, y0 + h / 2], color=ec, lw=0.75, alpha=0.65, zorder=zorder + 0.1)


def main() -> None:
    apply_style(preset="ieee_journal", base_font=11.0, title_font=12.0, tick_font=10.5, legend_font=10.5)

    fig, ax = plt.subplots(figsize=(11.6, 5.85))
    ax.set_xlim(0.0, 11.6)
    ax.set_ylim(0.0, 5.85)
    ax.axis("off")

    # Outer frame
    rbox(ax, 0.14, 0.16, 11.32, 5.52, fc="#F8FAFC", ec=OI["blue"], lw=1.4, ls="--", r=0.14, zorder=1)
    rbox(ax, 0.30, 5.18, 8.30, 0.38, fc=OI["blue"], ec="none", r=0.07, zorder=3)
    ax.text(
        4.45, 5.37,
        "Normalized Rank-8 SVD Bilinear Predictor vs. 70-D Additive Control",
        ha="center", va="center", fontsize=12.8, color="white", fontweight="bold", zorder=4,
    )

    # Col 1: Normalized Views h_bar and c_bar
    rbox(ax, 0.62, 2.94, 2.04, 1.28, fc="white", ec=OI["slate"], lw=1.25, r=0.09, zorder=3)
    ax.text(1.64, 3.96, "Normalized History", ha="center", va="center", fontsize=12.0, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(1.64, 3.38, r"$\bar{h}_t = \frac{h_t}{\|h_t\|_2+\epsilon} \in \mathbb{R}^{56}$", ha="center", va="center", fontsize=11.4, color=OI["slate"], zorder=5)

    rbox(ax, 0.62, 1.26, 2.04, 1.28, fc="white", ec=OI["slate"], lw=1.25, r=0.09, zorder=3)
    ax.text(1.64, 2.28, "Normalized Context", ha="center", va="center", fontsize=12.0, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(1.64, 1.70, r"$\bar{c}_t = \frac{c_t}{\|c_t\|_2+\epsilon} \in \mathbb{R}^{14}$", ha="center", va="center", fontsize=11.4, color=OI["slate"], zorder=5)

    # Col 2: SVD Projections (with matrix glyphs)
    rbox(ax, 2.98, 2.94, 2.14, 1.28, fc="white", ec=OI["blue"], lw=1.3, r=0.09, zorder=3)
    draw_svd_matrix(ax, 3.12, 3.24, w=0.44, h=0.52, ec=OI["blue"], zorder=5)
    ax.text(4.36, 3.90, "History SVD", ha="center", va="center", fontsize=12.0, fontweight="bold", color=OI["blue"], zorder=5)
    ax.text(4.36, 3.38, r"$U^{\mathsf{T}}\bar{h}_t \in \mathbb{R}^8$", ha="center", va="center", fontsize=11.6, color=OI["slate"], zorder=5)

    rbox(ax, 2.98, 1.26, 2.14, 1.28, fc="white", ec=OI["blue"], lw=1.3, r=0.09, zorder=3)
    draw_svd_matrix(ax, 3.12, 1.56, w=0.44, h=0.52, ec=OI["blue"], zorder=5)
    ax.text(4.36, 2.22, "Context SVD", ha="center", va="center", fontsize=12.0, fontweight="bold", color=OI["blue"], zorder=5)
    ax.text(4.36, 1.70, r"$V^{\mathsf{T}}\bar{c}_t \in \mathbb{R}^8$", ha="center", va="center", fontsize=11.6, color=OI["slate"], zorder=5)

    ortho_arrow(ax, [(2.66, 3.58), (2.98, 3.58)], color=OI["slate"], lw=1.6)
    ortho_arrow(ax, [(2.66, 1.90), (2.98, 1.90)], color=OI["slate"], lw=1.6)

    # Col 3: Rank-8 Interaction Node + Scalar Input Gate (with real plotted sigmoid curve)
    rbox(ax, 5.52, 2.82, 2.28, 1.48, fc="white", ec=OI["green"], lw=1.35, r=0.09, zorder=3)
    ax.add_patch(Circle((5.92, 3.48), 0.21, fc=OI["green_bg"], ec=OI["green"], lw=1.4, zorder=5))
    ax.text(5.92, 3.48, r"$\odot$", ha="center", va="center", fontsize=15.0, color=OI["green"], fontweight="bold", zorder=6)
    ax.text(6.98, 4.00, "Rank-8 Product", ha="center", va="center", fontsize=12.0, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(
        6.98, 3.36,
        r"$z_t = (U^{\mathsf{T}}\bar{h}_t)$" + "\n" + r"$\odot (V^{\mathsf{T}}\bar{c}_t)$",
        ha="center", va="center", fontsize=11.2, color=OI["slate"], linespacing=1.28, zorder=5,
    )

    rbox(ax, 5.52, 1.06, 2.28, 1.48, fc="white", ec=OI["gold"], lw=1.3, r=0.09, zorder=3)
    ax.text(6.66, 2.30, "Scalar Input Gate", ha="center", va="center", fontsize=12.0, fontweight="bold", color=OI["gold"], zorder=5)
    sx0, sy0, sw, sh = 5.70, 1.32, 0.72, 0.68
    ax.plot([sx0, sx0 + sw], [sy0 + sh * 0.5, sy0 + sh * 0.5], color="#CBD5E1", lw=0.85, zorder=4)
    ax.plot([sx0 + sw * 0.5, sx0 + sw * 0.5], [sy0, sy0 + sh], color="#CBD5E1", lw=0.85, zorder=4)
    zz = np.linspace(-4, 4, 50)
    ax.plot(sx0 + (zz + 4) / 8 * sw, sy0 + (1 / (1 + np.exp(-zz))) * sh, color=OI["gold"], lw=1.85, zorder=5)
    ax.text(
        7.12, 1.66,
        r"$\gamma_t = \sigma(m_t)$" + "\n" + r"$\in [\frac{1}{2}, 1)$",
        ha="center", va="center", fontsize=11.0, color=OI["slate"], linespacing=1.28, zorder=5,
    )

    ortho_arrow(ax, [(5.12, 3.58), (5.32, 3.58), (5.32, 3.74), (5.52, 3.74)], color=OI["blue"], lw=1.6)
    ortho_arrow(ax, [(5.12, 1.90), (5.32, 1.90), (5.32, 3.36), (5.52, 3.36)], color=OI["blue"], lw=1.6)

    # Col 4: Gated Interaction & Col 5: 78-D Ridge Predictor
    rbox(ax, 8.12, 2.82, 1.36, 1.48, fc="white", ec=OI["green"], lw=1.3, r=0.09, zorder=3)
    ax.text(8.80, 3.96, "Gated", ha="center", va="center", fontsize=12.2, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(
        8.80, 3.36,
        r"$\tilde{z}_t = \gamma_t z_t$" + "\n" + r"$\in \mathbb{R}^8$",
        ha="center", va="center", fontsize=11.4, color=OI["slate"], linespacing=1.28, zorder=5,
    )

    rbox(ax, 9.78, 1.92, 1.56, 2.38, fc="white", ec=OI["orange"], lw=1.4, r=0.10, zorder=3)
    ax.text(10.56, 3.96, "78-D Ridge", ha="center", va="center", fontsize=12.2, fontweight="bold", color=OI["orange"], zorder=5)
    ax.text(10.56, 3.34, r"$\phi_t = [h_t; c_t; \tilde{z}_t]$", ha="center", va="center", fontsize=10.8, color=OI["slate"], zorder=5)
    ax.text(
        10.56, 2.54,
        "Clipped + AR\n" + r"blend $\hat{d}_t$",
        ha="center", va="center", fontsize=11.0, color=OI["orange"], fontweight="bold", linespacing=1.28, zorder=5,
    )

    ortho_arrow(ax, [(7.80, 3.56), (8.12, 3.56)], color=OI["green"], lw=1.65)
    ortho_arrow(ax, [(7.80, 1.80), (8.80, 1.80), (8.80, 2.82)], color=OI["gold"], lw=1.55)
    ortho_arrow(ax, [(9.48, 3.56), (9.78, 3.56)], color=OI["green"], lw=1.65)

    # Top Dashed Bypass: 70-D Raw [h_t; c_t] shared with Additive Comparator
    ortho_arrow(ax, [(0.62, 3.58), (0.38, 3.58), (0.38, 4.76), (10.56, 4.76), (10.56, 4.30)], color=OI["slate"], lw=1.55, ls="--")
    ortho_arrow(ax, [(0.62, 1.90), (0.38, 1.90), (0.38, 3.58)], color=OI["slate"], lw=1.55, ls="--", arrow=False)
    ax.text(
        5.50, 4.76,
        r"Direct 70-D raw $[h_t; c_t]$ bypass (matched additive control)",
        ha="center", va="center", fontsize=11.4, color=OI["slate"], fontweight="bold",
        bbox=dict(fc="#F8FAFC", ec=OI["slate"], lw=0.75, pad=2.0), zorder=7,
    )

    # Bottom Dashed Bus: Raw mean m_t -> Scalar Input Gate
    ortho_arrow(ax, [(0.38, 1.90), (0.38, 0.58), (6.66, 0.58), (6.66, 1.06)], color=OI["gold"], lw=1.55, ls="--")
    ax.text(
        3.58, 0.58,
        r"Raw input mean $m_t = \frac{1}{70}\mathbf{1}^{\mathsf{T}}[h_t; c_t]$",
        ha="center", va="center", fontsize=11.2, color=OI["gold"], fontweight="bold",
        bbox=dict(fc="#F8FAFC", ec=OI["gold"], lw=0.75, pad=1.8), zorder=7,
    )

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig2",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig2.pdf",
        preset="ieee_journal",
        dpi=300,
        notes="V4 IEEE-readable large-typography upgrade of 32_J49 fig2.",
    )


if __name__ == "__main__":
    main()
