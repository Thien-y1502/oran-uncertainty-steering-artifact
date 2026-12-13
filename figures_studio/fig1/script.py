"""Generate Top-Journal Graphic-Rich Figure 1 for 32_J49_ORAN_Traffic_Steering.

Two-stage O-RAN RIC architecture (V4 IEEE-readable large typography):
Stage (a): Non-RT / Near-RT RIC SVD interaction predictor, plotted residual quantile uncertainty bars, trust & smoothing.
Stage (b): Capped-simplex feasibility gate, KL projection vs minimax fallback, gNodeB radio tower & 7-cell load split.
Zero silent fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch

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


def draw_gnodeb_tower(ax, cx, cy, h=0.74, ec=OI["blue"], zorder=5):
    ax.plot([cx - 0.16, cx, cx + 0.16], [cy - h * 0.44, cy + h * 0.34, cy - h * 0.44], color=ec, lw=1.45, zorder=zorder)
    ax.plot([cx - 0.095, cx + 0.095], [cy - h * 0.10, cy - h * 0.10], color=ec, lw=1.1, zorder=zorder)
    ax.add_patch(Circle((cx, cy + h * 0.38), 0.06, fc=OI["orange"], ec=ec, lw=1.0, zorder=zorder + 0.2))
    for rad in (0.18, 0.30):
        ax.add_patch(Arc((cx, cy + h * 0.38), rad * 2, rad * 2, theta1=-32, theta2=32, color=OI["green"], lw=1.15, zorder=zorder + 0.1))
        ax.add_patch(Arc((cx, cy + h * 0.38), rad * 2, rad * 2, theta1=148, theta2=212, color=OI["blue"], lw=1.15, zorder=zorder + 0.1))


def main() -> None:
    apply_style(preset="ieee_journal", base_font=11.0, title_font=12.0, tick_font=10.5, legend_font=10.5)

    fig, ax = plt.subplots(figsize=(11.8, 7.05))
    ax.set_xlim(0.0, 11.8)
    ax.set_ylim(0.0, 7.05)
    ax.axis("off")

    # =========================================================================
    # STAGE (a) TOP: O-RAN RIC STACK, SVD PREDICTION & UNCERTAINTY QUANTILES
    # =========================================================================
    rbox(ax, 0.14, 3.60, 11.52, 3.30, fc="#F8FAFC", ec=OI["blue"], lw=1.4, ls="--", r=0.14, zorder=1)
    rbox(ax, 0.30, 6.40, 7.26, 0.38, fc=OI["blue"], ec="none", r=0.07, zorder=3)
    ax.text(
        3.93, 6.59,
        "Stage (a) Near-RT RIC: SVD Interaction, Quantiles & Scoring",
        ha="center", va="center", fontsize=12.8, color="white", fontweight="bold", zorder=4,
    )

    # Non-RT RIC badge top-right
    rbox(ax, 7.74, 6.40, 3.76, 0.38, fc=OI["slate_bg"], ec=OI["slate"], lw=1.05, r=0.07, zorder=3)
    ax.text(
        9.62, 6.59,
        "Non-RT RIC: Nominal SVD & Ridge",
        ha="center", va="center", fontsize=11.2, color=OI["slate"], fontweight="bold", zorder=4,
    )

    # a1: Demand History & Radio Context (with 7-cell bar glyph)
    rbox(ax, 0.30, 5.08, 2.38, 1.18, fc="white", ec=OI["slate"], lw=1.25, r=0.09, zorder=3)
    ax.text(1.49, 6.02, "Demand History", ha="center", va="center", fontsize=12.4, fontweight="bold", color=OI["slate"], zorder=5)
    cell_vals = [0.34, 0.52, 0.28, 0.62, 0.45, 0.38, 0.56]
    for ci, cv in enumerate(cell_vals):
        rbox(ax, 0.44 + ci * 0.115, 5.20, 0.08, cv * 0.80, fc=OI["blue"], ec="none", r=0.01, zorder=5)
    ax.text(
        1.96, 5.52,
        r"$h_t \in \mathbb{R}^{56}$" + "\n" + r"($K{=}7, W{=}8$)",
        ha="center", va="center", fontsize=11.0, color=OI["slate"], linespacing=1.25, zorder=5,
    )

    rbox(ax, 0.30, 3.76, 2.38, 1.16, fc="white", ec=OI["slate"], lw=1.25, r=0.09, zorder=3)
    ax.text(1.49, 4.68, "Radio & Action", ha="center", va="center", fontsize=12.4, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(1.49, 4.28, r"$c_t = [r_t;\; a_{t-1}] \in \mathbb{R}^{14}$", ha="center", va="center", fontsize=11.2, color=OI["slate"], zorder=5)
    ax.text(1.49, 3.94, r"Capacity proxy $C_{t,i}$", ha="center", va="center", fontsize=10.8, color=OI["grey"], zorder=5)

    # a2: Interaction Predictor (with Hadamard cross-node)
    rbox(ax, 3.00, 3.76, 2.58, 2.50, fc="white", ec=OI["blue"], lw=1.3, r=0.10, zorder=3)
    ax.text(4.29, 6.00, "Interaction Predictor", ha="center", va="center", fontsize=12.5, fontweight="bold", color=OI["blue"], zorder=5)
    ax.add_patch(Circle((3.44, 5.22), 0.21, fc=OI["blue_bg"], ec=OI["blue"], lw=1.35, zorder=5))
    ax.text(3.44, 5.22, r"$\odot$", ha="center", va="center", fontsize=15.0, color=OI["blue"], fontweight="bold", zorder=6)
    ax.text(4.60, 5.40, r"SVD $U,V$ ($r{=}8$)", ha="center", va="center", fontsize=11.4, color=OI["slate"], zorder=5)
    ax.text(4.60, 5.02, r"Gated $\tilde{z}_t = \gamma_t z_t$", ha="center", va="center", fontsize=11.4, color=OI["blue"], fontweight="bold", zorder=5)
    ax.text(4.29, 4.42, r"Ridge + AR blend $\hat{d}_t$", ha="center", va="center", fontsize=11.5, color=OI["slate"], zorder=5)
    ax.text(4.29, 4.02, r"($0.25\,d_{t-1} + 0.75\,f_{\mathrm{BIL}}$)", ha="center", va="center", fontsize=10.8, color=OI["slate"], zorder=5)

    # a3: Uncertainty & Trust (Plotted Conformal/Residual Quantile Interval Bars)
    rbox(ax, 5.90, 3.76, 2.82, 2.50, fc="white", ec=OI["gold"], lw=1.3, r=0.10, zorder=3)
    ax.text(7.31, 6.00, "Uncertainty & Trust", ha="center", va="center", fontsize=12.5, fontweight="bold", color=OI["gold"], zorder=5)
    qx0, qy0, qw, qh = 6.12, 4.70, 2.38, 0.96
    ax.plot([qx0, qx0 + qw], [qy0, qy0], color=OI["slate"], lw=1.0, zorder=4)
    means = [0.46, 0.62, 0.38, 0.68, 0.52]
    errs = [0.16, 0.22, 0.14, 0.24, 0.18]
    for ci, (mv, ev) in enumerate(zip(means, errs)):
        xx = qx0 + 0.25 + ci * 0.47
        ax.plot([xx, xx], [qy0 + (mv - ev) * qh, qy0 + (mv + ev) * qh], color=OI["gold"], lw=2.3, zorder=5)
        ax.plot([xx - 0.085, xx + 0.085], [qy0 + (mv + ev) * qh, qy0 + (mv + ev) * qh], color=OI["orange"], lw=1.6, zorder=5)
        ax.plot([xx - 0.085, xx + 0.085], [qy0 + (mv - ev) * qh, qy0 + (mv - ev) * qh], color=OI["gold"], lw=1.3, zorder=5)
        ax.add_patch(Circle((xx, qy0 + mv * qh), 0.052, fc=OI["blue"], ec="white", lw=0.6, zorder=6))
    ax.text(7.31, 4.38, r"Sliding $q_{t,i}=Q_{0.99}$ (40 err.)", ha="center", va="center", fontsize=11.0, color=OI["slate"], zorder=5)
    ax.text(7.31, 4.00, r"Trust $\tau_t \in (0.65, 1]$", ha="center", va="center", fontsize=11.5, color=OI["gold"], fontweight="bold", zorder=5)

    # a4: Score & Smooth
    rbox(ax, 9.04, 3.76, 2.46, 2.50, fc="white", ec=OI["green"], lw=1.3, r=0.10, zorder=3)
    ax.text(10.27, 6.00, "Score & Smooth", ha="center", va="center", fontsize=12.5, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(10.27, 5.44, r"Cap. score $s_t(C_t, b_t)$", ha="center", va="center", fontsize=11.3, color=OI["slate"], zorder=5)
    ax.text(10.27, 4.96, r"$\tau_t s_t + (1{-}\tau_t)(\hat{d}_t{+}0.1)^{-1}$", ha="center", va="center", fontsize=10.5, color=OI["slate"], zorder=5)
    ax.text(10.27, 4.40, r"Smooth $\tilde{a}_t$ ($0.62/0.38$)", ha="center", va="center", fontsize=11.3, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(10.27, 4.00, r"Split $\tilde{a}_t \in \Delta_7$", ha="center", va="center", fontsize=11.2, color=OI["slate"], zorder=5)

    # Stage (a) orthogonal arrows
    ortho_arrow(ax, [(2.68, 5.66), (2.84, 5.66), (2.84, 5.01), (3.00, 5.01)], color=OI["slate"], lw=1.55)
    ortho_arrow(ax, [(2.68, 4.34), (2.84, 4.34), (2.84, 5.01)], color=OI["slate"], lw=1.55, arrow=False)
    ortho_arrow(ax, [(5.58, 5.01), (5.90, 5.01)], color=OI["blue"], lw=1.65)
    ortho_arrow(ax, [(8.72, 5.01), (9.04, 5.01)], color=OI["gold"], lw=1.65)

    # =========================================================================
    # STAGE (b) BOTTOM: CAPPED-SIMPLEX DECISION LAYER & gNodeB TRAFFIC SPLIT
    # =========================================================================
    rbox(ax, 0.14, 0.16, 11.52, 2.94, fc="#F7FCFB", ec=OI["green"], lw=1.4, ls="--", r=0.14, zorder=1)
    rbox(ax, 2.74, 2.64, 8.76, 0.36, fc=OI["green"], ec="none", r=0.07, zorder=3)
    ax.text(
        7.12, 2.82,
        r"Stage (b) Capped-Simplex Decision Layer & gNodeB Split (Future $D_{t+1}$ Unobserved)",
        ha="center", va="center", fontsize=12.4, color="white", fontweight="bold", zorder=4,
    )

    # b1: Cell Share Caps
    rbox(ax, 0.30, 0.34, 2.38, 2.16, fc="white", ec=OI["purple"], lw=1.3, r=0.10, zorder=3)
    ax.text(1.49, 2.26, "Cell Share Caps", ha="center", va="center", fontsize=12.4, fontweight="bold", color=OI["purple"], zorder=5)
    ax.text(1.49, 1.66, r"$u_{t,i} = \min\!\left\{0.98,\;\frac{C_{t,i}}{\hat{d}_{t,i}+q_{t,i}}\right\}$", ha="center", va="center", fontsize=11.4, color=OI["slate"], zorder=5)
    ax.text(1.49, 0.98, "Heuristic share cap", ha="center", va="center", fontsize=10.8, color=OI["grey"], zorder=5)
    ax.text(1.49, 0.62, r"(not prosp. $D_{t+1}$ safe)", ha="center", va="center", fontsize=10.5, color=OI["orange"], zorder=5)

    # b2: Feasibility Gate
    rbox(ax, 3.00, 0.34, 2.18, 2.16, fc="white", ec=OI["gold"], lw=1.3, r=0.10, zorder=3)
    ax.text(4.09, 2.26, "Feasibility Gate", ha="center", va="center", fontsize=12.4, fontweight="bold", color=OI["gold"], zorder=5)
    ax.text(4.09, 1.64, r"$\sum_{i=1}^K u_{t,i} \geq 1$?", ha="center", va="center", fontsize=12.6, color=OI["slate"], fontweight="bold", zorder=5)
    ax.text(4.09, 1.08, r"Nonempty $\mathcal{F}(u_t)$", ha="center", va="center", fontsize=11.3, color=OI["green"], zorder=5)
    ax.text(4.09, 0.66, "Exact Prop. 1 criterion", ha="center", va="center", fontsize=10.6, color=OI["grey"], zorder=5)
    ortho_arrow(ax, [(2.68, 1.42), (3.00, 1.42)], color=OI["purple"], lw=1.6)

    # b3a & b3b: KL Projection vs Minimax Fallback
    rbox(ax, 5.82, 1.50, 2.90, 1.00, fc="white", ec=OI["green"], lw=1.3, r=0.09, zorder=3)
    ax.text(7.27, 2.24, "KL Capped Projection", ha="center", va="center", fontsize=12.2, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(7.27, 1.80, r"$\arg\min_{a\in\mathcal{F}(u_t)} \mathrm{KL}(a\parallel\tilde{a}_t)$ (60 st.)", ha="center", va="center", fontsize=10.6, color=OI["slate"], zorder=5)

    rbox(ax, 5.82, 0.34, 2.90, 1.00, fc="white", ec=OI["orange"], lw=1.3, r=0.09, zorder=3)
    ax.text(7.27, 1.08, "Infeasible-Cap Fallback", ha="center", va="center", fontsize=12.2, fontweight="bold", color=OI["orange"], zorder=5)
    ax.text(7.27, 0.64, r"$a_t = u_t / (\mathbf{1}^{\mathsf{T}} u_t)$ (minimax)", ha="center", va="center", fontsize=11.0, color=OI["slate"], zorder=5)

    ortho_arrow(ax, [(5.18, 1.42), (5.48, 1.42), (5.48, 2.00), (5.82, 2.00)], color=OI["green"], lw=1.65)
    ax.text(5.48, 2.26, "Yes", ha="center", va="center", fontsize=11.2, color=OI["green"], fontweight="bold", bbox=dict(fc="#F7FCFB", ec="none", pad=1.0), zorder=7)
    ortho_arrow(ax, [(5.48, 1.42), (5.48, 0.84), (5.82, 0.84)], color=OI["orange"], lw=1.65)
    ax.text(5.48, 0.56, "No", ha="center", va="center", fontsize=11.2, color=OI["orange"], fontweight="bold", bbox=dict(fc="#F7FCFB", ec="none", pad=1.0), zorder=7)

    # b4: gNodeB Tower + 7-Cell Executed Split
    rbox(ax, 9.04, 0.34, 2.46, 2.16, fc="white", ec=OI["slate"], lw=1.3, r=0.10, zorder=3)
    ax.text(10.27, 2.26, "gNodeB Execution", ha="center", va="center", fontsize=12.2, fontweight="bold", color=OI["slate"], zorder=5)
    draw_gnodeb_tower(ax, 9.48, 1.54, h=0.72, ec=OI["blue"], zorder=5)
    ax.text(10.60, 1.80, r"Split $a_t \in \Delta_7$", ha="center", va="center", fontsize=11.4, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(10.60, 1.38, r"$\ell_{t+1,i} = a_{t,i} D_{t+1}$", ha="center", va="center", fontsize=11.2, color=OI["slate"], zorder=5)
    for ci, cv in enumerate([0.48, 0.40, 0.54, 0.36, 0.44, 0.50, 0.42]):
        rbox(ax, 9.30 + ci * 0.29, 0.48, 0.21, cv * 0.62, fc=OI["green_bg"], ec=OI["green"], lw=0.85, r=0.01, zorder=5)

    ortho_arrow(ax, [(8.72, 2.00), (8.88, 2.00), (8.88, 1.42), (9.04, 1.42)], color=OI["green"], lw=1.6)
    ortho_arrow(ax, [(8.72, 0.84), (8.88, 0.84), (8.88, 1.42)], color=OI["orange"], lw=1.6, arrow=False)

    # Cross-stage orthogonal drop from Score & Smooth (a4) -> Cell Share Caps (b1) through clean mid-gutter
    ortho_arrow(ax, [(10.27, 3.76), (10.27, 3.35), (1.49, 3.35), (1.49, 2.50)], color=OI["green"], lw=1.7, ls="--")
    ax.text(
        6.80, 3.35,
        r"Smoothed split $\tilde{a}_t$ & quantile radius $q_t$",
        ha="center", va="center", fontsize=11.4, color=OI["green"], fontweight="bold",
        bbox=dict(fc="white", ec=OI["green"], lw=0.8, pad=2.0), zorder=8,
    )

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig1",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig1.pdf",
        preset="ieee_journal",
        dpi=300,
        notes="V4 IEEE-readable large-typography upgrade of 32_J49 fig1.",
    )


if __name__ == "__main__":
    main()
