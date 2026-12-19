#!/usr/bin/env python3
"""Generate all 7 full-width (7.16 in) 100% vector Q1 IEEE figures for Paper #02.

Standards enforced:
  - True full-width IEEE double-column geometry: 7.16 in (width=\\textwidth in figure*).
  - 100% vector PDF (Type 42 STIX/Times fonts, 0 embedded raster images) + SVG + 300-DPI PNG QA.
  - Graphic-Rich Domain-Glyph architecture & mechanism schematics (fig1, fig2) with orthogonal
    (--|) routing, authentic O-RAN/5G/neural vector glyphs, and <=2-3 concise lines per block.
  - Fail-closed CSV/JSON data loading (zero silent .get(..., 0) / .fillna(0) / except: pass)
    and zero approximated error bars (every CI comes directly from verified CSV records).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pymupdf

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
BASE_SYNTH_DIR = RESULTS_DIR / "baseline_synthetic"
FIG_STUDIO = ROOT_DIR / "figures_studio"
OVERLEAF_DIR = ROOT_DIR / "overleaf_submit"

W_FULL = 7.16  # True IEEE two-column \textwidth in inches

OI = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gold": "#B87D00",
    "sky": "#56B4E9",
    "vermilion": "#C0392B",
    "slate": "#1E293B",
    "grey": "#64748B",
    "light_grey": "#CBD5E1",
    "blue_bg": "#EDF5FA",
    "orange_bg": "#FDF1E8",
    "green_bg": "#EBF7F2",
    "purple_bg": "#FAF0F5",
    "gold_bg": "#FDF7E7",
    "slate_bg": "#F1F5F9",
    "border": "#334155",
}


def apply_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": False,
        "font.size": 9.8,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.edgecolor": OI["border"],
        "grid.linestyle": ":",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    })


def style_axes(ax: plt.Axes, grid: str = "major") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, which=grid, linestyle=":", linewidth=0.65, alpha=0.45)


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required data file missing: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV file: {path}")
    return rows


def save_and_verify(fig: plt.Figure, stem: str, tight: bool = False) -> dict[str, Any]:
    FIG_STUDIO.mkdir(parents=True, exist_ok=True)
    OVERLEAF_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = FIG_STUDIO / f"{stem}.pdf"
    svg_path = FIG_STUDIO / f"{stem}.svg"
    png_path = FIG_STUDIO / f"{stem}.png"
    ov_pdf = OVERLEAF_DIR / f"{stem}.pdf"

    if tight:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    else:
        fig.savefig(pdf_path, format="pdf")
        fig.savefig(svg_path, format="svg")
        fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)

    ov_pdf.write_bytes(pdf_path.read_bytes())

    doc = pymupdf.open(str(pdf_path))
    if len(doc) != 1:
        raise RuntimeError(f"{stem}.pdf has {len(doc)} pages; expected 1")
    pg = doc[0]
    w_in = pg.rect.width / 72.0
    h_in = pg.rect.height / 72.0
    n_imgs = len(pg.get_images())
    doc.close()
    if n_imgs != 0:
        raise RuntimeError(f"{stem}.pdf contains {n_imgs} embedded raster images (must be 0)")

    sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    return {
        "figure": stem,
        "width_in": round(w_in, 3),
        "height_in": round(h_in, 3),
        "embedded_images": n_imgs,
        "sha256": sha,
    }


def draw_ortho_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 1.25,
    ls: str = "-",
    zorder: int = 3,
) -> None:
    if len(pts) < 2:
        raise ValueError("Need at least 2 points for arrow")
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
    p0, p1 = pts[-2], pts[-1]
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color, lw=lw, ls=ls, mutation_scale=1.0, zorder=zorder + 1,
        shrinkA=0.0, shrinkB=0.0,
    )
    ax.add_patch(arr)


def draw_rbox(
    ax: plt.Axes,
    x: float, y: float, w: float, h: float,
    fc: str, ec: str, lw: float = 1.1, ls: str = "-", rad: float = 0.08, zorder: int = 4,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_tower_glyph(ax: plt.Axes, cx: float, cy: float, scale: float, color: str) -> None:
    tri = Polygon(
        [(cx - 0.14 * scale, cy - 0.24 * scale), (cx + 0.14 * scale, cy - 0.24 * scale), (cx, cy + 0.18 * scale)],
        closed=True, facecolor="none", edgecolor=color, lw=1.05, zorder=6,
    )
    ax.add_patch(tri)
    ax.plot([cx - 0.07 * scale, cx + 0.07 * scale], [cy - 0.07 * scale, cy - 0.07 * scale], color=color, lw=0.85, zorder=6)
    ax.add_patch(Circle((cx, cy + 0.21 * scale), 0.045 * scale, facecolor=color, edgecolor=color, zorder=7))
    for r in (0.16 * scale, 0.27 * scale):
        ax.add_patch(Arc((cx, cy + 0.21 * scale), 2 * r, 2 * r, angle=0, theta1=-38, theta2=38, color=color, lw=0.85, zorder=6))
        ax.add_patch(Arc((cx, cy + 0.21 * scale), 2 * r, 2 * r, angle=0, theta1=142, theta2=218, color=color, lw=0.85, zorder=6))


# ---------------------------------------------------------------------------
# FIGURE 1: Graphic-Rich Domain-Glyph O-RAN Near-RT RIC Architecture & Cap Contrast
# ---------------------------------------------------------------------------

def make_fig1() -> dict[str, Any]:
    fig = plt.figure(figsize=(W_FULL, 4.18))
    ax = fig.add_axes([0.005, 0.005, 0.990, 0.990])
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 6.20)
    ax.axis("off")

    # Outer Stage (a) and Stage (b) frames
    draw_rbox(ax, 0.10, 2.74, 11.20, 3.36, fc="#FAFBFD", ec="#94A3B8", lw=0.95, ls="--", rad=0.10, zorder=1)
    ax.text(0.28, 5.90, "(a) Near-RT RIC xApp Pipeline: E2 Telemetry, Interaction Forecasting & Uncertainty Buffer",
            fontsize=9.3, fontweight="bold", color=OI["slate"], va="center", zorder=6)

    draw_rbox(ax, 0.10, 0.08, 11.20, 2.44, fc="#FAFBFD", ec="#94A3B8", lw=0.95, ls="--", rad=0.10, zorder=1)
    ax.text(0.28, 2.32, "(b) Shield Contrast: Local Cellwise Cap vs. Theorem 5 Aggregate Cap",
            fontsize=9.2, fontweight="bold", color=OI["slate"], va="center", zorder=6)

    # --- Stage (a) Block 1: E2 Multi-Cell Cluster with gNB Tower + Waveform Glyphs ---
    draw_rbox(ax, 0.28, 2.94, 2.54, 2.74, fc=OI["blue_bg"], ec=OI["blue"], lw=1.2, rad=0.09, zorder=4)
    ax.text(1.55, 5.47, "O-RAN E2 Cluster ($K=7$)", fontsize=8.6, fontweight="bold", color=OI["blue"], ha="center", va="center", zorder=6)
    draw_tower_glyph(ax, 0.78, 4.86, 0.62, OI["blue"])
    draw_tower_glyph(ax, 1.55, 4.84, 0.54, OI["blue"])
    draw_tower_glyph(ax, 2.30, 4.82, 0.46, OI["sky"])
    ax.text(1.55, 4.38, "Heterogeneous $C_{t,i}(r_{t,i})$", fontsize=7.9, color=OI["slate"], ha="center", va="center", zorder=6)

    # Miniature 5G burst waveform glyph inside Block 1
    draw_rbox(ax, 0.42, 3.24, 2.26, 0.92, fc="white", ec="#94A3B8", lw=0.7, rad=0.04, zorder=5)
    wx = np.linspace(0.48, 2.62, 45)
    wy = 3.44 + 0.14 * np.sin(4.8 * wx) + 0.36 * np.exp(-((wx - 1.32) / 0.15) ** 2) + 0.46 * np.exp(-((wx - 2.16) / 0.12) ** 2)
    ax.fill_between(wx, 3.28, wy, color=OI["sky"], alpha=0.28, zorder=5)
    ax.plot(wx, wy, color=OI["blue"], lw=1.2, zorder=6)
    ax.plot([0.46, 2.64], [3.78, 3.78], color=OI["orange"], lw=0.9, ls="--", zorder=6)
    ax.text(1.55, 3.09, "$h_t = [d_{t-W..t-1}],\\; c_t = [r_t; a_{t-1}]$", fontsize=7.5, color=OI["slate"], ha="center", va="center", zorder=6)

    # --- Stage (a) Block 2: Low-Rank Bilinear Predictor + Ridge ---
    draw_rbox(ax, 3.26, 3.92, 2.48, 1.76, fc=OI["slate_bg"], ec=OI["slate"], lw=1.15, rad=0.09, zorder=4)
    ax.text(4.50, 5.47, "Bilinear SVD-Ridge Head", fontsize=8.5, fontweight="bold", color=OI["slate"], ha="center", va="center", zorder=6)
    ax.add_patch(Circle((3.84, 4.88), 0.21, facecolor="white", edgecolor=OI["blue"], lw=1.1, zorder=6))
    ax.text(3.84, 4.88, "$\\bar{h}_t$", fontsize=8.3, ha="center", va="center", color=OI["blue"], zorder=7)
    ax.add_patch(Circle((4.50, 4.88), 0.19, facecolor=OI["orange_bg"], edgecolor=OI["orange"], lw=1.1, zorder=6))
    ax.text(4.50, 4.88, "$\\odot$", fontsize=10.5, ha="center", va="center", color=OI["orange"], fontweight="bold", zorder=7)
    ax.add_patch(Circle((5.16, 4.88), 0.21, facecolor="white", edgecolor=OI["green"], lw=1.1, zorder=6))
    ax.text(5.16, 4.88, "$\\bar{c}_t$", fontsize=8.3, ha="center", va="center", color=OI["green"], zorder=7)
    ax.plot([4.05, 4.31], [4.88, 4.88], color=OI["slate"], lw=1.0, zorder=5)
    ax.plot([4.69, 4.95], [4.88, 4.88], color=OI["slate"], lw=1.0, zorder=5)
    ax.text(4.50, 4.44, "Rank-8 SVD + gate $\\gamma_t$ + Ridge", fontsize=7.6, color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(4.50, 4.13, "$\\hat{d}_t = 0.25\\,d_{t-1} + 0.75\\,f_{\\mathrm{BIL}}$", fontsize=7.8, color=OI["blue"], ha="center", va="center", zorder=6)

    # --- Stage (a) Block 3: Online Calibration & ACI Uncertainty ---
    draw_rbox(ax, 3.26, 2.94, 2.48, 0.84, fc=OI["gold_bg"], ec=OI["gold"], lw=1.15, rad=0.08, zorder=4)
    ax.text(4.50, 3.55, "Causal Residual Calibration", fontsize=8.2, fontweight="bold", color=OI["gold"], ha="center", va="center", zorder=6)
    ax.text(4.50, 3.20, "Rolling $q_t$ & ACI $\\alpha_t \\to \\overline{D}^{\\mathrm{ACI}}_t$", fontsize=7.6, color=OI["slate"], ha="center", va="center", zorder=6)

    # --- Stage (a) Block 4: Uncertainty-Aware Trust Score & Smoothing ---
    draw_rbox(ax, 6.20, 3.54, 2.40, 2.14, fc=OI["green_bg"], ec=OI["green"], lw=1.2, rad=0.09, zorder=4)
    ax.text(7.40, 5.47, "Trust Score & Smoothing", fontsize=8.5, fontweight="bold", color=OI["green"], ha="center", va="center", zorder=6)
    draw_rbox(ax, 6.38, 4.52, 2.04, 0.72, fc="white", ec="#94A3B8", lw=0.7, rad=0.04, zorder=5)
    gx = np.linspace(6.46, 8.34, 50)
    gy = 4.58 + 0.50 * np.exp(-((gx - 7.26) / 0.34) ** 2)
    ax.fill_between(gx[gx <= 7.88], 4.58, gy[gx <= 7.88], color=OI["green"], alpha=0.22, zorder=5)
    ax.plot(gx, gy, color=OI["green"], lw=1.15, zorder=6)
    ax.plot([7.88, 7.88], [4.58, 5.16], color=OI["orange"], lw=1.2, ls="--", zorder=6)
    ax.text(8.12, 5.02, "$q_t$", fontsize=7.6, color=OI["orange"], ha="center", va="center", zorder=7)
    ax.text(7.40, 4.22, "$\\tau_t(q_t)\\,s_t + (1-\\tau_t)(\\hat{d}_t+0.1)^{-1}$", fontsize=7.3, color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(7.40, 3.82, "$\\tilde{a}_t = \\mathcal{N}(0.62\\,b_t + 0.38\\,a_{t-1})$", fontsize=7.6, color=OI["green"], ha="center", va="center", zorder=6)

    # --- Stage (a) Block 5: Unobserved Execution Environment ---
    draw_rbox(ax, 9.04, 3.54, 2.06, 2.14, fc=OI["purple_bg"], ec=OI["purple"], lw=1.15, rad=0.09, zorder=4)
    ax.text(10.07, 5.47, "Realized Step $t+1$", fontsize=8.5, fontweight="bold", color=OI["purple"], ha="center", va="center", zorder=6)
    ax.text(10.07, 5.00, "Unobserved $D_{t+1}$", fontsize=8.0, fontweight="bold", color=OI["vermilion"], ha="center", va="center", zorder=6)
    ax.text(10.07, 4.46, "Executed load:\n$\\ell_{t+1,i} = a_{t,i}\\,D_{t+1}$", fontsize=7.8, color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(10.07, 3.84, "Utility $R_{t+1}$ & $V^{\\mathrm{any}}$", fontsize=7.7, color=OI["slate"], ha="center", va="center", zorder=6)

    # Orthogonal arrows in Stage (a)
    draw_ortho_arrow(ax, [(2.82, 4.80), (3.26, 4.80)], color=OI["blue"], lw=1.3)
    draw_ortho_arrow(ax, [(2.82, 3.36), (3.26, 3.36)], color=OI["gold"], lw=1.2)
    draw_ortho_arrow(ax, [(5.74, 4.80), (6.20, 4.80)], color=OI["slate"], lw=1.3)
    draw_ortho_arrow(ax, [(5.74, 3.36), (5.98, 3.36), (5.98, 4.08), (6.20, 4.08)], color=OI["gold"], lw=1.2)
    # Downward bus from Stage (a) to Stage (b) shield — enters right of Panel (b) title with zero crossing
    draw_ortho_arrow(ax, [(7.40, 3.54), (7.40, 3.04), (8.21, 3.04), (8.21, 2.10)], color=OI["green"], lw=1.35)
    ax.text(7.80, 3.20, "Proposal $\\tilde{a}_t$ & caps", fontsize=7.6, color=OI["green"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FAFBFD", ec="none"), zorder=7)
    # Return action a_t from Stage (b) up to Execution Block 5
    draw_ortho_arrow(ax, [(10.90, 1.18), (11.14, 1.18), (11.14, 3.16), (10.07, 3.16), (10.07, 3.54)], color=OI["blue"], lw=1.35)
    ax.text(10.46, 2.98, "Action $a_t \\in \\Delta_K$", fontsize=7.8, fontweight="bold", color=OI["blue"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FAFBFD", ec="none"), zorder=7)

    # --- Stage (b): Mechanistic Contrast ---
    # Left box (Muted Neutral — Baseline Local Cap)
    draw_rbox(ax, 0.28, 0.24, 4.96, 1.86, fc="#F8FAFC", ec=OI["grey"], lw=1.15, rad=0.09, zorder=4)
    ax.text(2.76, 1.89, "Baseline Local Cellwise Cap (Theorem 5 Gap)", fontsize=8.4, fontweight="bold", color=OI["grey"], ha="center", va="center", zorder=6)
    ax.text(1.66, 1.06, "$u_{t,i} = C_{t,i} / (\\hat{d}_{t,i} + q_{t,i})$\nLoose caps ($\\sum u_i \\gg 1$);\nreal 5G $V^{\\mathrm{any}} = 45.2\\%$",
            fontsize=7.8, color=OI["slate"], ha="center", va="center", zorder=6)
    # Mini bar glyph showing cell overload spike above capacity line
    draw_rbox(ax, 3.16, 0.38, 1.92, 1.28, fc="white", ec="#CBD5E1", lw=0.75, rad=0.04, zorder=5)
    bx = [3.38, 3.74, 4.10, 4.46, 4.82]
    bh_cap = [0.66, 0.58, 0.52, 0.44, 0.36]
    bh_ld = [0.88, 0.48, 0.70, 0.34, 0.28]
    for xi, ci, li in zip(bx, bh_cap, bh_ld):
        col = OI["vermilion"] if li > ci else OI["light_grey"]
        ax.add_patch(Rectangle((xi - 0.11, 0.44), 0.22, li, facecolor=col, edgecolor=OI["border"], lw=0.6, zorder=6))
        ax.plot([xi - 0.14, xi + 0.14], [0.44 + ci, 0.44 + ci], color=OI["slate"], lw=1.1, zorder=7)
    ax.text(4.12, 1.52, "Overload above $C_{t,i}$", fontsize=7.2, color=OI["vermilion"], ha="center", va="center", fontweight="bold", zorder=7)

    # Right box (Focal Accent — Theorem 5 Aggregate-Cap Shield)
    draw_rbox(ax, 5.52, 0.24, 5.38, 1.86, fc=OI["blue_bg"], ec=OI["blue"], lw=1.45, rad=0.09, zorder=4)
    ax.text(8.21, 1.89, "Theorem 5 Aggregate-Cap Shield (ACI / CVaR)", fontsize=8.5, fontweight="bold", color=OI["blue"], ha="center", va="center", zorder=6)
    ax.text(7.10, 1.06, "$u^{\\mathrm{ACI}}_{t,i} = \\min\\{0.98,\\, C_{t,i} / \\overline{D}^{\\mathrm{ACI}}_t\\}$\nFeasible ($\\sum u_i \\geq 1$): KL waterfill (Prop. 2)\nInfeasible ($\\sum u_i < 1$): $u_i / S_u$ (Prop. 3)",
            fontsize=7.6, color=OI["slate"], ha="center", va="center", zorder=6)
    # Mini bar glyph cleanly separated on right side
    draw_rbox(ax, 8.80, 0.38, 1.94, 1.28, fc="white", ec=OI["blue"], lw=0.75, rad=0.04, zorder=5)
    bx2 = [9.02, 9.39, 9.76, 10.13, 10.50]
    bh_ld2 = [0.62, 0.54, 0.48, 0.41, 0.33]
    for xi, ci, li in zip(bx2, bh_cap, bh_ld2):
        ax.add_patch(Rectangle((xi - 0.11, 0.44), 0.22, li, facecolor=OI["green"], alpha=0.82, edgecolor=OI["border"], lw=0.6, zorder=6))
        ax.plot([xi - 0.14, xi + 0.14], [0.44 + ci, 0.44 + ci], color=OI["slate"], lw=1.1, zorder=7)
    ax.text(9.77, 1.52, "Safe: $V^{\\mathrm{any}} = 23.7\\%$", fontsize=7.3, color=OI["green"], ha="center", va="center", fontweight="bold", zorder=7)

    return save_and_verify(fig, "fig1", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 2: Graphic-Rich Low-Rank Bilinear Interaction Core vs. Additive Control
# ---------------------------------------------------------------------------

def make_fig2() -> dict[str, Any]:
    fig = plt.figure(figsize=(W_FULL, 3.65))
    ax = fig.add_axes([0.005, 0.005, 0.990, 0.990])
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.75)
    ax.axis("off")

    # Top container: Bilinear SVD-Ridge Core
    draw_rbox(ax, 0.10, 1.82, 11.20, 3.84, fc="#FAFBFD", ec=OI["blue"], lw=1.05, ls="--", rad=0.10, zorder=1)
    ax.text(0.28, 5.44, "(a) Low-Rank Gated Bilinear Representation ($\\phi_t \\in \\mathbb{R}^{78}$)",
            fontsize=9.3, fontweight="bold", color=OI["blue"], va="center", zorder=6)

    # Bottom container: 70-D Matched Additive Control
    draw_rbox(ax, 0.10, 0.08, 11.20, 1.54, fc="#F8FAFC", ec=OI["grey"], lw=1.0, ls="--", rad=0.10, zorder=1)
    ax.text(0.28, 1.40, "(b) Matched Same-Information Additive Control ($\\phi^{\\mathrm{ADD}}_t \\in \\mathbb{R}^{70}$)",
            fontsize=9.3, fontweight="bold", color=OI["grey"], va="center", zorder=6)

    # Input view 1: Demand History Matrix Glyph
    draw_rbox(ax, 0.28, 3.66, 1.76, 1.18, fc=OI["blue_bg"], ec=OI["blue"], lw=1.15, rad=0.08, zorder=4)
    ax.text(1.16, 4.64, "History $h_t \\in \\mathbb{R}^{56}$", fontsize=8.2, fontweight="bold", color=OI["blue"], ha="center", va="center", zorder=6)
    shades = [0.25, 0.55, 0.85, 0.40, 0.70, 0.30]
    for r in range(3):
        for c in range(6):
            val = shades[(r + c) % 6]
            ax.add_patch(Rectangle((0.46 + c * 0.23, 3.80 + r * 0.20), 0.20, 0.17,
                                   facecolor=OI["blue"], alpha=val, edgecolor="white", lw=0.4, zorder=6))

    # Input view 2: Radio & Action Context Glyph
    draw_rbox(ax, 0.28, 2.22, 1.76, 1.12, fc=OI["green_bg"], ec=OI["green"], lw=1.15, rad=0.08, zorder=4)
    ax.text(1.16, 3.13, "Context $c_t \\in \\mathbb{R}^{14}$", fontsize=8.2, fontweight="bold", color=OI["green"], ha="center", va="center", zorder=6)
    ax.text(1.16, 2.77, "Radio $r_t \\in \\mathbb{R}^7$", fontsize=7.9, color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(1.16, 2.45, "Prev. action $a_{t-1}$", fontsize=7.9, color=OI["slate"], ha="center", va="center", zorder=6)

    # Normalization + SVD Blocks
    draw_rbox(ax, 2.52, 3.74, 1.98, 1.04, fc="white", ec=OI["blue"], lw=1.1, rad=0.07, zorder=4)
    ax.text(3.51, 4.49, "$\\ell_2$ Norm + SVD $U$", fontsize=8.2, fontweight="bold", color=OI["blue"], ha="center", va="center", zorder=6)
    ax.text(3.51, 4.04, "$U^{\\top}\\bar{h}_t \\in \\mathbb{R}^{8}$", fontsize=8.3, color=OI["slate"], ha="center", va="center", zorder=6)

    draw_rbox(ax, 2.52, 2.26, 1.98, 1.04, fc="white", ec=OI["green"], lw=1.1, rad=0.07, zorder=4)
    ax.text(3.51, 3.01, "$\\ell_2$ Norm + SVD $V$", fontsize=8.2, fontweight="bold", color=OI["green"], ha="center", va="center", zorder=6)
    ax.text(3.51, 2.56, "$V^{\\top}\\bar{c}_t \\in \\mathbb{R}^{8}$", fontsize=8.3, color=OI["slate"], ha="center", va="center", zorder=6)

    # Hadamard Product Node
    ax.add_patch(Circle((5.18, 3.52), 0.32, facecolor=OI["orange_bg"], edgecolor=OI["orange"], lw=1.4, zorder=6))
    ax.text(5.18, 3.52, "$\\odot$", fontsize=14.0, fontweight="bold", color=OI["orange"], ha="center", va="center", zorder=7)
    ax.text(5.18, 4.06, "$z_t \\in \\mathbb{R}^8$", fontsize=8.3, fontweight="bold", color=OI["orange"], ha="center", va="center", zorder=6)

    # Scalar Input Gate with Plotted Sigmoid Curve Glyph
    draw_rbox(ax, 5.92, 2.74, 2.10, 1.56, fc=OI["gold_bg"], ec=OI["gold"], lw=1.15, rad=0.08, zorder=4)
    ax.text(6.97, 4.08, "Gate $\\gamma_t = \\sigma(m_t)$", fontsize=8.2, fontweight="bold", color=OI["gold"], ha="center", va="center", zorder=6)
    draw_rbox(ax, 6.14, 3.22, 1.66, 0.62, fc="white", ec="#CBD5E1", lw=0.65, rad=0.04, zorder=5)
    sx = np.linspace(-4, 4, 40)
    sy = 1.0 / (1.0 + np.exp(-sx))
    ax.plot(6.24 + (sx + 4) / 8.0 * 1.46, 3.28 + sy * 0.48, color=OI["gold"], lw=1.35, zorder=6)
    ax.plot([6.24, 7.70], [3.52, 3.52], color="#CBD5E1", lw=0.6, ls=":", zorder=5)
    ax.text(6.97, 2.95, "$\\tilde{z}_t = \\gamma_t\\,z_t$", fontsize=8.0, color=OI["slate"], ha="center", va="center", zorder=6)

    # Concatenation + Ridge Output + AR Blend
    draw_rbox(ax, 8.48, 2.74, 2.62, 2.04, fc=OI["blue_bg"], ec=OI["blue"], lw=1.25, rad=0.09, zorder=4)
    ax.text(9.79, 4.54, "Ridge ($\\alpha=2$) + Blend", fontsize=8.6, fontweight="bold", color=OI["blue"], ha="center", va="center", zorder=6)
    ax.text(9.79, 4.04, "$\\phi_t = [h_t;\\; c_t;\\; \\tilde{z}_t] \\in \\mathbb{R}^{78}$", fontsize=8.0, color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(9.79, 3.52, "$f_{\\mathrm{BIL}} = \\max\\{0.1,\\, \\hat{B}^{\\top}\\phi_t + \\hat{b}\\}$", fontsize=7.8, color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(9.79, 3.00, "$\\hat{d}_t = 0.25\\,d_{t-1} + 0.75\\,f_{\\mathrm{BIL}}$", fontsize=8.0, fontweight="bold", color=OI["blue"], ha="center", va="center", zorder=6)

    # Orthogonal routing for Top Panel (a)
    draw_ortho_arrow(ax, [(2.04, 4.26), (2.52, 4.26)], color=OI["blue"], lw=1.25)
    draw_ortho_arrow(ax, [(2.04, 2.78), (2.52, 2.78)], color=OI["green"], lw=1.25)
    draw_ortho_arrow(ax, [(4.50, 4.26), (4.74, 4.26), (4.74, 3.64), (4.86, 3.64)], color=OI["blue"], lw=1.2)
    draw_ortho_arrow(ax, [(4.50, 2.78), (4.74, 2.78), (4.74, 3.40), (4.86, 3.40)], color=OI["green"], lw=1.2)
    draw_ortho_arrow(ax, [(5.50, 3.52), (5.92, 3.52)], color=OI["orange"], lw=1.3)
    draw_ortho_arrow(ax, [(8.02, 3.52), (8.48, 3.52)], color=OI["gold"], lw=1.3)

    # Direct raw [h_t; c_t] bypass bus along top (cleanly BELOW title!) and bottom (to Gate m_t)
    draw_ortho_arrow(ax, [(2.24, 4.26), (2.24, 5.04), (9.79, 5.04), (9.79, 4.78)], color=OI["slate"], lw=1.05, ls="--")
    ax.text(6.02, 5.06, "Direct 70-D linear bypass $[h_t; c_t]$", fontsize=7.7, color=OI["slate"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FAFBFD", ec="none"), zorder=7)
    draw_ortho_arrow(ax, [(2.24, 2.78), (2.24, 2.00), (6.97, 2.00), (6.97, 2.74)], color=OI["gold"], lw=1.05, ls="--")
    ax.text(4.65, 2.00, "Raw mean $m_t = \\mathrm{mean}([h_t; c_t])$", fontsize=7.6, color=OI["gold"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FAFBFD", ec="none"), zorder=7)

    # Bottom Panel (b): Matched Additive Path (generous box width!)
    draw_rbox(ax, 0.28, 0.24, 2.40, 0.90, fc="white", ec=OI["grey"], lw=1.05, rad=0.07, zorder=4)
    ax.text(1.48, 0.69, "Concat $[h_t; c_t] \\in \\mathbb{R}^{70}$\n(Zero SVD / zero gate)", fontsize=8.0, color=OI["slate"], ha="center", va="center", zorder=6)

    draw_rbox(ax, 3.24, 0.24, 2.66, 0.90, fc="white", ec=OI["grey"], lw=1.05, rad=0.07, zorder=4)
    ax.text(4.57, 0.69, "Identical Ridge ($\\alpha=2$)\n+ $0.25/0.75$ AR Blend", fontsize=8.0, color=OI["slate"], ha="center", va="center", zorder=6)

    draw_rbox(ax, 6.46, 0.24, 4.64, 0.90, fc=OI["slate_bg"], ec=OI["slate"], lw=1.05, rad=0.07, zorder=4)
    ax.text(8.78, 0.84, "Additive Score ($0.55\\,C_{t,i} + 0.45/b_{t,i}$)", fontsize=8.1, fontweight="bold", color=OI["slate"], ha="center", va="center", zorder=6)
    ax.text(8.78, 0.46, "Synth.: 28.320 vs. 28.294 | Real 5G: 8.057 vs. 7.798", fontsize=7.7, color=OI["slate"], ha="center", va="center", zorder=6)

    draw_ortho_arrow(ax, [(2.68, 0.69), (3.24, 0.69)], color=OI["grey"], lw=1.2)
    draw_ortho_arrow(ax, [(5.90, 0.69), (6.46, 0.69)], color=OI["grey"], lw=1.2)

    return save_and_verify(fig, "fig2", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 3: Main Synthetic 128-Episode Utility Forest & Paired Contrasts
# ---------------------------------------------------------------------------

def make_fig3() -> dict[str, Any]:
    orig_u = load_csv(BASE_SYNTH_DIR / "utility_summary.csv")
    mod_s = load_csv(RESULTS_DIR / "synthetic_modern_baselines.csv")
    paired_orig = {r["comparator"]: r for r in load_csv(BASE_SYNTH_DIR / "paired_contrasts.csv")}
    mod_by_name = {r["method"]: r for r in mod_s}
    orig_by_name = {r["method"]: r for r in orig_u}

    # Panel (a): 100% exact seed-block 95% CIs from utility_summary.csv (7 principal methods)
    # Plus exact vertical reference line for ACI-Conformal (28.546) from synthetic_modern_baselines.csv
    items_a = [
        ("Matched additive", float(orig_by_name["Matched additive"]["mean_utility"]),
         float(orig_by_name["Matched additive"]["ci_low"]), float(orig_by_name["Matched additive"]["ci_high"]), OI["gold"]),
        ("Bilinear-ICUA", float(orig_by_name["Bilinear"]["mean_utility"]),
         float(orig_by_name["Bilinear"]["ci_low"]), float(orig_by_name["Bilinear"]["ci_high"]), OI["blue"]),
        ("Static-Uniform", float(orig_by_name["Static"]["mean_utility"]),
         float(orig_by_name["Static"]["ci_low"]), float(orig_by_name["Static"]["ci_high"]), OI["slate"]),
        ("MLP", float(orig_by_name["MLP"]["mean_utility"]),
         float(orig_by_name["MLP"]["ci_low"]), float(orig_by_name["MLP"]["ci_high"]), OI["purple"]),
        ("Robust-only", float(orig_by_name["Robust-only"]["mean_utility"]),
         float(orig_by_name["Robust-only"]["ci_low"]), float(orig_by_name["Robust-only"]["ci_high"]), OI["grey"]),
        ("Load-aware", float(orig_by_name["Load-aware"]["mean_utility"]),
         float(orig_by_name["Load-aware"]["ci_low"]), float(orig_by_name["Load-aware"]["ci_high"]), OI["sky"]),
        ("Forecast-only (inv.)", float(orig_by_name["Forecast-only"]["mean_utility"]),
         float(orig_by_name["Forecast-only"]["ci_low"]), float(orig_by_name["Forecast-only"]["ci_high"]), OI["orange"]),
    ]

    # Panel (b): 100% exact paired seed-block 95% CIs (Comparator minus Bilinear-ICUA)
    items_b = [
        ("ACI-Conformal", float(mod_by_name["ACI-Conformal"]["delta_u_vs_bil"]),
         float(mod_by_name["ACI-Conformal"]["delta_u_ci_lo"]), float(mod_by_name["ACI-Conformal"]["delta_u_ci_hi"]), OI["green"]),
        ("EWMA-Cap", float(mod_by_name["EWMA-Cap-Heuristic"]["delta_u_vs_bil"]),
         float(mod_by_name["EWMA-Cap-Heuristic"]["delta_u_ci_lo"]), float(mod_by_name["EWMA-Cap-Heuristic"]["delta_u_ci_hi"]), OI["sky"]),
        ("CVaR-LP", float(mod_by_name["CVaR-Stochastic"]["delta_u_vs_bil"]),
         float(mod_by_name["CVaR-Stochastic"]["delta_u_ci_lo"]), float(mod_by_name["CVaR-Stochastic"]["delta_u_ci_hi"]), OI["purple"]),
        ("Matched additive", -float(paired_orig["Matched additive"]["delta_utility"]),
         -float(paired_orig["Matched additive"]["ci_high"]), -float(paired_orig["Matched additive"]["ci_low"]), OI["gold"]),
        ("Static-Margin", float(mod_by_name["Static-Margin"]["delta_u_vs_bil"]),
         float(mod_by_name["Static-Margin"]["delta_u_ci_lo"]), float(mod_by_name["Static-Margin"]["delta_u_ci_hi"]), OI["grey"]),
        ("CE-Forecast LP", float(mod_by_name["CE-Forecast-Only"]["delta_u_vs_bil"]),
         float(mod_by_name["CE-Forecast-Only"]["delta_u_ci_lo"]), float(mod_by_name["CE-Forecast-Only"]["delta_u_ci_hi"]), OI["orange"]),
        ("Static-Uniform", -float(paired_orig["Static"]["delta_utility"]),
         -float(paired_orig["Static"]["ci_high"]), -float(paired_orig["Static"]["ci_low"]), OI["slate"]),
        ("MLP", -float(paired_orig["MLP"]["delta_utility"]),
         -float(paired_orig["MLP"]["ci_high"]), -float(paired_orig["MLP"]["ci_low"]), OI["slate"]),
        ("Robust-only", -float(paired_orig["Robust-only"]["delta_utility"]),
         -float(paired_orig["Robust-only"]["ci_high"]), -float(paired_orig["Robust-only"]["ci_low"]), OI["slate"]),
        ("Load-aware", -float(paired_orig["Load-aware"]["delta_utility"]),
         -float(paired_orig["Load-aware"]["ci_high"]), -float(paired_orig["Load-aware"]["ci_low"]), OI["slate"]),
        ("Forecast-only", -float(paired_orig["Forecast-only"]["delta_utility"]),
         -float(paired_orig["Forecast-only"]["ci_high"]), -float(paired_orig["Forecast-only"]["ci_low"]), OI["slate"]),
    ]

    fig = plt.figure(figsize=(W_FULL, 3.40))
    gs = fig.add_gridspec(1, 2, left=0.175, right=0.985, top=0.89, bottom=0.15, wspace=0.48)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a)
    y_a = np.arange(len(items_a))[::-1]
    aci_u = float(mod_by_name["ACI-Conformal"]["mean_utility"])
    ax1.axvline(aci_u, color=OI["green"], ls="--", lw=1.15, alpha=0.85, label=f"ACI-Conformal ({aci_u:.2f})")
    ax1.axvline(float(orig_by_name["Bilinear"]["mean_utility"]), color=OI["blue"], ls=":", lw=1.0, alpha=0.75)
    for yi, (lbl, m, lo, hi, col) in zip(y_a, items_a):
        ax1.errorbar(m, yi, xerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]],
                     fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3.0, markersize=5.4, zorder=5)
        ax1.text(hi + 0.08, yi, f"{m:.2f}", fontsize=8.0, va="center", ha="left", color=OI["slate"])
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([x[0] for x in items_a], fontsize=8.4)
    ax1.set_xlim(24.75, 29.45)
    ax1.set_xlabel("Mean Per-Step Utility ($R$)")
    ax1.set_title("(a) Principal Policies (Exact 95% CI)")
    ax1.legend(loc="lower right", fontsize=7.6)
    style_axes(ax1)

    # Panel (b)
    y_b = np.arange(len(items_b))[::-1]
    ax2.axvline(0.0, color=OI["blue"], ls="--", lw=1.05, zorder=2)
    for yi, (lbl, d, lo, hi, col) in zip(y_b, items_b):
        ax2.errorbar(d, yi, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                     fmt="s" if d > 0 else "o", color=col, ecolor=col, elinewidth=1.35, capsize=2.6, markersize=4.8, zorder=5)
        if d >= 0:
            ax2.text(hi + 0.09, yi, f"+{d:.3f}", fontsize=7.8, va="center", ha="left", color=col, fontweight="bold" if d > 0.1 else "normal")
        else:
            ax2.text(lo - 0.09, yi, f"{d:.3f}", fontsize=7.8, va="center", ha="right", color=OI["slate"])
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([x[0] for x in items_b], fontsize=8.2)
    ax2.set_xlim(-4.30, 1.32)
    ax2.set_xlabel("Paired $\\Delta R$ (Method minus Bilinear-ICUA)")
    ax2.set_title("(b) Seed-Block Paired Contrasts (95% CI)")
    style_axes(ax2)

    return save_and_verify(fig, "fig3", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 4: Scenario-by-Method Utility & Utility-Overload Trade-Off (100% Vector)
# ---------------------------------------------------------------------------

def make_fig4() -> dict[str, Any]:
    scen_rows = load_csv(BASE_SYNTH_DIR / "scenario_utilities.csv")
    orig_u = load_csv(BASE_SYNTH_DIR / "utility_summary.csv")
    mod_s = load_csv(RESULTS_DIR / "synthetic_modern_baselines.csv")

    scenarios = ["domain_shift", "mobility_burst", "low_radio", "independent_wave"]
    scen_labels = ["Domain\nshift", "Mobility\nburst", "Low\nradio", "Indep.\nwave"]
    x = np.arange(len(scenarios))

    fig = plt.figure(figsize=(W_FULL, 3.35))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.90, bottom=0.16, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    style_map = {
        "Bilinear": (OI["blue"], "o", "-", 2.0, 5.8, False),
        "Matched additive": (OI["green"], "D", "--", 1.5, 6.8, True),
        "Static": (OI["slate"], "s", "-", 1.5, 5.0, False),
        "MLP": (OI["purple"], "^", "-.", 1.4, 5.2, False),
        "Robust-only": (OI["gold"], "v", ":", 1.4, 5.0, False),
        "Load-aware": (OI["sky"], "P", ":", 1.3, 5.0, False),
        "Forecast-only": (OI["orange"], "X", "--", 1.4, 5.2, False),
    }
    for r in scen_rows:
        m = r["method"]
        vals = [float(r[s]) for s in scenarios]
        col, mk, ls, lw, ms, hollow = style_map[m]
        mfc = "none" if hollow else col
        ax1.plot(x, vals, marker=mk, ls=ls, color=col, lw=lw, markersize=ms,
                 markerfacecolor=mfc, markeredgewidth=1.4 if hollow else 0.8, label=m, zorder=6 if hollow else 5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(scen_labels, fontsize=8.5)
    ax1.set_ylabel("Mean Per-Step Utility ($R$)")
    ax1.set_ylim(7.8, 34.6)
    ax1.set_title("(a) Scenario Means Across 4 Shift Regimes")
    ax1.legend(loc="lower center", ncol=2, fontsize=7.3, handlelength=1.7, columnspacing=0.9, frameon=True)
    style_axes(ax1)

    orig_map = {r["method"]: r for r in orig_u}
    mod_map = {r["method"]: r for r in mod_s}
    pts = [
        ("ACI-Conformal", float(mod_map["ACI-Conformal"]["v_cell"]), float(mod_map["ACI-Conformal"]["mean_utility"]), OI["green"], "D", (-0.0025, 0.34), "right"),
        ("CVaR-LP", float(mod_map["CVaR-Stochastic"]["v_cell"]), float(mod_map["CVaR-Stochastic"]["mean_utility"]), OI["purple"], "s", (-0.0040, -0.32), "right"),
        ("Matched add.", float(orig_map["Matched additive"]["overload_frac"]), float(orig_map["Matched additive"]["mean_utility"]), OI["gold"], "D", (0.0020, 0.30), "left"),
        ("Bilinear-ICUA", float(orig_map["Bilinear"]["overload_frac"]), float(orig_map["Bilinear"]["mean_utility"]), OI["blue"], "o", (0.0022, -0.25), "left"),
        ("CE-Forecast", float(mod_map["CE-Forecast-Only"]["v_cell"]), float(mod_map["CE-Forecast-Only"]["mean_utility"]), OI["orange"], "^", (-0.0020, 0.04), "right"),
        ("Static", float(orig_map["Static"]["overload_frac"]), float(orig_map["Static"]["mean_utility"]), OI["slate"], "s", (0.0022, 0.05), "left"),
        ("MLP", float(orig_map["MLP"]["overload_frac"]), float(orig_map["MLP"]["mean_utility"]), OI["purple"], "^", (0.0025, 0.02), "left"),
        ("Robust-only", float(orig_map["Robust-only"]["overload_frac"]), float(orig_map["Robust-only"]["mean_utility"]), OI["gold"], "v", (-0.0025, 0.42), "right"),
        ("Load-aware", float(orig_map["Load-aware"]["overload_frac"]), float(orig_map["Load-aware"]["mean_utility"]), OI["sky"], "P", (0.0022, -0.02), "left"),
        ("Forecast-only", float(orig_map["Forecast-only"]["overload_frac"]), float(orig_map["Forecast-only"]["mean_utility"]), OI["orange"], "X", (0.0022, 0.04), "left"),
    ]
    for lbl, vx, uy, col, mk, (dx, dy), ha in pts:
        ax2.scatter(vx, uy, color=col, marker=mk, s=44, edgecolors="white", linewidths=0.6, zorder=6)
        ax2.annotate(
            lbl, xy=(vx, uy), xytext=(vx + dx, uy + dy),
            fontsize=7.6, color=OI["slate"], ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=7,
        )
    ax2.set_xlabel("Mean Cell-Overload Fraction ($V^{\\mathrm{cell}}$)")
    ax2.set_ylabel("Overall Mean Utility ($R$)")
    ax2.set_xlim(0.452, 0.495)
    ax2.set_ylim(24.7, 29.25)
    ax2.set_title("(b) Synthetic Utility vs. Cell Overload")
    style_axes(ax2)

    return save_and_verify(fig, "fig4", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 5: Ablation Sensitivity & Derived Excess-Load Decomposition
# ---------------------------------------------------------------------------

def make_fig5() -> dict[str, Any]:
    abl_rows = load_csv(BASE_SYNTH_DIR / "ablation_margins.csv")
    pair_rows = load_csv(BASE_SYNTH_DIR / "paired_contrasts.csv")

    fig = plt.figure(figsize=(W_FULL, 3.05))
    gs = fig.add_gridspec(1, 2, left=0.165, right=0.985, top=0.89, bottom=0.17, wspace=0.45)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    y1 = np.arange(len(abl_rows))[::-1]
    ax1.axvline(0.0, color=OI["blue"], ls="--", lw=1.0, zorder=2)
    for yi, r in zip(y1, abl_rows):
        d = float(r["delta_utility"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        col = OI["orange"] if d > 0.002 else OI["grey"]
        ax1.errorbar(d, yi, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                     fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3.0, markersize=5.4, zorder=5)
        ax1.text(hi + 0.0005, yi, f"{d:+.5f}", fontsize=7.9, va="center", ha="left", color=OI["slate"])
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r["perturbation"] for r in abl_rows], fontsize=8.5)
    ax1.set_xlim(-0.0022, 0.0175)
    ax1.set_xlabel("Ablation $\\Delta R$ (Perturbed minus Bilinear)")
    ax1.set_title("(a) Component Ablation Margins")
    style_axes(ax1)

    y2 = np.arange(len(pair_rows))[::-1]
    ax2.axvline(0.0, color=OI["blue"], ls="--", lw=1.0, zorder=2)
    for yi, r in zip(y2, pair_rows):
        de = float(r["delta_excess"])
        lo = float(r["excess_ci_low"])
        hi = float(r["excess_ci_high"])
        col = OI["orange"] if de > 0 else OI["green"]
        ax2.errorbar(de, yi, xerr=[[max(0.0, de - lo)], [max(0.0, hi - de)]],
                     fmt="s", color=col, ecolor=col, elinewidth=1.4, capsize=3.0, markersize=5.2, zorder=5)
        if de >= 0:
            ax2.text(hi + 0.05, yi, f"+{de:.4f}", fontsize=7.9, va="center", ha="left", color=OI["orange"], fontweight="bold")
        else:
            ax2.text(lo - 0.05, yi, f"{de:.4f}", fontsize=7.9, va="center", ha="right", color=OI["slate"])
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["comparator"] for r in pair_rows], fontsize=8.5)
    ax2.set_xlim(-2.08, 0.58)
    ax2.set_xlabel("Recovered $\\Delta \\overline{E}$ (Bilinear minus Comparator)")
    ax2.set_title("(b) Paired Excess-Load Difference")
    style_axes(ax2)

    return save_and_verify(fig, "fig5", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 6: Calibration Under Shift (Synthetic & Real 5G) + Real 5G Burst Trace
# ---------------------------------------------------------------------------

def make_fig6() -> dict[str, Any]:
    cov_synth = load_csv(BASE_SYNTH_DIR / "coverage_by_scenario.csv")
    real_sum = {r["method"]: r for r in load_csv(RESULTS_DIR / "real_5g_summary.csv")}
    trace_rows = load_csv(RESULTS_DIR / "real_5g_r2d1_trace.csv")

    fig = plt.figure(figsize=(W_FULL, 3.30))
    gs = fig.add_gridspec(1, 2, left=0.225, right=0.985, top=0.90, bottom=0.16, wspace=0.28, width_ratios=[1.00, 1.18])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    entries = [
        ("Synth: Indep. wave", float([r for r in cov_synth if r["scenario"] == "Independent wave"][0]["same_time_coverage"]), None, OI["blue"]),
        ("Synth: Mobility burst", float([r for r in cov_synth if r["scenario"] == "Mobility burst"][0]["same_time_coverage"]), None, OI["blue"]),
        ("Synth: Low radio", float([r for r in cov_synth if r["scenario"] == "Low radio"][0]["same_time_coverage"]), None, OI["blue"]),
        ("Synth: Domain shift", float([r for r in cov_synth if r["scenario"] == "Domain shift"][0]["same_time_coverage"]), None, OI["blue"]),
        ("Real 5G: ACI-Conf.", float(real_sum["ACI-Conformal"]["cov_agg"]), float(real_sum["ACI-Conformal"]["burst_cov_agg"]), OI["green"]),
        ("Real 5G: EWMA-Cap", float(real_sum["EWMA-Cap-Heuristic"]["cov_agg"]), float(real_sum["EWMA-Cap-Heuristic"]["burst_cov_agg"]), OI["sky"]),
        ("Real 5G: CVaR-LP", float(real_sum["CVaR-Stochastic"]["cov_agg"]), float(real_sum["CVaR-Stochastic"]["burst_cov_agg"]), OI["purple"]),
        ("Real 5G: CE-Forecast", float(real_sum["CE-Forecast-Only"]["cov_agg"]), float(real_sum["CE-Forecast-Only"]["burst_cov_agg"]), OI["orange"]),
    ]
    y = np.arange(len(entries))[::-1]
    ax1.axhline(3.5, color="#94A3B8", ls=":", lw=0.9)
    ax1.axvline(0.95, color=OI["green"], ls="--", lw=1.0, alpha=0.85, label="ACI target (0.95)")
    ax1.axvline(0.99, color=OI["grey"], ls=":", lw=1.0, alpha=0.85, label="Nominal (0.99)")

    for yi, (lbl, cov_all, cov_burst, col) in zip(y, entries):
        if cov_burst is not None:
            ax1.plot([cov_burst, cov_all], [yi, yi], color=col, lw=1.6, alpha=0.72, zorder=4)
            ax1.scatter(cov_burst, yi, color="white", edgecolors=col, marker="o", s=38, linewidths=1.5, zorder=6)
            ax1.scatter(cov_all, yi, color=col, marker="o", s=44, zorder=6)
            ax1.text(cov_burst - 0.025, yi, f"{cov_burst:.2f}", fontsize=7.4, ha="right", va="center", color=col)
            ax1.text(cov_all + 0.018, yi, f"{cov_all:.2f}", fontsize=7.4, ha="left", va="center", color=OI["slate"])
        else:
            ax1.scatter(cov_all, yi, color=col, marker="s", s=38, zorder=6)
            ax1.text(cov_all - 0.025, yi, f"{cov_all:.3f}", fontsize=7.4, ha="right", va="center", color=OI["slate"])

    ax1.scatter([], [], color=OI["slate"], marker="o", s=32, label="All steps")
    ax1.scatter([], [], color="white", edgecolors=OI["slate"], marker="o", s=32, linewidths=1.4, label="Extreme burst")
    ax1.set_yticks(y)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=8.0)
    ax1.set_xlim(0.10, 1.09)
    ax1.set_xlabel("Empirical Coverage Rate")
    ax1.set_title("(a) Shift & Burst Coverage")
    # Place legend in completely empty upper-left quadrant!
    ax1.legend(loc="upper left", fontsize=7.0, ncol=1, framealpha=0.96, borderpad=0.35, labelspacing=0.28)
    style_axes(ax1)

    t_s = np.array([float(r["time_s"]) for r in trace_rows])
    dem = np.array([float(r["demand_mbps"]) for r in trace_rows])
    cap = np.array([float(r["cap_total_mbps"]) for r in trace_rows])
    aci_u = np.array([float(r["aci_upper_mbps"]) for r in trace_rows])
    dhat = np.array([float(r["dhat_mbps"]) for r in trace_rows])

    ax2.fill_between(t_s, dhat, aci_u, color=OI["green"], alpha=0.18, label="ACI margin")
    ax2.plot(t_s, aci_u, color=OI["green"], lw=1.35, ls="--", label="ACI bound $\\overline{D}^{\\mathrm{ACI}}_t$")
    ax2.plot(t_s, cap, color=OI["orange"], lw=1.45, ls="-.", label="Cluster cap. $\\sum C_{t,i}$")
    ax2.plot(t_s, dem, color=OI["blue"], lw=1.55, label="Real 5G load $D_{t+1}$")

    peak_idx = int(np.argmax(dem))
    ax2.scatter(t_s[peak_idx], dem[peak_idx], color=OI["vermilion"], s=40, zorder=7)
    # Place burst callout cleanly in open mid-center whitespace below legend (t=65..160, y=68..102)
    ax2.annotate(
        f"Burst peak {dem[peak_idx]:.1f} Mbps\n($D_{{t+1}} > \\sum C_{{t,i}}$, Prop. 8)",
        xy=(t_s[peak_idx], dem[peak_idx]),
        xytext=(108, 86),
        fontsize=7.2, color=OI["vermilion"], fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.0, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["vermilion"], lw=0.7),
        zorder=8,
    )
    ax2.set_xlabel("Held-Out Real 5G Driving Time (s)")
    ax2.set_ylabel("Aggregate Rate (Mbps)")
    ax2.set_xlim(0, 248)
    ax2.set_ylim(0, 152)
    ax2.set_title("(b) Real 5G Driving Trace: Load vs. ACI")
    ax2.legend(loc="upper left", fontsize=7.1, ncol=1, borderpad=0.35, labelspacing=0.25)
    style_axes(ax2)

    return save_and_verify(fig, "fig6", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 7 (FLAGSHIP): Real Commercial 5G Multi-Regime Validation & Pareto Frontier
# ---------------------------------------------------------------------------

def make_fig7() -> dict[str, Any]:
    reg_rows = load_csv(RESULTS_DIR / "real_5g_by_regime.csv")
    sum_rows = load_csv(RESULTS_DIR / "real_5g_summary.csv")

    regimes = ["Mixed-5G-Static", "Mixed-5G-Driving", "Heavy-Download-5G", "Static-to-Driving"]
    reg_labels = ["Mixed-5G\nStatic", "Mixed-5G\nDriving", "Heavy-DL\n5G Burst", "Static$\\to$\nDriving"]

    fig = plt.figure(figsize=(W_FULL, 3.55))
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.90, bottom=0.16, wspace=0.27, width_ratios=[1.02, 1.12])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a): Grouped Bars across 4 Real 5G Regimes
    bar_methods = [
        ("Bilinear-ICUA", "Bilinear-ICUA", OI["blue"]),
        ("Static-Margin", "Static-Margin", OI["gold"]),
        ("CE-Forecast-Only", "CE-Forecast", OI["orange"]),
        ("ACI-Conformal", "ACI-Conformal", OI["green"]),
        ("CVaR-Stochastic", "CVaR-LP", OI["purple"]),
    ]
    x = np.arange(len(regimes))
    bw = 0.155
    offsets = (np.arange(len(bar_methods)) - (len(bar_methods) - 1) / 2.0) * bw
    lookup = {(r["regime"], r["method"]): float(r["mean_utility"]) for r in reg_rows}

    for idx_m, (mkey, mlbl, col) in enumerate(bar_methods):
        vals = [lookup[(rg, mkey)] for rg in regimes]
        ax1.bar(x + offsets[idx_m], vals, width=bw * 0.92, color=col, edgecolor="white", linewidth=0.5, label=mlbl, zorder=4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels, fontsize=8.3)
    ax1.set_ylabel("Mean Normalized Utility ($R$)")
    ax1.set_ylim(0, 23.8)
    ax1.set_title("(a) Real 5G Utility Across 4 Regimes")
    ax1.legend(loc="upper left", fontsize=7.3, ncol=2, columnspacing=0.75, borderpad=0.35)
    style_axes(ax1)

    # Panel (b): Real-5G Multi-Objective Pareto Frontier (ZERO text collisions!)
    smap = {r["method"]: r for r in sum_rows}
    ax2.add_patch(Rectangle((0.215, 11.15), 0.040, 0.55, facecolor=OI["green_bg"], edgecolor=OI["green"], lw=0.7, ls=":", zorder=1))

    pareto_specs = [
        ("EWMA-Cap-Heuristic", "EWMA-Cap (Sw 0.029, 0.24 ms)", OI["sky"], "^", (0.205, 12.48), "left"),
        ("ACI-Conformal", "ACI-Conformal (Sw 0.049, 0.26 ms, 94.1% cov)", OI["green"], "D", (0.278, 11.98), "left"),
        ("CVaR-Stochastic", "CVaR-LP (Sw 0.019, 5.12 ms)", OI["purple"], "s", (0.335, 11.25), "left"),
        ("CE-Forecast-Only", "CE-Forecast (Sw 0.008, 69.4% cov)", OI["orange"], "v", (0.330, 10.42), "left"),
        ("Static-Margin", "Static-Margin", OI["gold"], "P", (0.352, 9.25), "right"),
        ("Additive-UA", "Additive-UA", OI["slate"], "o", (0.388, 8.38), "right"),
        ("Bilinear-ICUA", "Bilinear-ICUA (Sw 0.093, local cap)", OI["blue"], "o", (0.398, 7.52), "right"),
        ("Static-Uniform", "Static-Uniform", OI["grey"], "X", (0.488, 6.78), "right"),
    ]
    for mkey, lbl, col, mk, (tx, ty), ha in pareto_specs:
        r = smap[mkey]
        vx = float(r["v_any"])
        uy = float(r["mean_utility"])
        ax2.scatter(vx, uy, color=col, marker=mk, s=50, edgecolors="white", linewidths=0.7, zorder=6)
        ax2.annotate(
            lbl, xy=(vx, uy), xytext=(tx, ty),
            fontsize=7.1, color=OI["slate"], ha=ha, va="center",
            fontweight="bold" if mkey in ("ACI-Conformal", "CVaR-Stochastic", "Bilinear-ICUA") else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=7,
        )

    ax2.annotate(
        "Better:\nLower SLA viol.,\nhigher utility",
        xy=(0.228, 11.16), xytext=(0.202, 9.20),
        fontsize=7.3, color=OI["green"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.18", fc=OI["green_bg"], ec=OI["green"], lw=0.7),
        zorder=8,
    )
    ax2.set_xlabel("Any-Cell SLA Violation Rate ($V^{\\mathrm{any}}$, lower is better)")
    ax2.set_ylabel("Real 5G Mean Utility ($R$)")
    ax2.set_xlim(0.190, 0.515)
    ax2.set_ylim(6.40, 12.90)
    ax2.set_title("(b) Real 5G Utility\u2013SLA\u2013Churn Frontier (32 Routes)")
    style_axes(ax2)

    return save_and_verify(fig, "fig7", tight=False)


def main() -> None:
    apply_ieee_style()
    manifest = [
        make_fig1(),
        make_fig2(),
        make_fig3(),
        make_fig4(),
        make_fig5(),
        make_fig6(),
        make_fig7(),
    ]
    (FIG_STUDIO / "figures_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    for item in manifest:
        print(
            f"{item['figure']}.pdf | {item['width_in']:.2f} x {item['height_in']:.2f} in | "
            f"imgs={item['embedded_images']} | sha256={item['sha256'][:16]}..."
        )


if __name__ == "__main__":
    main()
