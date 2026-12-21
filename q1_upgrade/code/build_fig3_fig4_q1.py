#!/usr/bin/env python3
"""Q1 Pure-Vector Figure Generator for Paper #02 (Fig 3 & Fig 4, exact 7.16 in print width).

Enforces OUTSIDE-only legends (zero overlap on curves/bands) and NullFormatter() on log axes.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
UPGRADE_DIR = CODE_DIR.parent
RES_DIR = UPGRADE_DIR / "results"
FIG_DIR = UPGRADE_DIR / "figures"
PAPER_ROOT = UPGRADE_DIR.parent
OVERLEAF_DIR = PAPER_ROOT.parents[1] / "OVERLEAF_FINAL_26_STRICT_Q1" / PAPER_ROOT.name

W_FULL = 7.16

OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "ink": "#1E293B",
    "slate": "#64748B",
}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.2,
        "axes.titlesize": 9.6,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, which="major", color="#E2E8F0", linewidth=0.55, zorder=0)
    ax.tick_params(direction="out", length=3.0, pad=2.5)


def sync_pdf(src: Path, name: str) -> None:
    for dst in [PAPER_ROOT / "paper" / name, FIG_DIR / name, OVERLEAF_DIR / name]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)


def build_fig3() -> Path:
    df_ep = pd.read_csv(RES_DIR / "synthetic_per_episode.csv")
    df_cum = pd.read_csv(RES_DIR / "synthetic_cumulative_convergence.csv")
    if len(df_ep) != 1024 or len(df_cum) != 1024:
        raise RuntimeError(f"Unexpected P02 row counts: ep={len(df_ep)}, cum={len(df_cum)}")

    fig = plt.figure(figsize=(W_FULL, 5.20))
    gs = GridSpec(
        2, 2, figure=fig, height_ratios=[1.05, 1.05],
        left=0.09, right=0.985, top=0.835, bottom=0.095,
        hspace=0.44, wspace=0.26,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    for ax in (ax_a, ax_b, ax_c):
        style_axes(ax)

    # Panel (a): 128-episode per-episode utility contrast vs Bilinear-ICUA
    panel_methods = [
        ("ACI-Conformal", OKABE["sky"], "-", "ACI-Conformal"),
        ("Additive-UA", OKABE["green"], "--", "Additive-UA"),
        ("Static-Margin", OKABE["slate"], "-.", "Static-Margin"),
        ("CE-Forecast-Only", OKABE["orange"], ":", "CE-Forecast-Only"),
        ("Static-Uniform", OKABE["vermillion"], "-", "Static-Uniform"),
    ]
    scen_bounds = [0.5, 32.5, 64.5, 96.5, 128.5]
    scen_labels = ["Domain Shift", "Mobility Burst", "Low Radio", "Independent Wave"]
    for idx_s, s_name in enumerate(scen_labels):
        if idx_s % 2 == 1:
            ax_a.axvspan(scen_bounds[idx_s], scen_bounds[idx_s + 1], color="#F8FAFC", zorder=0)
        if idx_s > 0:
            ax_a.axvline(scen_bounds[idx_s], color="#CBD5E1", lw=0.8, ls="--", zorder=1)
        ax_a.text(
            0.5 * (scen_bounds[idx_s] + scen_bounds[idx_s + 1]), 1.02, s_name,
            transform=ax_a.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=8.0, color=OKABE["ink"], fontweight="bold",
        )

    ax_a.axhline(0.0, color=OKABE["blue"], lw=1.45, ls="-", label="Bilinear-ICUA (ref = 0)", zorder=3)
    for m_name, col, ls, lab in panel_methods:
        sub = df_cum[df_cum["method"] == m_name].sort_values("ep_idx")
        x = sub["ep_idx"].to_numpy(dtype=float)
        y = sub["delta_r_ep"].to_numpy(dtype=float)
        roll = pd.Series(y).rolling(window=16, min_periods=1, center=True).median().to_numpy()
        ax_a.plot(x, y, color=col, lw=0.55, alpha=0.25, zorder=2)
        ax_a.plot(x, roll, color=col, lw=1.6, ls=ls, label=lab, zorder=4)

    ax_a.set_xlim(1, 128)
    ax_a.set_ylim(-4.6, 1.35)
    ax_a.set_xticks([1, 32, 64, 96, 128])
    ax_a.set_xlabel("Held-out evaluation episode index ($N = 128$ across 4 regimes)")
    ax_a.set_ylabel(r"Episode gain $\Delta R_e$ vs. Bilinear")
    ax_a.set_title("(a) Per-episode trajectory & 16-episode rolling median", loc="left", pad=15, fontweight="bold")

    # Shared figure-level legend cleanly OUTSIDE above row 0
    h_a, l_a = ax_a.get_legend_handles_labels()
    fig.legend(
        h_a, l_a, loc="upper center", bbox_to_anchor=(0.535, 0.992),
        ncol=6, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=7.6, handlelength=1.8, columnspacing=1.1,
    )

    # Panel (b): Cumulative running convergence & 95% empirical bootstrap CI funnel
    ax_b.axhline(0.0, color=OKABE["blue"], lw=1.2, ls="-", zorder=2)
    funnel_methods = [
        ("ACI-Conformal", OKABE["sky"], "ACI"),
        ("Additive-UA", OKABE["green"], "Add-UA"),
        ("Static-Margin", OKABE["slate"], "Margin"),
        ("CE-Forecast-Only", OKABE["orange"], "CE-Only"),
        ("Static-Uniform", OKABE["vermillion"], "Static"),
    ]
    label_y_targets = {
        "ACI-Conformal": 0.44,
        "Additive-UA": 0.16,
        "Static-Margin": -0.20,
        "CE-Forecast-Only": -0.66,
        "Static-Uniform": -1.27,
    }
    for m_name, col, short_tag in funnel_methods:
        sub = df_cum[df_cum["method"] == m_name].sort_values("ep_idx")
        x = sub["ep_idx"].to_numpy(dtype=float)
        y = sub["cum_delta_r"].to_numpy(dtype=float)
        lo = sub["cum_ci_lo"].to_numpy(dtype=float)
        hi = sub["cum_ci_hi"].to_numpy(dtype=float)
        ax_b.fill_between(x, lo, hi, color=col, alpha=0.14, zorder=1)
        ax_b.plot(x, y, color=col, lw=1.55, zorder=3)
        end_y = float(y[-1])
        ax_b.scatter([128.0], [end_y], color=col, s=22, zorder=4)
        ty = label_y_targets[m_name]
        ax_b.annotate(
            f"{short_tag} ({end_y:+.3f})", xy=(128.0, end_y), xytext=(138.0, ty),
            fontsize=7.3, color=col, fontweight="bold", va="center", ha="left",
            arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, shrinkA=1.5, shrinkB=4.0, color=col, lw=0.8),
        )

    ax_b.set_xlim(1, 196)
    ax_b.set_ylim(-1.55, 0.65)
    ax_b.set_xticks([1, 32, 64, 96, 128])
    ax_b.set_xlabel("Cumulative episodes processed ($b = 1\\ldots 128$)")
    ax_b.set_ylabel(r"Cumulative mean $\Delta R_b$ (95% CI)")
    ax_b.set_title("(b) Cumulative utility convergence & 95% CI funnel", loc="left", pad=6, fontweight="bold")

    # Panel (c): Tail overload norm ECDF across 128 episodes (uses top shared legend; zero box inside axes!)
    ecdf_methods = [
        ("Bilinear-ICUA", OKABE["blue"], "-", "Bilinear-ICUA"),
        ("ACI-Conformal", OKABE["sky"], "-", "ACI-Conformal"),
        ("Additive-UA", OKABE["green"], "--", "Additive-UA"),
        ("Static-Margin", OKABE["slate"], "-.", "Static-Margin"),
        ("CE-Forecast-Only", OKABE["orange"], ":", "CE-Forecast-Only"),
        ("Static-Uniform", OKABE["vermillion"], "-", "Static-Uniform"),
    ]
    max_ex = 0.0
    mean_map = {}
    for m_name, col, ls, _ in ecdf_methods:
        vals = np.sort(df_ep[df_ep["method"] == m_name]["excess_norm"].to_numpy(dtype=float))
        max_ex = max(max_ex, float(vals[-1]))
        mean_map[m_name] = float(vals.mean())
        ys = np.arange(1, len(vals) + 1) / float(len(vals))
        ax_c.step(vals, ys, where="post", color=col, lw=1.5, ls=ls, zorder=3)

    ax_c.axhline(0.95, color="#475569", lw=0.9, ls="--", zorder=2)
    ax_c.text(0.25, 0.90, "95th percentile", ha="left", fontsize=7.5, color="#475569")
    # Clean callout pointing directly to high-load tail separation without covering curves
    ax_c.annotate(
        f"Static-Uniform tail\n(mean={mean_map['Static-Uniform']:.2f} vs. Bilinear {mean_map['Bilinear-ICUA']:.2f})",
        xy=(6.35, 0.81), xytext=(2.85, 0.42),
        fontsize=7.3, color=OKABE["vermillion"], fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, shrinkA=1.5, shrinkB=3.0, color=OKABE["vermillion"], lw=0.85),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.6),
    )
    ax_c.set_xlim(-0.15, max_ex * 1.04)
    ax_c.set_ylim(0.0, 1.04)
    ax_c.set_xlabel("Episode mean overload norm $\\bar{e}_e$")
    ax_c.set_ylabel("Empirical CDF across 128 episodes")
    ax_c.set_title("(c) Tail overload ECDF across 128 held-out episodes", loc="left", pad=6, fontweight="bold")

    out_pdf = FIG_DIR / "fig3.pdf"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    sync_pdf(out_pdf, "fig3.pdf")
    return out_pdf


def build_fig4() -> Path:
    df_hist = pd.read_csv(RES_DIR / "forecaster_train_val_history.csv")
    df_5g = pd.read_csv(RES_DIR / "real_5g_online_step_adaptation.csv")
    df_ep = pd.read_csv(RES_DIR / "synthetic_per_episode.csv")
    if df_hist.empty or df_5g.empty or df_ep.empty:
        raise RuntimeError("Missing required P02 data for fig4")

    fig = plt.figure(figsize=(W_FULL, 5.75))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.095, right=0.985, top=0.855, bottom=0.085,
        hspace=0.72, wspace=0.26,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_axes(ax)

    # Panel (a): Synthetic 80-epoch MLPRegressor convergence (8 seeds)
    syn = df_hist[df_hist["domain"] == "synthetic"]
    grp_syn = syn.groupby("epoch")
    ep_x = np.sort(syn["epoch"].unique())
    for col_name, col, ls, lab in [
        ("train_mse", OKABE["blue"], "--", "MLP Train"),
        ("val_mse", OKABE["green"], "-", "MLP In-Domain Val"),
        ("shift_val_mse", OKABE["vermillion"], "-", "MLP OOD-Shift Val"),
    ]:
        med = grp_syn[col_name].median().to_numpy()
        q25 = grp_syn[col_name].quantile(0.25).to_numpy()
        q75 = grp_syn[col_name].quantile(0.75).to_numpy()
        ax_a.fill_between(ep_x, q25, q75, color=col, alpha=0.16, zorder=1)
        ax_a.plot(ep_x, med, color=col, ls=ls, lw=1.55, label=lab, zorder=3)

    bil_ref = float(syn[syn["epoch"] == 80]["bil_ridge_val_mse"].median())
    ax_a.axhline(bil_ref, color=OKABE["ink"], lw=1.1, ls=":", label=f"Bilinear Ridge ({bil_ref:.3f})", zorder=2)
    ax_a.set_yscale("log")
    ax_a.set_yticks([1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax_a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_a.set_xlim(1, 80)
    ax_a.set_xlabel("Training epoch (8 synthetic seeds)")
    ax_a.set_ylabel("Forecast MSE (log scale)")
    ax_a.set_title("(a) Synthetic MLP training vs. OOD shift", loc="left", pad=28, fontweight="bold")
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=6.9, handlelength=1.4, columnspacing=0.9,
    )

    # Panel (b): Real Irish 5G 80-epoch validation MSE across 32 routes
    r5g = df_hist[df_hist["domain"] == "real_5g"]
    reg_styles = [
        ("Mixed-5G-Static", OKABE["blue"], "-", "Mixed-Static"),
        ("Mixed-5G-Driving", OKABE["green"], "--", "Mixed-Drive"),
        ("Heavy-Download-5G", OKABE["orange"], "-.", "Heavy-DL"),
        ("Static-to-Driving", OKABE["vermillion"], "-", "Static->Drive"),
    ]
    ep_5g = np.sort(r5g["epoch"].unique())
    for r_name, col, ls, lab in reg_styles:
        sub = r5g[r5g["regime"] == r_name].groupby("epoch")["val_mse"]
        med = sub.median().to_numpy()
        q25 = sub.quantile(0.25).to_numpy()
        q75 = sub.quantile(0.75).to_numpy()
        ax_b.fill_between(ep_5g, q25, q75, color=col, alpha=0.12, zorder=1)
        ax_b.plot(ep_5g, med, color=col, ls=ls, lw=1.45, label=lab, zorder=3)

    r5_ridge = float(r5g[r5g["epoch"] == 80]["bil_ridge_val_mse"].median())
    ax_b.axhline(r5_ridge, color=OKABE["ink"], lw=1.1, ls=":", label=f"Ridge ({r5_ridge:.0f})", zorder=2)
    ax_b.set_yscale("log")
    ax_b.set_yticks([1e0, 1e1, 1e2, 1e3, 1e4])
    ax_b.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.set_xlim(1, 80)
    ax_b.set_xlabel("Training epoch (32 Irish 5G routes)")
    ax_b.set_ylabel("5G validation MSE (log scale)")
    ax_b.set_title("(b) Real 5G per-route MLP generalization", loc="left", pad=28, fontweight="bold")
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=6.6, handlelength=1.2, columnspacing=0.65,
    )

    # Panel (c): Scenario Utility vs Overload Cell Fraction across 128 raw episodes
    scen_markers = [
        ("domain_shift", "o", OKABE["blue"], "Domain Shift"),
        ("mobility_burst", "s", OKABE["orange"], "Mobility Burst"),
        ("low_radio", "^", OKABE["vermillion"], "Low Radio"),
        ("independent_wave", "D", OKABE["green"], "Indep. Wave"),
    ]
    bil_ep = df_ep[df_ep["method"] == "Bilinear-ICUA"]
    sta_ep = df_ep[df_ep["method"] == "Static-Uniform"]
    for s_name, mk, col, lab in scen_markers:
        bsub = bil_ep[bil_ep["scenario"] == s_name]
        ssub = sta_ep[sta_ep["scenario"] == s_name]
        ax_c.scatter(bsub["v_cell"], bsub["utility"], marker=mk, s=16, color=col, alpha=0.55, edgecolors="none", label=lab, zorder=3)
        bx, by = float(bsub["v_cell"].mean()), float(bsub["utility"].mean())
        sx, sy = float(ssub["v_cell"].mean()), float(ssub["utility"].mean())
        ax_c.scatter([bx], [by], marker=mk, s=52, color=col, edgecolors=OKABE["ink"], linewidths=0.9, zorder=5)
        ax_c.scatter([sx], [sy], marker=mk, s=36, color="white", edgecolors=col, linewidths=1.1, zorder=4)
        arrow = FancyArrowPatch((sx, sy), (bx, by), arrowstyle="-|>", mutation_scale=9.0, shrinkA=3.0, shrinkB=3.5, color=col, lw=1.1, alpha=0.9, zorder=4)
        ax_c.add_patch(arrow)

    ax_c.set_xlim(-0.04, 1.04)
    ax_c.set_xlabel(r"Overloaded-cell fraction $V^{\mathrm{cell}}$ (Static $\to$ Bilinear)")
    ax_c.set_ylabel("Episode utility $U$")
    ax_c.set_title("(c) Regime-conditioned utility vs. overload trade-off", loc="left", pad=34, fontweight="bold")
    ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=6.9, handlelength=1.2, columnspacing=0.9,
    )

    # Panel (d): Online step-by-step 5G per-route coverage adaptation (steps 115..238)
    step_methods = [
        ("Bilinear-ICUA", OKABE["blue"], "-"),
        ("ACI-Conformal", OKABE["sky"], "--"),
        ("CVaR-Stochastic", OKABE["green"], "-."),
        ("CE-Forecast-Only", OKABE["orange"], ":"),
    ]
    t_x = np.sort(df_5g["step_t"].unique())
    for m_name, col, ls in step_methods:
        sub = df_5g[df_5g["method"] == m_name].groupby("step_t")["step_cov_agg"]
        mean_c = sub.mean().to_numpy()
        se_c = sub.std(ddof=1).to_numpy() / np.sqrt(32.0)
        ax_d.fill_between(t_x, np.clip(mean_c - 1.96 * se_c, 0, 1.02), np.clip(mean_c + 1.96 * se_c, 0, 1.02), color=col, alpha=0.14, zorder=1)
        ax_d.plot(t_x, mean_c, color=col, ls=ls, lw=1.55, label=f"{m_name} ({float(mean_c.mean()):.3f})", zorder=3)

    ax_d.axhline(0.90, color="#475569", lw=0.9, ls="--", label="90% target", zorder=2)
    ax_d.set_xlim(float(t_x.min()), float(t_x.max()))
    ax_d.set_ylim(0.55, 1.03)
    ax_d.set_xlabel("Online 5G routing step $t$ (124 held-out steps, 32 routes)")
    ax_d.set_ylabel("Joint conformal coverage")
    ax_d.set_title("(d) Real 5G online step-by-step adaptation", loc="left", pad=36, fontweight="bold")
    ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=6.4, handlelength=1.25, columnspacing=0.6,
    )

    out_pdf = FIG_DIR / "fig4.pdf"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    sync_pdf(out_pdf, "fig4.pdf")
    return out_pdf


def delete_obsolete_fig5() -> None:
    for p in [
        OVERLEAF_DIR / "fig5.pdf",
        PAPER_ROOT / "paper" / "fig5.pdf",
        FIG_DIR / "fig5.pdf",
        PAPER_ROOT / "figures_studio" / "fig5.pdf",
    ]:
        if p.exists():
            p.unlink()


def main() -> None:
    configure_style()
    p3 = build_fig3()
    p4 = build_fig4()
    delete_obsolete_fig5()
    print(f"Regenerated P02 {p3.name} & {p4.name} with outside legends & NullFormatter")


if __name__ == "__main__":
    main()
