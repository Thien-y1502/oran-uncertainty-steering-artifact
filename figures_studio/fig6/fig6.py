from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, export_figure, style_axes


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    apply_style(preset="ieee_journal")
    rows = read_csv(ROOT / "experiments" / "results" / "coverage_by_scenario.csv")
    rows_rev = list(reversed(rows))

    fig, ax = plt.subplots(figsize=(3.55, 2.75))
    fig.subplots_adjust(left=0.33, right=0.96, top=0.86, bottom=0.21)

    y = list(range(len(rows_rev)))
    covs = [float(r["same_time_coverage"]) for r in rows_rev]
    colors = [OI["vermilion"] if c < 0.90 else OI["blue"] for c in covs]

    ax.hlines(y, 0.85, covs, colors=colors, linewidth=2.4, alpha=0.90, zorder=3)
    ax.scatter(covs, y, color=colors, s=56, zorder=5, edgecolors="white", linewidths=0.8)
    for i, c in enumerate(covs):
        ax.text(c, i + 0.17, f"{c:.4f}", va="bottom", ha="center", fontsize=8.6, color=colors[i], fontweight="bold")

    ax.axvline(0.99, color=OI["vermilion"], linestyle="--", linewidth=1.3, zorder=4)
    add_clean_lateral_callout(
        ax,
        text="Nominal rule\n(0.99 quantile)",
        xy=(0.99, -0.05),
        xytext=(0.974, -0.05),
        color=OI["vermilion"],
        side="left",
        shrinkB=3.5,
        fontsize=8.5,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([r["scenario"] for r in rows_rev], fontsize=8.8)
    ax.set_xlim(0.845, 1.015)
    ax.set_ylim(-0.72, 3.65)
    ax.set_xticks([0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel("Same-time residual coverage ($|\\hat{d}_t - d_t| \\leq q_t$)", fontsize=8.8)
    ax.set_title("Empirical Same-Time Residual Coverage", fontsize=9.6, fontweight="bold", pad=8)
    style_axes(ax, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig6",
        overleaf_pdf=ROOT / "overleaf_package" / "fig6.pdf",
        source_csvs=["experiments/results/coverage_by_scenario.csv"],
        dpi=600,
    )


if __name__ == "__main__":
    main()
