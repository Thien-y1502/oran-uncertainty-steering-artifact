from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    apply_style(preset="ieee_journal")
    rows = read_csv(ROOT / "experiments" / "results" / "coverage_by_scenario.csv")
    rows_rev = list(reversed(rows))

    fig, ax = plt.subplots(figsize=(3.55, 2.55))
    fig.subplots_adjust(left=0.33, right=0.96, top=0.86, bottom=0.22)

    y = list(range(len(rows_rev)))
    covs = [float(r["same_time_coverage"]) for r in rows_rev]
    colors = [OI["vermilion"] if c < 0.90 else OI["blue"] for c in covs]

    ax.barh(y, covs, height=0.55, color=colors, edgecolor="none", zorder=3)
    for i, c in enumerate(covs):
        ax.text(c - 0.004, i, f"{c:.4f}", va="center", ha="right", fontsize=8.8, color="white", fontweight="bold")

    ax.axvline(0.99, color=OI["vermilion"], linestyle="--", linewidth=1.3, zorder=4)
    ortho_callout(
        ax,
        text="Nominal rule\n(0.99 quantile)",
        xy=(0.99, 1.75),
        xytext=(0.962, 0.22),
        color=OI["vermilion"],
        mode="vh",
        fontsize=8.6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([r["scenario"] for r in rows_rev], fontsize=8.8)
    ax.set_xlim(0.84, 1.012)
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
