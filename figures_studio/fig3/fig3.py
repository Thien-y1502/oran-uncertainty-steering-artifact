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
    util_rows = read_csv(ROOT / "experiments" / "results" / "utility_summary.csv")
    pair_rows = read_csv(ROOT / "experiments" / "results" / "paired_contrasts.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.05))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.87, bottom=0.19, wspace=0.44)

    # Panel (a): Mean utility forest
    util_rev = list(reversed(util_rows))
    y1 = list(range(len(util_rev)))
    means = [float(r["mean_utility"]) for r in util_rev]
    err_lo = [float(r["mean_utility"]) - float(r["ci_low"]) for r in util_rev]
    err_hi = [float(r["ci_high"]) - float(r["mean_utility"]) for r in util_rev]

    for i, r in enumerate(util_rev):
        m = r["method"]
        if m == "Bilinear":
            col, mk = OI["blue"], "o"
        elif m == "Matched additive":
            col, mk = OI["green"], "D"
        else:
            col, mk = OI["slate"], "s"
        ax1.errorbar(
            means[i], i,
            xerr=[[err_lo[i]], [err_hi[i]]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.4, capsize=3.2,
            markersize=5.6, zorder=4
        )
        ax1.text(
            float(r["ci_high"]) + 0.08, i, f"{means[i]:.4f}",
            va="center", ha="left", fontsize=8.6,
            fontweight="bold" if m in ("Bilinear", "Matched additive") else "normal",
            color=col
        )

    ax1.set_yticks(y1)
    ax1.set_yticklabels([r["method"] for r in util_rev], fontsize=8.8)
    ax1.set_xlim(24.7, 29.45)
    ax1.set_xlabel("Mean per-step utility (95% seed-block CI)", fontsize=9.2)
    ax1.set_title("(a) Overall Utility (128 Episodes)", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax1, grid="major")

    # Panel (b): Paired differences (Bilinear minus comparator)
    pair_rev = list(reversed(pair_rows))
    y2 = list(range(len(pair_rev)))
    ax2.axvline(0.0, color=OI["slate"], linestyle="--", linewidth=1.1, zorder=2)

    for i, r in enumerate(pair_rev):
        d = float(r["delta_utility"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        col = OI["vermilion"] if d < 0 else OI["blue"]
        ax2.errorbar(
            d, i,
            xerr=[[d - lo], [hi - d]],
            fmt="o" if d >= 0 else "D", color=col, ecolor=col,
            elinewidth=1.4, capsize=3.2, markersize=5.6, zorder=4
        )
        if d >= 0:
            ax2.text(hi + 0.08, i, f"+{d:.4f}", va="center", ha="left", fontsize=8.6, color=col)

    add_clean_lateral_callout(
        ax2,
        text="Matched additive:\n\u22120.0264 [\u22120.0279, \u22120.0248]",
        xy=(-0.0264, 5.0),
        xytext=(1.15, 5.0),
        color=OI["vermilion"],
        side="right",
        shrinkB=6.5,
        fontsize=8.6,
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["comparator"] for r in pair_rev], fontsize=8.8)
    ax2.set_xlim(-0.35, 4.55)
    ax2.set_ylim(-0.6, 5.85)
    ax2.set_xlabel("Paired difference (Bilinear \u2212 comparator)", fontsize=9.2)
    ax2.set_title("(b) Paired Seed-Block Contrasts", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax2, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig3",
        overleaf_pdf=ROOT / "overleaf_package" / "fig3.pdf",
        source_csvs=[
            "experiments/results/utility_summary.csv",
            "experiments/results/paired_contrasts.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
