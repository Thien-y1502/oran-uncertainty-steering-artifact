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
    abl_rows = read_csv(ROOT / "experiments" / "results" / "ablation_margins.csv")
    pair_rows = read_csv(ROOT / "experiments" / "results" / "paired_contrasts.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.00))
    fig.subplots_adjust(left=0.155, right=0.985, top=0.87, bottom=0.19, wspace=0.46)

    # Panel (a): Ablation utility change relative to Bilinear
    abl_rev = list(reversed(abl_rows))
    ax1.axvline(0.0, color=OI["slate"], linestyle="--", linewidth=1.1, zorder=2)
    for i, r in enumerate(abl_rev):
        d = float(r["delta_utility"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        col = OI["orange"] if d > 0.002 else OI["blue"]
        ax1.errorbar(
            d, i,
            xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3.2,
            markersize=5.4, zorder=4
        )
        ax1.text(max(hi, d) + 0.0005, i, f"{d:+.5f}", va="center", ha="left", fontsize=8.6, color=col)

    ax1.set_yticks(range(len(abl_rev)))
    ax1.set_yticklabels([r["perturbation"] for r in abl_rev], fontsize=8.8)
    ax1.set_xlim(-0.002, 0.0178)
    ax1.set_xticks([0.0, 0.005, 0.010, 0.015])
    ax1.set_xlabel("Ablation minus Bilinear utility", fontsize=9.0)
    ax1.set_title("(a) Perturbation Sensitivity", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax1, grid="major")

    # Panel (b): Reconstructed paired excess-load magnitude difference
    pair_rev = list(reversed(pair_rows))
    ax2.axvline(0.0, color=OI["slate"], linestyle="--", linewidth=1.1, zorder=2)
    for i, r in enumerate(pair_rev):
        ex = float(r["delta_excess"])
        lo = float(r["excess_ci_low"])
        hi = float(r["excess_ci_high"])
        col = OI["vermilion"] if ex > 0 else OI["green"]
        ax2.errorbar(
            ex, i,
            xerr=[[ex - lo], [hi - ex]],
            fmt="o" if ex <= 0 else "D", color=col, ecolor=col,
            elinewidth=1.4, capsize=3.2, markersize=5.4, zorder=4
        )
        if ex < 0:
            ax2.text(hi + 0.04, i, f"\u2212{abs(ex):.4f}", va="center", ha="left", fontsize=8.6, color=col)

    add_clean_lateral_callout(
        ax2,
        text="Matched additive:\n+0.0121 excess load",
        xy=(0.0121, 5.0),
        xytext=(-0.72, 4.82),
        color=OI["vermilion"],
        side="left",
        shrinkB=6.5,
        fontsize=8.6,
    )

    ax2.set_yticks(range(len(pair_rev)))
    ax2.set_yticklabels([r["comparator"] for r in pair_rev], fontsize=8.8)
    ax2.set_xlim(-1.65, 0.25)
    ax2.set_ylim(-0.6, 5.85)
    ax2.set_xlabel("Derived excess difference (Bilinear \u2212 comp.)", fontsize=9.0)
    ax2.set_title("(b) Excess-Load Decomposition", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax2, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig5",
        overleaf_pdf=ROOT / "overleaf_package" / "fig5.pdf",
        source_csvs=[
            "experiments/results/ablation_margins.csv",
            "experiments/results/paired_contrasts.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
