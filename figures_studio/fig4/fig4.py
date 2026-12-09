from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from q1_figure_kit import OI, apply_style, export_figure, style_axes


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    apply_style(preset="ieee_journal")
    scen_rows = read_csv(ROOT / "experiments" / "results" / "scenario_utilities.csv")
    util_rows = read_csv(ROOT / "experiments" / "results" / "utility_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.25), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.145, right=0.985, top=0.88, bottom=0.18, wspace=0.34)

    # Panel (a): 7x4 Scenario heatmap
    cols = ["domain_shift", "mobility_burst", "low_radio", "independent_wave"]
    col_labels = ["Domain\nshift", "Mobility\nburst", "Low\nradio", "Indep.\nwave"]
    mat = np.array([[float(r[c]) for c in cols] for r in scen_rows])
    methods = [r["method"] for r in scen_rows]

    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=17.0, vmax=33.0)
    ax1.set_xticks(range(len(col_labels)))
    ax1.set_xticklabels(col_labels, fontsize=8.7)
    ax1.set_yticks(range(len(methods)))
    ax1.set_yticklabels(methods, fontsize=8.8)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if v >= 26.5 else "#111111"
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_col, fontsize=8.6)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8.6)
    cbar.set_label("Mean utility", fontsize=8.8)
    ax1.set_title("(a) Scenario-by-Method Mean Utility", fontsize=9.8, fontweight="bold", pad=8)

    # Panel (b): Utility vs Overload fraction scatter
    offsets = {
        "Matched additive": (-0.0014, 0.24, "right", "bottom"),
        "Bilinear": (-0.0014, -0.26, "right", "top"),
        "Static": (-0.0012, 0.16, "right", "bottom"),
        "MLP": (0.0012, -0.18, "left", "top"),
        "Robust-only": (-0.0012, 0.16, "right", "bottom"),
        "Load-aware": (0.0005, -0.26, "left", "top"),
        "Forecast-only": (0.0012, 0.14, "left", "bottom"),
    }
    for r in util_rows:
        m = r["method"]
        ov = float(r["overload_frac"])
        ut = float(r["mean_utility"])
        if m == "Bilinear":
            ax2.scatter(ov, ut, color=OI["blue"], marker="o", s=54, zorder=5, edgecolors="white", linewidths=0.7)
            col = OI["blue"]
        elif m == "Matched additive":
            ax2.scatter(ov, ut, facecolors="none", edgecolors=OI["green"], marker="D", s=115, zorder=6, linewidths=1.8)
            col = OI["green"]
        else:
            ax2.scatter(ov, ut, color=OI["slate"], marker="s", s=42, zorder=4, edgecolors="white", linewidths=0.7)
            col = OI["slate"]
        dx, dy, ha, va = offsets[m]
        ax2.text(
            ov + dx, ut + dy, m,
            fontsize=8.6, ha=ha, va=va, color=col,
            fontweight="bold" if m in ("Bilinear", "Matched additive") else "normal",
        )

    ax2.set_xlim(0.450, 0.478)
    ax2.set_ylim(24.9, 28.95)
    ax2.set_xlabel("Mean overloaded-cell fraction (lower is better)", fontsize=9.0)
    ax2.set_ylabel("Mean utility (higher is better)", fontsize=9.0)
    ax2.set_title("(b) Utility vs. Overload Trade-Off", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax2, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig4",
        overleaf_pdf=ROOT / "overleaf_package" / "fig4.pdf",
        source_csvs=[
            "experiments/results/scenario_utilities.csv",
            "experiments/results/utility_summary.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
