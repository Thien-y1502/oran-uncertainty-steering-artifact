#!/usr/bin/env python3
"""Lightweight CPU reproducibility & scikit-learn verification for Paper #02:
Interaction-Conditioned Uncertainty-Aware Traffic Steering for Open RAN.

Dependencies: Python standard library + numpy, scipy, scikit-learn, matplotlib.
Zero PyTorch, zero GPU, zero internet access required.

Fail-closed guarantees:
  1. Loads the archived real Irish 5G trace (q1_upgrade/results/real_5g_r2d1_trace.csv)
     and 32-route benchmark summary (q1_upgrade/results/real_5g_summary.csv).
  2. Runs a strictly causal low-rank Bilinear TruncatedSVD + sklearn.linear_model.Ridge
     forecaster alongside matched Additive Ridge and MLPRegressor baselines directly
     on the real Irish 5G trace (zero temporal leakage).
  3. Runs Online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) directly
     on the TruncatedSVD + Ridge residuals and verifies archived real-5G metrics.
  4. Saves crisp CPU verification figures and summary JSON into outputs_cpu/.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "q1_upgrade" / "results"
OUT_DIR = REPO_ROOT / "outputs_cpu"

TRACE_CSV = RESULTS_DIR / "real_5g_r2d1_trace.csv"
SUMMARY_CSV = RESULTS_DIR / "real_5g_summary.csv"
REGIME_CSV = RESULTS_DIR / "real_5g_by_regime.csv"

REQUIRED_TRACE_COLS = {
    "step",
    "time_s",
    "demand_mbps",
    "cap_total_mbps",
    "dhat_mbps",
    "aci_upper_mbps",
    "alpha_t",
    "excess_bil_mbps",
    "excess_aci_mbps",
}
REQUIRED_SUMMARY_COLS = {
    "method",
    "mean_utility",
    "v_any",
    "mean_excess_norm",
    "cov_agg",
    "burst_excess_norm",
}


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived artifact missing: {path}")
    return path


def load_csv_strict(path: Path, required_cols: set[str]) -> list[dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        missing = required_cols.difference(reader.fieldnames)
        if missing:
            raise KeyError(f"Missing columns in {path.name}: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"CSV has zero data rows: {path}")
    return rows


class SklearnBilinearSVDRidge:
    """Low-rank gated bilinear forecaster using TruncatedSVD + sklearn Ridge."""

    def __init__(self, rank: int = 4, alpha: float = 20.0) -> None:
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.h_mean_: np.ndarray | None = None
        self.c_mean_: np.ndarray | None = None
        self.svd_h_: TruncatedSVD | None = None
        self.svd_c_: TruncatedSVD | None = None
        self.ridge_: object | None = None

    def _phi(self, H: np.ndarray, C: np.ndarray) -> np.ndarray:
        if self.svd_h_ is None or self.svd_c_ is None or self.h_mean_ is None or self.c_mean_ is None:
            raise RuntimeError("SklearnBilinearSVDRidge called before fit().")
        Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-6)
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-6)
        Uh = self.svd_h_.transform(Hn - self.h_mean_)
        Vc = self.svd_c_.transform(Cn - self.c_mean_)
        z = Uh * Vc
        gate = 1.0 / (1.0 + np.exp(-np.clip(np.mean(np.hstack([H, C]), axis=1, keepdims=True), -15.0, 15.0)))
        return np.hstack([H, C, gate * z])

    def fit(self, H: np.ndarray, C: np.ndarray, y: np.ndarray) -> "SklearnBilinearSVDRidge":
        Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-6)
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-6)
        self.h_mean_ = Hn.mean(axis=0, keepdims=True)
        self.c_mean_ = Cn.mean(axis=0, keepdims=True)
        r = max(1, min(self.rank, H.shape[1] - 1, C.shape[1] - 1))
        self.svd_h_ = TruncatedSVD(n_components=r, random_state=42).fit(Hn - self.h_mean_)
        self.svd_c_ = TruncatedSVD(n_components=r, random_state=42).fit(Cn - self.c_mean_)
        self.ridge_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(self._phi(H, C), y)
        return self

    def predict(self, H: np.ndarray, C: np.ndarray) -> np.ndarray:
        if self.ridge_ is None:
            raise RuntimeError("SklearnBilinearSVDRidge called before fit().")
        raw = np.maximum(0.1, self.ridge_.predict(self._phi(H, C)))
        # Match 0.25*last_observed + 0.75*model blend from run_real_5g_and_modern_baselines.py
        return np.maximum(0.1, 0.25 * H[:, -1] + 0.75 * raw)


def build_causal_trace_features(
    demand: np.ndarray,
    cap_total: np.ndarray,
    window: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal lag history H_t and context C_t predicting demand[t+1]."""
    H_list, C_list, y_list, idx_list = [], [], [], []
    for t in range(window, len(demand) - 1):
        h = demand[t - window : t]
        cap_win = cap_total[t - window : t]
        c = np.array(
            [
                cap_total[t],
                float(np.mean(cap_win)),
                float(np.std(h)),
                float(demand[t] - demand[t - 1]),
                float(demand[t] / max(cap_total[t], 1e-6)),
                float(np.max(h)),
            ],
            dtype=float,
        )
        H_list.append(h)
        C_list.append(c)
        y_list.append(float(demand[t + 1]))
        idx_list.append(t + 1)
    return (
        np.asarray(H_list, dtype=float),
        np.asarray(C_list, dtype=float),
        np.asarray(y_list, dtype=float),
        np.asarray(idx_list, dtype=int),
    )


def run_online_aci(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    alpha_target: float = 0.05,
    gamma_aci: float = 0.05,
    window_len: int = 40,
) -> dict[str, np.ndarray | float]:
    """Strictly causal Online Adaptive Conformal Inference (Gibbs & Candes 2021)."""
    err_hist = list((y_cal - pred_cal).astype(float))
    alpha_t = float(alpha_target)

    uppers = np.zeros(len(y_test), dtype=float)
    alphas = np.zeros(len(y_test), dtype=float)
    covered = np.zeros(len(y_test), dtype=float)

    for i in range(len(y_test)):
        recent = np.asarray(err_hist[-window_len:], dtype=float)
        q_level = float(np.clip(1.0 - alpha_t, 0.50, 0.995))
        q_hat = float(np.quantile(recent, q_level))
        upper_i = float(max(pred_test[i], pred_test[i] + max(0.0, q_hat)))

        uppers[i] = upper_i
        alphas[i] = alpha_t
        miss = 1.0 if float(y_test[i]) > upper_i else 0.0
        covered[i] = 1.0 - miss

        # Strictly causal post-observation update
        err_hist.append(float(y_test[i] - pred_test[i]))
        alpha_t = float(np.clip(alpha_t + gamma_aci * (alpha_target - miss), 0.005, 0.50))

    return {
        "upper": uppers,
        "alpha_t": alphas,
        "empirical_coverage": float(np.mean(covered)),
        "mean_margin_mbps": float(np.mean(uppers - pred_test)),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load real Irish 5G trace and 32-route summary (fail-closed)
    trace_rows = load_csv_strict(TRACE_CSV, REQUIRED_TRACE_COLS)
    summary_rows = load_csv_strict(SUMMARY_CSV, REQUIRED_SUMMARY_COLS)
    _ = load_csv_strict(REGIME_CSV, {"regime", "method", "mean_utility", "v_any"})

    time_s = np.array([float(r["time_s"]) for r in trace_rows], dtype=float)
    demand = np.array([float(r["demand_mbps"]) for r in trace_rows], dtype=float)
    cap_total = np.array([float(r["cap_total_mbps"]) for r in trace_rows], dtype=float)
    arch_aci_upper = np.array([float(r["aci_upper_mbps"]) for r in trace_rows], dtype=float)
    arch_ex_bil = np.array([float(r["excess_bil_mbps"]) for r in trace_rows], dtype=float)
    arch_ex_aci = np.array([float(r["excess_aci_mbps"]) for r in trace_rows], dtype=float)

    if len(demand) != 124:
        raise AssertionError(f"Expected 124 real Irish 5G trace steps, found {len(demand)}")

    # Verify archived 32-route summary numbers
    summary_by_method = {r["method"]: r for r in summary_rows}
    for m in ("Bilinear-ICUA", "Additive-UA", "ACI-Conformal", "CVaR-Stochastic", "EWMA-Cap-Heuristic"):
        if m not in summary_by_method:
            raise KeyError(f"Missing expected method {m!r} in {SUMMARY_CSV.name}")

    u_bil = float(summary_by_method["Bilinear-ICUA"]["mean_utility"])
    u_aci = float(summary_by_method["ACI-Conformal"]["mean_utility"])
    v_bil = float(summary_by_method["Bilinear-ICUA"]["v_any"])
    v_aci = float(summary_by_method["ACI-Conformal"]["v_any"])
    if not (u_aci > u_bil and v_aci < v_bil):
        raise AssertionError("Archived real 5G summary violated expected ACI vs Bilinear-ICUA ordering.")

    # 2. Strictly chronological Train / Cal / Test on real Irish 5G r2d1 trace
    H, C, y, target_idx = build_causal_trace_features(demand, cap_total, window=8)
    n_tot = len(y)  # 115 causal transitions
    n_train = 45
    n_cal = 20
    tr_sl = slice(0, n_train)
    cal_sl = slice(n_train, n_train + n_cal)
    te_sl = slice(n_train + n_cal, n_tot)

    # Fit Low-Rank Bilinear TruncatedSVD + Ridge
    bil_model = SklearnBilinearSVDRidge(rank=4, alpha=20.0).fit(H[tr_sl], C[tr_sl], y[tr_sl])
    pred_bil_cal = bil_model.predict(H[cal_sl], C[cal_sl])
    pred_bil_te = bil_model.predict(H[te_sl], C[te_sl])

    # Fit Matched Additive Ridge
    X_add_tr = np.hstack([H[tr_sl], C[tr_sl]])
    X_add_te = np.hstack([H[te_sl], C[te_sl]])
    add_model = make_pipeline(StandardScaler(), Ridge(alpha=20.0)).fit(X_add_tr, y[tr_sl])
    pred_add_te = np.maximum(0.1, 0.25 * H[te_sl, -1] + 0.75 * np.maximum(0.1, add_model.predict(X_add_te)))

    # Fit Non-linear CPU MLPRegressor challenger
    mlp_model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(16,), solver="adam", learning_rate_init=0.01, alpha=5.0, max_iter=3000, tol=1e-2, random_state=42),
    ).fit(X_add_tr, y[tr_sl])
    pred_mlp_te = np.maximum(0.1, mlp_model.predict(X_add_te))

    # 3. Run Online ACI conformal bound directly on Bilinear TruncatedSVD + Ridge residuals
    aci_out = run_online_aci(
        y_cal=y[cal_sl],
        pred_cal=pred_bil_cal,
        y_test=y[te_sl],
        pred_test=pred_bil_te,
        alpha_target=0.05,
        gamma_aci=0.05,
        window_len=40,
    )
    arch_trace_cov = float(np.mean(demand <= arch_aci_upper))

    forecast_metrics = {
        "bilinear_svd_ridge_mae_mbps": round(float(mean_absolute_error(y[te_sl], pred_bil_te)), 4),
        "bilinear_svd_ridge_rmse_mbps": round(float(root_mean_squared_error(y[te_sl], pred_bil_te)), 4),
        "additive_ridge_mae_mbps": round(float(mean_absolute_error(y[te_sl], pred_add_te)), 4),
        "additive_ridge_rmse_mbps": round(float(root_mean_squared_error(y[te_sl], pred_add_te)), 4),
        "mlp_regressor_mae_mbps": round(float(mean_absolute_error(y[te_sl], pred_mlp_te)), 4),
        "mlp_regressor_rmse_mbps": round(float(root_mean_squared_error(y[te_sl], pred_mlp_te)), 4),
        "online_aci_empirical_coverage": round(float(aci_out["empirical_coverage"]), 4),
        "online_aci_mean_margin_mbps": round(float(aci_out["mean_margin_mbps"]), 4),
        "archived_r2d1_aci_coverage": round(arch_trace_cov, 4),
        "archived_r2d1_excess_bil_sum_mbps": round(float(np.sum(arch_ex_bil)), 3),
        "archived_r2d1_excess_aci_sum_mbps": round(float(np.sum(arch_ex_aci)), 3),
    }

    # 4. Render crisp 3-panel CPU verification figure
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.8,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), dpi=220)
    t_test = time_s[target_idx[te_sl]]

    # Panel A: Real Irish 5G trace + Bilinear TruncatedSVD-Ridge + Online ACI envelope
    ax = axes[0]
    ax.plot(t_test, y[te_sl], color="#222222", lw=1.4, label="Real 5G Demand")
    ax.plot(t_test, cap_total[target_idx[te_sl]], color="#009E73", ls="--", lw=1.2, label="Cluster Capacity")
    ax.plot(t_test, pred_bil_te, color="#0072B2", lw=1.4, label="SVD+Ridge Forecast")
    ax.fill_between(
        t_test,
        pred_bil_te,
        aci_out["upper"],
        color="#56B4E9",
        alpha=0.30,
        label=f"Online ACI Upper (cov={aci_out['empirical_coverage']:.2f})",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Aggregate Traffic (Mbps)")
    ax.set_title("(a) Irish 5G r2d1: SVD+Ridge + Online ACI")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Online ACI adaptive alpha_t and cumulative overload excess on r2d1
    ax = axes[1]
    cum_bil = np.cumsum(arch_ex_bil)
    cum_aci = np.cumsum(arch_ex_aci)
    ax.plot(time_s, cum_bil, color="#D55E00", lw=1.7, label=f"Bilinear-ICUA ({cum_bil[-1]:.1f} Mbps)")
    ax.plot(time_s, cum_aci, color="#0072B2", lw=1.7, label=f"ACI-Conformal ({cum_aci[-1]:.1f} Mbps)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cumulative Overload Excess (Mbps)")
    ax.set_title("(b) Real 5G r2d1 Cumulative Excess & ACI")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    ax2 = ax.twinx()
    ax2.plot(t_test, aci_out["alpha_t"], color="#CC79A7", ls=":", lw=1.4, label="ACI alpha_t")
    ax2.set_ylabel(r"Adaptive $\alpha_t$", color="#CC79A7")
    ax2.tick_params(axis="y", labelcolor="#CC79A7")
    ax2.spines["top"].set_visible(False)

    # Panel C: 32-route Irish 5G benchmark summary (Utility vs Violation Rate)
    ax = axes[2]
    methods = [r["method"] for r in summary_rows]
    utils = [float(r["mean_utility"]) for r in summary_rows]
    v_anys = [100.0 * float(r["v_any"]) for r in summary_rows]
    colors = [
        "#0072B2" if m == "ACI-Conformal"
        else "#D55E00" if m == "Bilinear-ICUA"
        else "#009E73" if m in ("CVaR-Stochastic", "EWMA-Cap-Heuristic")
        else "#666666"
        for m in methods
    ]
    ax.scatter(v_anys, utils, c=colors, s=55, zorder=4, edgecolors="white", linewidths=0.7)
    offsets = {
        "Bilinear-ICUA": (-62, -2),
        "Additive-UA": (-55, 3),
        "ACI-Conformal": (-6, -18),
        "CVaR-Stochastic": (8, 1),
        "CE-Forecast-Only": (7, -3),
        "Static-Margin": (-22, 8),
        "EWMA-Cap-Heuristic": (-2, 10),
        "Static-Uniform": (-56, -11),
    }
    for m, xv, yv in zip(methods, v_anys, utils):
        dx, dy = offsets[m]
        ax.annotate(m, (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=6.9)
    ax.set_ylim(7.00, 11.95)
    ax.set_xlim(21.0, 51.0)
    ax.set_xlabel("Any-Cell Overload Violation Rate (%)")
    ax.set_ylabel("Mean Steering Utility (32 Real 5G Routes)")
    ax.set_title("(c) 32-Route Real 5G Trade-off Frontier")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    png_path = OUT_DIR / "oran_5g_sklearn_repro.png"
    pdf_path = OUT_DIR / "oran_5g_sklearn_repro.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    report = {
        "paper": "02_Interaction-Conditioned_Uncertainty-Aware",
        "trace_steps_verified": len(demand),
        "n_methods_verified": len(summary_rows),
        "archived_real_5g_key_metrics": {
            "Bilinear-ICUA_utility": round(u_bil, 4),
            "ACI-Conformal_utility": round(u_aci, 4),
            "Bilinear-ICUA_v_any": round(v_bil, 4),
            "ACI-Conformal_v_any": round(v_aci, 4),
        },
        "sklearn_real_5g_r2d1_pipeline": forecast_metrics,
        "outputs": [str(png_path.relative_to(REPO_ROOT)), str(pdf_path.relative_to(REPO_ROOT))],
        "runtime_seconds": round(elapsed, 3),
    }
    json_path = OUT_DIR / "cpu_repro_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[PASS] Paper #02 O-RAN CPU scikit-learn verification complete in {elapsed:.2f}s")
    print(f"  Real 5G r2d1 (TruncatedSVD+Ridge): MAE={forecast_metrics['bilinear_svd_ridge_mae_mbps']:.3f} Mbps | "
          f"Online ACI coverage={forecast_metrics['online_aci_empirical_coverage']:.3f}")
    print(f"  32-route archived summary: Bilinear-ICUA U={u_bil:.3f} (v_any={v_bil:.3f}) -> "
          f"ACI-Conformal U={u_aci:.3f} (v_any={v_aci:.3f})")
    print(f"  Outputs: {png_path.name}, {pdf_path.name}, {json_path.name}")


if __name__ == "__main__":
    main()
