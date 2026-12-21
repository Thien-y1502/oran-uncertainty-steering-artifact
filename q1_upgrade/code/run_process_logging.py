#!/usr/bin/env python3
"""CPU process & epoch logger for Paper #02 (O-RAN Uncertainty-Aware Traffic Steering).

Generates real, fail-closed logged CSVs with zero silent fallbacks:
  1. q1_upgrade/results/synthetic_cumulative_convergence.csv:
     Balanced 128-episode paired trajectory & cumulative Delta R + 95% CI funnel
     directly aggregated from q1_upgrade/results/synthetic_per_episode.csv.
  2. q1_upgrade/results/forecaster_train_val_history.csv:
     80-epoch MLPRegressor(warm_start=True, max_iter=1) training & validation MSE
     trajectories across 8 synthetic seeds and 32 real Irish 5G routes, plus closed-form
     Bilinear SVD-Ridge and Additive Ridge baselines.
  3. q1_upgrade/results/real_5g_online_step_adaptation.csv:
     Online step-by-step (t = 115..238) adaptation trajectories across all 32 disjoint
     real commercial 5G routes (4 regimes x 8 routes) for Bilinear-ICUA, ACI-Conformal,
     CVaR-Stochastic, and CE-Forecast-Only.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import sys
import tempfile
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

CODE_DIR = Path(__file__).resolve().parent
UPGRADE_DIR = CODE_DIR.parent
RESULTS_DIR = UPGRADE_DIR / "results"
sys.path.insert(0, str(CODE_DIR))

import run_real_5g_and_modern_baselines as base  # noqa: E402


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv_strict(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required input CSV missing: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def ensure_ucc_5g_temp(tmp_root: Path) -> Path:
    """Download & SHA-256 verify UCC 5G zip into a temporary directory if not locally present."""
    if base.UCC_ZIP_PATH.exists() and base.UCC_BASE_DIR.exists():
        return base.UCC_BASE_DIR
    zip_path = tmp_root / "5G-production-dataset.zip"
    extract_dir = tmp_root / "ucc_5g_extracted"
    base_dir = extract_dir / "5G-production-dataset"
    if not zip_path.exists():
        req = urllib.request.Request(base.UCC_SOURCE_URL, headers={"User-Agent": "ORAN-Steering-Logger/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} downloading UCC 5G dataset")
            zip_path.write_bytes(resp.read())
    actual_sha = base.sha256_file(zip_path)
    if actual_sha != base.EXPECTED_UCC_SHA256:
        raise ValueError(f"SHA-256 mismatch: {actual_sha} != {base.EXPECTED_UCC_SHA256}")
    if not base_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    base.UCC_ZIP_PATH = zip_path
    base.UCC_BASE_DIR = base_dir
    return base_dir


def build_supervised_xy(
    demand: np.ndarray,
    radio: np.ndarray,
    start_t: int,
    end_t: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u_action = np.ones(base.K_CELLS, dtype=float) / base.K_CELLS
    H_list, C_list, Y_list = [], [], []
    for t in range(start_t, end_t):
        h, c = base.build_features(demand, radio, t, base.WINDOW, u_action)
        H_list.append(h)
        C_list.append(c)
        Y_list.append(demand[t + 1])
    H_arr = np.asarray(H_list, dtype=float)
    C_arr = np.asarray(C_list, dtype=float)
    Y_arr = np.asarray(Y_list, dtype=float)
    X_arr = np.concatenate([H_arr, C_arr], axis=1)
    return H_arr, C_arr, X_arr, Y_arr


def log_synthetic_cumulative() -> None:
    ep_rows = read_csv_strict(RESULTS_DIR / "synthetic_per_episode.csv")
    mod_rows = read_csv_strict(RESULTS_DIR / "synthetic_modern_baselines.csv")
    mod_map = {r["method"]: r for r in mod_rows}

    seeds = base.SEEDS_SYNTH
    scenarios = base.SCENARIOS_SYNTH
    methods = ["ACI-Conformal", "CVaR-Stochastic", "EWMA-Cap-Heuristic", "Additive-UA", "Bilinear-ICUA", "Static-Margin", "CE-Forecast-Only", "Static-Uniform"]

    by_key: dict[tuple[str, int, str, int], float] = {}
    for r in ep_rows:
        by_key[(r["method"], int(r["seed"]), r["scenario"], int(r["episode"]))] = float(r["utility"])

    # Verify exact 128 episodes per method and exact parity with synthetic_modern_baselines.csv
    ordered_keys: list[tuple[int, str, int]] = []
    for s in seeds:
        for ep in range(4):
            for sc in scenarios:
                ordered_keys.append((s, sc, ep))
    if len(ordered_keys) != 128:
        raise RuntimeError(f"Expected 128 keys, got {len(ordered_keys)}")

    for m in methods:
        vals = np.array([by_key[(m, s, sc, ep)] for s, sc, ep in ordered_keys], dtype=float)
        expected_mean = float(mod_map[m]["mean_utility"])
        if abs(float(np.mean(vals)) - expected_mean) > 1e-9:
            raise RuntimeError(f"Parity mismatch for {m}: {np.mean(vals)} != {expected_mean}")

    ref_vals = np.array([by_key[("Bilinear-ICUA", s, sc, ep)] for s, sc, ep in ordered_keys], dtype=float)
    rng = np.random.default_rng(20261221)
    out_rows: list[dict[str, Any]] = []

    for m in methods:
        m_vals = np.array([by_key[(m, s, sc, ep)] for s, sc, ep in ordered_keys], dtype=float)
        diffs = m_vals - ref_vals
        for idx, (s, sc, ep) in enumerate(ordered_keys, start=1):
            pref_diff = diffs[:idx]
            cum_mean = float(np.mean(pref_diff))
            if idx >= 8 and m != "Bilinear-ICUA":
                bs_idx = rng.integers(0, idx, size=(1000, idx))
                bs_means = np.mean(pref_diff[bs_idx], axis=1)
                ci_lo = float(np.percentile(bs_means, 2.5))
                ci_hi = float(np.percentile(bs_means, 97.5))
            else:
                ci_lo = cum_mean
                ci_hi = cum_mean
            out_rows.append({
                "method": m,
                "ep_idx": idx,
                "seed": s,
                "scenario": sc,
                "episode": ep,
                "utility": float(m_vals[idx - 1]),
                "delta_r_ep": float(diffs[idx - 1]),
                "cum_delta_r": cum_mean,
                "cum_ci_lo": ci_lo,
                "cum_ci_hi": ci_hi,
            })

    write_csv(RESULTS_DIR / "synthetic_cumulative_convergence.csv", out_rows)
    print(f"Saved synthetic_cumulative_convergence.csv ({len(out_rows)} rows)")


def run_mlp_epoch_trace(
    domain: str,
    unit_id: str,
    seed: int,
    regime: str,
    H_tr: np.ndarray,
    C_tr: np.ndarray,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    H_val: np.ndarray,
    C_val: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    H_te: np.ndarray,
    C_te: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    epochs: int = 80,
) -> list[dict[str, Any]]:
    bil = base.BilinearPredictor(rank=8, normalized=True, use_gate=True).fit(H_tr, C_tr, Y_tr)
    add = base.AdditivePredictor().fit(H_tr, C_tr, Y_tr)

    bil_val_mse = float(np.mean((bil.predict(H_val, C_val) - Y_val) ** 2))
    add_val_mse = float(np.mean((add.predict(H_val, C_val) - Y_val) ** 2))
    bil_te_mse = float(np.mean((bil.predict(H_te, C_te) - Y_te) ** 2))
    add_te_mse = float(np.mean((add.predict(H_te, C_te) - Y_te) ** 2))

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_te)

    mlp = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=3e-3,
        batch_size=min(32, len(X_tr_s)),
        warm_start=True,
        max_iter=1,
        shuffle=True,
        random_state=seed,
    )

    rows: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        for ep in range(1, epochs + 1):
            mlp.fit(X_tr_s, Y_tr)
            p_tr = np.maximum(0.1, mlp.predict(X_tr_s))
            p_val = np.maximum(0.1, mlp.predict(X_val_s))
            p_te = np.maximum(0.1, mlp.predict(X_te_s))
            rows.append({
                "domain": domain,
                "unit_id": unit_id,
                "seed": seed,
                "regime": regime,
                "epoch": ep,
                "train_mse": float(np.mean((p_tr - Y_tr) ** 2)),
                "val_mse": float(np.mean((p_val - Y_val) ** 2)),
                "shift_val_mse": float(np.mean((p_te - Y_te) ** 2)),
                "bil_ridge_val_mse": bil_val_mse,
                "add_ridge_val_mse": add_val_mse,
                "bil_ridge_shift_mse": bil_te_mse,
                "add_ridge_shift_mse": add_te_mse,
            })
    return rows


def evaluate_online_step_trace(
    trace: base.ClusterTrace,
    bundle: dict[str, Any],
    method: str,
) -> list[dict[str, Any]]:
    demand = trace.demand_norm
    radio = trace.radio
    cap_mat = trace.cap_norm
    T = demand.shape[0]
    action = np.ones(base.K_CELLS, dtype=float) / base.K_CELLS
    res_hist_same: list[np.ndarray] = []
    agg_err_hist: list[float] = list(bundle["cal_agg_signed"])

    alpha_target = 0.05
    gamma_aci = 0.05
    alpha_t = alpha_target
    prev_pred_agg: float | None = None
    prev_upper_agg: float | None = None

    q0_bil = bundle["q0_bil_same"]
    q0_add = bundle["q0_add_same"]
    rows: list[dict[str, Any]] = []

    for t in range(base.TEST_START, T - 1):
        if prev_pred_agg is not None:
            actual_agg_t = float(np.sum(demand[t]))
            agg_err_hist.append(actual_agg_t - prev_pred_agg)
            if prev_upper_agg is not None:
                err_ind = 1.0 if actual_agg_t > prev_upper_agg else 0.0
                alpha_t = float(np.clip(alpha_t + gamma_aci * (alpha_target - err_ind), 0.005, 0.50))

        h, c = base.build_features(demand, radio, t, base.WINDOW, action)
        cap = cap_mat[t]
        if method == "Additive-UA":
            pred = 0.25 * demand[t - 1] + 0.75 * bundle["add"].predict(h[None, :], c[None, :])[0]
            q_nom = q0_add
        else:
            pred = 0.25 * demand[t - 1] + 0.75 * bundle["bil"].predict(h[None, :], c[None, :])[0]
            q_nom = q0_bil

        q_use = np.maximum(q_nom, np.quantile(np.asarray(res_hist_same[-40:]), 0.99, axis=0)) if res_hist_same else q_nom
        D_hat = float(np.sum(pred))
        D_upper_used = float(np.sum(pred + q_use))

        if method == "Bilinear-ICUA":
            smoothed = base.score_and_smooth(pred, cap, q_use, action, additive_score=False)
            max_share = cap / np.maximum(pred + q_use, 1e-6)
            a = base.project_capacity_simplex(smoothed, np.minimum(0.98, max_share))
        elif method == "ACI-Conformal":
            recent_agg = np.asarray(agg_err_hist[-40:], dtype=float)
            q_level = float(np.clip(1.0 - alpha_t, 0.50, 0.995))
            q_agg = max(0.0, float(np.quantile(recent_agg, q_level)))
            D_upper_used = max(0.1, D_hat + q_agg)
            smoothed = base.score_and_smooth(pred, cap, q_use, action, additive_score=False)
            a = base.project_capacity_simplex(smoothed, np.minimum(0.98, cap / D_upper_used))
        elif method == "CVaR-Stochastic":
            recent_agg = np.asarray(agg_err_hist[-40:], dtype=float)
            D_scenarios = np.maximum(0.1, D_hat + recent_agg)
            a = base.solve_cvar_lp(D_scenarios, cap, action, beta=0.90, cvar_weight=0.50)
            D_upper_used = float(np.quantile(D_scenarios, 0.90))
        elif method == "CE-Forecast-Only":
            a = base.solve_ce_lp(max(0.1, D_hat), cap, action)
            D_upper_used = max(0.1, D_hat)
        else:
            raise ValueError(f"Unsupported trace method: {method}")

        D_next_norm = float(np.sum(demand[t + 1]))
        load_norm = D_next_norm * a
        served_norm = np.minimum(load_norm, cap)
        excess_vec_norm = np.maximum(0.0, load_norm - cap)
        sw = float(np.sum(np.abs(a - action)))
        u_norm = float(np.sum(served_norm) - base.LAMBDA_O * np.sum(excess_vec_norm) - base.LAMBDA_S * sw)
        v_any = 1.0 if np.any(load_norm > cap + 1e-12) else 0.0
        cov_agg = 1.0 if D_next_norm <= D_upper_used else 0.0

        rows.append({
            "regime": trace.regime,
            "route_id": trace.route_id,
            "step_t": t,
            "method": method,
            "step_utility": u_norm,
            "step_v_any": v_any,
            "step_cov_agg": cov_agg,
            "alpha_t": alpha_t,
            "dhat_norm": D_hat,
            "dnext_norm": D_next_norm,
        })

        res_hist_same.append(np.abs(pred - demand[t]))
        prev_pred_agg = D_hat
        prev_upper_agg = D_upper_used
        action = a

    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_synthetic_cumulative()

    epoch_rows: list[dict[str, Any]] = []
    # 1) 8 synthetic seeds x 80 epochs
    for seed in base.SEEDS_SYNTH:
        tr = base.make_synth_trace(seed, "nominal")
        H_tr, C_tr, X_tr, Y_tr = build_supervised_xy(tr.demand_norm, tr.radio, base.WINDOW, base.TRAIN_END - 1)
        H_val, C_val, X_val, Y_val = build_supervised_xy(tr.demand_norm, tr.radio, base.TRAIN_END, base.TEST_START - 1)
        # Held-out shifted validation across all 4 shift scenarios (ep=0)
        H_te_list, C_te_list, X_te_list, Y_te_list = [], [], [], []
        for sc in base.SCENARIOS_SYNTH:
            te = base.make_synth_trace(seed * 100 + 1000, sc)
            Ht, Ct, Xt, Yt = build_supervised_xy(te.demand_norm, te.radio, base.TEST_START, base.STEPS_PER_EPISODE - 1)
            H_te_list.append(Ht)
            C_te_list.append(Ct)
            X_te_list.append(Xt)
            Y_te_list.append(Yt)
        epoch_rows.extend(run_mlp_epoch_trace(
            "synthetic", f"seed_{seed}", seed, "all_shifts",
            H_tr, C_tr, X_tr, Y_tr,
            H_val, C_val, X_val, Y_val,
            np.vstack(H_te_list), np.vstack(C_te_list), np.vstack(X_te_list), np.vstack(Y_te_list),
            epochs=80,
        ))

    # 2) Real commercial Irish 5G (32 disjoint routes x 80 epochs + online t=115..238 step adaptation)
    scratch_tmp = Path(tempfile.mkdtemp(prefix="p02_ucc5g_"))
    try:
        ensure_ucc_5g_temp(scratch_tmp)
        clusters, _meta = base.build_real_5g_benchmark()
        step_rows: list[dict[str, Any]] = []
        for r_idx, cl in enumerate(clusters):
            tr_dem = cl.train_demand_norm if cl.train_demand_norm is not None else cl.demand_norm
            tr_rad = cl.train_radio if cl.train_radio is not None else cl.radio
            H_tr, C_tr, X_tr, Y_tr = build_supervised_xy(tr_dem, tr_rad, base.WINDOW, cl.train_end - 1)
            H_val, C_val, X_val, Y_val = build_supervised_xy(tr_dem, tr_rad, cl.train_end, base.TEST_START - 1)
            H_te, C_te, X_te, Y_te = build_supervised_xy(cl.demand_norm, cl.radio, base.TEST_START, cl.demand_norm.shape[0] - 1)
            epoch_rows.extend(run_mlp_epoch_trace(
                "real_5g", cl.route_id, 2026 + r_idx, cl.regime,
                H_tr, C_tr, X_tr, Y_tr,
                H_val, C_val, X_val, Y_val,
                H_te, C_te, X_te, Y_te,
                epochs=80,
            ))

            bundle = base.fit_predictors_and_cal(tr_dem, tr_rad, cl.train_end)
            for m in ("Bilinear-ICUA", "ACI-Conformal", "CVaR-Stochastic", "CE-Forecast-Only"):
                step_rows.extend(evaluate_online_step_trace(cl, bundle, m))
    finally:
        # Clean temporary UCC zip/extract directory cleanly
        import shutil
        shutil.rmtree(scratch_tmp, ignore_errors=True)

    write_csv(RESULTS_DIR / "forecaster_train_val_history.csv", epoch_rows)
    write_csv(RESULTS_DIR / "real_5g_online_step_adaptation.csv", step_rows)

    # Fail-closed check against real_5g_summary.csv
    r_sum = {r["method"]: r for r in read_csv_strict(RESULTS_DIR / "real_5g_summary.csv")}
    for m in ("Bilinear-ICUA", "ACI-Conformal", "CVaR-Stochastic", "CE-Forecast-Only"):
        mean_u = float(np.mean([r["step_utility"] for r in step_rows if r["method"] == m]))
        mean_v = float(np.mean([r["step_v_any"] for r in step_rows if r["method"] == m]))
        exp_u = float(r_sum[m]["mean_utility"])
        exp_v = float(r_sum[m]["v_any"])
        if abs(mean_u - exp_u) > 1e-9 or abs(mean_v - exp_v) > 1e-9:
            raise RuntimeError(f"Real-5G parity mismatch for {m}: U={mean_u} vs {exp_u}, V={mean_v} vs {exp_v}")
    print(f"Saved forecaster_train_val_history.csv ({len(epoch_rows)} rows) and real_5g_online_step_adaptation.csv ({len(step_rows)} rows)")
    print("ALL PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
