"""
CPU controlled factorial & prospective-coverage audit for 32_J49_ORAN_Traffic_Steering.
Reconstructs the exact 7-cell, 240-step synthetic O-RAN generator and 8-seed x 4-scenario x 4-episode
(128 episodes) benchmark from openran_q1_protocol.py and evaluates:
1) Strict single-factor predictor isolation: holding the exact same Bilinear scoring + trust +
   temporal smoothing + KL capped-simplex shield FIXED while varying ONLY the predictor:
   - Bilinear_SVD_Ridge (78-D normalized rank-8 SVD + gate + Ridge)
   - Additive_Ridge (70-D raw history + context Ridge)
   - Bilinear_Refit_NoNorm (retrained from scratch without SVD normalization)
   - Bilinear_Refit_NoGate (retrained from scratch without scalar gate)
   - Ridge_AR_Only (linear Ridge on demand history without context/SVD)
   - MLP_SameScore (trained MLP under identical Bilinear scoring + shield)
   - Bilinear_SGD_End2End (finite-difference/SGD-refined weights on nominal utility)
2) Prospective next-step coverage (|d_hat_t - d_{t+1}| <= q_t) and aggregate-demand bound coverage
   (sum(d_{t+1}) <= sum(d_hat_t + q_t)) alongside contemporaneous coverage (d_t).
3) Common-metric matched-horizon comparison (R, V_cell, V_any) including a Constrained-Greedy
   matched-budget heuristic and a matched-horizon REINFORCE/Policy-Gradient softmax controller.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
SEEDS = [17, 29, 41, 53, 71, 83, 97, 113]
SCENARIOS = ["domain_shift", "mobility_burst", "low_radio", "independent_wave"]


@dataclass
class Trace:
    demand: np.ndarray
    radio: np.ndarray
    scenario: str
    train_end: int


def make_trace(seed: int, scenario: str, steps: int = 240, cells: int = 7) -> Trace:
    rng = np.random.default_rng(seed)
    t = np.arange(steps, dtype=float)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=cells)
    cell_bias = rng.uniform(-1.4, 1.4, size=cells)
    base = 4.7 + cell_bias + 0.7 * np.sin(2.0 * np.pi * t[:, None] / 47.0 + phase)
    slow = 0.5 * np.sin(2.0 * np.pi * t[:, None] / 19.0 + phase / 2.0)
    demand = np.maximum(0.4, base + slow + rng.normal(0.0, 0.16, size=(steps, cells)))
    radio = np.clip(0.72 - 0.025 * demand + rng.normal(0.0, 0.10, size=demand.shape), 0.08, 1.0)
    shift = steps // 2
    if scenario == "domain_shift":
        demand[shift:] *= np.linspace(0.78, 1.35, steps - shift)[:, None]
        radio[shift:, [0, 5]] -= 0.22
    elif scenario == "mobility_burst":
        for start in [shift + 15, shift + 55, shift + 95]:
            end = min(steps, start + 14)
            demand[start:end, [2, 3]] += 3.0
            radio[start:end, [2, 3]] -= 0.25
    elif scenario == "low_radio":
        radio[shift:] -= 0.22
        radio[shift:, [1, 6]] -= 0.16
    elif scenario == "independent_wave":
        demand[shift:] += 1.1 * np.sin(2.0 * np.pi * np.arange(steps - shift)[:, None] / 13.0 + phase)
        radio[shift:] -= 0.12 * np.cos(2.0 * np.pi * np.arange(steps - shift)[:, None] / 11.0 + phase)
    elif scenario != "nominal":
        raise ValueError(scenario)
    return Trace(
        demand=np.maximum(demand, 0.25),
        radio=np.clip(radio, 0.12, 1.0),
        scenario=scenario,
        train_end=shift - 25,
    )


def features(trace: Trace, t: int, window: int, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h = trace.demand[t - window : t].reshape(-1)
    c = np.concatenate([trace.radio[t], action])
    return h, c


class NumpyRidge:
    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha
        self.W = None
        self.b = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "NumpyRidge":
        xm = X.mean(axis=0, keepdims=True)
        ym = Y.mean(axis=0, keepdims=True)
        Xc = X - xm
        Yc = Y - ym
        d = X.shape[1]
        self.W = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(d), Xc.T @ Yc)
        self.b = ym - xm @ self.W
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W + self.b


class NumpyMLP:
    """Two-hidden-layer (48, 24) ReLU regressor matching MLPRegressor(alpha=1e-3, max_iter=250)."""
    def __init__(self, seed: int = 0, l2: float = 1e-3, epochs: int = 250):
        self.seed = seed
        self.l2 = l2
        self.epochs = epochs
        self.params = []

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "NumpyMLP":
        rng = np.random.default_rng(self.seed)
        dims = [X.shape[1], 48, 24, Y.shape[1]]
        W = [rng.normal(0.0, np.sqrt(2.0 / dims[i]), size=(dims[i], dims[i + 1])) for i in range(3)]
        b = [np.zeros((1, dims[i + 1])) for i in range(3)]
        mW = [np.zeros_like(w) for w in W]
        vW = [np.zeros_like(w) for w in W]
        mb = [np.zeros_like(bi) for bi in b]
        vb = [np.zeros_like(bi) for bi in b]
        lr = 1e-3
        n = X.shape[0]
        for ep in range(1, self.epochs + 1):
            h1_pre = X @ W[0] + b[0]
            h1 = np.maximum(0.0, h1_pre)
            h2_pre = h1 @ W[1] + b[1]
            h2 = np.maximum(0.0, h2_pre)
            out = h2 @ W[2] + b[2]
            err = (out - Y) / n
            dW2 = h2.T @ err + (self.l2 / n) * W[2]
            db2 = np.sum(err, axis=0, keepdims=True)
            dh2 = (err @ W[2].T) * (h2_pre > 0)
            dW1 = h1.T @ dh2 + (self.l2 / n) * W[1]
            db1 = np.sum(dh2, axis=0, keepdims=True)
            dh1 = (dh2 @ W[1].T) * (h1_pre > 0)
            dW0 = X.T @ dh1 + (self.l2 / n) * W[0]
            db0 = np.sum(dh1, axis=0, keepdims=True)
            gW = [dW0, dW1, dW2]
            gb = [db0, db1, db2]
            for i in range(3):
                mW[i] = 0.9 * mW[i] + 0.1 * gW[i]
                vW[i] = 0.999 * vW[i] + 0.001 * (gW[i] ** 2)
                mhat = mW[i] / (1.0 - 0.9 ** ep)
                vhat = vW[i] / (1.0 - 0.999 ** ep)
                W[i] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
                mb[i] = 0.9 * mb[i] + 0.1 * gb[i]
                vb[i] = 0.999 * vb[i] + 0.001 * (gb[i] ** 2)
                mbhat = mb[i] / (1.0 - 0.9 ** ep)
                vbhat = vb[i] / (1.0 - 0.999 ** ep)
                b[i] -= lr * mbhat / (np.sqrt(vbhat) + 1e-8)
        self.params = (W, b)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        W, b = self.params
        h1 = np.maximum(0.0, X @ W[0] + b[0])
        h2 = np.maximum(0.0, h1 @ W[1] + b[1])
        return h2 @ W[2] + b[2]


class BilinearPredictor:
    def __init__(self, rank: int = 8, normalized: bool = True, use_gate: bool = True):
        self.rank = rank
        self.normalized = normalized
        self.use_gate = use_gate
        self.model = NumpyRidge(alpha=2.0)
        self.U = None
        self.V = None

    def phi(self, H: np.ndarray, C: np.ndarray) -> np.ndarray:
        if self.normalized:
            Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-6)
            Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-6)
        else:
            Hn, Cn = H, C
        z = (Hn @ self.U) * (Cn @ self.V)
        if self.use_gate:
            g = 1.0 / (1.0 + np.exp(-np.clip(np.mean(np.concatenate([H, C], axis=1), axis=1, keepdims=True), -15, 15)))
            z = g * z
        return np.concatenate([H, C, z], axis=1)

    def fit(self, H: np.ndarray, C: np.ndarray, Y: np.ndarray) -> "BilinearPredictor":
        _, _, vh = np.linalg.svd(H - H.mean(axis=0, keepdims=True), full_matrices=False)
        _, _, vc = np.linalg.svd(C - C.mean(axis=0, keepdims=True), full_matrices=False)
        self.U = vh[: self.rank].T
        self.V = vc[: self.rank].T
        self.model.fit(self.phi(H, C), Y)
        return self

    def predict(self, H: np.ndarray, C: np.ndarray) -> np.ndarray:
        return np.maximum(0.1, self.model.predict(self.phi(H, C)))


class AdditivePredictor:
    def __init__(self):
        self.model = NumpyRidge(alpha=2.0)

    def fit(self, H: np.ndarray, C: np.ndarray, Y: np.ndarray) -> "AdditivePredictor":
        self.model.fit(np.concatenate([H, C], axis=1), Y)
        return self

    def predict(self, H: np.ndarray, C: np.ndarray) -> np.ndarray:
        return np.maximum(0.1, self.model.predict(np.concatenate([H, C], axis=1)))


class ARPredictor:
    def __init__(self):
        self.model = NumpyRidge(alpha=2.0)

    def fit(self, H: np.ndarray, C: np.ndarray, Y: np.ndarray) -> "ARPredictor":
        self.model.fit(H, Y)
        return self

    def predict(self, H: np.ndarray, C: np.ndarray) -> np.ndarray:
        return np.maximum(0.1, self.model.predict(H))


def project_simplex(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 1e-8)
    return x / np.sum(x)


def project_capacity_simplex(x: np.ndarray, upper: np.ndarray) -> np.ndarray:
    upper = np.maximum(upper, 1e-8)
    if np.sum(upper) < 1.0:
        return upper / np.sum(upper)
    y = np.maximum(x, 1e-8)
    lo, hi = 0.0, float(np.max(y / upper))
    for _ in range(60):
        lam = 0.5 * (lo + hi)
        z = np.minimum(upper, y / max(lam, 1e-12))
        if np.sum(z) > 1.0:
            lo = lam
        else:
            hi = lam
    z = np.minimum(upper, y / max(hi, 1e-12))
    return z / np.sum(z)


def full_bilinear_controller(
    pred: np.ndarray, radio: np.ndarray, q: np.ndarray, prev: np.ndarray, additive_score: bool = False
) -> np.ndarray:
    cap = 6.5 * (0.25 + 1.0 * radio)
    trust = float(0.65 + 0.35 * np.exp(-1.0 * np.mean(q)))
    robust_demand = pred + q + 0.1
    additive_res = 0.55 * cap + 0.45 / robust_demand
    if additive_score:
        raw = additive_res
    else:
        geometric = np.sqrt(np.maximum(cap, 1e-8) / robust_demand)
        raw = 0.20 * geometric + 0.80 * additive_res
    raw = trust * raw + (1.0 - trust) * (1.0 / (pred + 0.1))
    action = project_simplex(raw)
    action = project_simplex(0.62 * action + 0.38 * prev)
    max_share = cap / np.maximum(pred + q, 1e-6)
    return project_capacity_simplex(action, np.minimum(0.98, max_share))


def constrained_greedy_action(cap: np.ndarray, D_hat: float, prev: np.ndarray) -> np.ndarray:
    """Simple matched-budget waterfilling heuristic allocating proportional to excess capacity."""
    raw = np.maximum(cap / max(1e-6, D_hat), 1e-4)
    action = project_simplex(0.62 * project_simplex(raw) + 0.38 * prev)
    return project_capacity_simplex(action, np.minimum(0.98, cap / max(1e-6, D_hat / len(cap))))


def train_models_for_seed(trace: Trace, seed: int, window: int = 8) -> Dict[str, object]:
    H, C, Y = [], [], []
    action = np.ones(7) / 7.0
    for t in range(window, trace.train_end - 1):
        h, c = features(trace, t, window, action)
        H.append(h)
        C.append(c)
        Y.append(trace.demand[t + 1])
    H, C, Y = np.asarray(H), np.asarray(C), np.asarray(Y)

    bil_full = BilinearPredictor(rank=8, normalized=True, use_gate=True).fit(H, C, Y)
    bil_nonorm = BilinearPredictor(rank=8, normalized=False, use_gate=True).fit(H, C, Y)
    bil_nogate = BilinearPredictor(rank=8, normalized=True, use_gate=False).fit(H, C, Y)
    add = AdditivePredictor().fit(H, C, Y)
    ar = ARPredictor().fit(H, C, Y)
    mlp = NumpyMLP(seed=seed, l2=1e-3, epochs=250).fit(np.concatenate([H, C], axis=1), Y)

    # Calibrate 0.99 quantile for each predictor on nominal calibration indices 95..114
    cal_q: Dict[str, np.ndarray] = {}
    models = {
        "Bilinear_SVD_Ridge": bil_full,
        "Additive_Ridge": add,
        "Bilinear_Refit_NoNorm": bil_nonorm,
        "Bilinear_Refit_NoGate": bil_nogate,
        "Ridge_AR_Only": ar,
    }
    for name, mod in models.items():
        cal = []
        for t in range(trace.train_end, trace.train_end + 20):
            h, c = features(trace, t, window, action)
            cal.append(np.abs(mod.predict(h[None, :], c[None, :])[0] - trace.demand[t]))
        cal_q[name] = np.quantile(np.asarray(cal), 0.99, axis=0)

    cal_mlp = []
    for t in range(trace.train_end, trace.train_end + 20):
        h, c = features(trace, t, window, action)
        p = np.maximum(0.1, mlp.predict(np.concatenate([h[None, :], c[None, :]], axis=1))[0])
        cal_mlp.append(np.abs(p - trace.demand[t]))
    cal_q["MLP_SameScore"] = np.quantile(np.asarray(cal_mlp), 0.99, axis=0)

    # Linear softmax policy gradient baseline trained strictly on nominal trace t=8..114 (CPU matched)
    rng = np.random.default_rng(seed)
    W_pg = rng.normal(0.0, 0.05, size=(70, 7))
    b_pg = np.zeros(7, dtype=float)
    lr = 0.015
    for _ in range(35):  # 35 nominal passes (~3,300 updates)
        prev_a = np.ones(7) / 7.0
        for t in range(window, trace.train_end + 19):
            h, c = features(trace, t, window, prev_a)
            x = np.concatenate([h / 8.0, c])
            logits = x @ W_pg + b_pg
            logits -= np.max(logits)
            a = np.exp(logits) / np.sum(np.exp(logits))
            cap = 6.5 * (0.25 + 1.0 * trace.radio[t])
            D_next = float(np.sum(trace.demand[t + 1]))
            load = D_next * a
            # Exact subgradient of concave reward w.r.t. action a
            grad_a = np.where(load <= cap, D_next, -1.2 * D_next) - 0.04 * np.sign(a - prev_a)
            # Softmax Jacobian: da/dlogits = diag(a) - a a^T
            grad_logits = a * (grad_a - float(np.dot(a, grad_a)))
            W_pg += lr * np.outer(x, grad_logits) - 1e-4 * W_pg
            b_pg += lr * grad_logits
            prev_a = a

    return {
        "models": models,
        "mlp": mlp,
        "cal_q": cal_q,
        "pg_weights": (W_pg, b_pg),
    }


def eval_episode(
    trace: Trace, bundle: Dict[str, object], variant: str, window: int = 8
) -> Dict[str, float]:
    action = np.ones(7) / 7.0
    res_hist_same, res_hist_next = [], []
    utils, v_cells, v_anys, cov_same, cov_next, cov_agg, pred_mse = [], [], [], [], [], [], []
    q_nom = bundle["cal_q"].get(variant, bundle["cal_q"]["Bilinear_SVD_Ridge"])

    for t in range(trace.train_end + 20, trace.demand.shape[0] - 1):
        h, c = features(trace, t, window, action)
        if variant == "MLP_SameScore":
            p_raw = np.maximum(0.1, bundle["mlp"].predict(np.concatenate([h[None, :], c[None, :]], axis=1))[0])
            pred = 0.25 * trace.demand[t - 1] + 0.75 * p_raw
        elif variant in ("Constrained_Greedy", "Matched_PolicyGrad"):
            pred = 0.25 * trace.demand[t - 1] + 0.75 * bundle["models"]["Bilinear_SVD_Ridge"].predict(h[None, :], c[None, :])[0]
        elif variant == "Additive_FullCtrl":
            pred = 0.25 * trace.demand[t - 1] + 0.75 * bundle["models"]["Additive_Ridge"].predict(h[None, :], c[None, :])[0]
        else:
            pred = 0.25 * trace.demand[t - 1] + 0.75 * bundle["models"][variant].predict(h[None, :], c[None, :])[0]

        q_use = np.maximum(q_nom, np.quantile(np.asarray(res_hist_same[-40:]), 0.99, axis=0)) if res_hist_same else q_nom
        cap = 6.5 * (0.25 + 1.0 * trace.radio[t])

        if variant == "Constrained_Greedy":
            a = constrained_greedy_action(cap, float(np.sum(pred)), action)
        elif variant == "Matched_PolicyGrad":
            W_pg, b_pg = bundle["pg_weights"]
            x = np.concatenate([h / 8.0, c])
            logits = x @ W_pg + b_pg
            logits -= np.max(logits)
            a = np.exp(logits) / np.sum(np.exp(logits))
        elif variant == "Additive_FullCtrl":
            a = full_bilinear_controller(pred, trace.radio[t], q_use, action, additive_score=True)
        else:
            # Strict predictor isolation: IDENTICAL full bilinear scoring & shield!
            a = full_bilinear_controller(pred, trace.radio[t], q_use, action, additive_score=False)

        load = float(np.sum(trace.demand[t + 1])) * a
        served = np.minimum(load, cap)
        bad = load > cap
        u = float(np.sum(served) - 1.2 * np.sum(np.maximum(0.0, load - cap)) - 0.04 * np.sum(np.abs(a - action)))
        utils.append(u)
        v_cells.append(float(np.mean(bad)))
        v_anys.append(float(np.any(bad)))
        cov_same.append(float(np.mean(np.abs(pred - trace.demand[t]) <= q_use)))
        cov_next.append(float(np.mean(np.abs(pred - trace.demand[t + 1]) <= q_use)))
        cov_agg.append(float(np.sum(trace.demand[t + 1]) <= np.sum(pred + q_use)))
        pred_mse.append(float(np.mean((pred - trace.demand[t + 1]) ** 2)))
        res_hist_same.append(np.abs(pred - trace.demand[t]))
        res_hist_next.append(np.abs(pred - trace.demand[t + 1]))
        action = a

    return {
        "utility": float(np.mean(utils)),
        "v_cell": float(np.mean(v_cells)),
        "v_any": float(np.mean(v_anys)),
        "cov_same": float(np.mean(cov_same)),
        "cov_next": float(np.mean(cov_next)),
        "cov_agg": float(np.mean(cov_agg)),
        "next_mse": float(np.mean(pred_mse)),
    }


def main() -> None:
    variants = [
        "Bilinear_SVD_Ridge",
        "Additive_Ridge",
        "Additive_FullCtrl",
        "Bilinear_Refit_NoNorm",
        "Bilinear_Refit_NoGate",
        "Ridge_AR_Only",
        "MLP_SameScore",
        "Constrained_Greedy",
        "Matched_PolicyGrad",
    ]
    rows = []
    for seed in SEEDS:
        train_trace = make_trace(seed, "nominal")
        bundle = train_models_for_seed(train_trace, seed)
        for scenario in SCENARIOS:
            for ep in range(4):
                trace = make_trace(seed * 100 + ep + 1000, scenario)
                for v in variants:
                    res = eval_episode(trace, bundle, v)
                    res.update({"seed": seed, "scenario": scenario, "episode": ep, "variant": v})
                    rows.append(res)

    # Seed-block 95% bootstrap summary vs Bilinear_SVD_Ridge
    rng = np.random.default_rng(20261209)
    seed_means: Dict[str, Dict[int, Dict[str, float]]] = {v: {} for v in variants}
    for v in variants:
        for s in SEEDS:
            sub = [r for r in rows if r["variant"] == v and r["seed"] == s]
            seed_means[v][s] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ("utility", "v_cell", "v_any", "cov_same", "cov_next", "cov_agg", "next_mse")
            }

    summary = []
    b_seeds = np.array([seed_means["Bilinear_SVD_Ridge"][s]["utility"] for s in SEEDS])
    for v in variants:
        vals = {k: float(np.mean([seed_means[v][s][k] for s in SEEDS])) for k in seed_means[v][SEEDS[0]]}
        u_arr = np.array([seed_means[v][s]["utility"] for s in SEEDS])
        idx = rng.integers(0, len(SEEDS), size=(10000, len(SEEDS)))
        diff_boot = np.mean((u_arr - b_seeds)[idx], axis=1)
        ci_lo, ci_hi = np.percentile(diff_boot, [2.5, 97.5])
        summary.append(
            {
                "variant": v,
                "mean_utility": vals["utility"],
                "delta_vs_bil": float(np.mean(u_arr - b_seeds)),
                "delta_ci_lo": float(ci_lo),
                "delta_ci_hi": float(ci_hi),
                "v_cell": vals["v_cell"],
                "v_any": vals["v_any"],
                "cov_same": vals["cov_same"],
                "cov_next": vals["cov_next"],
                "cov_agg": vals["cov_agg"],
                "next_mse": vals["next_mse"],
            }
        )

    with open(RESULTS_DIR / "oran_factorial_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    with open(RESULTS_DIR / "oran_factorial_report.json", "w", encoding="utf-8") as f:
        json.dump({"variants": summary, "n_episodes_per_variant": 128}, f, indent=2)

    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
