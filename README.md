# Interaction-Conditioned Uncertainty-Aware Traffic Steering for Open Radio Access Networks

**Public Reproducibility Code, Real Commercial 5G Benchmark, Modern Risk-Aware Baselines, and Vector Figure Artifact**

This repository provides the full reproducible experimental pipelines, real-trace provenance manifests, verified result tables, and 100% vector IEEE publication figures for *Interaction-Conditioned Uncertainty-Aware Traffic Steering for Open Radio Access Networks* (Nguyen Minh Tuan and Bui Phi Hung, PTIT).

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

Run the low-rank bilinear `TruncatedSVD` + `sklearn.linear_model.Ridge` forecaster, matched `Additive` / `MLPRegressor` baselines, and strictly causal Online Adaptive Conformal Inference (ACI) directly on the archived real Irish 5G trace (`q1_upgrade/results/real_5g_r2d1_trace.csv` and `real_5g_summary.csv`), generating verification plots in `outputs_cpu/`:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

## Repository Structure

- `q1_upgrade/` — Full Q1 upgrade artifact adding real commercial 5G validation and modern conformal/CVaR baselines:
  - `q1_upgrade/code/download_real_5g_traces.py` — Zero-auth downloader and SHA-256 verifier for the public Irish 5G Production Network Dataset (Raca et al., ACM MMSys 2020, `abc729d696b5e0ba34a9c6ed35a851f2868d2b5071be5efb8a49691c23bb1a9b`).
  - `q1_upgrade/code/run_real_5g_and_modern_baselines.py` — Executes (a) 32 strictly timestamp-disjoint 7-cell real 5G routes (3,968 decisions/method across 4 regimes, zero temporal leakage) and (b) the 128-episode synthetic shift benchmark with modern matched-budget comparators (ACI-Conformal, CVaR-Stochastic exact LP, CE-Forecast-Only exact LP, Static-Margin, and EWMA-Cap-Heuristic).
  - `q1_upgrade/code/generate_all_figures.py` — Regenerates all 7 true full-width (7.16 in) pure vector PDF figures (`fig1.pdf`–`fig7.pdf`, Type 42 STIX/Times fonts, 0 embedded raster images).
  - `q1_upgrade/results/` — Verified CSV/JSON outputs and `real_trace_provenance.json`.
  - `q1_upgrade/figures/` — All 7 publication vector figures (`fig1.pdf`–`fig7.pdf`) and `figures_manifest.json`.
  - `q1_upgrade/SHA256SUMS.txt` — Cryptographic integrity manifest for all `q1_upgrade/` files.
- `experiments/` & `figures_studio/` — Original controlled 128-episode factorial isolation and baseline verification artifacts retained intact for historical traceability.
- `requirements_cpu.txt` & `run_sklearn_repro.py` — Standalone lightweight CPU verification pipeline (`numpy`, `scipy`, `scikit-learn`, `matplotlib`).
- `requirements.txt` — Full Python dependencies (`numpy`, `scipy`, `pandas`, `matplotlib`, `pymupdf`).
- `CITATION.cff` & `.zenodo.json` — Structured citation metadata.

## Reproducing the Full Q1 Upgrade

```bash
pip install -r requirements.txt
python q1_upgrade/code/download_real_5g_traces.py
python q1_upgrade/code/run_real_5g_and_modern_baselines.py
python q1_upgrade/code/generate_all_figures.py
```

## License & Provenance

Released under the [MIT License](LICENSE). Upstream commercial 5G traces are retrieved directly from `uccmisl/5Gdataset` (Raca et al., ACM MMSys 2020, DOI `10.1145/3339825.3394938`) under their original repository license and verified via SHA-256 prior to processing.
