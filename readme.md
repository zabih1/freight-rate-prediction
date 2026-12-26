# Freight Rate Prediction — ML Engineering Assessment

End-to-end solution for forecasting freight load rates (`posted_rate`) across **12,000** future validation loads (November–December 2025) and the 31-day fixed December lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb) from **48,000** historical loads (January–October 2025).

---

## Key Findings & Data Quality Remediation

1. **Corrupted target labels (677 rows, 1.41%):** Out-of-fold log rate-per-mile residuals expose a completely empty separation gap (`[0.20, 0.50]`) between clean loads (`|resid| < 0.20`) and corrupted labels 2–5× off (`|resid| > 0.50`). A 5-fold OOF Huber screen removes these rows prior to model fitting.
2. **Spurious regime-switching feature (`quote_signal`):** `quote_signal` tracks actual RPM at $r > +0.97$ in months 1–3, 6, and 9; flips to $r < -0.98$ in months 4–5, 7, and 10; and collapses into pure random noise ($\mu \approx 2.05$, $r \approx 0.01$ with distance, identical across equipment) in month 8 and both validation months (Nov–Dec). It is excluded completely.
3. **Negative & missing weights / missing `market_index`:** Negative weights (292 train / 145 val) are sign-flipped copies of the positive distribution (`abs(weight)` recovers identical RPM and mean weight); missing weights (300 train / 165 val) are handled natively by LightGBM alongside explicit missingness and 47,500 lb cap flags. Missing `market_index` values (374 train / 249 val) are imputed using the same-day mean (zero cross-date leakage).
4. **Cold-start validation cities (8 unseen cities, 1,447 validation loads = 12.1%):** City-level residual variance after continuous coordinates sits at the sampling noise floor (`0.0007` vs `0.0006`), so continuous lat/lon, coordinate deltas, haversine distance, and circuity generalize cleanly without raw city IDs.
5. **Decomposable temporal & market dynamics:** Within-day fixed-effects diagnostics show `log(RPM)` is **linear in `market_index`** ($\hat{\beta}_{\text{mi}} = 0.1471$), exhibits a steady secular drift (**+7.16%/yr**), and undergoes a recurring quarter-end capacity squeeze (Mar, Jun, Sep → Dec) whose amplitude differs substantially by equipment type (Flatbed peak `+8.1%`, Reefer `+5.1%`, Dry Van `+2.4%`).

---

## Validation Strategy & Results

To avoid temporal and `quote_signal` leakage from random K-Fold splits, we evaluate using a **three-pronged validation protocol**:

- **4-Fold Expanding-Window Temporal Backtest (2-month horizon):** Trains strictly on `2025-01..T` and evaluates on `T+1..T+2` (`May–Jun`, `Jul–Aug`, `Aug–Sep`, `Sep–Oct`), with all outlier screening fit strictly inside each training fold. Fold 3 (`Aug–Sep`) directly mirrors `Nov–Dec` (months 2–3 of a quarter + Month 8 pure-noise `quote_signal`).
- **Cold-Start City Holdout (3 repeats × 8 held-out cities):** Holds out all loads touching 8 random cities to mirror the 8 unseen validation cities.
- **Adversarial Validation:** 5-fold LightGBM classifier yields ROC-AUC = `0.811` with `market_index` (`72.6%` gain from seasonal `log_market_index` trough) and drops to `0.560` on static load features alone.

### Model Comparison (4-Fold Expanding Backtest, Clean Labels)

| Model / Ablation | MAE ($) | RMSE ($) | MAPE (%) | Median APE (%) | Bias (%) |
|---|---:|---:|---:|---:|---:|
| Equipment RPM Baseline | 99.97 | 136.00 | 4.44% | 3.91% | -1.64% |
| Log-Linear OLS Baseline | 88.61 | 119.54 | 3.87% | 3.50% | -2.84% |
| LGBM + `quote_signal` (Trap) | 54.39 | 83.81 | 2.42% | 1.61% | -1.47% |
| LGBM Load-Only (No Level) | 78.18 | 108.07 | 3.26% | 2.97% | -2.97% |
| LGBM Coupled MI + Trend | 54.82 | 76.89 | 2.29% | 2.10% | -1.98% |
| LGBM Decomposed + Flat Level | 69.69 | 90.49 | 2.97% | 2.89% | -2.75% |
| **Final: Decomposed LGBM + OLS** | **33.92** | **49.04** | **1.43%** | **1.22%** | **-0.05%** |

- **Cold-Start City Holdout (8 held-out cities × 3 repeats):** MAE = **$36.83**, MAPE = **1.52%**, Bias = **+0.05%**.
- **December 2025 Fixed Lane (`Lexington → Fort Wayne`, 360 mi, Dry Van, 32,000 lb):** Ranges from **$829.73** (2025-12-01) to **$876.31** (2025-12-31), mean **$851.27** (`$2.36/mi`).

---

## Model Architecture

$$\log\!\left(\frac{\text{posted\_rate}}{\text{distance}}\right) = f_{\text{LGBM}}(\text{static load \& geo features}) + g_{\text{OLS}}(\text{market\_index},\; \text{date},\; \text{equipment})$$

- **Stage 1 (`f_LGBM`):** 5-seed LightGBM ensemble on strictly time-invariant load features (`log_distance`, `great_circle`, `circuity`, pickup/delivery coordinates & deltas, `equipment_code`, cleaned `weight` + flags). Excluding `market_index` from Stage 1 prevents greedy trees from absorbing secular trend during Jan–Jun and mis-extrapolating when `market_index` reverses in Jul–Dec.
- **Stage 2 (`g_OLS`):** Backfitted jointly (2 iterations) via OLS:
  `r ~ mi + t + C(equipment) * bs(doq_frac, df=6, lower_bound=0, upper_bound=1) + C(dow)`
  using normalized day-of-quarter `doq_frac ∈ [0, 1]` to align 90/91/92-day quarters cleanly without spline knot boundary errors.

---

## Repository Layout

```text
.
├── data/
│   ├── train-test.csv                      # 48,000 labeled dev loads (Jan–Oct 2025)
│   ├── validation.csv                      # 12,000 unlabeled validation loads (Nov–Dec 2025)
│   ├── validation-predictions-template.csv # Template for validation_predictions.csv
│   ├── december-chart-inputs.csv           # Raw 31-day December chart template
│   └── december_chart_inputs.csv           # Filled 31-day December predictions
├── freight_rate/
│   ├── config.py                           # Paths, thresholds, and constants
│   ├── data.py                             # Loading, cleaning, coordinate & daily lookups
│   ├── features.py                         # Static load features & calendar/market features
│   ├── model.py                            # OOF outlier screen & two-stage FreightRateModel
│   ├── evaluate.py                         # Temporal backtests, cold-start & adversarial tests
│   ├── plots.py                            # Diagnostic matplotlib figures
│   └── report.py                           # ReportLab PDF report builder
├── tests/
│   └── test_pipeline.py                    # Unit tests for cleaning, features & spline bounds
├── outputs/                                # Backtest CSVs, adversarial JSON & run summary
├── reports/
│   ├── figures/                            # Diagnostic charts embedded in the report
│   └── freight_rate_report.pdf             # Full assessment PDF report (incl. December chart)
├── scorer_results/
│   └── candidate_december.png              # Official December chart produced by score.py
├── validation_predictions.csv              # Final 12,000 validation predictions
├── run.py                                  # End-to-end training, validation & reporting CLI
├── score.py                                # Provided Spotter validation & chart generator
└── requirements.txt                        # Python dependencies
```

---

## Setup & Run Instructions

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Run Unit Tests

```bash
pytest tests/ -q
```

### 3. Run the Full Pipeline (Validation, Training, Predictions, Scorer & PDF Report)

```bash
python run.py
```

- Fast mode (skip 4-fold backtest suite and reuse cached `outputs/*.csv` to refit final model, predictions, chart, and report):
  ```bash
  python run.py --skip-backtest
  ```

### 4. Run the Provided Scorer Directly

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Expected output:

```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
Final validation metrics are calculated by Spotter after submission.
```
