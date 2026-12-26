"""End-to-end pipeline: clean, validate, train, predict, score, plot, and build PDF report."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from freight_rate.config import (
    DECEMBER_PREDICTIONS_PATH,
    FIGURE_DIR,
    OUTPUT_DIR,
    REPORT_PDF_PATH,
    ROOT,
    SCORER_DIR,
    VALIDATION_PREDICTIONS_PATH,
)
from freight_rate.data import city_coordinates, clean, daily_market, december_frame, load_raw
from freight_rate.evaluate import (
    adversarial_validation,
    cold_start_city_test,
    default_candidates,
    run_backtest,
)
from freight_rate.model import FreightRateModel, flag_label_outliers
from freight_rate.plots import (
    plot_backtest_comparison,
    plot_data_quality,
    plot_diagnostics,
    plot_temporal_structure,
)
from freight_rate.report import build_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full Freight Rate Prediction ML pipeline.")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip 4-fold backtest and validation suite.")
    parser.add_argument("--skip-report", action="store_true", help="Skip diagnostic figure and PDF report generation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Random seeds for final ensemble.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading and cleaning datasets...", flush=True)
    train_raw, val_raw, template, dec_raw = load_raw()
    coords = city_coordinates(train_raw, val_raw)
    daily = daily_market(train_raw, val_raw)
    train = clean(train_raw, daily)
    val = clean(val_raw, daily)
    dec = clean(december_frame(dec_raw, coords, daily), daily)

    tr_cities = set(train_raw["pickup"]) | set(train_raw["delivery"])
    va_cities = set(val_raw["pickup"]) | set(val_raw["delivery"])
    unseen_cities = sorted(va_cities - tr_cities)
    unseen_val_rows = int((val_raw["pickup"].isin(unseen_cities) | val_raw["delivery"].isin(unseen_cities)).sum())
    print(
        f"      Train: {len(train):,} rows ({train['date'].min().date()}..{train['date'].max().date()}); "
        f"Val: {len(val):,} rows ({len(unseen_cities)} unseen cities, {unseen_val_rows:,} rows).",
        flush=True,
    )

    print("[2/7] Running 5-fold OOF corrupted-label screen...", flush=True)
    outlier_mask, oof_abs_resid = flag_label_outliers(train, return_residuals=True)
    clean_mask = ~outlier_mask
    print(
        f"      Flagged {int(outlier_mask.sum()):,} corrupted labels ({100*outlier_mask.mean():.2f}%); "
        f"{int(clean_mask.sum()):,} clean loads retained.",
        flush=True,
    )

    backtest_path = OUTPUT_DIR / "backtest_results.csv"
    cold_start_path = OUTPUT_DIR / "cold_start_results.csv"
    adv_path = OUTPUT_DIR / "adversarial_validation.json"

    if not args.skip_backtest:
        print("[3/7] Running 4-fold expanding-window temporal backtests...", flush=True)
        candidates = default_candidates()
        backtest_df = run_backtest(train, candidates, clean_mask)
        backtest_df.to_csv(backtest_path, index=False)
        clean_bt = backtest_df[backtest_df["labels"] == "clean"]
        print("\n      Mean 4-fold backtest metrics (clean labels):", flush=True)
        print(
            clean_bt.groupby("model", sort=False)[["MAE", "RMSE", "MAPE_%", "MedianAPE_%", "Bias_%"]]
            .mean()
            .round(3)
            .to_string(),
            flush=True,
        )

        print("\n[4/7] Running cold-start city holdout & adversarial validation...", flush=True)
        cs_df = cold_start_city_test(train, clean_mask, n_cities=8, repeats=3)
        cs_df.to_csv(cold_start_path, index=False)
        print(
            f"      Cold-start (8 cities x 3 repeats): MAE=${cs_df['MAE'].mean():.2f}, "
            f"MAPE={cs_df['MAPE_%'].mean():.2f}%, Bias={cs_df['Bias_%'].mean():+.2f}%",
            flush=True,
        )

        adv_full = adversarial_validation(train, val, include_market_index=True)
        adv_nomi = adversarial_validation(train, val, include_market_index=False)
        adv_payload = {
            "auc_with_market_index": adv_full["auc"],
            "auc_static_load_only": adv_nomi["auc"],
            "top_feature": str(adv_full["importance"].index[0]),
            "top_feature_share": float(adv_full["importance"].iloc[0]),
            "importance_with_mi": adv_full["importance"].round(5).to_dict(),
        }
        adv_path.write_text(json.dumps(adv_payload, indent=2))
        print(
            f"      Adversarial validation AUC: {adv_full['auc']:.3f} (with market_index; "
            f"top={adv_payload['top_feature']} at {100*adv_payload['top_feature_share']:.1f}%), "
            f"{adv_nomi['auc']:.3f} (static load features only).",
            flush=True,
        )
    else:
        print("[3-4/7] Skipping backtest suite (--skip-backtest).", flush=True)
        backtest_df = pd.read_csv(backtest_path) if backtest_path.is_file() else None
        cs_df = pd.read_csv(cold_start_path) if cold_start_path.is_file() else None
        adv_payload = json.loads(adv_path.read_text()) if adv_path.is_file() else None

    print(f"\n[5/7] Training final {len(args.seeds)}-seed ensemble on all clean development data...", flush=True)
    final_model = FreightRateModel(seeds=tuple(args.seeds), level_mode="unified").fit(
        train, precomputed_outlier_mask=outlier_mask
    )
    slope_t = float(final_model.level_model_.params["t"])
    beta_mi = float(final_model.level_model_.params["mi"])
    print(
        f"      Stage-2 parameters: beta_mi={beta_mi:.4f}, daily trend={slope_t:.6f} ({365*slope_t*100:+.2f}%/yr).",
        flush=True,
    )

    print("[6/7] Generating validation & December predictions and running score.py...", flush=True)
    val_preds = final_model.predict(val)
    pred_map = pd.Series(val_preds, index=val["load_id"].astype(str))
    val_out = pd.DataFrame(
        {
            "load_id": template["load_id"].astype(str),
            "predicted_rate": np.round(template["load_id"].astype(str).map(pred_map).to_numpy(dtype=float), 2),
        }
    )
    val_out.to_csv(VALIDATION_PREDICTIONS_PATH, index=False)

    dec_preds = final_model.predict(dec)
    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)
    dec_out.to_csv(DECEMBER_PREDICTIONS_PATH, index=False)

    scorer_cmd = [
        sys.executable,
        str(ROOT / "score.py"),
        "--predictions",
        str(VALIDATION_PREDICTIONS_PATH),
        "--december-predictions",
        str(DECEMBER_PREDICTIONS_PATH),
        "--output-dir",
        str(SCORER_DIR),
    ]
    proc = subprocess.run(scorer_cmd, check=True, capture_output=True, text=True)
    for line in proc.stdout.strip().splitlines():
        print(f"      [score.py] {line}", flush=True)

    if not args.skip_report:
        if backtest_df is None or cs_df is None or adv_payload is None:
            raise RuntimeError("Backtest artifacts are required to build the report. Run without --skip-backtest.")
        print("[7/7] Generating diagnostic figures and PDF report...", flush=True)
        plot_data_quality(train, val, oof_abs_resid, FIGURE_DIR)
        plot_temporal_structure(final_model, FIGURE_DIR)
        plot_backtest_comparison(backtest_df, FIGURE_DIR)
        plot_diagnostics(final_model, train.loc[clean_mask], val, val_preds, FIGURE_DIR)

        clean_bt = backtest_df[backtest_df["labels"] == "clean"]
        model_order = list(dict.fromkeys(clean_bt["model"]))
        final_name = model_order[-1]
        bt_summary = []
        for m_name in model_order:
            g = clean_bt[clean_bt["model"] == m_name]
            bt_summary.append(
                {
                    "model": m_name,
                    "MAE": float(g["MAE"].mean()),
                    "RMSE": float(g["RMSE"].mean()),
                    "MAPE_%": float(g["MAPE_%"].mean()),
                    "MedianAPE_%": float(g["MedianAPE_%"].mean()),
                    "Bias_%": float(g["Bias_%"].mean()),
                    "is_final": m_name == final_name,
                }
            )
        final_per_fold = (
            clean_bt[clean_bt["model"] == final_name][
                ["fold", "train_window", "MAE", "RMSE", "MAPE_%", "MedianAPE_%", "Bias_%"]
            ]
            .to_dict(orient="records")
        )
        qs_row = next((r for r in bt_summary if "quote_signal" in r["model"]), bt_summary[0])
        dec_idx_min = int(np.argmin(dec_preds))
        dec_idx_max = int(np.argmax(dec_preds))

        summary = {
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "n_clean": int(clean_mask.sum()),
            "n_outliers": int(outlier_mask.sum()),
            "n_unseen_cities": int(len(unseen_cities)),
            "unseen_cities": unseen_cities,
            "n_unseen_val_rows": unseen_val_rows,
            "annual_drift_pct": float(365 * slope_t * 100),
            "beta_mi": beta_mi,
            "adv_auc": float(adv_payload["auc_with_market_index"]),
            "adv_auc_no_mi": float(adv_payload["auc_static_load_only"]),
            "adv_top_feature": adv_payload["top_feature"],
            "adv_top_share": float(adv_payload["top_feature_share"]),
            "final_backtest": next(r for r in bt_summary if r["is_final"]),
            "with_qs_mae": float(qs_row["MAE"]),
            "backtest_summary": bt_summary,
            "final_per_fold": final_per_fold,
            "cold_start": {
                "MAE": float(cs_df["MAE"].mean()),
                "RMSE": float(cs_df["RMSE"].mean()),
                "MAPE_%": float(cs_df["MAPE_%"].mean()),
                "MedianAPE_%": float(cs_df["MedianAPE_%"].mean()),
                "Bias_%": float(cs_df["Bias_%"].mean()),
            },
            "val_min": float(val_out["predicted_rate"].min()),
            "val_max": float(val_out["predicted_rate"].max()),
            "val_med": float(val_out["predicted_rate"].median()),
            "val_mean": float(val_out["predicted_rate"].mean()),
            "dec_min": float(dec_out["predicted_rate"].min()),
            "dec_max": float(dec_out["predicted_rate"].max()),
            "dec_mean": float(dec_out["predicted_rate"].mean()),
            "dec_min_date": str(dec_out.iloc[dec_idx_min]["date"]),
            "dec_max_date": str(dec_out.iloc[dec_idx_max]["date"]),
        }
        (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2))
        pdf_path = build_report(summary, REPORT_PDF_PATH, FIGURE_DIR, SCORER_DIR)
        print(f"      Created PDF report: {pdf_path}", flush=True)

    print("\nPipeline complete.", flush=True)


if __name__ == "__main__":
    main()
