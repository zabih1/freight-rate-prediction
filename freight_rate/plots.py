"""Publication-quality diagnostic figures for the freight rate report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURE_DIR, OUTLIER_LOG_THRESHOLD, TARGET

TEAL = "#064A56"
TEAL_LIGHT = "#2B8A9C"
AMBER = "#D97706"
CORAL = "#C84B31"
SLATE = "#455A60"
GRID = "#DCE4E6"
BG_TINT = "#F4F8F9"


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax.set_axisbelow(True)


def plot_data_quality(
    train: pd.DataFrame,
    val: pd.DataFrame,
    oof_abs_resid: np.ndarray,
    output_dir: Path = FIGURE_DIR,
) -> Path:
    """Two-panel audit: corrupted-label gap and quote_signal regime-switching trap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=180)

    # Panel A: Outlier residual gap
    clean_r = oof_abs_resid[oof_abs_resid <= OUTLIER_LOG_THRESHOLD]
    out_r = oof_abs_resid[oof_abs_resid > OUTLIER_LOG_THRESHOLD]
    bins = np.linspace(0, min(2.2, float(np.percentile(oof_abs_resid, 99.9))), 55)
    ax1.hist(clean_r, bins=bins, color=TEAL, alpha=0.85, label=f"Clean loads (n={len(clean_r):,})")
    ax1.hist(out_r, bins=bins, color=CORAL, alpha=0.90, label=f"Corrupted labels (n={len(out_r):,})")
    ax1.axvline(OUTLIER_LOG_THRESHOLD, color="#111827", linestyle="--", linewidth=1.4, label=f"Threshold = {OUTLIER_LOG_THRESHOLD:.3f}")
    ax1.axvspan(0.20, 0.50, color="#FDE68A", alpha=0.35, label="Empty separation gap [0.20, 0.50]")
    ax1.set_yscale("log")
    ax1.set_xlabel("|log(actual RPM) - OOF predicted log(RPM)|")
    ax1.set_ylabel("Load count (log scale)")
    ax1.set_title("A. Corrupted-Label Detection Gap", loc="left", fontsize=11.5, fontweight="bold", color="#102A30")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper right")
    _style_axis(ax1)

    # Panel B: quote_signal trap by month
    clean_train = train.loc[oof_abs_resid <= OUTLIER_LOG_THRESHOLD].copy()
    clean_train["rpm"] = clean_train[TARGET] / clean_train["distance"]
    clean_train["month"] = clean_train["date"].dt.month
    months = list(range(1, 13))
    corrs_rpm = []
    corrs_dist = []
    for m in range(1, 11):
        sub = clean_train[clean_train["month"] == m]
        corrs_rpm.append(sub["rpm"].corr(sub["quote_signal"]))
        corrs_dist.append(-sub["quote_signal"].corr(np.log(sub["distance"])))
    val_m = val.copy()
    val_m["month"] = val_m["date"].dt.month
    for m in (11, 12):
        sub = val_m[val_m["month"] == m]
        corrs_rpm.append(np.nan)
        corrs_dist.append(-sub["quote_signal"].corr(np.log(sub["distance"])))

    x = np.arange(1, 13)
    colors = [TEAL if c > 0.5 else (CORAL if c < -0.5 else AMBER) for c in corrs_rpm[:10]]
    ax2.bar(x[:10], corrs_rpm[:10], color=colors, width=0.62, alpha=0.88, label="Corr(RPM, quote_signal) [Train]")
    ax2.bar(x[10:], corrs_dist[10:], color=SLATE, width=0.62, alpha=0.75, hatch="//", label="-Corr(log dist, quote_signal) [Val]")
    ax2.axhline(0, color="#374151", linewidth=0.9)
    ax2.axvline(10.5, color="#6B7280", linestyle=":", linewidth=1.2)
    ax2.text(11.5, 0.72, "Validation\n(Pure Noise)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE)
    ax2.text(8.0, 0.25, "M8:\nNoise", ha="center", va="bottom", fontsize=8.0, color=AMBER, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"M{m}" for m in months], fontsize=8.8)
    ax2.set_ylim(-1.15, 1.15)
    ax2.set_ylabel("Pearson correlation")
    ax2.set_xlabel("2025 Month")
    ax2.set_title("B. Spurious 'quote_signal' Regime Flip & Collapse", loc="left", fontsize=11.5, fontweight="bold", color="#102A30")
    ax2.legend(frameon=False, fontsize=8.2, loc="lower left")
    _style_axis(ax2)

    fig.tight_layout(w_pad=2.2)
    out = output_dir / "fig1_data_quality.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_temporal_structure(
    model,
    output_dir: Path = FIGURE_DIR,
) -> Path:
    """Two-panel temporal decomposition: daily level trajectory & equipment quarter-end surge."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=180)

    dl = model.daily_level_.copy()
    # Weighted daily mean across equipment for Panel A
    daily_obs = (
        dl.groupby("date")
        .apply(lambda g: float(np.average(g["level"], weights=g["n"])), include_groups=False)
        .rename("obs_level")
    )
    all_dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    # Equipment-weighted predicted calendar level (holding market_index fixed at 1.0)
    # Center relative to Jan-1 fitted level so the y-axis shows clean % change since Jan 1.
    eq_weights = dl.groupby("equipment")["n"].sum()
    eq_weights = eq_weights / eq_weights.sum()
    pred_mix = np.zeros(len(all_dates))
    for eq, w in eq_weights.items():
        pred_mix += w * model.calendar_level(all_dates, np.full(len(all_dates), eq))
    anchor = float(pred_mix[0])
    pred_mix = pred_mix - anchor
    daily_obs = daily_obs - anchor

    ax1.scatter(daily_obs.index, 100 * daily_obs.values, s=9, color=TEAL_LIGHT, alpha=0.55, label="Observed daily calendar offset (Jan-Oct)")
    train_mask = all_dates <= pd.Timestamp("2025-10-31")
    val_mask = all_dates >= pd.Timestamp("2025-11-01")
    ax1.plot(all_dates[train_mask], 100 * pred_mix[train_mask], color=TEAL, linewidth=2.0, label="Fitted calendar level (in-sample)")
    ax1.plot(all_dates[val_mask], 100 * pred_mix[val_mask], color=CORAL, linewidth=2.2, linestyle="--", label="Extrapolated level (Nov-Dec)")
    ax1.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#FEE2E2", alpha=0.28)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax1.set_ylabel("Calendar level vs Jan 1 (%)")
    ax1.set_xlabel("2025 Date")
    ax1.set_title("A. Daily Price Level: Drift & Quarter-End Surges", loc="left", fontsize=11.5, fontweight="bold", color="#102A30")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")
    _style_axis(ax1)

    # Panel B: Quarter-end shape by equipment (evaluated over a 92-day quarter, centered at quarter start)
    q4_dates = pd.date_range("2025-10-01", "2025-12-31", freq="D")
    doq = np.arange(len(q4_dates))
    palette = {"Dry Van": TEAL, "Reefer": AMBER, "Flatbed": CORAL}
    # Subtract linear trend t * slope_t so we show pure intra-quarter shape
    slope_t = float(model.level_model_.params.get("t", 0.0))
    t_vals = (q4_dates - model.origin_).days.to_numpy(dtype=float)
    for eq in ("Flatbed", "Reefer", "Dry Van"):
        cal = pd.DataFrame(
            {
                "t": t_vals,
                "doq_frac": doq / float(len(q4_dates) - 1),
                "dow": np.zeros(len(q4_dates), dtype=int),
                "equipment": eq,
                "mi": np.ones(len(q4_dates), dtype=float),
            }
        )
        lvl = np.asarray(model.level_model_.predict(cal)) - slope_t * t_vals
        lvl = lvl - lvl[:15].mean()  # relative to first 2 weeks of quarter
        ax2.plot(doq, 100 * lvl, color=palette[eq], linewidth=2.3, label=f"{eq} (peak {100*lvl.max():+.1f}%)")
    ax2.axvline(61, color="#6B7280", linestyle=":", linewidth=1.1)
    ax2.text(62.5, ax2.get_ylim()[1] * 0.78, "Month 3 of Qtr\n(Mar/Jun/Sep/Dec)", fontsize=8.2, color=SLATE)
    ax2.set_xlabel("Day of quarter (0 = start, 91 = quarter end)")
    ax2.set_ylabel("Detrended intra-quarter lift (%)")
    ax2.set_title("B. Equipment-Specific Quarter-End Capacity Squeeze", loc="left", fontsize=11.5, fontweight="bold", color="#102A30")
    ax2.legend(frameon=False, fontsize=8.6, loc="upper left")
    _style_axis(ax2)

    fig.tight_layout(w_pad=2.2)
    out = output_dir / "fig2_temporal_structure.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_backtest_comparison(
    backtest_df: pd.DataFrame,
    output_dir: Path = FIGURE_DIR,
) -> Path:
    """Two-panel backtest chart: overall model ranking and per-fold MAPE/Bias."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = backtest_df[backtest_df["labels"] == "clean"].copy()
    summary = (
        clean.groupby("model", sort=False)[["MAE", "RMSE", "MAPE_%", "Bias_%"]]
        .mean()
        .sort_values("MAPE_%", ascending=False)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=180)

    # Panel A: Horizontal bar chart of mean MAPE (%)
    y_pos = np.arange(len(summary))
    best_model = summary.index[-1]
    bar_colors = [TEAL if m == best_model else "#94B3BA" for m in summary.index]
    bars = ax1.barh(y_pos, summary["MAPE_%"], color=bar_colors, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(summary.index, fontsize=8.8)
    ax1.set_xlabel("Mean out-of-time MAPE (%) across 4 folds")
    ax1.set_title("A. Model Comparison (2-Month Expanding Backtest)", loc="left", fontsize=11.2, fontweight="bold", color="#102A30")
    max_mape = float(summary["MAPE_%"].max())
    ax1.set_xlim(0, max_mape * 1.24)
    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax1.text(
            bar.get_width() + max_mape * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{row['MAPE_%']:.2f}% (${row['MAE']:.1f})",
            va="center",
            fontsize=8.1,
            color="#102A30",
        )
    ax1.grid(axis="x", color=GRID, linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax1.set_axisbelow(True)

    # Panel B: Per-fold MAPE for key LightGBM ablations
    folds = list(dict.fromkeys(clean["fold"]))
    x = np.arange(len(folds))
    focus_models = [m for m in clean["model"].unique() if "LGBM" in m or "Final" in m]
    line_colors = [CORAL, AMBER, TEAL_LIGHT, TEAL, "#0F766E"]
    for idx, m_name in enumerate(focus_models):
        sub = clean[clean["model"] == m_name].set_index("fold").reindex(folds)
        is_best = m_name == best_model
        ax2.plot(
            x,
            sub["MAPE_%"],
            marker="o",
            linewidth=2.4 if is_best else 1.5,
            markersize=5.5 if is_best else 4.0,
            linestyle="-" if is_best else "--",
            color=TEAL if is_best else line_colors[idx % len(line_colors)],
            label=m_name,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(folds, fontsize=8.5)
    ax2.set_ylim(1.0, 5.45)
    ax2.set_ylabel("Out-of-time MAPE (%)")
    ax2.set_xlabel("2-Month Forecast Fold")
    ax2.set_title("B. Per-Fold Generalization Across 2025", loc="left", fontsize=11.2, fontweight="bold", color="#102A30")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, fontsize=7.5, loc="upper left", ncol=1)
    _style_axis(ax2)

    fig.tight_layout(w_pad=2.2)
    out = output_dir / "fig3_backtest_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_diagnostics(
    model,
    train_clean: pd.DataFrame,
    val: pd.DataFrame,
    val_pred: np.ndarray,
    output_dir: Path = FIGURE_DIR,
) -> Path:
    """Two-panel diagnostics: gain feature importance and train vs validation RPM sanity check."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=180)

    # Panel A: Feature importance (top 12 by gain share)
    imp = model.feature_importance()
    imp_pct = (100 * imp / imp.sum()).head(12).iloc[::-1]
    ax1.barh(np.arange(len(imp_pct)), imp_pct.values, color=TEAL, alpha=0.88, height=0.65)
    ax1.set_yticks(np.arange(len(imp_pct)))
    ax1.set_yticklabels(imp_pct.index, fontsize=8.8)
    ax1.set_xlabel("Share of total LightGBM split gain (%)")
    ax1.set_title("A. Load-Stage Feature Importance (No Leakage)", loc="left", fontsize=11.2, fontweight="bold", color="#102A30")
    ax1.grid(axis="x", color=GRID, linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax1.set_axisbelow(True)

    # Panel B: RPM distribution comparison (Train actual clean vs Val predicted)
    train_rpm = (train_clean[TARGET] / train_clean["distance"]).to_numpy()
    val_rpm = val_pred / val["distance"].to_numpy()
    bins = np.linspace(1.5, 3.4, 48)
    ax2.hist(train_rpm, bins=bins, density=True, color=TEAL_LIGHT, alpha=0.45, label=f"Train clean actual (med=${np.median(train_rpm):.2f}/mi)")
    ax2.hist(val_rpm, bins=bins, density=True, histtype="step", linewidth=2.2, color=CORAL, label=f"Val predicted Nov-Dec (med=${np.median(val_rpm):.2f}/mi)")
    ax2.set_xlabel("Rate per mile ($/mi)")
    ax2.set_ylabel("Density")
    ax2.set_title("B. Validation Prediction Distribution Sanity Check", loc="left", fontsize=11.2, fontweight="bold", color="#102A30")
    ax2.legend(frameon=False, fontsize=8.4, loc="upper right")
    _style_axis(ax2)

    fig.tight_layout(w_pad=2.2)
    out = output_dir / "fig4_diagnostics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
