from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
SCORER_DIR = ROOT / "scorer_results"

VALIDATION_PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
DECEMBER_PREDICTIONS_PATH = DATA_DIR / "december_chart_inputs.csv"
REPORT_PDF_PATH = REPORT_DIR / "freight_rate_report.pdf"

TARGET = "posted_rate"
RANDOM_STATE = 42

# Residual threshold (in log space) used to flag corrupted labels.
# Clean loads sit within roughly +/-20% of the model; the corrupted ones are
# 2-5x too high or too low, so log(1.5) sits in the empty gap between them.
OUTLIER_LOG_THRESHOLD = 0.405

# Weight sanity limits (lb). Values outside are treated as missing.
WEIGHT_MIN = 1_000.0
WEIGHT_MAX = 50_000.0
WEIGHT_CAP = 47_500.0  # observed hard cap in the data


def data_file(name: str) -> Path:
    """Resolve a data file accepting either the underscore or hyphen spelling.

    The README refers to e.g. ``train_test.csv`` while the shipped files use
    ``train-test.csv``; accept whichever exists.
    """
    candidates = [DATA_DIR / name, DATA_DIR / name.replace("_", "-"), DATA_DIR / name.replace("-", "_")]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"None of {', '.join(str(c) for c in candidates)} exist")
