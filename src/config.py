"""Shared configuration for the Raspberry Pi humidity prediction project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"

RAW_CSV = RAW_DIR / "sensor_log.csv"
CLEAN_CSV = PROCESSED_DIR / "clean_data.csv"
SCALER_JSON = PROCESSED_DIR / "scaler_params.json"
STATS_JSON = RESULT_DIR / "descriptive_stats.json"
METRICS_JSON = RESULT_DIR / "model_metrics.json"

SAMPLE_INTERVAL_MIN = 30
STEPS_PER_DAY = 48
HISTORY_STEPS = 24          # 12 hours of history
HORIZON_STEPS = 24          # 12-hour-ahead forecast
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

for d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, RESULT_DIR):
    d.mkdir(parents=True, exist_ok=True)
