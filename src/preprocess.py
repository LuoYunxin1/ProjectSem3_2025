"""Denoising and min-max normalisation of the sensor trace.

Denoising: centred moving average (window 5) + median filter (window 5),
applied to all three channels. Normalisation parameters are fitted on the
training portion only, then applied to the whole series (no data leakage).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from config import RAW_CSV, CLEAN_CSV, SCALER_JSON, TRAIN_RATIO, RANDOM_SEED

COLS = ["soil_moisture_raw", "temperature_c", "humidity_pct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(RAW_CSV))
    ap.add_argument("--output", default=str(CLEAN_CSV))
    ap.add_argument("--window", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df[COLS] = df[COLS].apply(pd.to_numeric, errors="coerce")
    n_before = len(df)
    df[COLS] = df[COLS].interpolate(method="linear").bfill().ffill()
    df = df.dropna(subset=COLS).reset_index(drop=True)

    # Denoise: median filter removes spikes, moving average smooths the trend
    med = df[COLS].rolling(args.window, center=True, min_periods=1).median()
    denoised = med.rolling(args.window, center=True, min_periods=1).mean()

    split = int(len(df) * TRAIN_RATIO)
    params = {}
    for c in COLS:
        lo, hi = float(denoised[c].iloc[:split].min()), float(denoised[c].iloc[:split].max())
        span = hi - lo if hi > lo else 1.0
        params[c] = {"min": lo, "max": hi}
        df[c + "_denoised"] = denoised[c].values
        df[c + "_norm"] = (denoised[c] - lo) / span

    df.to_csv(args.output, index=False)
    Path(SCALER_JSON).write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"[preprocess] rows in={n_before} out={len(df)} window={args.window}")
    print(f"[preprocess] scaler fitted on first {split} rows -> {args.output}")


if __name__ == "__main__":
    main()
