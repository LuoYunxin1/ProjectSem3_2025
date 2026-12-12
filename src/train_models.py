"""Train and compare a linear-regression baseline and a lightweight LSTM.

Task: predict relative humidity (%) 12 hours ahead from the previous 12 hours
of (soil moisture, temperature, humidity). Chronological 80/20 split.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (CLEAN_CSV, METRICS_JSON, FIG_DIR, SCALER_JSON, HISTORY_STEPS,
                    HORIZON_STEPS, TRAIN_RATIO, RANDOM_SEED)
from lstm import TinyLSTM

FEATURES = ["soil_moisture_raw_norm", "temperature_c_norm", "humidity_pct_norm"]
TARGET = "humidity_pct_norm"


def build_windows(df):
    X_seq, y, times = [], [], []
    for end in range(HISTORY_STEPS, len(df) - HORIZON_STEPS + 1):
        X_seq.append(df[FEATURES].iloc[end - HISTORY_STEPS:end].values)
        y.append(df[TARGET].iloc[end + HORIZON_STEPS - 1])
        times.append(df["timestamp"].iloc[end + HORIZON_STEPS - 1])
    return np.array(X_seq), np.array(y), pd.to_datetime(times)


def linear_features(X_seq, times):
    """Baseline features: the last 8 humidity values plus current temperature and soil.

    Only information available at the moment the forecast is issued is used, so
    the baseline and the LSTM are compared on the same input information.
    """
    hum = X_seq[:, -8:, 2]
    return np.column_stack([hum, X_seq[:, -1, 0], X_seq[:, -1, 1]])


def metrics(y_true, y_pred):
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    global TIMES
    df = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp"])
    X_seq, y, TIMES = build_windows(df)
    n = len(y)
    split = int(n * TRAIN_RATIO)
    Xtr, Xte, ytr, yte = X_seq[:split], X_seq[split:], y[:split], y[split:]
    tte = TIMES[split:]
    print(f"[train] windows={n} train={split} test={n - split}")

    # --- Linear regression baseline ---
    lin = LinearRegression().fit(linear_features(Xtr, TIMES[:split]), ytr)
    lin_pred = lin.predict(linear_features(Xte, tte))
    m_lin = metrics(yte, lin_pred)

    # --- Lightweight LSTM ---
    lstm = TinyLSTM(input_dim=len(FEATURES), hidden_dim=16,
                    seed=RANDOM_SEED, lr=0.02)
    hist = []
    for epoch in range(1, 121):
        losses = [lstm.train_step(x, yy) for x, yy in zip(Xtr, ytr)]
        mse = float(np.mean(losses))
        if epoch % 20 == 0:
            hist.append((epoch, round(mse, 5)))
    lstm_pred = np.array([lstm.predict(x) for x in Xte])
    m_lst = metrics(yte, lstm_pred)

    # Denormalise back to percent for interpretable plots / metrics
    scaler = json.loads(Path(SCALER_JSON).read_text(encoding="utf-8"))
    p = scaler["humidity_pct"]
    denorm = lambda v: np.asarray(v) * (p["max"] - p["min"]) + p["min"]
    yte_pct, lin_pct, lst_pct = denorm(yte), denorm(lin_pred), denorm(lstm_pred)
    m_lin_pct = metrics(yte_pct, lin_pct)
    m_lst_pct = metrics(yte_pct, lst_pct)

    result = {
        "task": "12-hour-ahead relative humidity prediction",
        "samples_total": n, "train_windows": split, "test_windows": n - split,
        "linear_regression": m_lin_pct,
        "lstm": m_lst_pct,
        "lstm_train_loss": hist,
        "linear_coefficients": [round(float(c), 4) for c in lin.coef_],
        "linear_intercept": round(float(lin.intercept_), 4),
    }
    Path(METRICS_JSON).write_text(json.dumps(result, indent=2), encoding="utf-8")

    # ---- Figures used by the report ----
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tte, yte_pct, label="ground truth", lw=1.8, color="black")
    ax.plot(tte, lin_pct, label="linear regression", lw=1.3, alpha=0.9)
    ax.plot(tte, lst_pct, label="LSTM (16 cells)", lw=1.3, alpha=0.9)
    ax.set_ylabel("Relative humidity (%)")
    ax.set_xlabel("Forecast verification time")
    ax.set_title("12-hour-ahead forecasts vs. ground truth (test set)")
    ax.legend(loc="best")
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "forecast_comparison.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot([e for e, _ in hist], [l for _, l in hist], marker="o", ms=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE (normalised)")
    ax.set_title("LSTM training convergence")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lstm_training.png", bbox_inches="tight")
    plt.close(fig)

    print("[train] linear:", m_lin_pct)
    print("[train] LSTM   :", m_lst_pct)
    print(f"[train] metrics -> {METRICS_JSON}")


if __name__ == "__main__":
    main()
