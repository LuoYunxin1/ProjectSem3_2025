"""Descriptive statistics and time-series visualisation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import CLEAN_CSV, STATS_JSON, FIG_DIR, RANDOM_SEED

COLS = ["soil_moisture_raw", "temperature_c", "humidity_pct"]
UNITS = {"soil_moisture_raw": "ADC (0-1023)", "temperature_c": "deg C", "humidity_pct": "%"}


def main():
    df = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp"])
    stats = {}
    for c in COLS:
        s = df[c]
        stats[c] = {
            "mean": round(float(s.mean()), 3), "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3), "max": round(float(s.max()), 3),
            "median": round(float(s.median()), 3),
            "q1": round(float(s.quantile(0.25)), 3), "q3": round(float(s.quantile(0.75)), 3),
        }
    Path(STATS_JSON).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for ax, c in zip(axes, COLS):
        ax.plot(df["timestamp"], df[c], lw=0.9, alpha=0.55, label="raw")
        ax.plot(df["timestamp"], df[c + "_denoised"], lw=1.6, label="median + moving average")
        ax.set_ylabel(f"{c}\n({UNITS[c]})")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time")
    fig.suptitle("Raw and denoised sensor signals (48 h, no watering)", fontsize=12)
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "timeseries_denoising.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    corr = df[COLS].corr()
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(3), [c.replace("_", "\n") for c in COLS], fontsize=8)
    ax.set_yticks(range(3), [c.replace("_", "\n") for c in COLS], fontsize=8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation of sensor channels")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation.png", bbox_inches="tight")
    plt.close(fig)

    print("[analyze] statistics:", json.dumps(stats, ensure_ascii=False))
    print(f"[analyze] figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
