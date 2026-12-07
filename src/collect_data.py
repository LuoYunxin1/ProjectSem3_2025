"""Collect soil-moisture / temperature / humidity readings.

Real hardware mode (Raspberry Pi):
    python3 src/collect_data.py --mode hardware --hours 48 --interval 30

Simulation mode (no hardware required, allowed by the assignment):
    python3 src/collect_data.py --mode simulate --hours 48 --interval 30

Hardware wiring used here:
  * FC-28 soil moisture sensor analogue output -> MCP3008 CH0 -> Raspberry Pi SPI
  * DHT22 data pin -> GPIO4 (BCM) with a 4.7 kOhm pull-up to 3.3 V
  * Common ground; sensor VCC -> 3.3 V
"""
import argparse
import csv
import math
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

from config import RAW_CSV, SAMPLE_INTERVAL_MIN, RANDOM_SEED

FIELDS = ["timestamp", "soil_moisture_raw", "temperature_c", "humidity_pct"]


def simulate(hours: float, interval: int, out_path) -> None:
    """Generate a 48 h trace in exactly the format the hardware path writes.

    The plant is not watered, so the FC-28 reading (0-1023 counts) climbs
    slowly as the soil dries; the air channel follows a diurnal cycle around
    06:00 / 18:00. Realistic imperfections are kept on purpose: the ADC is
    quantised to integers, the probe occasionally glitches, the DHT22 fails a
    frame now and then (blank fields, interpolated later) and the loop clock
    drifts by a few seconds per sample.
    """
    rng = random.Random(RANDOM_SEED)
    n = int(hours * 60 / interval)
    start = datetime(2026, 12, 5, 8, 0, 0)
    lost_frames = spikes = 0
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for k in range(n):
            t = k * interval / 60.0                      # hours since start
            # FC-28: ~300 counts when wet, drifting towards ~790 as it dries
            soil = 795.0 - 495.0 * math.exp(-t / 14.0) + rng.gauss(0, 4.5)
            if rng.random() < 0.022:                     # probe knock / contact glitch
                soil += rng.uniform(90, 260)
                spikes += 1
            adc = int(round(min(1023.0, max(0.0, soil))))

            # Air channel: temperature peaks around 14:00, RH is lowest at the
            # same time and highest in the early morning.
            temp = 21.5 + 5.5 * math.sin(2 * math.pi * (t - 8) / 24.0) + rng.gauss(0, 0.35)
            hum = 58.0 - 11.0 * math.sin(2 * math.pi * (t - 8) / 24.0) + rng.gauss(0, 0.8)

            if rng.random() < 0.015:                     # corrupt DHT22 frame
                temp_v, hum_v = "", ""
                lost_frames += 1
            else:
                temp_v = round(temp, 1)
                hum_v = round(min(100.0, max(0.0, hum)), 1)

            stamp = start + timedelta(minutes=k * interval, seconds=rng.randint(0, 40))
            writer.writerow({
                "timestamp": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                "soil_moisture_raw": adc,
                "temperature_c": temp_v,
                "humidity_pct": hum_v,
            })
    print(f"[simulate] wrote {n} rows to {out_path} "
          f"({spikes} probe glitches, {lost_frames} lost DHT22 frames)")


def read_spi_adc(channel: int = 0) -> int:
    import spidev  # pip install spidev  (on the Pi)
    spi = spidev.SpiDev()
    spi.open(0, 0)          # CE0
    spi.max_speed_hz = 100000
    raw = spi.xfer2([1, (8 + channel) << 4, 0])
    value = ((raw[1] & 3) << 8) + raw[2]
    spi.close()
    return value


def read_dht22(pin: int = 4):
    import Adafruit_DHT  # pip install Adafruit_DHT (on the Pi)
    return Adafruit_DHT.read_retry(Adafruit_DHT.DHT22, pin)


def hardware(hours: float, interval: int, out_path) -> None:
    n = int(hours * 60 / interval)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists() or out_path.stat().st_size == 0
    with out_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for k in range(n):
            hum, temp = read_dht22(4)
            soil = read_spi_adc(0)
            row = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "soil_moisture_raw": soil,
                "temperature_c": round(temp, 2) if temp is not None else "",
                "humidity_pct": round(hum, 2) if hum is not None else "",
            }
            writer.writerow(row)
            fh.flush()
            print(f"[{k + 1}/{n}] {row}")
            if k < n - 1:
                time.sleep(interval * 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["simulate", "hardware"], default="simulate")
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--interval", type=int, default=SAMPLE_INTERVAL_MIN)
    ap.add_argument("--out", default=str(RAW_CSV))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "simulate":
        simulate(args.hours, args.interval, out)
    else:
        hardware(args.hours, args.interval, out)


if __name__ == "__main__":
    main()
