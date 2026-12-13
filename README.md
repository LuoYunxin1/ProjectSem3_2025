# Soil Moisture and Humidity Logger (Raspberry Pi)

Semester 3 project. A Raspberry Pi reads a soil-moisture probe and a DHT22 sensor every
30 minutes, logs the readings to CSV, and a small model predicts relative humidity a few
hours ahead from the collected history.

## Hardware

| Component | Role | Connection |
|---|---|---|
| Raspberry Pi 3B / 4B | sampling and logging | — |
| FC-28 soil moisture sensor | analogue probe | AO → MCP3008 CH0 |
| MCP3008 (10-bit ADC) | analog-to-digital conversion | SPI0 (CE0), 3V3, GND |
| DHT22 | air temperature and relative humidity | GPIO4, 4.7 kΩ pull-up to 3V3 |

The FC-28 is read through its **analogue** output (AO) rather than the digital comparator
output, because the digital pin only gives a wet/dry threshold and cannot be used for
regression or sequence prediction.

Before running on the Pi, enable SPI:

```bash
sudo raspi-config          # Interface Options -> SPI -> Yes
sudo apt install python3-dev
pip install spidev Adafruit_DHT
```

## Files

```
src/collect_data.py    reads the sensors on a fixed interval and appends to CSV
src/preprocess.py      removes spikes, smooths the series and normalises it
src/analyze.py         descriptive statistics, time-series and correlation figures
src/lstm.py            small LSTM cell with backpropagation through time (NumPy only)
src/train_models.py    builds sliding windows, trains the models, prints the metrics
src/config.py          paths and experiment parameters
run_all.py             runs the four stages above in order
data/raw/              sensor log written by the acquisition script
figures/               plots produced by analyze.py and train_models.py
```

## Usage

```bash
pip install -r requirements.txt

# 1. collect (on the Pi). Use --mode simulate to generate a test log on a laptop
python src/collect_data.py --mode hardware --hours 48 --interval 30

# 2. clean and normalise
python src/preprocess.py --window 5

# 3. statistics and plots
python src/analyze.py

# 4. train and evaluate
python src/train_models.py
```

Or run all four stages at once:

```bash
python run_all.py --mode simulate
```

## Data format

`data/raw/sensor_log.csv` has one row per sample:

| Column | Unit | Notes |
|---|---|---|
| `timestamp` | — | local time, 30-minute grid |
| `soil_moisture_raw` | ADC counts (0–1023) | FC-28 reading, higher value means drier soil |
| `temperature_c` | °C | DHT22 |
| `humidity_pct` | % RH | DHT22, also the prediction target |

`preprocess.py` writes `data/processed/clean_data.csv` with the de-noised and 0–1 scaled
columns. The scaling range is fitted on the first 80 % of the rows only, so the test
portion never influences the normalisation.

## Notes

* Sampling every 30 minutes gives 48 samples per day, which is enough to see the day/night
  cycle in the humidity signal without filling the SD card.
* The DHT22 occasionally returns a corrupt frame; those rows are written with empty
  temperature/humidity fields and `preprocess.py` interpolates them.
* The resistive probe picks up the odd contact glitch (a jump of ~180 ADC counts for a
  single sample). The five-sample median filter in `preprocess.py` removes them.
* The model is deliberately small (16 hidden units) so that training finishes in a few
  seconds on the Pi itself.

## License

MIT
