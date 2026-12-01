# Maharashtra Digital Climate Twin

A next-day weather forecasting system for Maharashtra, India, with an interactive Streamlit dashboard.
It predicts **maximum temperature, minimum temperature and rainfall** for every 0.1° (~10 km) land cell
from the previous 7 days of ERA5-Land reanalysis, and lets users explore forecasts by district and
taluka, run what-if scenarios, and inspect extreme events.

Academic project: a Maharashtra pilot of an "AI-powered Digital Twin of India's climate".

## Headline results

Test period 2022–2025, mean absolute error over the 5,661 land cells (lower is better).

| Method | tmax (°C) | tmin (°C) | rain (mm) |
|---|---|---|---|
| Persistence ("same as yesterday") | 0.899 | 0.667 | 3.075 |
| Single ConvLSTM | 0.834 | 0.634 | 2.759 |
| 5 averaged ConvLSTMs | 0.800 | 0.589 | 2.714 |
| Mixed ensemble | 0.769 | 0.556 | 2.553 |
| **8 averaged ResUNets (temperature)** | **0.687** | **0.506** | 2.395 |
| **Final system** (ResUNets + wide-domain rain networks) | **0.687** | **0.506** | **2.329** |

The 8 ResUNets beat persistence by 23.6 % (tmax), 24.2 % (tmin) and 22.1 % (rain).
The full story (five phases, every experiment and its numbers) is in [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md); a compact table is in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## What is in this repository

| Part | Where | Purpose |
|---|---|---|
| Dashboard | `app.py`, `dashboard/` | Streamlit app (four tabs), one folder per tab plus `common/` |
| Tools and tests | `tools/`, `tests/` | Boundary-asset builder, regression check, bundle smoke test |
| Models | `model/` | `model_defs.py` (the network definitions used for every checkpoint), `final_system.py` (the final temperature + rain system), `unet_model.py` (standalone training sketch) |
| Results | `results/` | Saved score files: final scores, baseline tables with confidence intervals, all earlier experiments |
| Data and training | [docs/TRAINING.md](docs/TRAINING.md), `notebooks/` | How the data was built and the models trained (Google Colab + Earth Engine); the five Colab notebooks, described in [docs/NOTEBOOKS.md](docs/NOTEBOOKS.md) |
| Docs | `docs/` | Architecture, models, data, experiments, project history, checkpoints, notebooks, setup |

The trained weights and forecast data (`ui_ready_bundle/`) are **not stored in git** because of their size.
See [docs/DATA.md](docs/DATA.md) for what the bundle contains and how to obtain it.

## Dashboard

| Tab | What it shows |
|---|---|
| Map View | District averages of the forecast on an OpenStreetMap base, drill down to taluka level and individual grid cells |
| What-If | Shift an input (e.g. soil moisture, wind, humidity) and see how the next-day forecast changes |
| Extreme Events | Counts of very hot days and heavy / very heavy rain days by year and area, and whether the forecast caught them |
| Results & Models | Verification scores, how the model improved over versions, what worked |

## Quick start

```bash
git clone https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin.git
cd Maharashtra-Digital-Climate-Twin
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place the data bundle as ./ui_ready_bundle/ (see docs/DATA.md)
streamlit run app.py          # opens http://localhost:8501
```

Full instructions and troubleshooting: [docs/SETUP.md](docs/SETUP.md).

## Method in brief

* **Data:** ERA5-Land daily aggregates (`ECMWF/ERA5_LAND/DAILY_AGGR`) from Google Earth Engine, 2000-01-01 to 2026-09-24,
  grid 67 × 91 at 0.1°, 9,764 days. Nothing else (no IMD, no satellite data) goes into the forecast.
* **Inputs:** 7 days × 9 channels (tmax, tmin, rain, skin temperature, soil moisture, u/v wind, dewpoint, pressure).
* **Models:** ConvLSTM baseline (121,315 parameters); U-Net and ResUNet (1,945,763 parameters) that see the whole map at once.
* **Loss:** MSE on temperature plus Huber (δ = 0.5) on rain, masked to land.
* **Final forecast:** equal-weight average of 8 independently trained ResUNets.
* **Split:** train 2000–2018, validation 2019–2021, test 2022–2025, 2026 preliminary hindcast.

Details: [docs/MODEL.md](docs/MODEL.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Known limitations

* Forecast is one day ahead only; a single-day rain *onset* is largely unpredictable from yesterday's state.
* ERA5-Land is a reanalysis, not station data; its July 2026 rain totals look overstated against gauge reports.
* Live inference in the dashboard (What-If) uses the ResUNet ensemble in `model.pt`. The wide-domain rain networks and heavy-rain
  probabilities are part of the evaluated system but are not confirmed as wired into the interface.
* 2026 results are preliminary and may change when ERA5-Land is revised.

## Status

The interface is paused while modelling continues (more models, better rainfall, more variants).
