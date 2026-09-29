# SETUP.md — Getting Started with the Maharashtra Digital Climate Twin

A step-by-step guide to running this project from a completely fresh clone,
written for someone encountering this codebase for the first time.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Clone and Environment Setup](#2-clone-and-environment-setup)
3. [Installing Dependencies](#3-installing-dependencies)
4. [Model & Data Setup](#4-model--data-setup)
5. [Running the App](#5-running-the-app)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. Prerequisites

### Python

This project requires **Python 3.12**. It was developed and tested on Python 3.12.3.
Python 3.10 or 3.11 may work but are not tested.

Check your installed version:

```bash
python3 --version
```

If you do not have Python 3.12, install it via your system package manager or
from [python.org/downloads](https://www.python.org/downloads/).

### System-level dependencies

| Dependency | Why it's needed | Install |
|---|---|---|
| **git** | Cloning the repo | Pre-installed on most systems; `sudo apt install git` on Ubuntu |
| **pip** | Installing Python packages | Included with Python 3.12+ |
| **C build tools** | Required by `shapely` and `torch` wheels | `sudo apt install build-essential` on Ubuntu / Xcode CLI tools on macOS |

> [!NOTE]
> On most modern systems the `shapely` and `torch` packages ship as
> pre-built wheels that need no compilation. The C build tools are only
> required if pip falls back to building from source.

---

## 2. Clone and Environment Setup

### Clone the repository

```bash
git clone <repository-url>
cd digital-twin
```

Replace `<repository-url>` with the actual URL of this repository.

### Create a virtual environment

```bash
python3.12 -m venv .venv
```

This creates an isolated Python environment in the `.venv/` folder.
The `.gitignore` already excludes it from version control.

### Activate the virtual environment

**Linux / macOS:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

Your terminal prompt will change to show `(.venv)` when the environment is active.
All subsequent commands in this guide assume the environment is activated.

---

## 3. Installing Dependencies

With the virtual environment active, install all required packages:

```bash
pip install -r requirements.txt
```

This installs the following packages (and their transitive dependencies):

| Package | Purpose |
|---|---|
| `numpy` | Numerical array operations, `.npy` data loading |
| `pandas` | District-level data aggregation and DataFrames |
| `torch` | PyTorch — running the ConvLSTM ensemble model |
| `shapely` | Geospatial polygon operations (grid-to-district mapping) |
| `folium` | Interactive Leaflet.js map rendering |
| `branca` | Colormaps and HTML element helpers for Folium |
| `streamlit` | Web UI framework |
| `streamlit-folium` | Embeds Folium maps inside Streamlit pages |
| `plotly` | Interactive charts (heatmaps, bar charts) |
| `jinja2` | HTML templating used by Folium's legend rendering |

> [!TIP]
> The `torch` package is large (~2 GB for the full CUDA build). If you are
> running on a CPU-only machine and want a smaller download, install the
> CPU-only wheel first before running `pip install -r requirements.txt`:
>
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

---

## 4. Model & Data Setup

### Why these files are missing

The `ui_ready_bundle/` directory is listed in `.gitignore` and is **not
included in this repository**. It contains large binary files (a trained
PyTorch model checkpoint, multi-year NumPy arrays of climate data, and
pre-computed result JSONs) that are impractical to store in git.

These files are **provided separately by the project author** and come from
an external training pipeline. You must obtain them and place them in the
correct structure manually before the app will run.

### Required directory structure

Create the `ui_ready_bundle/` folder in the project root and populate it
exactly as shown:

```
digital-twin/
└── ui_ready_bundle/
    ├── model.pt                          # Trained PyTorch ensemble checkpoint
    ├── model_inference.py                # Inference module (load_model, predict, STATS, etc.)
    ├── maharashtra_districts.geojson     # District boundary polygons for Maharashtra
    ├── final_scores.json                 # Model evaluation metrics (MAE by stage/variant)
    ├── channel_ablation.json             # Feature importance / channel ablation results
    ├── uncertainty_calibration_plot.png  # Calibration plot image shown in the Results tab
    └── data/
        ├── X_2022.npy                    # Input features for 2022 (shape: [N, 7, 9, 27, 37])
        ├── y_2022.npy                    # Target variables for 2022 (shape: [N, 3, 27, 37])
        ├── mask_2022.npy                 # Land-cell mask for 2022 (shape: [N, 27, 37])
        ├── X_2023.npy
        ├── y_2023.npy
        ├── mask_2023.npy
        ├── X_2024.npy
        ├── y_2024.npy
        ├── mask_2024.npy
        ├── X_2025.npy
        ├── y_2025.npy
        └── mask_2025.npy
```

### File descriptions

| File | Description |
|---|---|
| `model.pt` | Serialised PyTorch state dict for the 5-model ConvLSTM ensemble. Loaded once at startup via `torch.load`. |
| `model_inference.py` | Python module that the app imports as a package (`from ui_ready_bundle.model_inference import ...`). Must export `load_model`, `predict`, `LAT_GRID`, `LON_GRID`, and `STATS`. |
| `maharashtra_districts.geojson` | GeoJSON FeatureCollection of Maharashtra's 36 districts. Each Feature must have a `properties.district` field (lowercase string). |
| `final_scores.json` | Nested JSON with MAE scores for each model stage and hyperparameter sweep variant. Consumed by the **Results & Models** tab. |
| `channel_ablation.json` | JSON produced by `run_channel_ablation.py`. Contains per-channel MAE degradation values. Consumed by the **Feature Importance** sub-view. |
| `uncertainty_calibration_plot.png` | PNG image displayed in the Results tab. |
| `data/X_YYYY.npy` | Weekly-windowed input features for year YYYY. Each sample is a 7-day window of 9 channels on a 27×37 grid. |
| `data/y_YYYY.npy` | Corresponding target values: Tmax, Tmin, and Rainfall on the same grid. |
| `data/mask_YYYY.npy` | Boolean land mask — `True` for grid cells that lie within Maharashtra. |

> [!IMPORTANT]
> The app will raise a `FileNotFoundError` or `ModuleNotFoundError` on
> startup if any of the above files are missing. See
> [Troubleshooting](#6-troubleshooting) below.

### Obtaining the files

Contact the project author to receive a copy of the `ui_ready_bundle/`
directory. The files are generated by a separate training pipeline and
cannot be reconstructed from this repository alone.

---

## 5. Running the App

With the virtual environment active and `ui_ready_bundle/` in place, start
the Streamlit development server:

```bash
streamlit run app.py
```

### What successful startup looks like

You should see output similar to:

```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Streamlit will then open `http://localhost:8501` in your default browser
automatically. If it does not, open that URL manually.

### First-load behaviour

- A brief animated intro overlay appears for ~3 seconds, then fades out.
- The sidebar loads a date picker (default: 21 May 2025) and a variable
  selector (Tmax / Tmin / Rainfall).
- The first map render is **slow** (10–30 seconds) because the model runs
  an inference pass and the grid-to-district assignment is computed and
  cached. Subsequent renders for the same year are fast.

### Default URL

```
http://localhost:8501
```

To use a different port: `streamlit run app.py --server.port 8502`

---

## 6. Troubleshooting

### `ModuleNotFoundError: No module named 'streamlit'` (or any other package)

**Cause:** The virtual environment is not activated, or `pip install` was
not run.

**Fix:**

```bash
source .venv/bin/activate      # activate the venv
pip install -r requirements.txt
streamlit run app.py
```

---

### `ModuleNotFoundError: No module named 'ui_ready_bundle'`

**Cause:** The `ui_ready_bundle/` directory is missing entirely from the
project root.

**Fix:** Obtain the `ui_ready_bundle/` directory from the project author
and place it at `digital-twin/ui_ready_bundle/`. Verify it exists:

```bash
ls ui_ready_bundle/
# Expected: model.pt  model_inference.py  maharashtra_districts.geojson
#           final_scores.json  channel_ablation.json
#           uncertainty_calibration_plot.png  data/
```

---

### `FileNotFoundError: [Errno 2] No such file or directory: 'ui_ready_bundle/model.pt'`

**Cause:** The `ui_ready_bundle/` directory exists but one or more
required files are missing inside it.

**Fix:** Cross-reference the [required structure](#required-directory-structure)
above and ensure every listed file is present. Common culprits:
- Missing `data/X_YYYY.npy` / `y_YYYY.npy` / `mask_YYYY.npy` for the year
  shown in the date picker (default is 2025; make sure `X_2025.npy` etc.
  are present).
- `model.pt` not copied across.
- `maharashtra_districts.geojson` missing or misnamed.

---

### `FileNotFoundError` when switching to a different year

**Cause:** The selected date falls in a year for which `.npy` data files
do not exist.

**Fix:** Ensure `data/X_YYYY.npy`, `data/y_YYYY.npy`, and
`data/mask_YYYY.npy` exist for every year you want to browse
(2022–2025). The date picker is clamped to 8 Jan 2022 – 25 Dec 2025.

---

### Map renders blank or shows only grey polygons

**Cause:** The model returned no valid predictions for the selected date,
or the grid-to-district assignment found no land cells.

**Fix:** Choose a different date. If all dates fail, check that
`mask_YYYY.npy` has non-zero `True` values (the land mask may be corrupt).

---

### The app is very slow on first load

**Cause:** On the first run, Streamlit's `@st.cache_resource` and
`@st.cache_data` caches are cold. The grid-to-district assignment performs
a point-in-polygon test for every cell on the 27×37 grid against all 36
district polygons.

**Fix:** This is normal. Wait for the spinner to complete. Subsequent runs
within the same session are served from cache.

---

### Port 8501 is already in use

**Fix:**

```bash
streamlit run app.py --server.port 8502
```

---

*Last updated: September 2026*
