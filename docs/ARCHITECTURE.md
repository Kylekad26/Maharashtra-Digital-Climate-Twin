# Architecture Overview

## Repository layout

```
app.py                      Streamlit entry point (run: streamlit run app.py)
dashboard/
  common/                   data_loader.py, district_logic.py, styles.py
  map_tab/                  map_view.py, chart_view.py, explain_text.py
  whatif_tab/               whatif_logic.py, whatif_map.py, whatif_view.py
  extremes_tab/             extremes_logic.py, extremes_map.py, extremes_view.py
  results_tab/              results_view.py
tools/                      build_boundary_assets.py, regression_check.py, verify_regression.py, regression_baseline.txt
tests/                      test_bundle_smoke.py
model/                      model definitions and the final forecasting system (not used by the app)
notebooks/                  the five Colab notebooks
results/                    saved score files
docs/                       documentation
ui_ready_bundle/            data bundle and model weights (not in git)
```

Run the tools and tests from the repository root, for example `python -m tools.verify_regression` and `python -m tests.test_bundle_smoke`.
File names in the tables below are written with their folder; line numbers in the call-site table refer to the files before the reorganisation and may have shifted.


This document describes the structure of the Maharashtra Digital Climate Twin codebase, module connections, data flows, shared state keys, and conventions.

---

## 1. Module Inventory

Every Python module in this repository, its primary purpose, and its public interface:

| Module | Primary Purpose | Called By / Functions Called | Execution Scope |
| :--- | :--- | :--- | :--- |
| `app.py` | Main Streamlit application entry point; mode switcher, persistent sidebar controls, layout containers. | Top-level script. Invokes tab renderers: `build_folium_map`, `render_whatif_view`, `render_extreme_events_tab`, `render_results_tab`, `render_forecast_vs_actual_chart`, `render_explain_dialog`. | App Runtime |
| `dashboard/common/data_loader.py` | Centralized caching and disk loader for model checkpoints, bundle arrays, overlap tables, and GeoJSON boundaries. | Called by almost all modules. Provides: `get_model()`, `load_meta()`, `load_geojson()`, `load_cells_geojson()`, `load_cells_v3_geojson()`, `load_edge_fill_geojson()`, `load_talukas_geojson()`, `load_forecast_data()`, `load_actual_data()`, `load_cube9_ui()`, `load_mask()`, `load_mask_v3()`, `load_district_id()`, `load_cell_district_overlap()`, `load_cell_taluka_overlap()`, `load_cell_skill()`. | App Runtime |
| `dashboard/common/district_logic.py` | Grid coordinate mappings, date index conversions, spatial overlap area-weighting, and Mumbai nearest-cell fallback. | Called by `app.py`, `dashboard/map_tab/map_view.py`, `dashboard/whatif_tab/whatif_logic.py`, `dashboard/extremes_tab/extremes_logic.py`, `dashboard/map_tab/chart_view.py`, `dashboard/map_tab/explain_text.py`. Functions: `date_to_index()`, `index_to_date()`, `build_grid_assignment()`, `get_daily_cells()`, `district_summary()`, `get_nearest_fallback_cells()`. | App Runtime |
| `dashboard/map_tab/map_view.py` | Interactive Folium map renderer for the Map View tab; district and cell styling, floating legend control. | Called by `app.py`. Functions: `build_folium_map()`, `_build_legend_control()`, `get_fixed_colormap()`. | App Runtime |
| `dashboard/map_tab/chart_view.py` | Isolated time-series comparison chart ("Forecast vs actual over time") inside an `st.fragment`. | Called by `app.py`. Function: `render_forecast_vs_actual_chart()`. | App Runtime |
| `dashboard/map_tab/explain_text.py` | "Why this forecast?" modal dialog logic and text generation using seasonal climatology baseline attribution. | Called by `app.py`. Functions: `render_explain_dialog()`, `compute_explanation()`, `get_seasonal_normals_dict()`. | App Runtime |
| `dashboard/whatif_tab/whatif_logic.py` | What-if scenario execution applying physical perturbations to 7-day input windows and evaluating live model inference. | Called by `dashboard/whatif_tab/whatif_view.py`. Function: `run_whatif_scenario()`. | App Runtime |
| `dashboard/whatif_tab/whatif_map.py` | Folium choropleth map renderer for scenario forecasts and baseline differences. | Called by `dashboard/whatif_tab/whatif_view.py`. Function: `build_whatif_folium_map()`. | App Runtime |
| `dashboard/whatif_tab/whatif_view.py` | UI layout for the What-If Simulator tab; handles scenario parameter selections and summary panels. | Called by `app.py`. Function: `render_whatif_view()`. | App Runtime |
| `dashboard/extremes_tab/extremes_logic.py` | Vectorized matrix operations computing daily area-weighted series and threshold breaches for actual and forecast arrays. | Called by `dashboard/extremes_tab/extremes_view.py`. Functions: `get_extreme_events_data()`, `compute_event_matrix()`, `find_longest_streak()`. | App Runtime |
| `dashboard/extremes_tab/extremes_map.py` | Folium choropleth map renderer for extreme event occurrence days by district and taluka. | Called by `dashboard/extremes_tab/extremes_view.py`. Function: `build_extremes_folium_map()`. | App Runtime |
| `dashboard/extremes_tab/extremes_view.py` | Main renderer for Extreme Events tab: calendar heatmaps, monthly bars, and forecast verification ("Did the forecast catch these days?"). | Called by `app.py`. Function: `render_extreme_events_tab()`. | App Runtime |
| `dashboard/results_tab/results_view.py` | Results & Models tab renderer: verification tables across periods and measures, model build history bar chart, and findings list. | Called by `app.py`. Function: `render_results_tab()`, `load_scores_v2()`, `load_model_history()`. | App Runtime |
| `dashboard/common/styles.py` | Global custom CSS injection: typography, chrome layout, button styling, dialog sizing, and container rules. | Called by `app.py`. Function: `inject_custom_css()`. | App Runtime |
| `tests/test_bundle_smoke.py` | Standalone verification test script verifying bundle data files, date conversions, spatial fallbacks, and model parity. | Executed standalone CLI test: `python test_bundle_smoke.py`. | **Offline test** (not imported by app) |
| `tools/build_boundary_assets.py` | Offline utility script for generating boundary geometries and overlap weights. Writes to `ui_ready_bundle/data/` and `data/`. | Standalone builder script. | **Offline builder** (not imported by app) |
| `run_channel_ablation.py` | Offline script for running input channel sensitivity ablations. **Obsolete/broken**: imports removed `load_year_data` function. | Standalone analysis script. | **Offline script** (broken, not imported by app) |
| `ui_ready_bundle/model_defs.py` | PyTorch network definition (`ResUNet`) architecture with residual blocks and skip connections. | Imported by `ui_ready_bundle/model_inference.py`. Class: `ResUNet`. | App Runtime |
| `ui_ready_bundle/model_inference.py` | Model checkpoint loading and forward inference wrapper with physical denormalization and rain scaling. | Called by `dashboard/common/data_loader.py`, `dashboard/whatif_tab/whatif_logic.py`, `dashboard/map_tab/explain_text.py`, `tests/test_bundle_smoke.py`. Functions: `load_model()`, `predict()`. | App Runtime |

---

## 2. Data Loader Call Sites & Status

AST parse of `dashboard/common/data_loader.py` functions that open bundle data files and their call sites across the codebase:

| Function | Files Loaded | Called From (Module:Line) | Status |
| :--- | :--- | :--- | :--- |
| `get_model()` | `model.pt` | `test_bundle_smoke.py:101`, `whatif_logic.py:54` | Used (live inference & smoke test) |
| `load_meta()` | `meta.json` | `extremes_view.py:185`, `district_logic.py:64,127,188,215`, `whatif_logic.py:56`, `test_bundle_smoke.py:38` | Used |
| `load_geojson()` | `maharashtra_districts.geojson` | `app.py:288`, `extremes_view.py:145`, `district_logic.py:128`, `test_bundle_smoke.py:61` | Used |
| `load_cells_geojson()` | `cells.geojson` | None | **Unused** (imported in `map_view.py:16`, never called) |
| `load_forecast_data()` | `forecast.npy` | `chart_view.py:46,62`, `district_logic.py:182`, `extremes_logic.py:53`, `map_view.py:162`, `test_bundle_smoke.py:94` | Used |
| `load_actual_data()` | `actual.npy` | `chart_view.py:47,63`, `district_logic.py:194`, `extremes_logic.py:52`, `map_view.py:163` | Used |
| `load_cube9_ui()` | `cube9_ui.npy` | `explain_text.py:149`, `whatif_logic.py:55`, `test_bundle_smoke.py:93` | Used |
| `load_mask()` | `mask.npy` | `district_logic.py:62,121,124` | Used (v2 fallback branch) |
| `load_district_id()` | `district_id.npy` | `district_logic.py:63` | Used (v2 fallback branch) |
| `load_cells_v3_geojson()` | `cells_v3.geojson` | `app.py:307`, `map_view.py:351`, `whatif_map.py:169` | Used |
| `load_edge_fill_geojson()` | `edge_fill.geojson` | `app.py:308` | Used (cache warm-up in `app.py`; imported in `map_view.py:18` but not called) |
| `load_mask_v3()` | `mask_v3.npy` | `app.py:309`, `district_logic.py:83,117` | Used |
| `load_cell_district_overlap()` | `cell_district_overlap.csv` | `app.py:310`, `chart_view.py:52,68`, `district_logic.py:84,118,220`, `explain_text.py:101`, `extremes_logic.py:56`, `whatif_logic.py:100` | Used |
| `load_talukas_geojson()` | `talukas_assigned.geojson`, `maharashtra_talukas.geojson` | `app.py:311`, `chart_view.py:92,162,203`, `district_logic.py:287`, `extremes_logic.py:103`, `extremes_map.py:136`, `map_view.py:205`, `whatif_logic.py:133`, `whatif_map.py:196` | Used |
| `load_cell_taluka_overlap()` | `cell_taluka_overlap.csv` | `app.py:312`, `chart_view.py:109`, `district_logic.py:286`, `extremes_logic.py:104`, `whatif_logic.py:132` | Used |
| `load_cell_skill()` | `cell_skill.npy` | None | **Unused** (imported in `map_view.py:21`, never called) |

*Note on `load_year_data`*: Does **not** exist in `dashboard/common/data_loader.py`. Only referenced by `run_channel_ablation.py:4`, rendering that offline script non-functional under the current bundle.

---

## 3. Boundary Files and Root `data/` Directory

The repository root contains an untracked `data/` folder containing boundary geometry and overlap assets:
- `data/cell_district_overlap.csv`
- `data/cell_taluka_overlap.csv`
- `data/cells_v3.geojson`
- `data/edge_fill.geojson`
- `data/mask_v3.npy`
- `data/talukas_assigned.geojson`

### File Comparison (`cmp`)
Comparison between root `data/` files and `ui_ready_bundle/data/`:
- Every file in `data/` is byte-for-byte **IDENTICAL** to its counterpart in `ui_ready_bundle/data/`.

### Loader Fallback Logic
In `dashboard/common/data_loader.py` (lines 72–131), functions attempt to read from `ui_ready_bundle/data/` first. If absent, they fall back to root `data/`:
```python
p = DATA / "cells_v3.geojson"
if not p.exists():
    p = ROOT / "data" / "cells_v3.geojson"
```
Because all files are present in `ui_ready_bundle/data/`, the running application reads exclusively from **`ui_ready_bundle/data/`**.

### Builder Script and Git Status
- `tools/build_boundary_assets.py` writes identical copies simultaneously to both `ui_ready_bundle/data/` and `data/` (lines 278–287, 348–358).
- The root `data/` directory is **not** tracked by git (`git ls-files data` returns empty) and is untracked in Git status.

---

## 4. Import Graph

```text
                               app.py
                                 │
     ┌──────────────┬────────────┼─────────────┬──────────────┬──────────────┐
     │              │            │             │              │              │
     ▼              ▼            ▼             ▼              ▼              ▼
 styles.py     map_view.py  chart_view.py  whatif_view.py  extremes_view.py results_view.py
                    │            │             │              │              │
                    │            │      ┌──────┴──────┐       │              │
                    │            │      ▼             ▼       ▼              │
                    │            │ whatif_logic.py whatif_map extremes_map.py│
                    │            │      │             │       │              │
                    │            │      │             └───────┤              │
                    ▼            ▼      ▼                     ▼              ▼
                 district_logic.py ──► extremes_logic.py ──► explain_text.py │
                        │                                             │      │
                        └──────────────────────┬──────────────────────┘      │
                                               │                             │
                                               ▼                             ▼
                                        data_loader.py ◄─────────────────────┘
                                               │
                                               ▼
                                  ui_ready_bundle.model_inference
                                               │
                                               ▼
                                    ui_ready_bundle.model_defs
```

---

## 3. Data Flow per Tab

### Map View
- **Bundle Files Read**: `forecast.npy` (`[T, 3, 67, 91]`), `actual.npy` (`[T, 3, 67, 91]`), `maharashtra_districts.geojson`, `cell_district_overlap.csv`, `cell_taluka_overlap.csv`, `meta.json`.
- **Cached Functions**:
  - `load_forecast_data()`, `load_actual_data()` (`st.cache_resource`, mmap).
  - `district_summary(day_idx, apply_rain_scale)`: Area-weighted district averages.
  - `get_daily_cells(day_idx, apply_rain_scale)`: 2,717 land grid cell values.
  - `render_forecast_vs_actual_chart()`: Cached daily series per area inside an `st.fragment`.
- **Computation**: Purely uses precomputed arrays (`forecast.npy` and `actual.npy`). Does **not** run live neural network inference.
- **"Why this forecast?" Dialog**: Opened on button click. Computes live inference using `model_inference.predict` across 9 batched climatology replacements in ~0.6 s.

### What-If Simulator
- **Bundle Files Read**: `cube9_ui.npy` (`[T+7, 9, 67, 91]` normalized float16), `model.pt` (8 ResUNet state dicts), `stats.json`, `land_mask.npy`, `cell_district_overlap.csv`, `cell_taluka_overlap.csv`.
- **Cached Functions**:
  - `get_model()` (`st.cache_resource`).
  - `run_whatif_scenario(day_idx, scenario_var, amount, scope, apply_rain_scale)` (`st.cache_data`).
- **Computation**: **Live inference**. Perturbs input channels on land cells only in physical units, normalizes back to z-scores, and runs all 8 ResUNets via `predict()`.

### Extreme Events
- **Bundle Files Read**: `actual.npy`, `forecast.npy`, `cell_district_overlap.csv`, `cell_taluka_overlap.csv`, `meta.json`.
- **Cached Functions**:
  - `get_extreme_events_data()` (`st.cache_data`): Matrix multiplication computing daily district and taluka series across 1,728 days for both actual and forecast.
  - `compute_event_matrix(year, how_to_count, event_label, apply_rain_scale)` (`st.cache_data`): Evaluates binary masks for Caught, Missed, False Alarms, and persistence baseline.
- **Computation**: Vectorized matrix operations and threshold filtering. Precomputed daily series.

### Results & Models
- **Bundle Files Read**: `scores_v2.json`, `model_history.json`.
- **Cached Functions**:
  - `load_scores_v2()` (`st.cache_data`).
  - `load_model_history()` (`st.cache_data`).
- **Computation**: Static JSON dictionary parsing, formatting into tables and Plotly bar charts.

---

## 4. Shared `st.session_state` Keys

| Key | Managed In | Read In | Purpose |
| :--- | :--- | :--- | :--- |
| `mode` | `app.py` (Mode switcher) | `app.py` | Current active tab (`map`, `whatif`, `extreme`, `results`). |
| `app_selected_date` | `app.py` (Date input) | All tabs | Selected prediction date; preserved across tabs. |
| `app_selected_variable` | `app.py` (Variable radio) | All tabs | Selected variable (`tmax`, `tmin`, `rain`); preserved across tabs. |
| `rain_bias_corrected` | `app.py`, `dashboard/extremes_tab/extremes_view.py` | All tabs | Boolean state for rain bias correction toggle ($k = 1.164$). |
| `loaded_district` | `app.py` (Map View form) | `dashboard/map_tab/map_view.py`, `dashboard/map_tab/chart_view.py`, `dashboard/map_tab/explain_text.py` | Active loaded district for Map View ("All Maharashtra" or district name). |
| `whatif_loaded_district`| `app.py` (What-If form) | `dashboard/whatif_tab/whatif_view.py` | Active loaded district for What-If Simulator. |
| `extreme_loaded_district`| `dashboard/extremes_tab/extremes_view.py` (Form)| `dashboard/extremes_tab/extremes_view.py` | Active loaded district for Extreme Events tab. |
| `show_model_cells` | `app.py` (Toggle) | `dashboard/map_tab/map_view.py` | Toggle for displaying model grid cells on Folium map. |
| `results_view_select` | `app.py` (Sidebar radio) | `dashboard/results_tab/results_view.py` | Selected view in Results tab (`Scores`, `How it improved`). |
| `results_period_select` | `app.py` (Sidebar select)| `dashboard/results_tab/results_view.py` | Selected evaluation period in Results tab. |
| `results_measure_select`| `app.py` (Sidebar select)| `dashboard/results_tab/results_view.py` | Selected error metric in Results tab (`MAE`, `RMSE`, `bias`). |
| `results_var_radio` | `app.py` (Sidebar radio) | `dashboard/results_tab/results_view.py` | Selected variable for step progression chart. |

---

## 5. Architectural Conventions

1. **Grid Specification**: Dimensions are strictly `67` rows $\times$ `91` columns, at 0.1° resolution.
2. **Orientation**: North-up. Row 0 corresponds to latitude 22.1°N; row 66 corresponds to 15.5°N (`LAT_GRID` is descending). Columns 0 to 90 correspond to 72.5°E to 81.5°E (`LON_GRID` is ascending).
3. **Physical Units**: Forecast and actual arrays store physical values (°C for temperature, mm for rain; rain clipped at 0.0 mm).
4. **Input Cube Normalization**: `cube9_ui.npy` stores normalized z-scores (channels 0–2) and standardized anomalies (channels 3–8).
5. **Spatial Aggregation**: All district and taluka averages use area-weighted fraction sums from `cell_district_overlap.csv` and `cell_taluka_overlap.csv` over land cells only.
6. **Mumbai Fallback**: Districts with zero intersecting land grid cell centroids (such as Mumbai City) fall back to the nearest land cell centroid (`row=31, col=4`, lat 19.0°N, lon 72.9°E).
7. **Rain Bias Multiplier**: Rain scale factor ($k = 1.164$) is applied exclusively to predicted/forecast rainfall. It is never applied to actual observations, temperature, or other variables.

---

## 6. How to Add a New View

1. Add a new module file (e.g. `myview_view.py`) implementing a top-level renderer function `render_myview_tab()`.
2. Register the mode key and label in `app.py` under the `modes = {...}` dictionary.
3. Add a branch in `app.py` (`elif st.session_state.mode == "myview":`) calling `render_myview_tab()`.
4. Define any necessary persistent sidebar widgets in `app.py` within `with st.sidebar:`, guarded by `if st.session_state.mode == "myview":`.
5. Run `python test_bundle_smoke.py` and test UI switching without session state leaks.

---

## Not Verified

- None. All modules, imports, and state keys verified against repository source code.
