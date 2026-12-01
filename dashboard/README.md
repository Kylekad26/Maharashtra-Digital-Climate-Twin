# Dashboard

The Streamlit app lives here; `app.py` in the repository root is the entry point (`streamlit run app.py`).

| Folder | Tab or role |
|---|---|
| `common/` | Shared code: data loading, district/taluka aggregation, styling |
| `map_tab/` | Map View: map, forecast-vs-actual chart, "Why this forecast?" |
| `whatif_tab/` | What-If scenarios |
| `extremes_tab/` | Extreme Events |
| `results_tab/` | Results & Models |

Each tab folder follows the same pattern: `*_logic.py` (calculations), `*_map.py` (maps) and `*_view.py` (layout). See the [architecture guide](../docs/ARCHITECTURE.md).
