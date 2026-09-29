# =====================================================
# DISTRICT LOGIC — grid-to-district mapping, aggregation
# =====================================================
from datetime import date, timedelta
import numpy as np
import pandas as pd
import streamlit as st
from shapely.geometry import Point, shape
from ui_ready_bundle.model_inference import LAT_GRID, LON_GRID, STATS, predict


VARIABLES = {
    "tmax": ("Max temp", "°C"),
    "tmin": ("Min temp", "°C"),
    "rain": ("Rainfall", "mm"),
}


@st.cache_data
def build_grid_assignment(_geojson):
    districts = [
        (f["properties"]["district"], shape(f["geometry"])) for f in _geojson["features"]
    ]
    rows = []
    for row, lat in enumerate(LAT_GRID):
        for col, lon in enumerate(LON_GRID):
            pt = Point(lon, lat)
            match = next((name for name, poly in districts if poly.covers(pt)), None)
            rows.append({"row": row, "col": col, "lat": lat, "lon": lon, "district": match})
    return pd.DataFrame(rows)


def date_for_sample(year: int, sample_index: int) -> date:
    return date(year, 1, 1) + timedelta(days=7 + sample_index)


def run_prediction(model, x_data, sample_index):
    return predict(model, np.array(x_data[sample_index], copy=True))


def district_summary(prediction, mask, grid_assignment, actual=None):
    values = [np.asarray(prediction[v], dtype=float).reshape(-1) for v in VARIABLES]
    predicted = np.column_stack(values)
    valid = np.asarray(mask).reshape(-1).astype(bool)

    cells = grid_assignment.copy()
    cells["valid"] = valid
    cells["tmax"], cells["tmin"], cells["rain"] = predicted[:, 0], predicted[:, 1], predicted[:, 2]
    cells = cells[cells["valid"] & cells["district"].notna()].copy()

    summary = cells.groupby("district", as_index=False)[list(VARIABLES)].mean().sort_values("district")

    if actual is not None:
        actual_arr = np.asarray(actual, dtype=float)
        actual_vals = np.stack(
            [actual_arr[i] * STATS[v]["std"] + STATS[v]["mean"] for i, v in enumerate(VARIABLES)],
            axis=0,
        ).reshape(3, -1).T
        actual_cells = grid_assignment.copy()
        actual_cells["valid"] = valid
        for i, v in enumerate(VARIABLES):
            actual_cells[f"actual_{v}"] = actual_vals[:, i]
        actual_cells = actual_cells[actual_cells["valid"] & actual_cells["district"].notna()]
        actual_summary = actual_cells.groupby("district", as_index=False)[
            [f"actual_{v}" for v in VARIABLES]
        ].mean()
        summary = summary.merge(actual_summary, on="district", how="left")

    return summary, cells