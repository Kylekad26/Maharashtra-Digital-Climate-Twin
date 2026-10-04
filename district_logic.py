# =====================================================
# DISTRICT LOGIC — grid-to-district mapping, aggregation
# =====================================================
from datetime import date
from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
import streamlit as st
from shapely.geometry import shape

from data_loader import (
    load_geojson,
    load_meta,
    load_mask,
    load_district_id,
    load_forecast_data,
    load_actual_data,
)
from ui_ready_bundle.model_inference import LAT_GRID, LON_GRID, predict

FIRST_DATE = date(2022, 1, 1)
LAST_DATE = date(2026, 9, 24)

VARIABLES = {
    "tmax": ("Max temp", "°C"),
    "tmin": ("Min temp", "°C"),
    "rain": ("Rainfall", "mm"),
}


def date_to_index(d: date) -> int:
    """
    Convert calendar date to global day index.
    Raises ValueError if outside 2022-01-01 .. 2026-09-24.
    """
    if not (FIRST_DATE <= d <= LAST_DATE):
        raise ValueError(f"Date {d} out of range. Allowed range: {FIRST_DATE} to {LAST_DATE}.")
    return (d - FIRST_DATE).days


def index_to_date(i: int) -> date:
    """
    Convert global day index to calendar date.
    Raises IndexError if outside 0 .. 1727.
    """
    total_days = (LAST_DATE - FIRST_DATE).days + 1
    if not (0 <= i < total_days):
        raise IndexError(f"Index {i} out of bounds for range 0 to {total_days - 1}.")
    return date.fromordinal(FIRST_DATE.toordinal() + i)


@st.cache_data
def build_grid_assignment() -> pd.DataFrame:
    """
    Build the base 2628-cell DataFrame from mask.npy, district_id.npy, and meta.json.
    LAT_GRID is descending (row 0 = lat 22.1).
    Districts are mapped directly from district_id.npy.
    """
    mask = load_mask()
    d_id = load_district_id()
    meta = load_meta()
    districts = meta["districts"]

    rows, cols = np.where(mask)
    lats = [LAT_GRID[r] for r in rows]
    lons = [LON_GRID[c] for c in cols]
    d_names = [districts[d_id[r, c]] if d_id[r, c] >= 0 else None for r, c in zip(rows, cols)]

    df = pd.DataFrame({
        "row": rows,
        "col": cols,
        "lat": lats,
        "lon": lons,
        "district": d_names,
    })
    return df


@st.cache_data
def get_nearest_fallback_cells() -> Dict[str, Dict[str, Any]]:
    """
    Find nearest valid cell to centroid for districts having 0 cells (e.g. MUMBAI).
    Returns mapping: {district_name: {'row': r, 'col': c, 'lat': lat, 'lon': lon, 'approximate': True}}
    """
    mask = load_mask()
    d_id = load_district_id()
    meta = load_meta()
    geojson = load_geojson()
    districts = meta["districts"]

    # Check which districts have 0 valid cells
    cell_counts = {d: 0 for d in districts}
    rows, cols = np.where(mask)
    for r, c in zip(rows, cols):
        idx = d_id[r, c]
        if idx >= 0:
            cell_counts[districts[idx]] += 1

    zero_districts = {d for d, c in cell_counts.items() if c == 0}
    if not zero_districts:
        return {}

    valid_lats = np.array([LAT_GRID[r] for r in rows])
    valid_lons = np.array([LON_GRID[c] for c in cols])

    fallbacks = {}
    for feat in geojson["features"]:
        d_name = feat["properties"]["district"]
        if d_name in zero_districts:
            centroid = shape(feat["geometry"]).centroid
            dists_sq = (valid_lats - centroid.y) ** 2 + (valid_lons - centroid.x) ** 2
            nearest_idx = np.argmin(dists_sq)
            nr, nc = rows[nearest_idx], cols[nearest_idx]
            fallbacks[d_name] = {
                "row": int(nr),
                "col": int(nc),
                "lat": float(LAT_GRID[nr]),
                "lon": float(LON_GRID[nc]),
                "approximate": True,
            }
    return fallbacks


def get_daily_cells(
    day_idx: int,
    apply_rain_scale: bool = False,
    custom_prediction: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Build per-cell DataFrame for the selected day index (2628 rows).
    Contains: row, col, lat, lon, district, tmax, tmin, rain, actual_tmax, actual_tmin, actual_rain.
    """
    cells = build_grid_assignment().copy()
    rows = cells["row"].values
    cols = cells["col"].values

    if custom_prediction is not None:
        p_tmax = np.asarray(custom_prediction["tmax"])
        p_tmin = np.asarray(custom_prediction["tmin"])
        p_rain = np.asarray(custom_prediction["rain"])
        cells["tmax"] = p_tmax[rows, cols]
        cells["tmin"] = p_tmin[rows, cols]
        rain_vals = p_rain[rows, cols]
    else:
        fc = load_forecast_data()[day_idx]  # [3, 67, 91]
        cells["tmax"] = fc[0, rows, cols]
        cells["tmin"] = fc[1, rows, cols]
        rain_vals = fc[2, rows, cols].copy()

    if apply_rain_scale:
        meta = load_meta()
        rain_scale_k = float(meta.get("rain_scale_k", 1.164))
        rain_vals = np.clip(rain_vals * rain_scale_k, 0, None)

    cells["rain"] = rain_vals

    act = load_actual_data()[day_idx]  # [3, 67, 91]
    cells["actual_tmax"] = act[0, rows, cols]
    cells["actual_tmin"] = act[1, rows, cols]
    cells["actual_rain"] = act[2, rows, cols]
    cells["approximate"] = False

    return cells


def district_summary(
    day_idx: int,
    apply_rain_scale: bool = False,
    custom_prediction: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute district summaries (means over valid cells).
    Ensures 36 districts are present:
    Districts with 0 cells (e.g. Mumbai) receive the value of their nearest valid 11 km cell,
    flagged with approximate=True and display label 'approximate (nearest 11 km cell)'.
    """
    cells = get_daily_cells(day_idx, apply_rain_scale=apply_rain_scale, custom_prediction=custom_prediction)
    meta = load_meta()
    all_districts = meta["districts"]

    metrics = ["tmax", "tmin", "rain", "actual_tmax", "actual_tmin", "actual_rain"]
    summary = cells.groupby("district", as_index=False)[metrics].mean()
    summary["approximate"] = False

    # Check for missing districts (like MUMBAI)
    missing = [d for d in all_districts if d not in summary["district"].values]
    if missing:
        fallbacks = get_nearest_fallback_cells()
        fallback_rows = []
        for d in missing:
            if d in fallbacks:
                fb = fallbacks[d]
                r, c = fb["row"], fb["col"]
                # Extract values for this cell
                match_cell = cells[(cells["row"] == r) & (cells["col"] == c)]
                if not match_cell.empty:
                    row_vals = match_cell.iloc[0].to_dict()
                    row_dict = {
                        "district": d,
                        "approximate": True,
                    }
                    for m in metrics:
                        row_dict[m] = row_vals[m]
                    fallback_rows.append(row_dict)

        if fallback_rows:
            fb_df = pd.DataFrame(fallback_rows)
            summary = pd.concat([summary, fb_df], ignore_index=True)

    summary = summary.sort_values("district").reset_index(drop=True)
    summary["note"] = summary["approximate"].apply(
        lambda app: "approximate (nearest 11 km cell)" if app else ""
    )

    return summary, cells


def run_prediction(model, X_sample, rain_scale: Optional[float] = None) -> Dict[str, Any]:
    """
    Runs model prediction on normalized X_sample (for what-if scenarios).
    Wraps model_inference.predict.
    """
    return predict(model, X_sample, rain_scale=rain_scale)