"""Spatial coordinate mappings, date conversions, and area-weighted aggregation logic.

Reads bundle data files:
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/mask.npy`
- `ui_ready_bundle/data/mask_v3.npy`
- `ui_ready_bundle/data/district_id.npy`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/maharashtra_districts.geojson`
- `ui_ready_bundle/data/meta.json`
Provides `date_to_index()`, `index_to_date()`, `build_grid_assignment()`,
`get_nearest_fallback_cells()`, `get_daily_cells()`, `district_summary()`,
`compute_taluka_summary()`, `run_prediction()`, and constants `FIRST_DATE`, `LAST_DATE`, `VARIABLES`.
Called by almost all application view modules.
"""

# ---- Imports ----
from datetime import date
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from shapely.geometry import shape
import streamlit as st

from dashboard.common.data_loader import (
    load_actual_data,
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_district_id,
    load_forecast_data,
    load_geojson,
    load_mask,
    load_mask_v3,
    load_meta,
    load_talukas_geojson,
)
from ui_ready_bundle.model_inference import LAT_GRID, LON_GRID, predict

# ---- Constants ----
FIRST_DATE = date(2022, 1, 1)
LAST_DATE = date(2026, 9, 24)  # 2026 data ends on 2026-09-24

VARIABLES = {
    "tmax": ("Max temp", "°C"),
    "tmin": ("Min temp", "°C"),
    "rain": ("Rainfall", "mm"),
}


# ---- Pure helpers ----
def date_to_index(d: date) -> int:
    """Convert calendar date to global day index (0 = 2022-01-01).

    Args:
        d: Date object in range 2022-01-01 to 2026-09-24.

    Raises:
        ValueError if d is outside the valid contract range.
    """
    if not (FIRST_DATE <= d <= LAST_DATE):
        raise ValueError(f"Date {d} out of range. Allowed range: {FIRST_DATE} to {LAST_DATE}.")
    return (d - FIRST_DATE).days


def index_to_date(i: int) -> date:
    """Convert global day index to calendar date.

    Args:
        i: Integer day offset from 2022-01-01.

    Raises:
        IndexError if i is outside valid range 0..1727.
    """
    total_days = (LAST_DATE - FIRST_DATE).days + 1
    if not (0 <= i < total_days):
        raise IndexError(f"Index {i} out of bounds for range 0 to {total_days - 1}.")
    return date.fromordinal(FIRST_DATE.toordinal() + i)


# ---- Cached loaders ----
@st.cache_data
def build_grid_assignment(version: str = "v3") -> pd.DataFrame:
    """Build grid coordinate and primary district assignment table.

    Grid convention: 67 rows x 91 cols, north-up (row 0 = lat 22.1°N, descending).
    Version 'v3' uses mask_v3.npy (2,717 cells chosen by boundary polygon overlap).
    Version 'v2' falls back to legacy mask.npy (2,628 cells chosen by cell center).

    Args:
        version: 'v3' (default) or legacy 'v2'.

    Returns:
        DataFrame with columns [row, col, lat, lon, district].
    """
    if version == "v2":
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

    # v3 grid assignment
    try:
        mask = load_mask_v3()
        overlap_df = load_cell_district_overlap()
        primary_d = (
            overlap_df.sort_values("area_fraction", ascending=False)
            .groupby(["row", "col"], as_index=False)
            .first()[["row", "col", "district"]]
        )
    except Exception:
        return build_grid_assignment(version="v2")

    rows, cols = np.where(mask)
    lats = [LAT_GRID[r] for r in rows]
    lons = [LON_GRID[c] for c in cols]

    df = pd.DataFrame({
        "row": rows,
        "col": cols,
        "lat": lats,
        "lon": lons,
    })
    df = df.merge(primary_d, on=["row", "col"], how="left")
    return df


@st.cache_data
def get_nearest_fallback_cells(version: str = "v3") -> Dict[str, Dict[str, Any]]:
    """Find nearest valid land cell centroid for districts having 0 weight in overlap table.

    Used for coastal districts (such as Mumbai City) whose land area falls between 0.1° cell centroids.

    Returns:
        Mapping: {district_name: {'row': r, 'col': c, 'lat': lat, 'lon': lon, 'approximate': True}}
    """
    if version == "v3":
        try:
            mask = load_mask_v3()
            overlap_df = load_cell_district_overlap()
            district_weights = overlap_df.groupby("district")["area_fraction"].sum()
        except Exception:
            mask = load_mask()
            district_weights = pd.Series(dtype=float)
    else:
        mask = load_mask()
        district_weights = pd.Series(dtype=float)

    meta = load_meta()
    geojson = load_geojson()
    districts = meta["districts"]

    zero_districts = set()
    for d in districts:
        w = district_weights.get(d, 0.0)
        if w <= 0.0:
            zero_districts.add(d)

    rows, cols = np.where(mask)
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


# ---- Pure helpers / Aggregations ----
def get_daily_cells(
    day_idx: int,
    apply_rain_scale: bool = False,
    custom_prediction: Optional[Dict[str, Any]] = None,
    version: str = "v3",
) -> pd.DataFrame:
    """Extract 2,717 active cell values for a given day in physical units.

    Applies the rain bias multiplier (1.164x) to forecast rainfall only (never to actuals).

    Args:
        day_idx: Target date day index.
        apply_rain_scale: Whether the 1.164 multiplier toggle is active.
        custom_prediction: Optional dict from what-if simulation forward pass.
        version: Grid mask version ('v3' default).

    Returns:
        DataFrame with columns [row, col, lat, lon, district, tmax, tmin, rain,
        actual_tmax, actual_tmin, actual_rain, approximate].
    """
    cells = build_grid_assignment(version=version).copy()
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
    version: str = "v3",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute area-weighted district means from cell_district_overlap.csv.

    Includes Mumbai nearest-cell fallback for districts with zero intersecting centroids.

    Returns:
        Tuple of (summary_df, cells_df) covering all 36 Maharashtra districts.
    """
    cells = get_daily_cells(day_idx, apply_rain_scale=apply_rain_scale, custom_prediction=custom_prediction, version=version)
    meta = load_meta()
    all_districts = meta["districts"]
    metrics = ["tmax", "tmin", "rain", "actual_tmax", "actual_tmin", "actual_rain"]

    try:
        overlap_df = load_cell_district_overlap()
        merged = overlap_df.merge(cells[["row", "col"] + metrics], on=["row", "col"], how="inner")

        summary_rows = []
        for d in all_districts:
            d_subset = merged[merged["district"] == d]
            total_weight = d_subset["area_fraction"].sum()
            if total_weight > 0:
                d_dict = {"district": d, "approximate": False}
                for m in metrics:
                    d_dict[m] = float((d_subset[m] * d_subset["area_fraction"]).sum() / total_weight)
                summary_rows.append(d_dict)

        summary = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame(columns=["district", "approximate"] + metrics)
    except Exception:
        summary = cells.groupby("district", as_index=False)[metrics].mean()
        summary["approximate"] = False

    missing = [d for d in all_districts if d not in summary["district"].values]
    if missing:
        fallbacks = get_nearest_fallback_cells(version=version)
        fallback_rows = []
        for d in missing:
            if d in fallbacks:
                fb = fallbacks[d]
                r, c = fb["row"], fb["col"]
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
    """Run model forward prediction wrapper on normalized X_sample."""
    return predict(model, X_sample, rain_scale=rain_scale)


def compute_taluka_summary(cells_df: pd.DataFrame) -> pd.DataFrame:
    """Compute area-weighted taluka averages using cell_taluka_overlap.csv."""
    overlap_df = load_cell_taluka_overlap()
    talukas_gj = load_talukas_geojson()

    metrics = ["tmax", "tmin", "rain", "actual_tmax", "actual_tmin", "actual_rain"]
    merged = overlap_df.merge(cells_df[["row", "col"] + metrics], on=["row", "col"], how="inner")

    grouped = merged.groupby("taluka_id")
    rows = []
    for t_id, group in grouped:
        total_w = group["area_fraction"].sum()
        row_dict = {"taluka_id": int(t_id)}
        for m in metrics:
            row_dict[m] = float((group[m] * group["area_fraction"]).sum() / total_w) if total_w > 0 else 0.0
        rows.append(row_dict)

    summary_df = pd.DataFrame(rows)
    meta_records = []
    for f in talukas_gj["features"]:
        p = f["properties"]
        meta_records.append({
            "taluka_id": int(p["taluka_id"]),
            "taluka": p["taluka"],
            "district": p["current_district"],
            "area_km2": float(p.get("area_km2", 0.0)),
            "n_cells": int(p.get("n_cells", 1)),
        })
    meta_df = pd.DataFrame(meta_records)
    return meta_df.merge(summary_df, on="taluka_id", how="left")