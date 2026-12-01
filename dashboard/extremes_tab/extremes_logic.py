"""Extreme climate events logic, threshold definitions, and verification matrices.

Reads bundle data files:
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/meta.json`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
Provides `get_extreme_events_data()`, `compute_event_matrix()`, and `find_longest_streak()`.
Called by `extremes_view.py`.
"""

# ---- Imports ----
from datetime import date, timedelta
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.common.data_loader import (
    load_actual_data,
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_forecast_data,
    load_meta,
    load_talukas_geojson,
)
from dashboard.common.district_logic import FIRST_DATE, get_nearest_fallback_cells

# ---- Constants ----
TOTAL_DAYS = 1728  # 2022-01-01 to 2026-09-24 (2026 ends on 2026-09-24)
PARTIAL_YEAR = 2026
PARTIAL_END_DATE = date(2026, 9, 24)

EVENT_FIXED = [
    ("Very hot days (max temp 40 C or more)", "tmax", 40.0),
    ("Heavy rain days (64.5 mm or more)", "rain", 64.5),
    ("Very heavy rain days (115.6 mm or more)", "rain", 115.6),
]

EVENT_UNUSUAL = [
    ("Hottest 5% of days for this area", "tmax", 95.0),
    ("Rainiest 5% of wet days for this area", "rain", 95.0),
    ("Rainiest 1% of wet days for this area", "rain", 99.0),
    ("Rainiest 0.1% of wet days for this area", "rain", 99.9),
]


# ---- Cached loaders ----
@st.cache_data
def get_extreme_events_data() -> Dict[str, Any]:
    """Precompute area-weighted daily time series for all 36 districts and 360 talukas.

    Computes multi-year arrays (2022-01-01 to 2026-09-24) for both actual and forecast.
    Baseline percentiles for 'Unusual for this area' are computed from the 2022-2025 actual series.

    Returns:
        Dict with keys: dates, years, months, districts, dist_ac, dist_fc, dist_thresholds,
        taluka_meta_df, taluka_ac, taluka_fc, taluka_thresholds.
    """
    ac = load_actual_data()    # [T, 3, 67, 91] physical
    fc = load_forecast_data()  # [T, 3, 67, 91] physical
    T = ac.shape[0]

    meta = load_meta()
    districts = meta["districts"]
    N_dist = len(districts)

    dates = [FIRST_DATE + timedelta(days=i) for i in range(T)]
    years = np.array([d.year for d in dates])
    months = np.array([d.month for d in dates])
    mask_base = (years <= 2025)

    dist_overlap = load_cell_district_overlap()
    fallbacks = get_nearest_fallback_cells(version="v3")

    # 1. District level time series (actual and forecast)
    dist_ac = {}
    dist_fc = {}
    for v_name, v_idx in [("tmax", 0), ("rain", 2)]:
        ac_2d = ac[:, v_idx, :, :]
        fc_2d = fc[:, v_idx, :, :]
        if v_name == "rain":
            ac_2d = np.clip(ac_2d, 0.0, None)
            fc_2d = np.clip(fc_2d, 0.0, None)

        mat_ac = np.zeros((T, N_dist), dtype=np.float32)
        mat_fc = np.zeros((T, N_dist), dtype=np.float32)
        for j, d in enumerate(districts):
            sub = dist_overlap[dist_overlap["district"] == d]
            tot_w = sub["area_fraction"].sum()
            if tot_w > 0:
                rows = sub["row"].values
                cols = sub["col"].values
                w = (sub["area_fraction"].values / tot_w).astype(np.float32)
                mat_ac[:, j] = ac_2d[:, rows, cols] @ w
                mat_fc[:, j] = fc_2d[:, rows, cols] @ w
            else:
                # Fallback for districts without direct land cell centroid intersection (Mumbai)
                fb = fallbacks.get(d, {"row": 31, "col": 4})
                mat_ac[:, j] = ac_2d[:, fb["row"], fb["col"]]
                mat_fc[:, j] = fc_2d[:, fb["row"], fb["col"]]
        dist_ac[v_name] = mat_ac
        dist_fc[v_name] = mat_fc

    # 2. District thresholds from ACTUAL series over 2022-2025 baseline
    dist_thresholds = {
        "tmax_95": np.percentile(dist_ac["tmax"][mask_base], 95.0, axis=0),
        "rain_95": np.zeros(N_dist, dtype=np.float32),
        "rain_99": np.zeros(N_dist, dtype=np.float32),
        "rain_99.9": np.zeros(N_dist, dtype=np.float32),
    }
    for j in range(N_dist):
        rain_vals = dist_ac["rain"][mask_base, j]
        wet = rain_vals[rain_vals >= 1.0]
        if len(wet) > 0:
            dist_thresholds["rain_95"][j] = np.percentile(wet, 95.0)
            dist_thresholds["rain_99"][j] = np.percentile(wet, 99.0)
            dist_thresholds["rain_99.9"][j] = np.percentile(wet, 99.9)

    # 3. Taluka level time series (actual and forecast)
    talukas_gj = load_talukas_geojson()
    tal_overlap = load_cell_taluka_overlap()
    taluka_records = []
    for f in talukas_gj["features"]:
        p = f["properties"]
        taluka_records.append({
            "taluka_id": int(p["taluka_id"]),
            "taluka": p["taluka"],
            "district": p["current_district"],
            "area_km2": float(p.get("area_km2", 0.0)),
        })
    taluka_meta_df = pd.DataFrame(taluka_records)
    N_tal = len(taluka_meta_df)

    taluka_ac = {}
    taluka_fc = {}
    for v_name, v_idx in [("tmax", 0), ("rain", 2)]:
        ac_2d = ac[:, v_idx, :, :]
        fc_2d = fc[:, v_idx, :, :]
        if v_name == "rain":
            ac_2d = np.clip(ac_2d, 0.0, None)
            fc_2d = np.clip(fc_2d, 0.0, None)

        mat_ac = np.zeros((T, N_tal), dtype=np.float32)
        mat_fc = np.zeros((T, N_tal), dtype=np.float32)
        for j, r in taluka_meta_df.iterrows():
            t_id = r["taluka_id"]
            sub = tal_overlap[tal_overlap["taluka_id"] == t_id]
            tot_w = sub["area_fraction"].sum()
            if tot_w > 0:
                rows = sub["row"].values
                cols = sub["col"].values
                w = (sub["area_fraction"].values / tot_w).astype(np.float32)
                mat_ac[:, j] = ac_2d[:, rows, cols] @ w
                mat_fc[:, j] = fc_2d[:, rows, cols] @ w
            else:
                d_idx = districts.index(r["district"]) if r["district"] in districts else 0
                mat_ac[:, j] = dist_ac[v_name][:, d_idx]
                mat_fc[:, j] = dist_fc[v_name][:, d_idx]
        taluka_ac[v_name] = mat_ac
        taluka_fc[v_name] = mat_fc

    # 4. Taluka thresholds from ACTUAL series over 2022-2025 baseline
    taluka_thresholds = {
        "tmax_95": np.percentile(taluka_ac["tmax"][mask_base], 95.0, axis=0),
        "rain_95": np.zeros(N_tal, dtype=np.float32),
        "rain_99": np.zeros(N_tal, dtype=np.float32),
        "rain_99.9": np.zeros(N_tal, dtype=np.float32),
    }
    for j in range(N_tal):
        rain_vals = taluka_ac["rain"][mask_base, j]
        wet = rain_vals[rain_vals >= 1.0]
        if len(wet) > 0:
            taluka_thresholds["rain_95"][j] = np.percentile(wet, 95.0)
            taluka_thresholds["rain_99"][j] = np.percentile(wet, 99.0)
            taluka_thresholds["rain_99.9"][j] = np.percentile(wet, 99.9)

    return {
        "dates": dates,
        "years": years,
        "months": months,
        "districts": districts,
        "dist_ac": dist_ac,
        "dist_fc": dist_fc,
        "dist_thresholds": dist_thresholds,
        "taluka_meta_df": taluka_meta_df,
        "taluka_ac": taluka_ac,
        "taluka_fc": taluka_fc,
        "taluka_thresholds": taluka_thresholds,
    }


# ---- Pure helpers ----
def compute_event_matrix(
    year: int,
    how_to_count: str,
    event_label: str,
    data: Dict[str, Any],
    apply_rain_scale: bool = False,
) -> Dict[str, Any]:
    """Compute binary event indicator matrices and counts for a specified year.

    Applies the optional 1.164 rain bias multiplier to forecast rainfall only.

    Args:
        year: Analysis year (2022..2026).
        how_to_count: 'Fixed limits' or 'Unusual for this area'.
        event_label: Descriptive event string matching EVENT_FIXED or EVENT_UNUSUAL.
        data: Precomputed data dictionary from `get_extreme_events_data()`.
        apply_rain_scale: Whether to scale forecast rainfall by 1.164.

    Returns:
        Dict of binary indicator matrices for actual and forecast, daily counts, and slices.
    """
    years = data["years"]
    yr_mask = (years == year)
    dates_yr = [d for d, m in zip(data["dates"], yr_mask) if m]
    months_yr = data["months"][yr_mask]

    if how_to_count == "Fixed limits":
        matched = [e for e in EVENT_FIXED if e[0] == event_label]
        _, var, fixed_th = matched[0] if matched else EVENT_FIXED[0]
        dist_th = fixed_th
        taluka_th = fixed_th
    else:
        matched = [e for e in EVENT_UNUSUAL if e[0] == event_label]
        _, var, pct = matched[0] if matched else EVENT_UNUSUAL[0]
        if var == "tmax":
            dist_th = data["dist_thresholds"]["tmax_95"]
            taluka_th = data["taluka_thresholds"]["tmax_95"]
        else:
            pct_key = {95.0: "rain_95", 99.0: "rain_99", 99.9: "rain_99.9"}.get(pct, "rain_95")
            dist_th = data["dist_thresholds"][pct_key]
            taluka_th = data["taluka_thresholds"][pct_key]

    meta = load_meta()
    rain_scale_k = float(meta.get("rain_scale_k", 1.164)) if (var == "rain" and apply_rain_scale) else 1.0

    # District series (apply rain correction to forecast rain only)
    dist_ac_yr = data["dist_ac"][var][yr_mask]
    dist_fc_yr = data["dist_fc"][var][yr_mask] * rain_scale_k

    if np.isscalar(dist_th):
        dist_event_ac = (dist_ac_yr >= dist_th)
        dist_event_fc = (dist_fc_yr >= dist_th)
    else:
        dist_event_ac = (dist_ac_yr >= dist_th[None, :])
        dist_event_fc = (dist_fc_yr >= dist_th[None, :])

    # Taluka series (apply rain correction to forecast rain only)
    taluka_ac_yr = data["taluka_ac"][var][yr_mask]
    taluka_fc_yr = data["taluka_fc"][var][yr_mask] * rain_scale_k

    if np.isscalar(taluka_th):
        taluka_event_ac = (taluka_ac_yr >= taluka_th)
        taluka_event_fc = (taluka_fc_yr >= taluka_th)
    else:
        taluka_event_ac = (taluka_ac_yr >= taluka_th[None, :])
        taluka_event_fc = (taluka_fc_yr >= taluka_th[None, :])

    dist_day_counts = dist_event_ac.sum(axis=0)
    taluka_day_counts = taluka_event_ac.sum(axis=0)

    return {
        "dates_yr": dates_yr,
        "months_yr": months_yr,
        "dist_event_ac": dist_event_ac,
        "dist_event_fc": dist_event_fc,
        "taluka_event_ac": taluka_event_ac,
        "taluka_event_fc": taluka_event_fc,
        "dist_day_counts": dist_day_counts,
        "taluka_day_counts": taluka_day_counts,
        "dist_ac_yr": dist_ac_yr,
        "dist_fc_yr": dist_fc_yr,
        "taluka_ac_yr": taluka_ac_yr,
        "taluka_fc_yr": taluka_fc_yr,
        "var": var,
    }


def find_longest_streak(binary_vec: np.ndarray) -> int:
    """Calculate the longest consecutive True run in a 1D boolean array."""
    max_streak = 0
    curr = 0
    for val in binary_vec:
        if val:
            curr += 1
            if curr > max_streak:
                max_streak = curr
        else:
            curr = 0
    return max_streak
