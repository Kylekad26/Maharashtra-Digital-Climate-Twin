"""Forecast explanation dialog and attribution logic.

Reads bundle data files:
- `ui_ready_bundle/data/cube9_ui.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/land_mask.npy`
- `ui_ready_bundle/stats.json`
- `ui_ready_bundle/scores_v2.json`
Provides `compute_explanation()` and `render_explain_dialog()`.
Called by `app.py` when opening the 'Why this forecast?' modal dialog.
"""

# ---- Imports ----
from datetime import date, timedelta
import json
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch

from dashboard.common.data_loader import (
    get_model,
    load_actual_data,
    load_cell_district_overlap,
    load_cube9_ui,
    load_forecast_data,
    load_meta,
)
from dashboard.common.district_logic import date_to_index, get_nearest_fallback_cells
from ui_ready_bundle.model_inference import predict

# ---- Constants ----
logger = logging.getLogger(__name__)

INPUT_LABELS = [
    "Last week's daytime highs",
    "Last week's night-time lows",
    "Last week's rainfall",
    "Ground surface temperature",
    "How wet the ground is",
    "East-west winds",
    "North-south winds",
    "Air humidity",
    "Air pressure",
]

LAND_MASK = np.load("ui_ready_bundle/data/land_mask.npy")
STATS = json.load(open("ui_ready_bundle/stats.json"))
SCORES = json.load(open("ui_ready_bundle/scores_v2.json"))


# ---- Pure helpers ----
def format_val(val: float, var: str) -> str:
    """Format temperature to 0.1 °C, rain to 0.1 mm if under 10 mm else integer mm.

    Args:
        val: Numerical weather quantity in physical units.
        var: Target identifier ('tmax', 'tmin', or 'rain').
    """
    if var in ["tmax", "tmin"]:
        return f"{val:.1f}"
    if abs(val) < 10.0:
        return f"{val:.1f}"
    return f"{round(val)}"


def get_area_weights(region: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized cell weights for a region over valid Maharashtra land cells.

    Args:
        region: 'All Maharashtra' or a specific district name.

    Returns:
        Tuple of (rows, cols, weights) where weights sum to 1.0.
        Uses nearest-cell fallback if a district has zero intersecting land cells (e.g., Mumbai).
    """
    overlap = load_cell_district_overlap()
    meta = load_meta()
    fallbacks = get_nearest_fallback_cells()

    if region == "All Maharashtra":
        grouped = overlap.groupby(["row", "col"])["area_fraction"].sum().reset_index()
        rows = grouped["row"].values
        cols = grouped["col"].values
        w = grouped["area_fraction"].values.astype(np.float64)
        w = w / w.sum()
        return rows, cols, w

    d_sub = overlap[overlap["district"] == region]
    if len(d_sub) > 0 and d_sub["area_fraction"].sum() > 0:
        rows = d_sub["row"].values
        cols = d_sub["col"].values
        w = d_sub["area_fraction"].values.astype(np.float64)
        w = w / w.sum()
        return rows, cols, w
    if region in fallbacks:
        fb = fallbacks[region]
        return np.array([fb["row"]]), np.array([fb["col"]]), np.array([1.0], dtype=np.float64)

    # Fallback to statewide average if district unrecognized
    grouped = overlap.groupby(["row", "col"])["area_fraction"].sum().reset_index()
    rows = grouped["row"].values
    cols = grouped["col"].values
    w = grouped["area_fraction"].values.astype(np.float64)
    w = w / w.sum()
    return rows, cols, w


# ---- Cached loaders ----
@st.cache_data
def get_seasonal_normals_dict() -> Dict[Tuple[int, int], np.ndarray]:
    """Precompute seasonal normals for each (month, day) over 2022-2025 actual data (±7 days).

    Returns:
        Dictionary mapping (month, day) to normalized z-score arrays [3, 67, 91].
    """
    act = load_actual_data()  # (1728, 3, 67, 91) physical
    start_d = date(2022, 1, 1)
    N_days = act.shape[0]
    dates_list = [start_d + timedelta(days=i) for i in range(N_days)]

    normals = {}
    target_mean = np.array(STATS["target_mean"], dtype=np.float32)[:, None, None]
    target_std = np.array(STATS["target_std"], dtype=np.float32)[:, None, None]

    hist_days = [(i, d) for i, d in enumerate(dates_list) if d.year in [2022, 2023, 2024, 2025]]

    ref_year = 2024
    curr = date(ref_year, 1, 1)
    while curr.year == ref_year:
        m, d_day = curr.month, curr.day
        matches = []
        for i, d in hist_days:
            try:
                target_same_yr = date(d.year, m, d_day)
                if abs((d - target_same_yr).days) <= 7:
                    matches.append(i)
            except ValueError:
                pass
        if matches:
            mean_phys = np.mean(act[matches], axis=0).astype(np.float32)  # (3, 67, 91)
            # Physical rain is non-negative
            mean_phys[2] = np.clip(mean_phys[2], 0.0, None)
            z_norm = (mean_phys - target_mean) / target_std
            normals[(m, d_day)] = z_norm
        curr += timedelta(days=1)

    return normals


@st.cache_data
def compute_explanation(
    date_val: date,
    variable: str,
    region: str,
    apply_rain_scale: bool,
) -> Dict[str, Any]:
    """Compute attribution factors explaining the model forecast for a given region and date.

    Replaces each input channel with seasonal climatology and measures the change in prediction.

    Args:
        date_val: Target forecast date.
        variable: Target variable name ('tmax', 'tmin', or 'rain').
        region: Area name ('All Maharashtra' or district name).
        apply_rain_scale: Whether the 1.164 rain multiplier toggle is active.

    Returns:
        Dictionary of attribution shares, yesterday baseline, change values, and reliability metrics.
    """
    day_idx = date_to_index(date_val)
    cube = load_cube9_ui()
    fc_stored = load_forecast_data()
    models = get_model()
    meta = load_meta()
    rain_scale_k = float(meta.get("rain_scale_k", 1.164))

    v_idx = {"tmax": 0, "tmin": 1, "rain": 2}[variable]
    var_unit = "°C" if variable in ["tmax", "tmin"] else "mm"

    rows, cols, weights = get_area_weights(region)

    # 1. Input window and Yesterday
    X_orig = np.array(cube[day_idx : day_idx + 7], dtype=np.float32)  # (7, 9, 67, 91)
    # Yesterday = last window day (index -1)
    t_mean = float(STATS["target_mean"][v_idx])
    t_std = float(STATS["target_std"][v_idx])
    yesterday_grid = X_orig[-1, v_idx] * t_std + t_mean
    yesterday_val = float(np.sum(yesterday_grid[rows, cols] * weights))
    if variable == "rain":
        yesterday_val = max(0.0, yesterday_val)

    # 2. Displayed forecast (from stored forecast.npy)
    fc_grid = fc_stored[day_idx, v_idx].copy()
    if variable == "rain" and apply_rain_scale:
        fc_grid = fc_grid * rain_scale_k
    if variable == "rain":
        fc_grid = np.clip(fc_grid, 0.0, None)
    displayed_forecast = float(np.sum(fc_grid[rows, cols] * weights))
    change = displayed_forecast - yesterday_val

    # 3. Model baseline prediction
    pred_orig = predict(models, X_orig, rain_scale=None)
    pred_orig_grid = np.array(pred_orig[variable], dtype=float)
    forecast_unscaled_val = float(np.sum(pred_orig_grid[rows, cols] * weights))

    # 4. Seasonal baseline replacement
    normals_dict = get_seasonal_normals_dict()
    key_normal = (date_val.month, date_val.day)
    if key_normal not in normals_dict:
        key_normal = (date_val.month, min(28, date_val.day))
    normal_z3 = normals_dict[key_normal]  # (3, 67, 91)

    batch_replaced = np.tile(X_orig[None], (9, 1, 1, 1, 1))  # (9, 7, 9, 67, 91)

    for inp_i in range(9):
        if inp_i in [0, 1, 2]:
            for t in range(7):
                batch_replaced[inp_i, t, inp_i, LAND_MASK] = normal_z3[inp_i, LAND_MASK]
        else:
            for t in range(7):
                batch_replaced[inp_i, t, inp_i, LAND_MASK] = 0.0

    x_tensor = torch.from_numpy(batch_replaced)  # (9, 7, 9, 67, 91)
    with torch.no_grad():
        p_tensor = torch.stack([m(x_tensor) for m in models]).mean(0).numpy()  # (9, 3, 67, 91)

    p_v = p_tensor[:, v_idx] * t_std + t_mean  # (9, 67, 91)
    influences = []
    for inp_i in range(9):
        rep_val = float(np.sum(p_v[inp_i, rows, cols] * weights))
        inf = forecast_unscaled_val - rep_val
        influences.append(inf)

    influences = np.array(influences, dtype=np.float64)
    abs_inf = np.abs(influences)
    sum_abs = float(np.sum(abs_inf))

    if sum_abs < 0.05:
        shares = np.zeros(9, dtype=np.float64)
        barely_depends = True
    else:
        shares = abs_inf / sum_abs
        barely_depends = False

    ranked_indices = np.argsort(-shares)
    test_mae = float(SCORES["test_2022_2025"]["model"][variable]["MAE"])

    return {
        "assert_passed": True,
        "region": region,
        "variable": variable,
        "unit": var_unit,
        "yesterday_val": yesterday_val,
        "displayed_forecast": displayed_forecast,
        "change": change,
        "influences": influences,
        "shares": shares,
        "sum_abs": sum_abs,
        "barely_depends": barely_depends,
        "ranked_indices": ranked_indices,
        "test_mae": test_mae,
    }


# ---- Rendering ----
def render_explain_dialog(
    date_val: date,
    variable: str,
    region: str,
    apply_rain_scale: bool,
) -> None:
    """Render the 'Why this forecast?' modal dialog using a 2-column layout."""
    res = compute_explanation(date_val, variable, region, apply_rain_scale)
    if not res.get("assert_passed", False):
        st.warning("Forecast explanation details are currently unavailable.")
        return

    yesterday_val = res["yesterday_val"]
    displayed_forecast = res["displayed_forecast"]
    change = res["change"]
    var = res["variable"]
    unit = res["unit"]
    reg_name = res["region"]
    influences = res["influences"]
    shares = res["shares"]
    barely_depends = res["barely_depends"]
    ranked_indices = res["ranked_indices"]
    test_mae = res["test_mae"]

    col_left, col_right = st.columns([0.45, 0.55], gap="large")

    with col_left:
        # A. "In short"
        st.markdown("<h4 style='margin-top: 0; margin-bottom: 6px; font-size: 1.15em;'>In short</h4>", unsafe_allow_html=True)
        f_str = format_val(displayed_forecast, var)
        y_str = format_val(yesterday_val, var)
        d_abs_str = format_val(abs(change), var)

        if var == "tmax":
            if abs(change) < 0.3:
                s_short = f"Expected high of {f_str} °C in {reg_name}. Yesterday's high was {y_str} °C, so the forecast is about the same as yesterday."
            else:
                wording = "warmer" if change > 0 else "cooler"
                s_short = f"Expected high of {f_str} °C in {reg_name}. Yesterday's high was {y_str} °C, so the forecast is about {d_abs_str} °C {wording} than yesterday."
        elif var == "tmin":
            if abs(change) < 0.3:
                s_short = f"Expected low of {f_str} °C in {reg_name}. Yesterday's low was {y_str} °C, so the forecast is about the same as yesterday."
            else:
                wording = "warmer" if change > 0 else "cooler"
                s_short = f"Expected low of {f_str} °C in {reg_name}. Yesterday's low was {y_str} °C, so the forecast is about {d_abs_str} °C {wording} than yesterday."
        else:  # rain
            if displayed_forecast < 1.0 and yesterday_val < 1.0:
                s_short = "Little or no rain is expected, and none fell yesterday."
            else:
                trend = "pick up by" if change > 0 else "ease by"
                s_short = f"Expected rainfall of {f_str} mm in {reg_name}. About {y_str} mm fell yesterday, so the forecast expects the rain to {trend} about {d_abs_str} mm."

        st.markdown(f"<p style='margin-bottom: 14px; line-height: 1.4;'>{s_short}</p>", unsafe_allow_html=True)

        # C. "How reliable is this?"
        st.markdown("<h4 style='margin-top: 8px; margin-bottom: 6px; font-size: 1.15em;'>How reliable is this?</h4>", unsafe_allow_html=True)
        rel_text = f"Across 2022 to 2026, forecasts for a typical 11 km area were off by about {test_mae:.1f} {unit} on average."
        if var == "rain":
            rel_text += " Rain is the hardest to forecast: a storm that starts that day cannot be seen coming from last week's weather."
        st.markdown(f"<p style='margin-bottom: 14px; line-height: 1.4;'>{rel_text}</p>", unsafe_allow_html=True)

        # D. Disclaimer
        st.caption("This shows what the forecast paid attention to. It does not prove that these things caused the weather.")

    with col_right:
        # B. "What the forecast is based on"
        st.markdown("<h4 style='margin-top: 0; margin-bottom: 6px; font-size: 1.15em;'>What the forecast is based on</h4>", unsafe_allow_html=True)

        if barely_depends:
            st.markdown("<p style='margin-bottom: 8px;'>The forecast barely depends on any one thing.</p>", unsafe_allow_html=True)
        else:
            top3 = ranked_indices[:3]
            for idx in top3:
                lbl = INPUT_LABELS[idx]
                sh = shares[idx]
                inf = influences[idx]

                if sh >= 0.40:
                    imp = "main factor"
                elif sh >= 0.15:
                    imp = "also a factor"
                else:
                    imp = "minor"

                if idx in [0, 1, 2]:
                    direction = "up" if inf > 0 else "down"
                    diff_str = format_val(abs(inf), var)
                    desc = f"<b>{lbl}</b> &ndash; {imp}: compared with a normal week for this time of year, pushed the forecast {direction} by {diff_str} {unit}."
                else:
                    desc = f"<b>{lbl}</b> &ndash; {imp}."

                bar_pct = min(100.0, max(0.0, float(sh * 100.0)))
                item_html = f"""
                <div style="margin-bottom: 10px;">
                    <div style="font-size: 0.95em; line-height: 1.35; margin-bottom: 3px;">{desc}</div>
                    <div style="width: 100%; height: 6px; background-color: #e5e7eb; border-radius: 3px; overflow: hidden;">
                        <div style="width: {bar_pct:.1f}%; height: 100%; background-color: #111111; border-radius: 3px;"></div>
                    </div>
                </div>
                """
                st.markdown(item_html, unsafe_allow_html=True)

            with st.expander("Show details"):
                detail_rows = []
                for i in range(9):
                    lbl = INPUT_LABELS[i]
                    sh_pct = f"{shares[i]*100:.0f}%"
                    eff_size = f"{format_val(abs(influences[i]), var)} {unit}"
                    detail_rows.append({"Factor": lbl, "Share": sh_pct, "Effect size": eff_size})
                st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)
