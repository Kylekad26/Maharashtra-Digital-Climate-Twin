"""Time-series chart component comparing daily forecasts and actual observations.

Reads bundle data files:
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/meta.json`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
Provides `compute_all_area_series()` and `render_forecast_vs_actual_chart()`.
Called by `app.py` inside the Map View tab.
"""

# ---- Imports ----
from datetime import date, timedelta
from typing import Any, Dict

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.common.data_loader import (
    load_actual_data,
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_forecast_data,
    load_meta,
    load_talukas_geojson,
)
from dashboard.common.district_logic import FIRST_DATE, VARIABLES, get_nearest_fallback_cells


# ---- Cached loaders ----
@st.cache_data
def compute_all_area_series(
    area_type: str,
    area_id: str,
    variable: str,
    apply_rain_scale: bool,
) -> Dict[str, Any]:
    """Compute the complete multi-day time series for an area via vectorized weighting.

    Args:
        area_type: 'state', 'district', or 'taluka'.
        area_id: Area identifier ('All Maharashtra', district name, or taluka ID/name).
        variable: Target variable ('tmax', 'tmin', or 'rain').
        apply_rain_scale: Whether the 1.164 rain multiplier toggle is active.

    Returns:
        Dict with keys:
          'predicted': 1D ndarray [T] in physical units.
          'actual': 1D ndarray [T] in physical units.
          'area_name': Display name string.
          'is_small_or_fallback': Boolean indicating sub-grid or fallback area.
    """
    fc = load_forecast_data()  # [T, 3, 67, 91]
    ac = load_actual_data()    # [T, 3, 67, 91]
    T = fc.shape[0]
    var_idx = {"tmax": 0, "tmin": 1, "rain": 2}[variable]

    meta = load_meta()
    rain_scale_k = float(meta.get("rain_scale_k", 1.164)) if (variable == "rain" and apply_rain_scale) else 1.0

    is_small_or_fallback = False
    area_name = area_id

    if area_type == "state":
        area_name = "All Maharashtra"
        dist_overlap = load_cell_district_overlap()
        # Sum area fraction per cell across all districts to get cell weight in state
        cell_weights = dist_overlap.groupby(["row", "col"], as_index=False)["area_fraction"].sum()
        rows = cell_weights["row"].values
        cols = cell_weights["col"].values
        w = cell_weights["area_fraction"].values
        w = w / w.sum()

        fc_cells = fc[:, var_idx, rows, cols]  # [T, N]
        ac_cells = ac[:, var_idx, rows, cols]  # [T, N]

        pred = (fc_cells @ w) * rain_scale_k
        actual = ac_cells @ w

    elif area_type == "district":
        area_name = area_id.title()
        dist_overlap = load_cell_district_overlap()
        d_sub = dist_overlap[dist_overlap["district"] == area_id]
        total_w = d_sub["area_fraction"].sum()

        if total_w > 0:
            rows = d_sub["row"].values
            cols = d_sub["col"].values
            w = d_sub["area_fraction"].values / total_w

            fc_cells = fc[:, var_idx, rows, cols]
            ac_cells = ac[:, var_idx, rows, cols]

            pred = (fc_cells @ w) * rain_scale_k
            actual = ac_cells @ w
        else:
            # Fallback for coastal districts with no direct land cell centroids (Mumbai)
            is_small_or_fallback = True
            fallbacks = get_nearest_fallback_cells(version="v3")
            fb = fallbacks.get(area_id, {"row": 31, "col": 4})
            r, c = fb["row"], fb["col"]
            pred = fc[:, var_idx, r, c] * rain_scale_k
            actual = ac[:, var_idx, r, c]

    else:  # taluka
        talukas_gj = load_talukas_geojson()
        tal_match = [f for f in talukas_gj["features"] if str(f["properties"].get("taluka_id")) == str(area_id)]
        if not tal_match:
            tal_match = [f for f in talukas_gj["features"] if f["properties"].get("taluka") == str(area_id)]

        if tal_match:
            feat = tal_match[0]
            area_name = feat["properties"].get("taluka", str(area_id)).title()
            area_km2 = float(feat["properties"].get("area_km2", 0.0))
            if area_km2 < 116.0:
                is_small_or_fallback = True
            t_id = feat["properties"]["taluka_id"]
        else:
            area_name = str(area_id).title()
            t_id = area_id

        tal_overlap = load_cell_taluka_overlap()
        t_sub = tal_overlap[tal_overlap["taluka_id"] == t_id]
        tot_w = t_sub["area_fraction"].sum()

        if tot_w > 0:
            rows = t_sub["row"].values
            cols = t_sub["col"].values
            w = t_sub["area_fraction"].values / tot_w

            fc_cells = fc[:, var_idx, rows, cols]
            ac_cells = ac[:, var_idx, rows, cols]

            pred = (fc_cells @ w) * rain_scale_k
            actual = ac_cells @ w
        else:
            is_small_or_fallback = True
            pred = np.zeros(T)
            actual = np.zeros(T)

    if variable == "rain":
        actual = np.clip(actual, 0.0, None)
        pred = np.clip(pred, 0.0, None)

    return {
        "predicted": pred,
        "actual": actual,
        "area_name": area_name,
        "is_small_or_fallback": is_small_or_fallback,
    }


# ---- Rendering ----
def render_forecast_vs_actual_chart(
    selected_date: date,
    variable: str,
    loaded_region: str,
    apply_rain_scale: bool,
) -> None:
    """Render the interactive Plotly time-series comparison chart and summary text."""
    with st.container(border=True):
        st.subheader("Forecast vs actual over time")

        ctrl_col1, ctrl_col2 = st.columns([0.6, 0.4])

        # Area options
        if loaded_region == "All Maharashtra":
            meta = load_meta()
            districts = sorted(meta["districts"])
            area_options = ["All Maharashtra"] + districts
        else:
            talukas_gj = load_talukas_geojson()
            d_talukas = [
                f["properties"]["taluka"]
                for f in talukas_gj["features"]
                if f["properties"].get("current_district") == loaded_region
            ]
            d_talukas = sorted(list(set(d_talukas)))
            area_options = ["Whole district"] + d_talukas

        with ctrl_col1:
            selected_area_choice = st.selectbox(
                "Area",
                options=area_options,
                index=0,
                key="chart_area_select",
            )

        with ctrl_col2:
            window_days = st.selectbox(
                "Window",
                options=[30, 90],
                format_func=lambda w: f"{w} days",
                index=0,
                key="chart_window_select",
            )

        if loaded_region == "All Maharashtra":
            if selected_area_choice == "All Maharashtra":
                area_type = "state"
                area_id = "All Maharashtra"
            else:
                area_type = "district"
                area_id = selected_area_choice
        else:
            if selected_area_choice == "Whole district":
                area_type = "district"
                area_id = loaded_region
            else:
                talukas_gj = load_talukas_geojson()
                match = [
                    f for f in talukas_gj["features"]
                    if f["properties"].get("current_district") == loaded_region
                    and f["properties"].get("taluka") == selected_area_choice
                ]
                area_type = "taluka"
                area_id = match[0]["properties"]["taluka_id"] if match else selected_area_choice

        # Fetch series
        series_data = compute_all_area_series(
            area_type=area_type,
            area_id=str(area_id),
            variable=variable,
            apply_rain_scale=apply_rain_scale,
        )

        pred_full = series_data["predicted"]
        act_full = series_data["actual"]
        display_area_name = series_data["area_name"]
        if selected_area_choice == "Whole district":
            display_area_name = loaded_region.title()

        # Date window slicing
        end_idx = (selected_date - FIRST_DATE).days
        start_idx = max(0, end_idx - window_days + 1)
        actual_window_len = end_idx - start_idx + 1

        date_list = [FIRST_DATE + timedelta(days=i) for i in range(start_idx, end_idx + 1)]
        pred_slice = pred_full[start_idx : end_idx + 1]
        act_slice = act_full[start_idx : end_idx + 1]

        var_label, unit = VARIABLES[variable]

        # Build Plotly Chart
        fig = go.Figure()

        if variable == "rain":
            fig.add_trace(go.Bar(
                x=date_list,
                y=act_slice,
                name="Actual",
                marker_color="#2b5c8f",
                opacity=0.75,
                hovertemplate="%{x|%Y-%m-%d}<br>Actual: %{y:.1f} " + unit + "<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=date_list,
                y=pred_slice,
                name="Predicted",
                mode="lines+markers",
                line=dict(color="#e6550d", width=2.5),
                marker=dict(size=4),
                hovertemplate="%{x|%Y-%m-%d}<br>Predicted: %{y:.1f} " + unit + "<extra></extra>",
            ))
        else:
            accent_col = "#d95f02" if variable == "tmax" else "#3182bd"
            fig.add_trace(go.Scatter(
                x=date_list,
                y=pred_slice,
                name="Predicted",
                mode="lines",
                line=dict(color=accent_col, width=2.5, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d}<br>Predicted: %{y:.1f} " + unit + "<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=date_list,
                y=act_slice,
                name="Actual",
                mode="lines",
                line=dict(color="#1f2937", width=2.5),
                hovertemplate="%{x|%Y-%m-%d}<br>Actual: %{y:.1f} " + unit + "<extra></extra>",
            ))

        fig.add_vline(
            x=selected_date,
            line_width=1.5,
            line_dash="dot",
            line_color="#4b5563",
        )

        fig.update_layout(
            height=340,
            margin=dict(l=45, r=20, t=25, b=35),
            xaxis_title="Date",
            yaxis_title=f"{var_label} ({unit})",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
            hovermode="x unified",
            template="plotly_white",
        )

        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        # Summary sentences
        diffs = np.abs(pred_slice - act_slice)
        mae = float(np.mean(diffs))

        if variable == "rain":
            s1 = f"Across these {actual_window_len} days the forecast was off by about {round(mae)} {unit} on average for {display_area_name}."
        else:
            s1 = f"Across these {actual_window_len} days the forecast was off by about {mae:.1f} {unit} on average for {display_area_name}."
        st.write(s1)

        if variable == "rain":
            sum_pred = round(float(np.sum(pred_slice)))
            sum_act = round(float(np.sum(act_slice)))
            s2 = f"Total rain over the period: {sum_pred} mm predicted, {sum_act} mm actual."
            st.write(s2)

        max_idx = int(np.argmax(diffs))
        miss_date = date_list[max_idx]
        miss_p = pred_slice[max_idx]
        miss_a = act_slice[max_idx]

        if variable == "rain":
            s3 = f"Biggest miss: {miss_date:%Y-%m-%d}, predicted {round(miss_p)} mm, actual {round(miss_a)} mm."
        else:
            s3 = f"Biggest miss: {miss_date:%Y-%m-%d}, predicted {miss_p:.1f} {unit}, actual {miss_a:.1f} {unit}."
        st.write(s3)

        if series_data["is_small_or_fallback"]:
            st.caption("This area is smaller than one forecast cell, so its numbers are shared with neighbouring areas.")
