"""Main view component for the Extreme Events tab.

Reads bundle data files indirectly via `extremes_logic`, `extremes_map`, and `data_loader`.
Provides `render_extreme_events_tab()`, `render_monthly_barchart()`, and `render_district_calendar_heatmap()`.
Called by `app.py`.
"""

# ---- Imports ----
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from dashboard.common.data_loader import load_geojson, load_meta
from dashboard.extremes_tab.extremes_logic import (
    EVENT_FIXED,
    EVENT_UNUSUAL,
    PARTIAL_YEAR,
    compute_event_matrix,
    find_longest_streak,
    get_extreme_events_data,
)
from dashboard.extremes_tab.extremes_map import build_extremes_folium_map


# ---- Rendering ----


def render_monthly_barchart(
    year: int,
    months_yr: np.ndarray,
    event_counts_daily: np.ndarray,
    area_title: str,
):
    """
    Renders monthly bar chart of event days Jan..Dec.
    Months with no data (Oct, Nov, Dec in 2026) are hatched/labeled 'no data'.
    """
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_counts = []
    has_data = []

    for m in range(1, 13):
        m_mask = (months_yr == m)
        if year == PARTIAL_YEAR and m > 9:
            monthly_counts.append(0)
            has_data.append(False)
        else:
            c = int(event_counts_daily[m_mask].sum())
            monthly_counts.append(c)
            has_data.append(True)

    fig = go.Figure()

    # Active months trace
    active_x = [month_names[i] for i in range(12) if has_data[i]]
    active_y = [monthly_counts[i] for i in range(12) if has_data[i]]
    fig.add_trace(go.Bar(
        x=active_x,
        y=active_y,
        name="Event days",
        marker_color="#d95f02",
        hovertemplate="%{x}: %{y} days<extra></extra>",
    ))

    # Partial / No Data months trace
    if year == PARTIAL_YEAR:
        no_data_x = [month_names[i] for i in range(12) if not has_data[i]]
        no_data_y = [max(1, max(active_y, default=1) * 0.15)] * len(no_data_x)
        fig.add_trace(go.Bar(
            x=no_data_x,
            y=no_data_y,
            name="No data",
            marker=dict(
                color="#e5e7eb",
                pattern=dict(shape="/", fillmode="replace", fgcolor="#9ca3af"),
            ),
            hoverinfo="x+name",
        ))

    fig.update_layout(
        title=f"Monthly event days ({area_title}, {year})",
        height=260,
        margin=dict(l=40, r=20, t=40, b=30),
        xaxis_title="Month",
        yaxis_title="Days",
        template="plotly_white",
        showlegend=(year == PARTIAL_YEAR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_district_calendar_heatmap(
    year: int,
    district_name: str,
    dates_yr: list,
    binary_event: np.ndarray,
    vals_yr: np.ndarray,
    var: str,
):
    """
    Weekly layout district calendar heatmap highlighting event days.
    """
    unit = "°C" if var == "tmax" else "mm"
    val_label = "Max temp" if var == "tmax" else "Rain"
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    start_weekday = dates_yr[0].weekday()
    day_of_year = np.arange(len(dates_yr))
    week = (day_of_year + start_weekday) // 7
    weekday = np.array([d.weekday() for d in dates_yr])

    hover_text = []
    for d, b, v in zip(dates_yr, binary_event, vals_yr):
        tag = "EVENT" if b else "Normal"
        hover_text.append(f"{d:%d %b %Y}: {val_label} {v:.1f} {unit} ({tag})")

    fig = go.Figure(data=go.Heatmap(
        x=week,
        y=weekday,
        z=binary_event.astype(int),
        text=hover_text,
        hoverinfo="text",
        colorscale=[[0, "#f3f4f6"], [1, "#d95f02"]],
        showscale=False,
        xgap=2,
        ygap=2,
        zmin=0,
        zmax=1,
    ))

    fig.update_layout(
        title=f"Calendar view — {district_name.title()} ({year})",
        height=200,
        margin=dict(l=40, r=20, t=40, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            tickmode="array",
            tickvals=list(range(7)),
            ticktext=weekdays,
            autorange="reversed",
        ),
        template="plotly_white",
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_extreme_events_tab(apply_rain_scale: bool = None):
    """
    Main renderer for the Extreme Events tab.
    """
    geojson = load_geojson()
    meta_districts = sorted(list(set(f["properties"]["district"] for f in geojson["features"])))
    region_options = ["All Maharashtra"] + meta_districts

    if "extreme_loaded_district" not in st.session_state:
        st.session_state.extreme_loaded_district = "All Maharashtra"

    data = get_extreme_events_data()

    # Left sidebar controls
    with st.sidebar:
        with st.container(border=True):
            st.subheader("Extreme Events")
            year = st.selectbox("Year", options=[2022, 2023, 2024, 2025, 2026], index=2, key="extreme_year")

            how_to_count = st.selectbox(
                "How to count",
                options=["Fixed limits", "Unusual for this area"],
                index=0,
                key="extreme_how_to_count",
            )

            with st.popover("ⓘ Info"):
                st.write(
                    "Fixed limits were set for station records. This data runs about 1.5 C cooler for max "
                    "temperature and averages rain over 11 km areas, so very hot and heavy rain days can be undercounted."
                )

            if how_to_count == "Fixed limits":
                event_options = [e[0] for e in EVENT_FIXED]
            else:
                event_options = [e[0] for e in EVENT_UNUSUAL]

            event_label = st.radio("Event type", options=event_options, key="extreme_event_type")

            # Check if selected event is rain
            matched_fixed = [e for e in EVENT_FIXED if e[0] == event_label]
            matched_unusual = [e for e in EVENT_UNUSUAL if e[0] == event_label]
            curr_var = (matched_fixed[0][1] if matched_fixed else (matched_unusual[0][1] if matched_unusual else "tmax"))

            meta = load_meta()
            rain_scale_k = float(meta.get("rain_scale_k", 1.164))

            if "rain_bias_corrected" not in st.session_state:
                st.session_state.rain_bias_corrected = True

            if curr_var == "rain":
                apply_rain_scale = st.toggle(
                    f"Bias-correct rain (x{rain_scale_k:.3f})",
                    value=st.session_state.rain_bias_corrected,
                    key="sidebar_rain_scale",
                )
                st.session_state.rain_bias_corrected = apply_rain_scale
            else:
                apply_rain_scale = st.session_state.rain_bias_corrected

    # Compute event matrix
    calc = compute_event_matrix(
        year=year,
        how_to_count=how_to_count,
        event_label=event_label,
        data=data,
        apply_rain_scale=apply_rain_scale,
    )

    dates_yr = calc["dates_yr"]
    months_yr = calc["months_yr"]
    dist_event_ac = calc["dist_event_ac"]  # (days, N_dist)
    dist_event_fc = calc["dist_event_fc"]  # (days, N_dist)
    taluka_event_ac = calc["taluka_event_ac"]  # (days, N_tal)
    taluka_event_fc = calc["taluka_event_fc"]  # (days, N_tal)
    dist_day_counts = calc["dist_day_counts"]  # (N_dist,)
    taluka_day_counts = calc["taluka_day_counts"]  # (N_tal,)
    dist_ac_yr = calc["dist_ac_yr"]
    dist_fc_yr = calc["dist_fc_yr"]
    taluka_ac_yr = calc["taluka_ac_yr"]
    taluka_fc_yr = calc["taluka_fc_yr"]
    var = calc["var"]

    districts = data["districts"]
    taluka_meta_df = data["taluka_meta_df"]

    # 1. Summary line(s)
    total_area_days = int(dist_event_ac.sum())
    partial_note = " (January to 24 September only)" if year == PARTIAL_YEAR else ""
    rain_2026_note = " 2026 data is preliminary; some very heavy rain amounts may be overstated." if (year == PARTIAL_YEAR and var == "rain") else ""

    if total_area_days == 0:
        summary_sentence = f"No {event_label} were recorded in {year}{partial_note} at this level.{rain_2026_note}"
    elif how_to_count == "Fixed limits" and total_area_days < 10:
        summary_sentence = f"Only {total_area_days} such days were recorded in {year}{partial_note}; this level is rare in area averages.{rain_2026_note}"
    else:
        # Most affected district & Longest streak
        most_affected_idx = int(np.argmax(dist_day_counts))
        most_affected_dist = districts[most_affected_idx].title()
        most_affected_count = int(dist_day_counts[most_affected_idx])

        streaks = [find_longest_streak(dist_event_ac[:, j]) for j in range(len(districts))]
        max_streak_idx = int(np.argmax(streaks))
        max_streak_dist = districts[max_streak_idx].title()
        max_streak_val = streaks[max_streak_idx]

        summary_sentence = (
            f"In {year}{partial_note}, {total_area_days} area-days with {event_label} across Maharashtra. "
            f"Most affected: {most_affected_dist} ({most_affected_count} days). "
            f"Longest run: {max_streak_val} days in a row in {max_streak_dist}.{rain_2026_note}"
        )

    # Main view layout
    @st.fragment
    def render_extreme_map_and_charts():
        map_col, right_col = st.columns([0.75, 0.25])

        with right_col:
            with st.container(border=True):
                st.subheader("Region")
                with st.form("extreme_region_form", clear_on_submit=False):
                    curr_idx = region_options.index(st.session_state.extreme_loaded_district)
                    form_region = st.selectbox(
                        "Region",
                        options=region_options,
                        index=curr_idx,
                        label_visibility="collapsed",
                    )
                    load_btn = st.form_submit_button("Load", type="primary", width="stretch")

                if load_btn:
                    if st.session_state.extreme_loaded_district != form_region:
                        with st.spinner("Loading map..."):
                            st.session_state.extreme_loaded_district = form_region

        # Prepare counts dict for Map
        loaded_dist = st.session_state.extreme_loaded_district
        if loaded_dist == "All Maharashtra":
            counts_dict = {d: int(dist_day_counts[i]) for i, d in enumerate(districts)}
        else:
            # Taluka counts for this district
            d_talukas = taluka_meta_df[taluka_meta_df["district"] == loaded_dist]
            counts_dict = {}
            for idx, r in d_talukas.iterrows():
                counts_dict[r["taluka"]] = int(taluka_day_counts[idx])

        with map_col:
            st.info(summary_sentence)
            m = build_extremes_folium_map(
                counts_dict=counts_dict,
                districts_geojson=geojson,
                selected_district=loaded_dist,
            )
            st_folium(m, width="stretch", height=720, key="extreme_map", returned_objects=[])

        # Charts Section
        st.divider()
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            if loaded_dist == "All Maharashtra":
                # State-wide daily event counts (sum across districts)
                daily_event_series = dist_event_ac.sum(axis=1)
                render_monthly_barchart(year, months_yr, daily_event_series, "All Maharashtra")
            else:
                d_idx = districts.index(loaded_dist) if loaded_dist in districts else 0
                daily_event_series = dist_event_ac[:, d_idx]
                render_monthly_barchart(year, months_yr, daily_event_series, loaded_dist.title())

        with chart_col2:
            if loaded_dist == "All Maharashtra":
                # Default to most affected district, with selectbox to change
                most_idx = int(np.argmax(dist_day_counts))
                cal_dist = st.selectbox(
                    "District calendar",
                    options=[d.title() for d in districts],
                    index=most_idx,
                    key="extreme_cal_dist_select",
                )
                c_idx = districts.index(cal_dist.upper()) if cal_dist.upper() in districts else most_idx
                render_district_calendar_heatmap(
                    year,
                    cal_dist,
                    dates_yr,
                    dist_event_ac[:, c_idx],
                    dist_ac_yr[:, c_idx],
                    var,
                )
            else:
                d_idx = districts.index(loaded_dist) if loaded_dist in districts else 0
                render_district_calendar_heatmap(
                    year,
                    loaded_dist,
                    dates_yr,
                    dist_event_ac[:, d_idx],
                    dist_ac_yr[:, d_idx],
                    var,
                )

        # Verification Section: "Did the forecast catch these days?"
        st.divider()
        st.subheader("Did the forecast catch these days?")

        if loaded_dist == "All Maharashtra":
            ev_ac = dist_event_ac
            ev_fc = dist_event_fc
        else:
            d_idx = districts.index(loaded_dist) if loaded_dist in districts else 0
            ev_ac = dist_event_ac[:, d_idx:d_idx+1]
            ev_fc = dist_event_fc[:, d_idx:d_idx+1]

        caught_count = int(np.sum(ev_ac & ev_fc))
        missed_count = int(np.sum(ev_ac & (~ev_fc)))
        false_alarms_count = int(np.sum((~ev_ac) & ev_fc))
        total_a = caught_count + missed_count

        # "Same as yesterday" persistence baseline
        yesterday_guess = np.zeros_like(ev_ac, dtype=bool)
        yesterday_guess[1:] = ev_ac[:-1]
        cp_count = int(np.sum(ev_ac & yesterday_guess))
        fp_count = int(np.sum((~ev_ac) & yesterday_guess))

        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Caught", caught_count)
        col_m2.metric("Missed", missed_count)
        col_m3.metric("False alarms", false_alarms_count)

        if total_a == 0:
            st.write(f"There were no {event_label} to catch in {year}{partial_note}.")
        elif total_a < 10:
            st.write(
                f"Too few {event_label} to judge how well the forecast caught them{partial_note}. "
                f"The forecast flagged {caught_count} caught and {false_alarms_count} false alarms."
            )
            st.write(
                f"Too few {event_label} to judge how well a 'same as yesterday' guess would have done{partial_note}."
            )
        else:
            pct_val = (caught_count / total_a) * 100.0
            st.write(
                f"Of {total_a} {event_label}{partial_note}, the forecast flagged {caught_count} "
                f"({pct_val:.0f}%). It also flagged {false_alarms_count} days that did not happen."
            )
            pct_cp = (cp_count / total_a) * 100.0
            st.write(
                f"A simple 'same as yesterday' guess would have flagged {cp_count} of them "
                f"({pct_cp:.0f}%) but raised {fp_count} false alarms."
            )

        # Timeline for selected area
        unit = "°C" if var == "tmax" else "mm"
        if loaded_dist == "All Maharashtra":
            default_t_idx = int(np.argmax(dist_day_counts))
            time_area_name = st.selectbox(
                "Area timeline",
                options=[d.title() for d in districts],
                index=default_t_idx,
                key="extreme_verification_timeline_select",
            )
            t_idx = districts.index(time_area_name.upper()) if time_area_name.upper() in districts else default_t_idx
            tl_ac_ev = dist_event_ac[:, t_idx]
            tl_fc_ev = dist_event_fc[:, t_idx]
            tl_ac_val = dist_ac_yr[:, t_idx]
            tl_fc_val = dist_fc_yr[:, t_idx]
        else:
            d_idx = districts.index(loaded_dist) if loaded_dist in districts else 0
            time_area_name = loaded_dist.title()
            tl_ac_ev = dist_event_ac[:, d_idx]
            tl_fc_ev = dist_event_fc[:, d_idx]
            tl_ac_val = dist_ac_yr[:, d_idx]
            tl_fc_val = dist_fc_yr[:, d_idx]

        # Build timeline scatter plot
        fig_tl = go.Figure()

        # Caught days: both actual and forecast flagged
        caught_mask = tl_ac_ev & tl_fc_ev
        if np.any(caught_mask):
            fig_tl.add_trace(go.Scatter(
                x=[dates_yr[i] for i in np.where(caught_mask)[0]],
                y=[1] * int(caught_mask.sum()),
                mode="markers",
                name="Caught (actual & forecast)",
                marker=dict(
                    symbol="star",
                    size=13,
                    color="#2ca02c",
                    line=dict(width=1.5, color="#1b631b")
                ),
                customdata=np.column_stack([tl_fc_val[caught_mask], tl_ac_val[caught_mask]]),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Forecast: %{customdata[0]:.1f} " + unit + "<br>Actual: %{customdata[1]:.1f} " + unit + "<extra>Caught</extra>",
            ))

        # Missed days: actual event only (not flagged by forecast)
        missed_mask = tl_ac_ev & (~tl_fc_ev)
        if np.any(missed_mask):
            fig_tl.add_trace(go.Scatter(
                x=[dates_yr[i] for i in np.where(missed_mask)[0]],
                y=[1] * int(missed_mask.sum()),
                mode="markers",
                name="Missed (actual only)",
                marker=dict(
                    symbol="circle",
                    size=10,
                    color="#d95f02",
                ),
                customdata=np.column_stack([tl_fc_val[missed_mask], tl_ac_val[missed_mask]]),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Forecast: %{customdata[0]:.1f} " + unit + "<br>Actual: %{customdata[1]:.1f} " + unit + "<extra>Missed</extra>",
            ))

        # False alarms: forecast flagged only (not actual event)
        fa_mask = (~tl_ac_ev) & tl_fc_ev
        if np.any(fa_mask):
            fig_tl.add_trace(go.Scatter(
                x=[dates_yr[i] for i in np.where(fa_mask)[0]],
                y=[1] * int(fa_mask.sum()),
                mode="markers",
                name="False alarm (forecast only)",
                marker=dict(
                    symbol="circle-open",
                    size=10,
                    color="#1f77b4",
                    line=dict(width=2, color="#1f77b4")
                ),
                customdata=np.column_stack([tl_fc_val[fa_mask], tl_ac_val[fa_mask]]),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Forecast: %{customdata[0]:.1f} " + unit + "<br>Actual: %{customdata[1]:.1f} " + unit + "<extra>False alarm</extra>",
            ))

        # If no events occurred at all on timeline, show an empty placeholder line across year
        if not (np.any(caught_mask) or np.any(missed_mask) or np.any(fa_mask)):
            fig_tl.add_trace(go.Scatter(
                x=[dates_yr[0], dates_yr[-1]],
                y=[1, 1],
                mode="lines",
                line=dict(dash="dot", color="#d1d5db"),
                hoverinfo="skip",
                showlegend=False,
            ))

        fig_tl.update_layout(
            title=f"Event timeline — {time_area_name} ({year})",
            height=160,
            margin=dict(l=40, r=20, t=35, b=25),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0.5, 1.5]),
            xaxis=dict(showgrid=True, zeroline=False),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="closest",
        )
        st.plotly_chart(fig_tl, width="stretch", config={"displayModeBar": False})

        st.caption("Based on the forecast made from the day before; judged against ERA5-Land values, not station records.")

    render_extreme_map_and_charts()
