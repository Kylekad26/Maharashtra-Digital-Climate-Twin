"""Main Streamlit application entry point for the Maharashtra Digital Climate Twin.

Coordinates global layout, custom styling injection, persistent sidebar controls,
mode navigation, cache warm-up, and tab view routing (Map View, What-If Simulator,
Extreme Events, Results & Models).
"""

# ---- Imports ----
from datetime import date

import numpy as np
import streamlit as st
from streamlit_folium import st_folium

from dashboard.common.data_loader import (
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_cells_v3_geojson,
    load_edge_fill_geojson,
    load_geojson,
    load_mask_v3,
    load_meta,
    load_talukas_geojson,
)
from dashboard.common.district_logic import (
    FIRST_DATE,
    LAST_DATE,
    VARIABLES,
    date_to_index,
    district_summary,
)
from dashboard.map_tab.map_view import build_folium_map
from dashboard.common.styles import inject_custom_css

# ---- Page config ----
st.set_page_config(
    page_title="Maharashtra Digital Climate Twin",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Rendering ----
inject_custom_css()

# ---- State initialization ----
if "intro_shown" not in st.session_state:
    st.session_state.intro_shown = False

if "selected_district" not in st.session_state:
    st.session_state.selected_district = None

if "mode" not in st.session_state:
    st.session_state.mode = "map"

if not st.session_state.intro_shown:
    st.session_state.intro_shown = True
    st.markdown("""
    <style>
    .intro-overlay {
        position: fixed;
        top: 0; left: 0; width: 100vw; height: 100vh;
        background-color: #F5F1E8;
        z-index: 9999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        animation: fadeOutOverlay 0.8s ease-in-out 2.8s forwards;
    }
    
    /* Main Title Lockup */
    .title-lockup {
        display: flex;
        flex-direction: column;
        align-items: center;
    }
    .intro-title-container {
        display: flex;
        flex-direction: row;
        gap: 0.3em;
    }
    .intro-word {
        font-size: 4em;
        font-weight: 900;
        color: #111111;
        opacity: 0;
        animation: gentleEntrance 0.8s ease-out forwards;
    }
    .intro-word-1 { animation-delay: 0.1s; }
    .intro-word-2 { animation-delay: 0.4s; }
    
    .intro-tagline {
        font-size: 1.2em;
        font-weight: 400;
        color: #555555;
        margin-top: 10px;
        opacity: 0;
        animation: fadeInTagline 0.8s ease-out 1.2s forwards;
    }
    
    @keyframes gentleEntrance {
        0% { opacity: 0; transform: translateY(-12px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInTagline {
        0% { opacity: 0; transform: translateY(8px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeOutOverlay {
        0% { opacity: 1; }
        100% { opacity: 0; visibility: hidden; pointer-events: none; }
    }
    </style>
<div class="intro-overlay">
<div class="title-lockup">
<div class="intro-title-container">
<span class="intro-word intro-word-1">Maharashtra</span>
<span class="intro-word intro-word-2">Climate Twin</span>
</div>
<div class="intro-tagline">Simulating Maharashtra's climate, district by district</div>
</div>
</div>
    """, unsafe_allow_html=True)

# =====================================================
# MODE SWITCHER
# =====================================================
cols = st.columns(4)
modes = {
    "map": "Map View",
    "whatif": "What-If Scenario",
    "extreme": "Extreme Events",
    "results": "Results & Models"
}
for i, (m_key, m_label) in enumerate(modes.items()):
    with cols[i]:
        if st.button(m_label, type="primary" if st.session_state.mode == m_key else "secondary", width="stretch"):
            st.session_state.mode = m_key
            st.rerun()

# =====================================================
# SIDEBAR CONTROLS — use Streamlit's native collapsible sidebar
# =====================================================
# Initialize persistent sidebar state
if "app_selected_date" not in st.session_state:
    st.session_state.app_selected_date = date(2025, 5, 21)
if "app_selected_variable" not in st.session_state:
    st.session_state.app_selected_variable = "tmax"
if "rain_bias_corrected" not in st.session_state:
    st.session_state.rain_bias_corrected = True

with st.sidebar:
    st.markdown("<h1 style='font-size: 1.8em; font-weight: 900; color: #111111; line-height: 1.2; margin-top: -40px; margin-bottom: 0; padding-bottom: 0;'>Maharashtra Climate Twin</h1>", unsafe_allow_html=True)
    st.divider()

    meta_cfg = load_meta()
    rain_scale_k = float(meta_cfg.get("rain_scale_k", 1.164))

    # In Extreme Events and Results & Models tabs, hide "Prediction date" and "Variable" radio
    if st.session_state.mode not in ["extreme", "results"]:
        with st.container(border=True):
            selected_date = st.date_input(
                "Prediction date",
                value=st.session_state.app_selected_date,
                min_value=FIRST_DATE,
                max_value=LAST_DATE,
                key="sidebar_date_input",
            )
            st.session_state.app_selected_date = selected_date
            sample_index = date_to_index(selected_date)
            st.info(f"**{selected_date:%d %B %Y}**")

        with st.container(border=True):
            var_label = "View variable" if st.session_state.mode == "whatif" else "Variable"
            curr_var_idx = list(VARIABLES).index(st.session_state.app_selected_variable) if st.session_state.app_selected_variable in VARIABLES else 0
            variable = st.radio(
                var_label,
                options=list(VARIABLES),
                index=curr_var_idx,
                format_func=lambda v: f"{VARIABLES[v][0]} ({VARIABLES[v][1]})",
                key="sidebar_variable_radio",
            )
            st.session_state.app_selected_variable = variable

            if st.session_state.mode == "whatif":
                apply_rain_scale = st.toggle(
                    f"Bias-correct rain (x{rain_scale_k:.3f})",
                    value=st.session_state.rain_bias_corrected,
                    key="sidebar_rain_scale",
                )
                st.session_state.rain_bias_corrected = apply_rain_scale
            else:
                if variable == "rain":
                    apply_rain_scale = st.toggle(
                        f"Bias-correct rain (x{rain_scale_k:.3f})",
                        value=st.session_state.rain_bias_corrected,
                        key="sidebar_rain_scale",
                    )
                    st.session_state.rain_bias_corrected = apply_rain_scale
                else:
                    apply_rain_scale = st.session_state.rain_bias_corrected
    elif st.session_state.mode == "results":
        selected_date = st.session_state.app_selected_date
        sample_index = date_to_index(selected_date)
        variable = st.session_state.app_selected_variable
        apply_rain_scale = st.session_state.rain_bias_corrected

        with st.container(border=True):
            st.subheader("Results")
            res_view = st.radio(
                "View",
                options=["Scores", "How it improved"],
                index=0,
                key="results_view_select",
            )
            if res_view == "Scores":
                res_period = st.selectbox(
                    "Period",
                    options=["2022-2025 test period", "January to 24 September 2026 (preliminary)"],
                    index=0,
                    help=(
                        "The networks were trained on 2000-2018 and chosen using 2019-2021; "
                        "2022 onward was held back to measure these scores. "
                        "2026 data is preliminary and may be revised; July's very heavy rain amounts in particular may be overstated."
                    ),
                    key="results_period_select",
                )
                res_measure = st.selectbox(
                    "Measure",
                    options=[
                        "Average miss (MAE)",
                        "Big misses count more (RMSE)",
                        "Runs high or low (bias)",
                    ],
                    index=0,
                    help=(
                        "MAE: the average size of the miss, smaller is better. "
                        "RMSE: like MAE but large misses count more. "
                        "Bias: above 0 means the forecast runs too high."
                    ),
                    key="results_measure_select",
                )
                res_var = "Max temp"
            elif res_view == "How it improved":
                res_period = "2022-2025 test period"
                res_measure = "Average miss (MAE)"
                res_var = st.radio(
                    "Variable",
                    options=["Max temp", "Min temp", "Rainfall"],
                    index=0,
                    key="results_var_radio",
                )
            else:
                res_period = "2022-2025 test period"
                res_measure = "Average miss (MAE)"
                res_var = "Max temp"
    else:
        selected_date = st.session_state.app_selected_date
        sample_index = date_to_index(selected_date)
        variable = st.session_state.app_selected_variable
        apply_rain_scale = st.session_state.rain_bias_corrected

    if st.session_state.mode == "whatif":
        geojson_data = load_geojson()
        meta_districts = sorted(list(set(f["properties"]["district"] for f in geojson_data["features"])))
        whatif_region_options = ["All Maharashtra"] + meta_districts

        if "whatif_loaded_district" not in st.session_state:
            st.session_state.whatif_loaded_district = "All Maharashtra"
        if "whatif_show_cells" not in st.session_state:
            st.session_state.whatif_show_cells = False

        with st.container(border=True):
            st.subheader("Region")
            with st.form("whatif_region_sidebar_form", clear_on_submit=False):
                curr_reg_idx = whatif_region_options.index(st.session_state.whatif_loaded_district)
                selected_sidebar_region = st.selectbox(
                    "Region",
                    options=whatif_region_options,
                    index=curr_reg_idx,
                    label_visibility="collapsed",
                )
                whatif_load_btn = st.form_submit_button("Load", type="primary", width="stretch")

            if whatif_load_btn:
                if st.session_state.whatif_loaded_district != selected_sidebar_region:
                    with st.spinner("Loading map..."):
                        st.session_state.whatif_loaded_district = selected_sidebar_region

            if st.session_state.whatif_loaded_district != "All Maharashtra":
                st.session_state.whatif_show_cells = st.toggle(
                    "Show model cells",
                    value=st.session_state.whatif_show_cells,
                )
            else:
                st.session_state.whatif_show_cells = False

# =====================================================
# MAIN CONTENT
# =====================================================
if st.session_state.mode == "map":
    # Warm-up on first load
    if not st.session_state.get("map_warmed_up", False):
        with st.spinner("Preparing map..."):
            load_geojson()
            load_cells_v3_geojson()
            load_edge_fill_geojson()
            load_mask_v3()
            load_cell_district_overlap()
            load_talukas_geojson()
            load_cell_taluka_overlap()
            st.session_state.map_warmed_up = True

    geojson = load_geojson()
    summary, cells = district_summary(sample_index, apply_rain_scale=apply_rain_scale)

    if summary.empty:
        st.error("No valid land grid cells for this date.")
        st.stop()

    meta_districts = [f["properties"]["district"] for f in geojson["features"]]
    meta_districts = sorted(list(set(meta_districts)))
    region_options = ["All Maharashtra"] + meta_districts

    # Active loaded region vs pending form region
    if "loaded_district" not in st.session_state:
        st.session_state.loaded_district = "All Maharashtra"
    if "show_model_cells" not in st.session_state:
        st.session_state.show_model_cells = False

    @st.fragment
    def render_map_and_panel():
        map_col, right_col = st.columns([0.75, 0.25])

        with right_col:
            with st.container(border=True):
                st.subheader("Region")
                with st.form("region_form", clear_on_submit=False):
                    curr_idx = region_options.index(st.session_state.loaded_district)
                    form_region = st.selectbox(
                        "Region",
                        options=region_options,
                        index=curr_idx,
                        label_visibility="collapsed",
                    )
                    load_btn = st.form_submit_button("Load", type="primary", width="stretch")

                if load_btn:
                    if st.session_state.loaded_district != form_region:
                        with st.spinner("Loading map..."):
                            st.session_state.loaded_district = form_region

                @st.dialog("Why this forecast?", width="large")
                def show_explain_dialog():
                    with st.spinner("Analyzing forecast..."):
                        from dashboard.map_tab.explain_text import render_explain_dialog
                        render_explain_dialog(
                            date_val=selected_date,
                            variable=variable,
                            region=st.session_state.loaded_district,
                            apply_rain_scale=apply_rain_scale,
                        )

                if st.button("Explain this forecast", width="stretch"):
                    show_explain_dialog()

                # Optional cell toggle when in district view
                if st.session_state.loaded_district != "All Maharashtra":
                    st.session_state.show_model_cells = st.toggle(
                        "Show model cells",
                        value=st.session_state.show_model_cells,
                    )
                else:
                    st.session_state.show_model_cells = False

                show_time_chart = st.toggle(
                    "Show forecast vs actual",
                    value=st.session_state.get("show_time_chart", False),
                    key="toggle_show_time_chart",
                )

        with map_col:
            m = build_folium_map(
                summary_df=summary,
                districts_geojson=geojson,
                variable=variable,
                cells_df=cells,
                selected_district=st.session_state.loaded_district,
                scale_mode="Fit to selection",
                show_cells=st.session_state.show_model_cells,
                day_idx=sample_index,
                apply_rain_scale=apply_rain_scale,
            )
            # returned_objects=[] prevents click events from triggering any Streamlit rerun
            st_folium(
                m,
                width="stretch",
                height=720,
                key="main_map",
                returned_objects=[],
            )

        # Isolated chart section below the map, rendered immediately when toggle is active
        if st.session_state.get("toggle_show_time_chart", False):
            try:
                from dashboard.map_tab.chart_view import render_forecast_vs_actual_chart
                render_forecast_vs_actual_chart(
                    selected_date=selected_date,
                    variable=variable,
                    loaded_region=st.session_state.loaded_district,
                    apply_rain_scale=apply_rain_scale,
                )
            except Exception as e:
                st.exception(e)

    render_map_and_panel()
elif st.session_state.mode == "whatif":
    from dashboard.whatif_tab.whatif_view import render_whatif_view
    render_whatif_view(
        sample_index=sample_index,
        viewing_variable=variable,
        apply_rain_scale=apply_rain_scale,
    )
elif st.session_state.mode == "extreme":
    from dashboard.extremes_tab.extremes_view import render_extreme_events_tab
    render_extreme_events_tab(apply_rain_scale=apply_rain_scale)
elif st.session_state.mode == "results":
    from dashboard.results_tab.results_view import render_results_tab
    render_results_tab(
        view=st.session_state.get("results_view_select", "Scores"),
        period=st.session_state.get("results_period_select", "2022-2025 test period"),
        measure=st.session_state.get("results_measure_select", "Average miss (MAE)"),
        variable=st.session_state.get("results_var_radio", "Max temp"),
    )
else:
    # Placeholder for other modes
    st.markdown(f'''
    <div class="map-card-placeholder">
        <h3 style="text-align: center; margin-top: 20%; color: #555;">{modes[st.session_state.mode]} — coming soon</h3>
    </div>
    ''', unsafe_allow_html=True)