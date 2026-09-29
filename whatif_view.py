import streamlit as st
import numpy as np
import pandas as pd
from streamlit_folium import st_folium
from data_loader import get_model, load_year_data, load_geojson
from whatif_logic import CHANNEL_MAP, CHANNEL_DISPLAY, WHATIF_ELIGIBLE_CHANNELS, run_whatif
from whatif_map import build_whatif_map
from district_logic import build_grid_assignment, district_summary

from datetime import date, timedelta

def render_whatif_view():
    model = get_model()
    
    overall_min = date(2022, 1, 1) + timedelta(days=7)
    overall_max = date(2025, 12, 25)
    
    with st.sidebar:
        with st.container(border=True):
            st.subheader("What-If Controls")
            
            selected_date = st.date_input(
                "Select Date",
                value=date(2025, 5, 21),
                min_value=overall_min,
                max_value=overall_max,
            )
            
            col1, col2 = st.columns([0.85, 0.15], vertical_alignment="bottom")
            with col1:
                channel_idx = st.selectbox(
                    "Select Channel to Perturb", 
                    options=WHATIF_ELIGIBLE_CHANNELS,
                    format_func=lambda x: CHANNEL_DISPLAY[x]["label"]
                )
            with col2:
                with st.popover("ⓘ"):
                    st.markdown(f"**{CHANNEL_DISPLAY[channel_idx]['label']}**")
                    st.write(CHANNEL_DISPLAY[channel_idx]["help"])
            
            delta_options = {
                "Much Lower": -1.5,
                "Lower": -0.75,
                "No Change": 0.0,
                "Higher": 0.75,
                "Much Higher": 1.5
            }
            
            delta_label = st.select_slider(
                "How Much Change?",
                options=list(delta_options.keys()),
                value="Higher"
            )
            delta = delta_options[delta_label]
            st.caption("This shows how far above or below the normal range for that week we're testing — not a real-world unit like °C or mm.")
            
            run_pressed = st.button("Run Scenario", type="primary", width="stretch")
            
        with st.container(border=True):
            var_to_view = st.radio("View Delta For", ["tmax", "tmin", "rain"], horizontal=True, format_func=lambda x: x.upper())
    
    year = selected_date.year
    x_data, y_data, mask_data = load_year_data(year)
    
    year_start = date(year, 1, 1) + timedelta(days=7)
    sample_index = (selected_date - year_start).days
    sample_index = max(0, min(sample_index, len(x_data) - 1))
    
    X_sample = x_data[sample_index]
    
    if run_pressed:
        with st.spinner("Running scenario — this can take a few seconds..."):
            result = run_whatif(model, X_sample, channel_idx, delta)
            st.session_state.whatif_result = result
            
    if "whatif_result" in st.session_state:
        st.write("### Scenario Results Map")
        
        geojson = load_geojson()
        grid_assignment = build_grid_assignment(geojson)
        mask = np.asarray(mask_data[sample_index])
        
        baseline_summary, cells_df = district_summary(st.session_state.whatif_result["baseline"], mask, grid_assignment, actual=y_data[sample_index])
        scenario_summary, _ = district_summary(st.session_state.whatif_result["scenario"], mask, grid_assignment)
        
        with st.spinner("Drawing the map..."):
            m = build_whatif_map(cells_df, st.session_state.whatif_result["delta"], var_to_view, geojson)
            st_folium(m, width="stretch", height=720, key="whatif_map", returned_objects=[])
            
        st.write("### District Averages")
        res_df = pd.DataFrame({
            "District": baseline_summary["district"],
            "Baseline Prediction": baseline_summary[var_to_view],
            "Scenario Prediction": scenario_summary[var_to_view],
            "Actually Observed": baseline_summary[f"actual_{var_to_view}"]
        })
        st.dataframe(res_df, hide_index=True, width="stretch")
    else:
        st.info("Set your parameters in the sidebar and click 'Run Scenario' to see results.")
