# =====================================================
# APP.PY — Maharashtra Digital Climate Twin
# =====================================================
import streamlit as st
import numpy as np
from datetime import date
from data_loader import load_geojson
from district_logic import (
    VARIABLES,
    FIRST_DATE,
    LAST_DATE,
    date_to_index,
    district_summary,
)
from map_view import build_folium_map
from streamlit_folium import st_folium
from styles import inject_custom_css

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(page_title="Maharashtra Digital Climate Twin", page_icon="🌦️", layout="wide")

# =====================================================
# CUSTOM CSS
# =====================================================
inject_custom_css()

# =====================================================
# SESSION STATE
# =====================================================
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
with st.sidebar:
    st.markdown("<h1 style='font-size: 1.8em; font-weight: 900; color: #111111; line-height: 1.2; margin-top: -40px; margin-bottom: 0; padding-bottom: 0;'>Maharashtra Climate Twin</h1>", unsafe_allow_html=True)
    st.divider()
    
    if st.session_state.mode == "map":
        with st.container(border=True):
            selected_date = st.date_input(
                "Prediction date",
                value=date(2025, 5, 21),
                min_value=FIRST_DATE,
                max_value=LAST_DATE,
            )
            sample_index = date_to_index(selected_date)

            st.info(f"**{selected_date:%d %B %Y}**")

        with st.container(border=True):
            variable = st.radio(
                "Variable", options=list(VARIABLES),
                format_func=lambda v: f"{VARIABLES[v][0]} ({VARIABLES[v][1]})",
            )
            display_mode = st.radio(
                "Display Value",
                options=["Forecast", "Actual", "Error"],
                horizontal=True,
            )
            apply_rain_scale = st.toggle("Bias-correct rain (x1.164)", value=False)
            skill_layer = st.selectbox(
                "Skill Layer (Optional)",
                options=["None", "Model Skill (MAE)", "Persistence Skill (MAE)"],
            )

# =====================================================
# MAIN CONTENT
# =====================================================
if st.session_state.mode == "map":
    geojson = load_geojson()
    summary, cells = district_summary(sample_index, apply_rain_scale=apply_rain_scale)

    if summary.empty:
        st.error("No valid land grid cells for this date.")
        st.stop()

    st.caption("Model grid cells, about 11 km. Values are ERA5-Land reanalysis, not station observations.")

    if st.session_state.selected_district is None:
        m = build_folium_map(
            summary,
            geojson,
            variable,
            cells_df=cells,
            display_mode=display_mode,
            skill_layer=skill_layer if skill_layer != "None" else None,
        )
        # Render map directly; styling is applied via CSS targeting the iframe wrapper
        map_data = st_folium(m, width="stretch", height=720, key="main_map", returned_objects=["last_object_clicked_tooltip"])
        clicked = map_data.get("last_object_clicked_tooltip")
        if clicked:
            # Handle tooltip if it is district name or formatted string
            clicked_clean = clicked.split("\n")[0].replace("District:", "").strip().upper()
            if clicked_clean in summary["district"].values:
                st.session_state.selected_district = clicked_clean
                st.rerun()
            elif clicked in summary["district"].values:
                st.session_state.selected_district = clicked
                st.rerun()
    else:
        st.button("← Back to Maharashtra", on_click=lambda: st.session_state.update(selected_district=None))
        st.subheader(f"📍 {st.session_state.selected_district.title()}")
        district_cells = cells[cells["district"] == st.session_state.selected_district]
        st.dataframe(district_cells[["lat", "lon", "tmax", "tmin", "rain"]], hide_index=True, width="stretch")
elif st.session_state.mode == "whatif":
    try:
        from whatif_view import render_whatif_view
        render_whatif_view()
    except Exception as e:
        st.info("What-If Scenario is currently being migrated for the new model bundle.")
elif st.session_state.mode == "extreme":
    try:
        from extremes_view import render_extreme_events_tab
        render_extreme_events_tab()
    except Exception as e:
        st.info("Extreme Events tab is currently being migrated for the new model bundle.")
elif st.session_state.mode == "results":
    try:
        from results_view import render_results_tab
        render_results_tab()
    except Exception as e:
        st.info("Results & Models tab is currently being migrated for the new model bundle.")
else:
    # Placeholder for other modes
    st.markdown(f'''
    <div class="map-card-placeholder">
        <h3 style="text-align: center; margin-top: 20%; color: #555;">{modes[st.session_state.mode]} — coming soon</h3>
    </div>
    ''', unsafe_allow_html=True)