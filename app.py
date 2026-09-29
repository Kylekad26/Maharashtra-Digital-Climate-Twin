# =====================================================
# APP.PY — Maharashtra Digital Climate Twin
# =====================================================
import streamlit as st
import numpy as np
from datetime import date, timedelta
from data_loader import get_model, load_geojson, load_year_data
from district_logic import (
    VARIABLES, build_grid_assignment,
    run_prediction, district_summary,
)
from map_view import build_folium_map
from streamlit_folium import st_folium
from styles import inject_custom_css
from whatif_view import render_whatif_view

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
            overall_min = date(2022, 1, 1) + timedelta(days=7)
            overall_max = date(2025, 12, 25)

            selected_date = st.date_input(
                "Prediction date",
                value=date(2025, 5, 21),
                min_value=overall_min,
                max_value=overall_max,
            )

            year = selected_date.year
            x_data, y_data, mask_data = load_year_data(year)

            year_start = date(year, 1, 1) + timedelta(days=7)
            sample_index = (selected_date - year_start).days
            sample_index = max(0, min(sample_index, len(x_data) - 1))

            st.info(f"**{selected_date:%d %B %Y}**")

        with st.container(border=True):
            variable = st.radio(
                "Variable", options=list(VARIABLES),
                format_func=lambda v: f"{VARIABLES[v][0]} ({VARIABLES[v][1]})",
            )

# =====================================================
# MAIN CONTENT
# =====================================================
if st.session_state.mode == "map":
    model = get_model()
    geojson = load_geojson()
    grid_assignment = build_grid_assignment(geojson)

    prediction = run_prediction(model, x_data, sample_index)
    actual = np.asarray(y_data[sample_index])
    summary, cells = district_summary(prediction, np.asarray(mask_data[sample_index]), grid_assignment, actual)

    if summary.empty:
        st.error("No valid land grid cells for this date.")
        st.stop()

    if st.session_state.selected_district is None:
        m = build_folium_map(summary, geojson, variable)
        # Render map directly; styling is applied via CSS targeting the iframe wrapper
        map_data = st_folium(m, width="stretch", height=720, key="main_map", returned_objects=["last_object_clicked_tooltip"])
        clicked = map_data.get("last_object_clicked_tooltip")
        if clicked:
            st.session_state.selected_district = clicked
            st.rerun()
    else:
        st.button("← Back to Maharashtra", on_click=lambda: st.session_state.update(selected_district=None))
        st.subheader(f"📍 {st.session_state.selected_district.title()}")
        district_cells = cells[cells["district"] == st.session_state.selected_district]
        st.dataframe(district_cells[["lat", "lon", "tmax", "tmin", "rain"]], hide_index=True, width="stretch")
elif st.session_state.mode == "whatif":
    render_whatif_view()
elif st.session_state.mode == "extreme":
    from extremes_view import render_extreme_events_tab
    render_extreme_events_tab()
elif st.session_state.mode == "results":
    from results_view import render_results_tab
    render_results_tab()
else:
    # Placeholder for other modes
    st.markdown(f'''
    <div class="map-card-placeholder">
        <h3 style="text-align: center; margin-top: 20%; color: #555;">{modes[st.session_state.mode]} — coming soon</h3>
    </div>
    ''', unsafe_allow_html=True)