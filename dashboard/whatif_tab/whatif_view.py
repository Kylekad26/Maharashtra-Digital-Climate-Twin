"""UI view component for the What-If Simulator tab.

Reads bundle data files indirectly via `whatif_logic`, `whatif_map`, and `data_loader`.
Provides `render_whatif_view()`.
Called by `app.py`.
"""

# ---- Imports ----
import streamlit as st
from streamlit_folium import st_folium

from dashboard.common.data_loader import load_geojson
from dashboard.whatif_tab.whatif_logic import format_sentence, run_whatif_scenario
from dashboard.whatif_tab.whatif_map import build_whatif_folium_map


# ---- Rendering ----


def render_whatif_view(
    sample_index: int,
    viewing_variable: str,
    apply_rain_scale: bool,
):
    """
    Renders the What-If scenario view.
    Reuses Map View renderer layout: 75% map, 25% control panel.
    Right panel:
      1. Region box (Region selectbox + Load button in st.form)
      2. Show model cells toggle (district view only)
      3. Scenario box (What changes radio, Amount selectbox, Applies to radio, plain-language sentence)
    Scenario changes update immediately (no Load button needed) and without page reload or white flash.
    """
    geojson = load_geojson()
    meta_districts = [f["properties"]["district"] for f in geojson["features"]]
    meta_districts = sorted(list(set(meta_districts)))
    region_options = ["All Maharashtra"] + meta_districts

    if "whatif_loaded_district" not in st.session_state:
        st.session_state.whatif_loaded_district = "All Maharashtra"
    if "whatif_show_cells" not in st.session_state:
        st.session_state.whatif_show_cells = False

    @st.fragment
    def render_whatif_map_and_panel():
        map_col, right_col = st.columns([0.75, 0.25])

        with right_col:
            # Scenario box (only scenario on the right side, updates immediately on change)
            with st.container(border=True):
                st.subheader("Scenario")
                what_changes_label = st.radio(
                    "What changes?",
                    options=[
                        "Yesterday's high temperature",
                        "Yesterday's low temperature",
                        "Yesterday's rainfall",
                    ],
                    key="whatif_what_changes",
                )
                scenario_var = {
                    "Yesterday's high temperature": "tmax",
                    "Yesterday's low temperature": "tmin",
                    "Yesterday's rainfall": "rain",
                }[what_changes_label]

                if scenario_var in ["tmax", "tmin"]:
                    temp_options = [2.0, 1.0, -1.0, -2.0]
                    amount = st.selectbox(
                        "Amount",
                        options=temp_options,
                        index=0,  # default +2 °C
                        format_func=lambda x: f"{x:+.0f} °C",
                        key="whatif_temp_amount_select",
                    )
                else:
                    rain_options = [10.0, 5.0, -5.0, -10.0]
                    amount = st.selectbox(
                        "Amount",
                        options=rain_options,
                        index=1,  # default +5 mm
                        format_func=lambda x: f"{x:+.0f} mm",
                        key="whatif_rain_amount_select",
                    )

                scope = st.radio(
                    "Applies to",
                    options=["Yesterday only", "The last 7 days"],
                    index=0,
                    key="whatif_scope",
                )

                # Compute scenario result (cached)
                result = run_whatif_scenario(
                    day_idx=sample_index,
                    scenario_var=scenario_var,
                    amount=amount,
                    scope=scope,
                    apply_rain_scale=apply_rain_scale,
                )

                # Plain-language sentence directly under the scenario controls
                sentence = format_sentence(
                    scenario_var=scenario_var,
                    amount=amount,
                    scope=scope,
                    statewide_delta=result["statewide_delta"][scenario_var],
                )
                st.markdown(f"*{sentence}*")

                with st.popover("Help"):
                    st.write("This shows how the forecast reacts to a different yesterday. It is not a prediction of real weather.")

        with map_col:
            m = build_whatif_folium_map(
                scenario_result=result,
                districts_geojson=geojson,
                variable=viewing_variable,
                selected_district=st.session_state.whatif_loaded_district,
                show_cells=st.session_state.whatif_show_cells,
            )
            st_folium(
                m,
                width="stretch",
                height=720,
                key="whatif_main_map",
                returned_objects=[],
            )

    render_whatif_map_and_panel()

