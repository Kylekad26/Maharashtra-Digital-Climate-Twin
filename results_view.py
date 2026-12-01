"""Results & Models tab view component displaying verification scores and history.

Reads bundle data files:
- `ui_ready_bundle/scores_v2.json`
- `ui_ready_bundle/model_history.json`
Provides `render_results_tab()`, `load_scores_v2()`, and `load_model_history()`.
Called by `app.py`.
"""

# ---- Imports ----
import json
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ---- Cached loaders ----
@st.cache_data(show_spinner=False)
def load_scores_v2() -> Dict[str, Any]:
    """Load model verification scores across test and hindcast splits."""
    path = "ui_ready_bundle/scores_v2.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_model_history() -> Dict[str, Dict[str, float]]:
    """Load step-by-step model evolution history across development milestones."""
    path = "ui_ready_bundle/model_history.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---- Rendering ----
def render_results_tab(
    view: str = "Scores",
    period: str = "2022-2025 test period",
    measure: str = "Average miss (MAE)",
    variable: str = "Max temp",
) -> None:
    """Render the Results & Models dashboard tab.

    Args:
        view: Active subview ('Scores' or 'How it improved').
        period: Time window ('2022-2025 test period' or 'January to 24 September 2026 (preliminary)').
        measure: Metric ('Average miss (MAE)', 'Big misses count more (RMSE)', or 'Runs high or low (bias)').
        variable: Variable for progression chart ('Max temp', 'Min temp', or 'Rainfall').
    """
    st.subheader("Final forecast: 8 networks averaged")

    scores = load_scores_v2()
    t22 = scores["test_2022_2025"]
    t26 = scores["hindcast_2026_jan_sep24"]
    vars_info = [("Max temp", "tmax", "°C"), ("Min temp", "tmin", "°C"), ("Rainfall", "rain", "mm")]

    # 1. SCORES VIEW
    if view == "Scores":
        period_title = "2022–2025 Test Period" if "2022-2025" in period else "January to 24 September 2026 (Preliminary Hindcast)"
        st.caption(f"Verification window: **{period_title}** | Metric: **{measure}**")

        m_key = "MAE" if "MAE" in measure else ("RMSE" if "RMSE" in measure else "bias")
        m_label = "MAE" if m_key == "MAE" else ("RMSE" if m_key == "RMSE" else "Bias")
        is_mae = (m_key == "MAE")
        is_bias = (m_key == "bias")
        bias_note = " (above 0 = forecast too high)" if is_bias else ""

        # Top metric callout cards for quick scanning
        active_split = t22 if "2022-2025" in period else t26
        m_cols = st.columns(3, gap="small")
        for idx, (label, key, unit) in enumerate(vars_info):
            with m_cols[idx]:
                with st.container(border=True):
                    m_val = active_split["model"][key][m_key]
                    p_val = active_split["persistence"][key][m_key]
                    val_str = f"{m_val:+.2f} {unit}" if is_bias else f"{m_val:.2f} {unit}"
                    if is_mae:
                        improvement = ((p_val - m_val) / p_val) * 100.0
                        delta_str = f"{improvement:.0f}% better than baseline"
                        st.metric(label=f"{label} ({m_label})", value=val_str, delta=delta_str)
                    elif is_bias:
                        st.metric(label=f"{label} ({m_label})", value=val_str, help="Closer to 0.00 is better")
                    else:
                        st.metric(label=f"{label} ({m_label})", value=val_str)

        st.markdown("")

        # Structured side-by-side display for Table and Chart
        col_table, col_chart = st.columns([0.48, 0.52], gap="medium")

        # Build single compact table
        with col_table:
            with st.container(border=True):
                st.markdown(f"**Comparison Table ({m_label})**")
                rows = []
                if "2022-2025" in period:
                    for label, key, unit in vars_info:
                        p_val = t22["persistence"][key][m_key]
                        l_val = t22["linear"][key][m_key]
                        m_val = t22["model"][key][m_key]

                        row = {
                            "Variable": label,
                            "Same as yesterday": f"{p_val:+.2f} {unit}" if is_bias else f"{p_val:.2f} {unit}",
                            "Simple trend": f"{l_val:+.2f} {unit}" if is_bias else f"{l_val:.2f} {unit}",
                            "This forecast": f"{m_val:+.2f} {unit}" if is_bias else f"{m_val:.2f} {unit}",
                        }
                        if is_mae:
                            better = ((p_val - m_val) / p_val) * 100.0
                            row["Improvement"] = f"{better:.0f}% better"
                        rows.append(row)
                else:
                    for label, key, unit in vars_info:
                        p_val = t26["persistence"][key][m_key]
                        m_val = t26["model"][key][m_key]

                        row = {
                            "Variable": label,
                            "Same as yesterday": f"{p_val:+.2f} {unit}" if is_bias else f"{p_val:.2f} {unit}",
                            "This forecast": f"{m_val:+.2f} {unit}" if is_bias else f"{m_val:.2f} {unit}",
                        }
                        if is_mae:
                            better = ((p_val - m_val) / p_val) * 100.0
                            row["Improvement"] = f"{better:.0f}% better"
                        rows.append(row)

                df_scores = pd.DataFrame(rows)
                st.dataframe(df_scores, width="stretch", hide_index=True)

        # Build grouped bar chart
        with col_chart:
            with st.container(border=True):
                st.markdown(f"**Visual Breakdown ({m_label})**")
                fig = go.Figure()
                var_labels = ["Max temp", "Min temp", "Rainfall"]

                if "2022-2025" in period:
                    p_vals = [t22["persistence"][k][m_key] for _, k, _ in vars_info]
                    l_vals = [t22["linear"][k][m_key] for _, k, _ in vars_info]
                    m_vals = [t22["model"][k][m_key] for _, k, _ in vars_info]

                    fig.add_trace(go.Bar(
                        name="Same as yesterday",
                        x=var_labels,
                        y=p_vals,
                        marker_color="#9ca3af",
                        text=[f"{v:+.2f}" if is_bias else f"{v:.2f}" for v in p_vals],
                        textposition="auto",
                    ))
                    fig.add_trace(go.Bar(
                        name="Simple trend",
                        x=var_labels,
                        y=l_vals,
                        marker_color="#6baed6",
                        text=[f"{v:+.2f}" if is_bias else f"{v:.2f}" for v in l_vals],
                        textposition="auto",
                    ))
                    fig.add_trace(go.Bar(
                        name="This forecast",
                        x=var_labels,
                        y=m_vals,
                        marker_color="#2b8cbe",
                        text=[f"{v:+.2f}" if is_bias else f"{v:.2f}" for v in m_vals],
                        textposition="auto",
                    ))
                else:
                    p_vals = [t26["persistence"][k][m_key] for _, k, _ in vars_info]
                    m_vals = [t26["model"][k][m_key] for _, k, _ in vars_info]

                    fig.add_trace(go.Bar(
                        name="Same as yesterday",
                        x=var_labels,
                        y=p_vals,
                        marker_color="#9ca3af",
                        text=[f"{v:+.2f}" if is_bias else f"{v:.2f}" for v in p_vals],
                        textposition="auto",
                    ))
                    fig.add_trace(go.Bar(
                        name="This forecast",
                        x=var_labels,
                        y=m_vals,
                        marker_color="#2b8cbe",
                        text=[f"{v:+.2f}" if is_bias else f"{v:.2f}" for v in m_vals],
                        textposition="auto",
                    ))

                fig.update_layout(
                    title=dict(text=f"{measure}{bias_note}", font=dict(size=13)),
                    yaxis_title=f"{m_label} (smaller is better)" if not is_bias else "Bias (closer to 0 is better)",
                    barmode="group",
                    height=280,
                    margin=dict(l=20, r=20, t=35, b=20),
                    template="plotly_white",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # 2. HOW IT IMPROVED VIEW
    elif view == "How it improved":
        history = load_model_history()
        step_names = list(history.keys())

        var_code = "tmax" if variable == "Max temp" else ("tmin" if variable == "Min temp" else "rain")
        unit = "°C" if var_code in ["tmax", "tmin"] else "mm"

        y_steps = step_names[::-1]  # Bottom to top
        x_vals = [history[s][var_code] for s in y_steps]
        colors = ["#2b8cbe" if "Final" in s else ("#9ca3af" if "Same as yesterday" in s else "#6baed6") for s in y_steps]

        baseline_val = history.get("1. Same as yesterday", {}).get(var_code, x_vals[0])
        final_val = history.get("9. Final average (8 networks)", {}).get(var_code, x_vals[-1])
        overall_gain = ((baseline_val - final_val) / baseline_val) * 100.0 if baseline_val else 0.0

        with st.container(border=True):
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                st.metric("Starting baseline error", f"{baseline_val:.3f} {unit}")
            with col_stat2:
                st.metric("Final ensemble error", f"{final_val:.3f} {unit}", delta=f"{overall_gain:.1f}% reduction", delta_color="inverse")
            with col_stat3:
                st.metric("Architecture progression", f"{len(step_names)} iterations tested")

        with st.container(border=True):
            fig_step = go.Figure(go.Bar(
                x=x_vals,
                y=y_steps,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.3f} {unit}" for v in x_vals],
                textposition="auto",
            ))
            fig_step.update_layout(
                title=f"Error at each step of the build — {variable} (2022-2025 test period)",
                height=340,
                margin=dict(l=10, r=20, t=40, b=30),
                xaxis_title=f"Error (MAE, {unit}, smaller is better)",
                template="plotly_white",
            )
            st.plotly_chart(fig_step, width="stretch", config={"displayModeBar": False})

    st.divider()
    st.caption("Compared with ERA5-Land weather data (about 11 km), not station records.")
