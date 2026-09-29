import streamlit as st
import json
import pandas as pd
import plotly.graph_objects as go

@st.cache_data(show_spinner=False)
def load_scores():
    with open("ui_ready_bundle/final_scores.json", "r") as f:
        return json.load(f)

@st.cache_data(show_spinner=False)
def load_ablation_scores():
    with open("ui_ready_bundle/channel_ablation.json", "r") as f:
        return json.load(f)

def render_results_tab():
    scores = load_scores()
    
    with st.sidebar:
        with st.container(border=True):
            view_mode = st.radio("Select View", options=["Model Progression", "Ablation & Tuning", "Feature Importance"])
        
    st.subheader("Model Evaluation Results")
    
    # Headline metrics
    cols = st.columns(3)
    final_scores = scores["ensemble_5model_test"]
    with cols[0]:
        st.metric("Final Ensemble Tmax MAE", f"{final_scores['tmax']['mae']:.3f} °C")
    with cols[1]:
        st.metric("Final Ensemble Tmin MAE", f"{final_scores['tmin']['mae']:.3f} °C")
    with cols[2]:
        st.metric("Final Ensemble Rain MAE", f"{final_scores['rain']['mae']:.3f} mm")
        
    st.divider()
    
    if view_mode == "Model Progression":
        stages = ["Baseline", "Single ConvLSTM", "Stacked ConvLSTM", "5-Model Ensemble (Final)"]
        
        tmax_vals = [
            scores["baseline"]["tmax"]["mae"],
            scores["convlstm_single_layer"]["tmax"],
            scores["convlstm_stacked"]["tmax"],
            scores["ensemble_5model_test"]["tmax"]["mae"]
        ]
        
        tmin_vals = [
            scores["baseline"]["tmin"]["mae"],
            scores["convlstm_single_layer"]["tmin"],
            scores["convlstm_stacked"]["tmin"],
            scores["ensemble_5model_test"]["tmin"]["mae"]
        ]
        
        rain_vals = [
            scores["baseline"]["rain"]["mae"],
            scores["convlstm_single_layer"]["rain"],
            scores["convlstm_stacked"]["rain"],
            scores["ensemble_5model_test"]["rain"]["mae"]
        ]
        
        baseline_sources = [
            f"Baseline ({scores['baseline']['tmax']['source']})",
            f"Baseline ({scores['baseline']['tmin']['source']})",
            f"Baseline ({scores['baseline']['rain']['source']})"
        ]
        
        fig = go.Figure()
        
        x = ["Tmax", "Tmin", "Rain"]
        stage_colors = ["#c0d6e4", "#7da8c9", "#4078a6", "#ca0020"]
        
        for i, stage in enumerate(stages):
            hover_texts = baseline_sources if i == 0 else [stage] * 3
                
            fig.add_trace(go.Bar(
                name=stage,
                x=x,
                y=[tmax_vals[i], tmin_vals[i], rain_vals[i]],
                marker_color=stage_colors[i],
                text=[f"{v:.3f}" for v in [tmax_vals[i], tmin_vals[i], rain_vals[i]]],
                textposition="auto",
                hovertext=hover_texts,
                hoverinfo="text+y"
            ))
            
        fig.update_layout(
            title="Model Performance Progression",
            yaxis_title="MAE (lower is better)",
            barmode="group",
            plot_bgcolor="#F5F1E8",
            paper_bgcolor="#F5F1E8",
            font=dict(color="#111111", size=14),
            margin=dict(l=0, r=0, t=50, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig, width="stretch")
        st.caption("The final ensemble improves on every baseline and every individual model variant across all three variables.")

    elif view_mode == "Ablation & Tuning":
        st.subheader("Hyperparameter Sweep")
        st.write(scores["hyperparameter_sweep_9ch"]["conclusion"])
        
        sweep = scores["hyperparameter_sweep_9ch"]
        variants = ["baseline", "wide_48", "weight_decay", "lowlr_patience", "wide_wd_lowlr"]
        data = []
        for v in variants:
            data.append({"Variant": v, "Tmax MAE": sweep[v]["tmax"], "Tmin MAE": sweep[v]["tmin"], "Rain MAE": sweep[v]["rain"]})
        st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")
        
        st.markdown("### Bias Diagnosis")
        st.info(scores["convlstm_era5_bias_diagnosis"]["explanation"])
        
    elif view_mode == "Feature Importance":
        ablation = load_ablation_scores()
        base_tmax = ablation["baseline"]["tmax"]
        base_tmin = ablation["baseline"]["tmin"]
        base_rain = ablation["baseline"]["rain"]
        
        st.markdown(f"**Full model:** Tmax {base_tmax:.3f}°C, Tmin {base_tmin:.3f}°C, Rain {base_rain:.3f}mm")
        
        channels = []
        tmax_deg = []
        tmin_deg = []
        rain_deg = []
        
        for k, v in ablation["channels"].items():
            channels.append(v["name"].replace("_", " ").title())
            tmax_deg.append(v["tmax_degradation"])
            tmin_deg.append(v["tmin_degradation"])
            rain_deg.append(v["rain_degradation"])
            
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name="Tmax", y=channels, x=tmax_deg, orientation="h",
            marker_color=["#ca0020" if x > 0 else "#0571b0" for x in tmax_deg]
        ))
        
        fig.add_trace(go.Bar(
            name="Tmin", y=channels, x=tmin_deg, orientation="h",
            marker_color=["#ca0020" if x > 0 else "#0571b0" for x in tmin_deg]
        ))
        
        fig.add_trace(go.Bar(
            name="Rain", y=channels, x=rain_deg, orientation="h",
            marker_color=["#ca0020" if x > 0 else "#0571b0" for x in rain_deg]
        ))
        
        fig.update_layout(
            title="Feature Importance",
            xaxis_title="MAE Degradation When Removed (°C or mm)",
            barmode="group",
            plot_bgcolor="#F5F1E8",
            paper_bgcolor="#F5F1E8",
            font=dict(color="#111111", size=14),
            margin=dict(l=0, r=0, t=50, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=500
        )
        
        # Center the x-axis around 0 if there are negative values
        min_deg = min(min(tmax_deg), min(tmin_deg), min(rain_deg))
        max_deg = max(max(tmax_deg), max(tmin_deg), max(rain_deg))
        if min_deg < 0:
            limit = max(abs(min_deg), abs(max_deg)) * 1.1
            fig.update_xaxes(range=[-limit, limit])
        
        st.plotly_chart(fig, width="stretch")
        st.caption("No single auxiliary channel dominates — Skin Temperature shows the largest single effect (on Tmin), with most other channels contributing modest or near-zero improvements. This is consistent with the model drawing most of its signal from historical Tmax/Tmin/Rain, with auxiliary channels providing a smaller supporting role.")
