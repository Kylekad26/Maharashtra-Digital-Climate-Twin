import streamlit as st
import pandas as pd
import plotly.express as px
from extremes_logic import flag_extreme_days, monthly_extreme_counts

@st.cache_data(show_spinner=False)
def get_extremes_data_daily(year: int, grid_assignment: pd.DataFrame):
    return flag_extreme_days(year, grid_assignment)

@st.cache_data(show_spinner=False)
def get_extremes_data(year: int, grid_assignment: pd.DataFrame):
    daily_df = get_extremes_data_daily(year, grid_assignment)
    all_dist = grid_assignment["district"].dropna().unique()
    monthly_df = monthly_extreme_counts(daily_df, all_districts=all_dist)
    return monthly_df

def render_extreme_heatmap(year: int, grid_assignment: pd.DataFrame, metric: str):
    with st.spinner(f"Aggregating {year} daily extremes..."):
        monthly_df = get_extremes_data(year, grid_assignment)
    
    # Pivot: index=district, columns=month, values=metric
    pivot_df = monthly_df.pivot(index="district", columns="month", values=metric)
    
    # Convert month numbers to names
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Reindex columns just to be absolutely sure 1-12 are present in order
    pivot_df = pivot_df.reindex(columns=range(1, 13), fill_value=0)
    pivot_df.columns = month_names
    
    # Sort districts alphabetically
    pivot_df = pivot_df.sort_index(ascending=True)
    
    color_scale = "YlOrRd" if "heatwave" in metric else "PuBu"
    
    # Title casing the district names for better display
    pivot_df.index = pivot_df.index.str.title()
    
    fig = px.imshow(
        pivot_df,
        labels=dict(x="Month", y="District", color="Days"),
        x=pivot_df.columns,
        y=pivot_df.index,
        color_continuous_scale=color_scale,
        aspect="auto",
        zmin=0
    )
    
    # Apply theme
    fig.update_layout(
        title="Extreme Weather Events",
        plot_bgcolor="#F5F1E8",
        paper_bgcolor="#F5F1E8",
        font=dict(color="#111111", size=14),
        xaxis=dict(tickangle=0, side="top", title_font=dict(color="#111111"), tickfont=dict(color="#111111")),
        yaxis=dict(autorange="reversed", title_font=dict(color="#111111"), tickfont=dict(color="#111111")),
        margin=dict(l=0, r=0, t=50, b=0),
        height=750,
        coloraxis_colorbar=dict(title_font=dict(color="#111111"), tickfont=dict(color="#111111"))
    )
    
    st.plotly_chart(fig, width="stretch")

import plotly.graph_objects as go
import numpy as np

def render_district_calendar(year: int, district: str, grid_assignment: pd.DataFrame, metric: str):
    daily_df = get_extremes_data_daily(year, grid_assignment)
    dist_df = daily_df[daily_df["district"] == district.upper()].copy()
    
    full_dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    full_df = pd.DataFrame({"date": full_dates.date})
    
    dist_df["date"] = pd.to_datetime(dist_df["date"]).dt.date
    df = pd.merge(full_df, dist_df, on="date", how="left")
    
    if metric == "heatwave_days":
        df["flagged"] = df["is_heatwave_day"].fillna(False).infer_objects(copy=False).astype(int)
        val_col, unit, label = "tmax", "°C", "Tmax"
        color = "#ca0020"
    elif metric == "heavy_rain_days":
        df["flagged"] = (df["rain_category"] == "heavy").astype(int)
        val_col, unit, label = "rain", "mm", "Rain"
        color = "#0571b0"
    elif metric == "very_heavy_rain_days":
        df["flagged"] = (df["rain_category"] == "very_heavy").astype(int)
        val_col, unit, label = "rain", "mm", "Rain"
        color = "#0571b0"
    elif metric == "extremely_heavy_rain_days":
        df["flagged"] = (df["rain_category"] == "extremely_heavy").astype(int)
        val_col, unit, label = "rain", "mm", "Rain"
        color = "#0571b0"
        
    start_weekday = pd.to_datetime(f"{year}-01-01").weekday()
    df["day_of_year"] = np.arange(len(df))
    df["week"] = (df["day_of_year"] + start_weekday) // 7
    df["weekday"] = pd.to_datetime(df["date"]).dt.weekday
    
    df["hover_text"] = df.apply(
        lambda row: f"{row['date'].strftime('%d %b %Y')} — {label} {row[val_col]:.1f}{unit}" 
        if not pd.isna(row[val_col]) else f"{row['date'].strftime('%d %b %Y')} — No Data",
        axis=1
    )
    
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    
    fig = go.Figure(data=go.Heatmap(
        x=df["week"],
        y=df["weekday"],
        z=df["flagged"],
        text=df["hover_text"],
        hoverinfo="text",
        colorscale=[[0, "#E8E4D9"], [1, color]],
        showscale=False,
        xgap=2,
        ygap=2,
        zmin=0, zmax=1
    ))
    
    metrics_names = {
        "heatwave_days": "Heatwaves",
        "heavy_rain_days": "Heavy Rain",
        "very_heavy_rain_days": "Very Heavy Rain",
        "extremely_heavy_rain_days": "Extremely Heavy Rain",
    }
    
    fig.update_layout(
        title=f"{district.title()} — {metrics_names[metric]} ({year})",
        plot_bgcolor="#F5F1E8",
        paper_bgcolor="#F5F1E8",
        font=dict(color="#111111", size=14),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(
            showgrid=False, zeroline=False, tickmode="array",
            tickvals=list(range(7)), ticktext=weekdays, autorange="reversed",
            title_font=dict(color="#111111"), tickfont=dict(color="#111111")
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        height=200
    )
    
    st.plotly_chart(fig, width="stretch")

def render_extreme_events_tab():
    from data_loader import load_geojson
    from district_logic import build_grid_assignment
    
    geojson = load_geojson()
    grid_assignment = build_grid_assignment(geojson)
    districts = sorted([d.title() for d in grid_assignment["district"].dropna().unique()])
    
    with st.sidebar:
        with st.container(border=True):
            st.subheader("Extreme Events Controls")
            year = st.selectbox("Select Year", options=[2022, 2023, 2024, 2025], index=2) # default to 2024
            
            metrics = {
                "heatwave_days": "Heatwaves (Tmax ≥ 40°C)",
                "heavy_rain_days": "Heavy Rain (≥ 64.5mm)",
                "very_heavy_rain_days": "Very Heavy Rain (≥ 115.6mm)",
                "extremely_heavy_rain_days": "Extremely Heavy Rain (≥ 204.4mm)",
            }
            metric = st.selectbox("Select Metric", options=list(metrics.keys()), format_func=lambda x: metrics[x])
            
        with st.container(border=True):
            st.subheader("Calendar Drill-down")
            selected_district = st.selectbox("Select District", options=districts)
        
    render_extreme_heatmap(year, grid_assignment, metric)
    
    st.divider()
    
    if selected_district:
        render_district_calendar(year, selected_district, grid_assignment, metric)
