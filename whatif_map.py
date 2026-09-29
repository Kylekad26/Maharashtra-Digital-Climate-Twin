import folium
import branca.colormap as cm
import numpy as np
import pandas as pd
from shapely.geometry import shape, box, mapping
from shapely.ops import unary_union

from map_view import VARIABLE_LABELS, MH_BOUNDS, _build_legend_control

def build_whatif_map(cells_df, delta_dict, variable, geojson):
    """
    Build a map that colors districts by the delta value instead of the absolute prediction.
    Uses a diverging colormap (blue = negative, red = positive), centered at zero.
    """
    delta_vals = delta_dict[variable]
    
    df = cells_df.copy()
    df['delta'] = delta_vals[df['row'].values, df['col'].values]
    
    delta_summary = df.groupby("district", as_index=False)["delta"].mean()
    
    m = folium.Map(
        tiles="OpenStreetMap",
        min_zoom=6,
        max_bounds=True,
        zoom_control=True,
        zoomDelta=0.25,
        zoomSnap=0.25,
    )
    m.fit_bounds(MH_BOUNDS, padding=(5, 5))

    # --- mask everything outside Maharashtra ---
    maharashtra_shape = unary_union(
        [shape(f["geometry"]).buffer(0) for f in geojson["features"]]
    )
    world_box = box(-180, -85, 180, 85)
    mask_shape = world_box.difference(maharashtra_shape)

    folium.GeoJson(
        mapping(mask_shape),
        style_function=lambda x: {
            "fillColor": "#f5f5f5",
            "fillOpacity": 1.0,
            "color": "none",
            "weight": 0,
        },
    ).add_to(m)

    # --- diverging colormap ---
    max_abs = max(abs(delta_summary["delta"].min()), abs(delta_summary["delta"].max()))
    if max_abs == 0 or np.isnan(max_abs):
        max_abs = 0.1
        
    colormap = cm.LinearColormap(
        colors=['#0571b0', '#f7f7f7', '#ca0020'], 
        vmin=-max_abs, 
        vmax=max_abs,
        index=[-max_abs, 0, max_abs]
    )
    
    label, unit = VARIABLE_LABELS[variable]

    def style_function(feature):
        name = feature["properties"]["district"]
        row = delta_summary[delta_summary.district == name]
        value = row["delta"].values[0] if not row.empty else None
        return {
            "fillColor": colormap(value) if value is not None and not np.isnan(value) else "#cccccc",
            "color": "#1a1a1a",
            "weight": 2,
            "fillOpacity": 0.75,
        }

    for feature in geojson["features"]:
        name = feature["properties"]["district"]
        row = delta_summary[delta_summary.district == name]
        if row.empty:
            popup_html = f"<b>{name.title()}</b><br>No data"
        else:
            delta_val = row["delta"].values[0]
            sign = "+" if delta_val > 0 else ""
            popup_html = (
                f"<b>{name.title()}</b><br>"
                f"<b>Δ {label}: {sign}{delta_val:.2f} {unit}</b>"
            )
        folium.GeoJson(
            feature,
            style_function=style_function,
            highlight_function=lambda x: {"weight": 3, "fillOpacity": 0.9},
            tooltip=folium.Tooltip(name.title()),
            popup=folium.Popup(popup_html, max_width=250, keep_in_view=True),
        ).add_to(m)

    # --- floating legend ---
    _build_legend_control(colormap, f"Δ {label}", unit).add_to(m)

    # --- district labels ---
    for feature in geojson["features"]:
        name = feature["properties"]["district"]
        centroid = shape(feature["geometry"]).centroid
        folium.map.Marker(
            [centroid.y, centroid.x],
            icon=folium.DivIcon(html=f'''
                <div style="font-size:11px; font-weight:700; color:#000000;
                            text-shadow: -1px -1px 0 #fff, 1px -1px 0 #fff,
                                         -1px 1px 0 #fff, 1px 1px 0 #fff;
                            white-space:nowrap;">
                    {name.title()}
                </div>
            '''),
        ).add_to(m)

    return m
