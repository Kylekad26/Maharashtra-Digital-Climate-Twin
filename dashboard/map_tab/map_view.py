"""Interactive Folium map view component for district and taluka spatial exploration.

Reads bundle data files:
- `ui_ready_bundle/maharashtra_districts.geojson`
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/data/cells_v3.geojson`
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/meta.json`
Provides `build_folium_map()`, `_build_legend_control()`, `get_fixed_colormap()`,
and constants `VARIABLE_LABELS`, `MH_BOUNDS`.
Called by `app.py`.
"""

# ---- Imports ----
import copy
from typing import Any, Dict, Optional

import branca.colormap as cm
from branca.element import MacroElement
import folium
from jinja2 import Template
import numpy as np
import pandas as pd
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from dashboard.common.data_loader import (
    load_actual_data,
    load_cells_v3_geojson,
    load_forecast_data,
    load_meta,
    load_talukas_geojson,
)

# ---- Constants ----

VARIABLE_LABELS = {
    "tmax": ("Max temp", "°C"),
    "tmin": ("Min temp", "°C"),
    "rain": ("Rainfall", "mm"),
}

# Maharashtra bounding box [SW, NE]
MH_BOUNDS = [[15.3, 72.3], [22.2, 81.7]]

# Fixed colormap bounds across all dates
FIXED_LIMITS = {
    "forecast": {
        "tmax": (20.0, 45.0),
        "tmin": (10.0, 32.0),
        "rain": (0.0, 100.0),
    },
    "actual": {
        "tmax": (20.0, 45.0),
        "tmin": (10.0, 32.0),
        "rain": (0.0, 100.0),
    },
    "error": {
        "tmax": (-6.0, 6.0),
        "tmin": (-6.0, 6.0),
        "rain": (-40.0, 40.0),
    },
    "skill_model": {
        "tmax": (0.4, 1.0),
        "tmin": (0.3, 0.9),
        "rain": (1.0, 6.0),
    },
    "skill_persistence": {
        "tmax": (0.4, 1.2),
        "tmin": (0.3, 1.0),
        "rain": (1.0, 8.0),
    },
}


def get_fixed_colormap(variable: str, display_mode: str, apply_rain_scale: bool = False) -> cm.ColorMap:
    """Return fixed linear or diverging colormap depending on variable and display mode."""
    vmin, vmax = FIXED_LIMITS.get(display_mode, FIXED_LIMITS["forecast"]).get(variable, (0.0, 1.0))
    if variable == "rain" and apply_rain_scale:
        meta = load_meta()
        rain_scale_k = float(meta.get("rain_scale_k", 1.164))
        vmax = vmax * rain_scale_k

    if display_mode == "error":
        return cm.LinearColormap(
            colors=["#0571b0", "#92c5de", "#f7f7f7", "#f4a582", "#ca0020"],
            vmin=vmin,
            vmax=vmax,
            index=[vmin, vmin / 2, 0.0, vmax / 2, vmax],
        )
    elif "skill" in display_mode:
        return cm.linear.Purples_09.scale(vmin, vmax)
    else:
        if variable == "tmax":
            return cm.linear.YlOrRd_09.scale(vmin, vmax)
        elif variable == "tmin":
            return cm.linear.PuBu_09.scale(vmin, vmax)
        else:  # rain
            return cm.linear.Blues_09.scale(vmin, vmax)


def _build_legend_control(colormap, label: str, unit: str):
    """Floating legend via pure Leaflet control."""
    vmin = colormap.vmin
    vmax = colormap.vmax
    n = 8
    stops = []
    for i in range(n):
        val = vmin + (vmax - vmin) * i / (n - 1)
        colour = colormap(val)
        pct = round(i / (n - 1) * 100)
        stops.append(f"{colour} {pct}%")
    gradient = ", ".join(stops)

    bar_width = 156
    legend_html = (
        f'<div style="'
        f'width:180px;box-sizing:border-box;'
        f'background:white;padding:8px;border-radius:6px;'
        f'box-shadow:0 1px 6px rgba(0,0,0,0.35);'
        f'font-family:sans-serif;">'
        f'<div style="font-size:12px;font-weight:700;color:#1a1a1a;'
        f'margin-bottom:5px;white-space:nowrap;">{label} ({unit})</div>'
        f'<div style="height:12px;width:{bar_width}px;'
        f'background:linear-gradient(to right,{gradient});'
        f'border-radius:3px;margin-bottom:3px;"></div>'
        f'<div style="display:flex;justify-content:space-between;'
        f'width:{bar_width}px;font-size:10px;color:#1a1a1a;white-space:nowrap;">'
        f'<span>{vmin:.1f}</span><span>{vmax:.1f}</span>'
        f'</div>'
        f'</div>'
    )
    legend_html_js = legend_html.replace("\\", "\\\\").replace("`", "\\`")

    element = MacroElement()
    element._template = Template("""
        {% macro script(this, kwargs) %}
        (function() {
            var legend = L.control({position: 'topright'});
            legend.onAdd = function(map) {
                var div = L.DomUtil.create('div', 'leaflet-legend-control');
                div.innerHTML = `""" + legend_html_js + """`;
                L.DomEvent.disableClickPropagation(div);
                L.DomEvent.disableScrollPropagation(div);
                return div;
            };
            legend.addTo({{ this._parent.get_name() }});
        })();
        {% endmacro %}
    """)
    return element


import streamlit as st

@st.cache_data
def compute_grid_colors(
    day_idx: int,
    variable: str,
    apply_rain_scale: bool = False,
) -> Dict[str, Any]:
    """
    Vectorized computation of 67x91 predicted colors using numpy.
    Returns:
      {
        'color_grid': list of lists (67x91 strings),
        'fc_grid': 67x91 ndarray,
        'act_grid': 67x91 ndarray,
      }
    """
    var_idx = {"tmax": 0, "tmin": 1, "rain": 2}[variable]
    fc_full = np.array(load_forecast_data()[day_idx][var_idx], dtype=float)
    act_full = np.array(load_actual_data()[day_idx][var_idx], dtype=float)

    if variable == "rain" and apply_rain_scale:
        meta = load_meta()
        rain_scale_k = float(meta.get("rain_scale_k", 1.164))
        fc_full = np.clip(fc_full * rain_scale_k, 0, None)

    colormap = get_fixed_colormap(variable, "forecast", apply_rain_scale=apply_rain_scale)
    flat_vals = fc_full.ravel()

    colors_flat = [colormap(v) if not np.isnan(v) else "#cccccc" for v in flat_vals]
    color_grid = [colors_flat[r * 91 : (r + 1) * 91] for r in range(67)]

    return {
        "color_grid": color_grid,
        "fc_grid": fc_full,
        "act_grid": act_full,
    }


def build_folium_map(
    summary_df: pd.DataFrame,
    districts_geojson: Dict[str, Any],
    variable: str,
    cells_df: pd.DataFrame,
    selected_district: str = "All Maharashtra",
    scale_mode: str = "Fit to selection",
    show_cells: bool = False,
    day_idx: int = 1236,
    apply_rain_scale: bool = False,
) -> folium.Map:
    """
    Build Folium Map designed around district -> taluka drill-down.
    - Map colours are always the PREDICTED values of the selected variable.
    - Statewide view (All Maharashtra): 36 district polygons coloured by predicted district mean.
    - District view: zooms to district, masks everything outside with opaque white polygon,
      draws only that district's talukas coloured by predicted taluka mean with thick outlines (weight 2).
    - Click cards: Name, Predicted, Actual.
    """
    base_label, unit = VARIABLE_LABELS[variable]

    # Precompute taluka summary if in district view
    talukas_raw = load_talukas_geojson()
    taluka_df = None
    if selected_district != "All Maharashtra":
        from dashboard.common.district_logic import compute_taluka_summary
        taluka_df = compute_taluka_summary(cells_df)
        taluka_df = taluka_df[taluka_df["district"] == selected_district]

    # Determine Colormap
    if selected_district != "All Maharashtra" and taluka_df is not None and not taluka_df.empty:
        # Always fit the colour scale to selection in district view
        t_vals = taluka_df[variable].values
        vmin = float(np.nanmin(t_vals)) if len(t_vals) > 0 else 0.0
        vmax = float(np.nanmax(t_vals)) if len(t_vals) > 0 else 1.0
        if vmax - vmin <= 1e-4:
            vmax = vmin + 1.0
        if variable == "tmax":
            colormap = cm.linear.YlOrRd_09.scale(vmin, vmax)
        elif variable == "tmin":
            colormap = cm.linear.PuBu_09.scale(vmin, vmax)
        else:
            colormap = cm.linear.Blues_09.scale(vmin, vmax)
    else:
        # Fixed per-variable scale for statewide view
        colormap = get_fixed_colormap(variable, "forecast", apply_rain_scale=apply_rain_scale)

    legend_title = f"Predicted {base_label}"

    # 1. Base Map Setup
    m = folium.Map(
        tiles="OpenStreetMap",
        min_zoom=6,
        max_bounds=True,
        zoom_control=True,
        zoomDelta=0.25,
        zoomSnap=0.25,
    )

    world_box = box(-180, -85, 180, 85)

    if selected_district == "All Maharashtra":
        maharashtra_shape = unary_union(
            [shape(f["geometry"]).buffer(0) for f in districts_geojson["features"]]
        )
        minx, miny, maxx, maxy = maharashtra_shape.bounds
        # Fit bounds to exact Maharashtra boundary with padding so Konkan and North are completely visible
        m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(15, 15))
        outer_mask = world_box.difference(maharashtra_shape)
        folium.GeoJson(
            mapping(outer_mask),
            style_function=lambda x: {
                "fillColor": "#ffffff",
                "fillOpacity": 1.0,
                "color": "none",
                "weight": 0,
            },
        ).add_to(m)

        # Statewide view: 36 district polygons colored by area-weighted district mean
        dist_lookup = {}
        for _, r in summary_df.iterrows():
            dist_lookup[r["district"]] = {
                "forecast": r[variable],
                "actual": r[f"actual_{variable}"],
            }

        dist_features = copy.deepcopy(districts_geojson["features"])
        for feat in dist_features:
            d_name = feat["properties"]["district"]
            d_data = dist_lookup.get(d_name, {"forecast": 0.0, "actual": 0.0})
            val = d_data["forecast"]

            color = colormap(val) if not np.isnan(val) else "#cccccc"
            feat["properties"]["fillColor"] = color
            feat["properties"]["name_html"] = f"<b>{d_name.title()}</b>"
            feat["properties"]["predicted_html"] = f"{d_data['forecast']:.1f} {unit}"
            feat["properties"]["actual_html"] = f"{d_data['actual']:.1f} {unit}"

        # Popup card for district: Name, Predicted value, Actual value
        district_popup = folium.GeoJsonPopup(
            fields=["name_html", "predicted_html", "actual_html"],
            aliases=["District:", "Predicted:", "Actual:"],
            localize=True,
            labels=True,
            style="font-family:sans-serif;font-size:12px;padding:4px;",
        )

        folium.GeoJson(
            {"type": "FeatureCollection", "features": dist_features},
            style_function=lambda x: {
                "fillColor": x["properties"].get("fillColor", "#cccccc"),
                "color": "#222222",
                "weight": 1.5,
                "fillOpacity": 0.85,
            },
            highlight_function=lambda x: {"weight": 3.0, "color": "#000000", "fillOpacity": 0.95},
            popup=district_popup,
        ).add_to(m)

        # District name labels at centroids
        for feature in districts_geojson["features"]:
            name = feature["properties"]["district"]
            centroid = shape(feature["geometry"]).centroid
            folium.map.Marker(
                [centroid.y, centroid.x],
                icon=folium.DivIcon(html=f'''
                    <div style="font-size:11px; font-weight:700; color:#000000;
                                text-shadow: -1px -1px 0 #fff, 1px -1px 0 #fff,
                                             -1px 1px 0 #fff, 1px 1px 0 #fff;
                                white-space:nowrap; pointer-events:none;">
                        {name.title()}
                    </div>
                '''),
            ).add_to(m)

    else:
        # District View: find target district polygon
        target_feat = next(
            (f for f in districts_geojson["features"] if f["properties"]["district"] == selected_district),
            None
        )
        if target_feat:
            dist_poly = shape(target_feat["geometry"]).buffer(0)
            bounds = dist_poly.bounds  # minx, miny, maxx, maxy
            m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]], padding=(10, 10))

            # Mask everything outside with opaque white polygon
            outside_district = world_box.difference(dist_poly)
            folium.GeoJson(
                mapping(outside_district),
                style_function=lambda x: {
                    "fillColor": "#ffffff",
                    "fillOpacity": 1.0,
                    "color": "none",
                    "weight": 0,
                },
            ).add_to(m)

        # Optional underlying model cells
        if show_cells:
            grid_cache = compute_grid_colors(
                day_idx=day_idx,
                variable=variable,
                apply_rain_scale=apply_rain_scale,
            )
            color_grid = grid_cache["color_grid"]

            base_cells_gj = load_cells_v3_geojson()
            d_cells = cells_df[cells_df["district"] == selected_district]
            valid_rc = set(zip(d_cells["row"], d_cells["col"]))
            cell_feats = []
            for feat in base_cells_gj["features"]:
                r = feat["properties"]["row"]
                c = feat["properties"]["col"]
                if (r, c) in valid_rc:
                    feat_copy = copy.deepcopy(feat)
                    feat_copy["properties"]["fillColor"] = color_grid[r][c]
                    cell_feats.append(feat_copy)

            if cell_feats:
                folium.GeoJson(
                    {"type": "FeatureCollection", "features": cell_feats},
                    style_function=lambda x: {
                        "fillColor": x["properties"].get("fillColor", "#cccccc"),
                        "color": "#666666",
                        "weight": 0.5,
                        "fillOpacity": 0.45,
                    },
                ).add_to(m)

        # Draw district's talukas
        t_lookup = {}
        if taluka_df is not None:
            for _, r in taluka_df.iterrows():
                t_lookup[int(r["taluka_id"])] = {
                    "forecast": r[variable],
                    "actual": r[f"actual_{variable}"],
                }

        district_talukas = [
            copy.deepcopy(f) for f in talukas_raw["features"]
            if f["properties"].get("current_district") == selected_district
        ]

        for feat in district_talukas:
            t_id = feat["properties"].get("taluka_id")
            t_name = feat["properties"].get("taluka", "Unknown")

            stats = t_lookup.get(t_id, {"forecast": 0.0, "actual": 0.0})
            fc_val = stats["forecast"]
            act_val = stats["actual"]

            val_for_color = fc_val
            color = colormap(val_for_color) if not np.isnan(val_for_color) else "#cccccc"

            feat["properties"]["fillColor"] = color
            feat["properties"]["taluka_html"] = f"<b>{t_name.title()}</b>"
            feat["properties"]["district_html"] = selected_district.title()
            feat["properties"]["predicted_html"] = f"{fc_val:.1f} {unit}"
            feat["properties"]["actual_html"] = f"{act_val:.1f} {unit}"

        # Taluka click popup card: Name (taluka and district), Predicted value, Actual value
        taluka_popup = folium.GeoJsonPopup(
            fields=["taluka_html", "district_html", "predicted_html", "actual_html"],
            aliases=["Taluka:", "District:", "Predicted:", "Actual:"],
            localize=True,
            labels=True,
            style="font-family:sans-serif;font-size:12px;padding:4px;",
        )

        folium.GeoJson(
            {"type": "FeatureCollection", "features": district_talukas},
            style_function=lambda x: {
                "fillColor": x["properties"].get("fillColor", "#cccccc"),
                "color": "#111111",
                "weight": 2.0,
                "fillOpacity": 0.85,
            },
            highlight_function=lambda x: {"weight": 3.2, "color": "#000000", "fillOpacity": 0.95},
            popup=taluka_popup,
        ).add_to(m)

        # Permanent labels at representative points for talukas >= 116 km2
        for feat in district_talukas:
            area_km2 = float(feat["properties"].get("area_km2", 0.0))
            if area_km2 >= 116.0:
                rep_lat = feat["properties"].get("rep_lat")
                rep_lon = feat["properties"].get("rep_lon")
                if rep_lat and rep_lon:
                    t_name = feat["properties"].get("taluka", "").title()
                    folium.map.Marker(
                        [rep_lat, rep_lon],
                        icon=folium.DivIcon(html=f'''
                            <div style="font-size:11px; font-weight:700; color:#111111;
                                        text-shadow: -1px -1px 0 #fff, 1px -1px 0 #fff,
                                                     -1px 1px 0 #fff, 1px 1px 0 #fff;
                                        white-space:nowrap; pointer-events:none;">
                                {t_name}
                            </div>
                        '''),
                    ).add_to(m)


    button_pressed_macro = MacroElement()
    button_pressed_macro._template = Template("""
        {% macro script(this, kwargs) %}
        (function() {
            var map = {{ this._parent.get_name() }};
            var activeLayer = null;
            var originalStyle = null;

            map.on('popupopen', function(e) {
                var layer = e.popup._source;
                if (layer && layer.setStyle) {
                    if (activeLayer && activeLayer.setStyle && originalStyle) {
                        activeLayer.setStyle(originalStyle);
                    }
                    activeLayer = layer;
                    originalStyle = {
                        weight: layer.options.weight,
                        color: layer.options.color,
                        fillOpacity: layer.options.fillOpacity
                    };
                    layer.setStyle({
                        weight: 3.5,
                        color: '#000000',
                        fillOpacity: 0.98
                    });
                }
            });

            map.on('popupclose', function(e) {
                if (activeLayer && activeLayer.setStyle && originalStyle) {
                    activeLayer.setStyle(originalStyle);
                    activeLayer = null;
                    originalStyle = null;
                }
            });
        })();
        {% endmacro %}
    """)
    m.add_child(button_pressed_macro)

    # Floating Legend
    _build_legend_control(colormap, legend_title, unit).add_to(m)

    return m