# =====================================================
# MAP_VIEW.PY — Folium map with 2628 model cells & district boundaries
# =====================================================
import copy
from typing import Dict, Any, Optional
import folium
import branca.colormap as cm
from branca.element import MacroElement
from jinja2 import Template
import numpy as np
import pandas as pd
from shapely.geometry import shape, box, mapping
from shapely.ops import unary_union

from data_loader import load_cells_geojson, load_cell_skill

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


def get_fixed_colormap(variable: str, display_mode: str) -> cm.ColorMap:
    """Return fixed linear or diverging colormap depending on variable and display mode."""
    vmin, vmax = FIXED_LIMITS.get(display_mode, FIXED_LIMITS["forecast"]).get(variable, (0.0, 1.0))

    if display_mode == "error":
        # Diverging colormap centered at zero: Blue = underprediction, Red = overprediction
        return cm.LinearColormap(
            colors=["#0571b0", "#92c5de", "#f7f7f7", "#f4a582", "#ca0020"],
            vmin=vmin,
            vmax=vmax,
            index=[vmin, vmin / 2, 0.0, vmax / 2, vmax],
        )
    elif "skill" in display_mode:
        # Purples: Lower MAE is better (light), higher MAE is dark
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


def build_folium_map(
    summary_df: pd.DataFrame,
    geojson: Dict[str, Any],
    variable: str,
    cells_df: pd.DataFrame,
    display_mode: str = "Forecast",
    skill_layer: Optional[str] = None,
) -> folium.Map:
    """
    Build Folium Map displaying the 2628 model grid cells colored by the active variable/mode,
    with Maharashtra district boundary outlines overlaid.
    """
    # 1. Base Map
    m = folium.Map(
        tiles="OpenStreetMap",
        min_zoom=6,
        max_bounds=True,
        zoom_control=True,
        zoomDelta=0.25,
        zoomSnap=0.25,
    )
    m.fit_bounds(MH_BOUNDS, padding=(5, 5))

    # 2. Outside Maharashtra Mask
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

    # 3. Determine active mode and colormap
    effective_mode = "forecast"
    if skill_layer == "Model Skill (MAE)":
        effective_mode = "skill_model"
    elif skill_layer == "Persistence Skill (MAE)":
        effective_mode = "skill_persistence"
    else:
        effective_mode = display_mode.lower()

    colormap = get_fixed_colormap(variable, effective_mode)
    base_label, unit = VARIABLE_LABELS[variable]

    if effective_mode == "error":
        legend_title = f"Error ({base_label})"
    elif "skill" in effective_mode:
        legend_title = f"{base_label} MAE"
    elif effective_mode == "actual":
        legend_title = f"Observed {base_label}"
    else:
        legend_title = f"Forecast {base_label}"

    # 4. Prepare cell lookup values
    # cells_df has columns: row, col, lat, lon, district, tmax, tmin, rain, actual_tmax, actual_tmin, actual_rain
    lookup = {}
    for _, row in cells_df.iterrows():
        lookup[(int(row["row"]), int(row["col"]))] = {
            "tmax": row["tmax"],
            "tmin": row["tmin"],
            "rain": row["rain"],
            "actual_tmax": row["actual_tmax"],
            "actual_tmin": row["actual_tmin"],
            "actual_rain": row["actual_rain"],
            "error_tmax": row["tmax"] - row["actual_tmax"],
            "error_tmin": row["tmin"] - row["actual_tmin"],
            "error_rain": row["rain"] - row["actual_rain"],
        }

    skill_data = load_cell_skill() if "skill" in effective_mode else None
    var_idx = {"tmax": 0, "tmin": 1, "rain": 2}[variable]

    # 5. Populate cells GeoJSON features
    base_cells_gj = load_cells_geojson()
    cells_geojson_data = {
        "type": "FeatureCollection",
        "features": copy.deepcopy(base_cells_gj["features"]),
    }

    for feat in cells_geojson_data["features"]:
        r = feat["properties"]["row"]
        c = feat["properties"]["col"]
        d = feat["properties"]["district"]
        lat = feat["properties"]["lat"]
        lon = feat["properties"]["lon"]

        cell_data = lookup.get((r, c))
        if cell_data:
            fc_val = cell_data[variable]
            act_val = cell_data[f"actual_{variable}"]
            err_val = cell_data[f"error_{variable}"]
        else:
            fc_val = act_val = err_val = 0.0

        # Decide color value
        if effective_mode == "forecast":
            val_for_color = fc_val
        elif effective_mode == "actual":
            val_for_color = act_val
        elif effective_mode == "error":
            val_for_color = err_val
        elif effective_mode == "skill_model":
            val_for_color = float(skill_data[0, var_idx, r, c])
        elif effective_mode == "skill_persistence":
            val_for_color = float(skill_data[1, var_idx, r, c])
        else:
            val_for_color = fc_val

        color = colormap(val_for_color) if not np.isnan(val_for_color) else "#cccccc"
        feat["properties"]["fillColor"] = color
        feat["properties"]["forecast_str"] = f"{fc_val:.1f} {unit}"
        feat["properties"]["actual_str"] = f"{act_val:.1f} {unit}"
        feat["properties"]["error_str"] = f"{err_val:+.1f} {unit}"
        feat["properties"]["coords_str"] = f"{lat:.1f}°N, {lon:.1f}°E"

    # Add Cell Polygons Layer
    folium.GeoJson(
        cells_geojson_data,
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#444444",
            "weight": 0.5,
            "fillOpacity": 0.82,
        },
        highlight_function=lambda x: {"weight": 2.0, "color": "#111111", "fillOpacity": 0.95},
        tooltip=folium.GeoJsonTooltip(
            fields=["district", "coords_str", "forecast_str", "actual_str", "error_str"],
            aliases=["District:", "Coord:", "Forecast:", "Actual:", "Error:"],
            localize=True,
            sticky=True,
        ),
    ).add_to(m)

    # 6. Overlay District Outlines
    for feat in geojson["features"]:
        d_name = feat["properties"]["district"]
        folium.GeoJson(
            feat,
            style_function=lambda x: {
                "fillColor": "none",
                "color": "#111111",
                "weight": 2.2,
                "fillOpacity": 0.0,
            },
            highlight_function=lambda x: {
                "weight": 3.5,
                "color": "#000000",
                "fillColor": "#111111",
                "fillOpacity": 0.1,
            },
            tooltip=folium.Tooltip(d_name.title()),
        ).add_to(m)

    # 7. Add Floating Legend
    _build_legend_control(colormap, legend_title, unit).add_to(m)

    # 8. District Name Centroids
    for feature in geojson["features"]:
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

    return m