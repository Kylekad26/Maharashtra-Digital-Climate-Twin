"""Folium choropleth map renderer for What-If scenario impacts.

Reads bundle data files:
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/data/cells_v3.geojson`
Provides `build_whatif_folium_map()`.
Called by `whatif_view.py`.
"""

# ---- Imports ----
import copy
from typing import Any, Dict

import branca.colormap as cm
import folium
from folium.elements import MacroElement
from jinja2 import Template
import numpy as np
import pandas as pd
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from dashboard.common.data_loader import load_cells_v3_geojson, load_talukas_geojson
from dashboard.map_tab.map_view import MH_BOUNDS, VARIABLE_LABELS, _build_legend_control


# ---- Rendering ----


def build_whatif_folium_map(
    scenario_result: Dict[str, Any],
    districts_geojson: Dict[str, Any],
    variable: str,
    selected_district: str = "All Maharashtra",
    show_cells: bool = False,
) -> folium.Map:
    """
    Build Folium Map for What-If Scenarios.
    - Colors districts/talukas by the CHANGE (scenario minus baseline).
    - Symmetric diverging colormap centered on 0, fitted to the selection.
    - Click cards: Baseline, Scenario, Change with units.
    """
    base_label, unit = VARIABLE_LABELS[variable]
    delta_col = f"delta_{variable}"
    base_col = f"base_{variable}"
    scen_col = f"scen_{variable}"

    district_df = scenario_result["district_df"]
    taluka_df = scenario_result["taluka_df"]
    cells_df = scenario_result["cells"]

    # 1. Determine symmetric diverging colormap centered at 0
    if selected_district == "All Maharashtra":
        vals = district_df[delta_col].dropna().values
    else:
        d_talukas = taluka_df[taluka_df["district"] == selected_district]
        vals = d_talukas[delta_col].dropna().values if not d_talukas.empty else np.array([0.0])

    max_abs = float(np.nanmax(np.abs(vals))) if len(vals) > 0 else 0.5
    if max_abs < 0.05 or np.isnan(max_abs):
        max_abs = 0.5

    # Diverging colormap centered on 0: blue (negative) -> light gray -> red (positive)
    colormap = cm.LinearColormap(
        colors=["#0571b0", "#92c5de", "#f7f7f7", "#f4a582", "#ca0020"],
        vmin=-max_abs,
        vmax=max_abs,
        index=[-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs],
    )
    legend_title = f"Δ {base_label}"

    # 2. Base Map Setup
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
        m.fit_bounds(MH_BOUNDS, padding=(5, 5))
        maharashtra_shape = unary_union(
            [shape(f["geometry"]).buffer(0) for f in districts_geojson["features"]]
        )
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

        dist_lookup = {}
        for _, r in district_df.iterrows():
            dist_lookup[r["district"]] = {
                "base": r[base_col],
                "scen": r[scen_col],
                "delta": r[delta_col],
            }

        dist_features = copy.deepcopy(districts_geojson["features"])
        for feat in dist_features:
            d_name = feat["properties"]["district"]
            d_data = dist_lookup.get(d_name, {"base": 0.0, "scen": 0.0, "delta": 0.0})
            delta_val = d_data["delta"]
            sign = "+" if delta_val > 0 else ""

            color = colormap(delta_val) if not np.isnan(delta_val) else "#cccccc"
            feat["properties"]["fillColor"] = color
            feat["properties"]["name_html"] = f"<b>{d_name.title()}</b>"
            feat["properties"]["baseline_html"] = f"{d_data['base']:.1f} {unit}"
            feat["properties"]["scenario_html"] = f"{d_data['scen']:.1f} {unit}"
            feat["properties"]["change_html"] = f"<b>{sign}{delta_val:.2f} {unit}</b>"

        # Click card: Baseline, Scenario, Change with units
        district_popup = folium.GeoJsonPopup(
            fields=["name_html", "baseline_html", "scenario_html", "change_html"],
            aliases=["District:", "Baseline:", "Scenario:", "Change:"],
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
        # District View: Zoom to district
        target_feat = next(
            (f for f in districts_geojson["features"] if f["properties"]["district"] == selected_district),
            None
        )
        if target_feat:
            dist_poly = shape(target_feat["geometry"]).buffer(0)
            bounds = dist_poly.bounds
            m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]], padding=(10, 10))

            # Mask everything outside with opaque white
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
            base_cells_gj = load_cells_v3_geojson()
            d_cells = cells_df[cells_df["district"] == selected_district]
            valid_rc = set(zip(d_cells["row"], d_cells["col"]))
            cell_delta_map = {(r["row"], r["col"]): r[delta_col] for _, r in d_cells.iterrows()}

            cell_feats = []
            for feat in base_cells_gj["features"]:
                r = feat["properties"]["row"]
                c = feat["properties"]["col"]
                if (r, c) in valid_rc:
                    feat_copy = copy.deepcopy(feat)
                    c_del = cell_delta_map.get((r, c), 0.0)
                    feat_copy["properties"]["fillColor"] = colormap(c_del)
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
        talukas_raw = load_talukas_geojson()
        t_lookup = {}
        for _, r in taluka_df[taluka_df["district"] == selected_district].iterrows():
            t_lookup[int(r["taluka_id"])] = {
                "base": r[base_col],
                "scen": r[scen_col],
                "delta": r[delta_col],
            }

        district_talukas = [
            copy.deepcopy(f) for f in talukas_raw["features"]
            if f["properties"].get("current_district") == selected_district
        ]

        for feat in district_talukas:
            t_id = feat["properties"].get("taluka_id")
            t_name = feat["properties"].get("taluka", "Unknown")
            stats = t_lookup.get(t_id, {"base": 0.0, "scen": 0.0, "delta": 0.0})
            delta_val = stats["delta"]
            sign = "+" if delta_val > 0 else ""

            color = colormap(delta_val) if not np.isnan(delta_val) else "#cccccc"
            feat["properties"]["fillColor"] = color
            feat["properties"]["taluka_html"] = f"<b>{t_name.title()}</b>"
            feat["properties"]["district_html"] = selected_district.title()
            feat["properties"]["baseline_html"] = f"{stats['base']:.1f} {unit}"
            feat["properties"]["scenario_html"] = f"{stats['scen']:.1f} {unit}"
            feat["properties"]["change_html"] = f"<b>{sign}{delta_val:.2f} {unit}</b>"

        taluka_popup = folium.GeoJsonPopup(
            fields=["taluka_html", "district_html", "baseline_html", "scenario_html", "change_html"],
            aliases=["Taluka:", "District:", "Baseline:", "Scenario:", "Change:"],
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

    # Click card persistent focus macro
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

    _build_legend_control(colormap, legend_title, unit).add_to(m)

    return m
