"""Folium interactive choropleth map for the Extreme Events tab.

Reads bundle data files:
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/maharashtra_districts.geojson`
Provides `build_extremes_folium_map()`.
Called by `extremes_view.py`.
"""

import copy
from typing import Any, Dict

import branca.colormap as cm
import folium
from folium.elements import MacroElement
from jinja2 import Template
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from dashboard.common.data_loader import load_talukas_geojson
from dashboard.map_tab.map_view import MH_BOUNDS, _build_legend_control


# ---- Rendering ----
def build_extremes_folium_map(
    counts_dict: Dict[str, int],
    districts_geojson: Dict[str, Any],
    selected_district: str = "All Maharashtra",
) -> folium.Map:
    """Build interactive Folium choropleth map for extreme event occurrences.

    Args:
        counts_dict: Mapping of district or taluka names to breach day counts.
        districts_geojson: GeoJSON FeatureCollection of Maharashtra districts.
        selected_district: Active district selection ('All Maharashtra' or district name).

    Returns:
        Configured folium.Map instance with choropleth shading, tooltips, and floating legend.
    """
    m = folium.Map(
        tiles="OpenStreetMap",
        min_zoom=6,
        max_bounds=True,
        zoom_control=True,
        zoomDelta=0.25,
        zoomSnap=0.25,
    )
    world_box = box(-180, -85, 180, 85)

    vals = list(counts_dict.values())
    max_val = max(vals) if vals else 0
    all_zero = (max_val == 0)

    # Determine colormap
    if all_zero:
        colormap = None
    else:
        vmax = max(1, max_val)
        colormap = cm.linear.YlOrRd_09.scale(0, vmax)

    if selected_district == "All Maharashtra":
        maharashtra_shape = unary_union(
            [shape(f["geometry"]).buffer(0) for f in districts_geojson["features"]]
        )
        minx, miny, maxx, maxy = maharashtra_shape.bounds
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
            interactive=False,
        ).add_to(m)

        dist_features = copy.deepcopy(districts_geojson["features"])
        for feat in dist_features:
            d_name = feat["properties"]["district"]
            count = counts_dict.get(d_name, 0)
            fill_col = "#e5e7eb" if all_zero else colormap(count)
            feat["properties"]["fillColor"] = fill_col
            feat["properties"]["name_html"] = f"<b>{d_name.title()}</b>"
            feat["properties"]["count_html"] = f"{count} days"

        district_popup = folium.GeoJsonPopup(
            fields=["name_html", "count_html"],
            aliases=["District:", "Event days:"],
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
            tooltip=folium.GeoJsonTooltip(
                fields=["district", "count_html"],
                aliases=["District:", "Days:"],
                style="font-family:sans-serif;font-size:12px;",
            ),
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
        # One district selected: show talukas
        talukas_gj = load_talukas_geojson()
        district_talukas = [
            f for f in talukas_gj["features"]
            if f["properties"].get("current_district") == selected_district
        ]

        if district_talukas:
            district_shape = unary_union(
                [shape(f["geometry"]).buffer(0) for f in district_talukas]
            )
            minx, miny, maxx, maxy = district_shape.bounds
            m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(20, 20))

            outer_mask = world_box.difference(district_shape)
            folium.GeoJson(
                mapping(outer_mask),
                style_function=lambda x: {
                    "fillColor": "#ffffff",
                    "color": "#ffffff",
                    "weight": 0,
                    "fillOpacity": 0.85,
                },
                interactive=False,
            ).add_to(m)

            for feat in district_talukas:
                t_name = feat["properties"]["taluka"]
                count = counts_dict.get(t_name, 0)
                area_km2 = float(feat["properties"].get("area_km2", 0.0))

                if all_zero:
                    fill_col = "#e5e7eb"
                else:
                    fill_col = colormap(count)

                fallback_note = (
                    "<div style='font-size:11px; color:#9ca3af; margin-top:4px; font-style:italic;'>"
                    "approximate (shares numbers with neighbours)</div>"
                    if area_km2 < 116.0 else ""
                )

                card_html = f"""
                <div style="font-family:-apple-system,BlinkMacSystemFont,sans-serif; padding:4px 8px; min-width:140px;">
                    <div style="font-size:13px; font-weight:700; color:#111;">{t_name.title()}</div>
                    <div style="font-size:11px; color:#6b7280;">Taluka, {selected_district.title()}</div>
                    <div style="font-size:12px; color:#111; margin-top:4px; font-weight:600;">{count} days</div>
                    {fallback_note}
                </div>
                """

                folium.GeoJson(
                    feat,
                    style_function=lambda x, fc=fill_col: {
                        "fillColor": fc,
                        "color": "#374151",
                        "weight": 1.2,
                        "fillOpacity": 0.75,
                    },
                    highlight_function=lambda x: {
                        "weight": 2.5,
                        "color": "#000000",
                        "fillOpacity": 0.95,
                    },
                    tooltip=folium.Tooltip(f"{t_name.title()}: {count} days"),
                    popup=folium.Popup(card_html, max_width=250),
                ).add_to(m)

            # District boundary outline on top
            folium.GeoJson(
                mapping(district_shape),
                style_function=lambda x: {
                    "fillColor": "none",
                    "color": "#111111",
                    "weight": 2.5,
                },
                interactive=False,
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

    # Persistent click outline macro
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

    if colormap is not None:
        _build_legend_control(colormap, "Event days", "days").add_to(m)

    return m
