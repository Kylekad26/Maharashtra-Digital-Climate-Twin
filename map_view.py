# =====================================================
# MAP_VIEW.PY — Folium map construction
# =====================================================
import folium
import branca.colormap as cm
from branca.element import MacroElement
from jinja2 import Template
from shapely.geometry import shape, box, mapping
from shapely.ops import unary_union

VARIABLE_LABELS = {
    "tmax": ("Max temp", "°C"),
    "tmin": ("Min temp", "°C"),
    "rain": ("Rainfall", "mm"),
}

# Maharashtra bounding box [SW, NE]
MH_BOUNDS = [[15.3, 72.3], [22.2, 81.7]]


def get_colormap(variable, summary_df):
    scales = {
        "tmax": cm.linear.YlOrRd_09,
        "tmin": cm.linear.PuBu_09,
        "rain": cm.linear.GnBu_09,
    }
    return scales[variable].scale(
        summary_df[variable].min(), summary_df[variable].max()
    )


def _build_legend_control(colormap, label, unit):
    """
    Return a MacroElement that adds a floating legend via a pure L.control()
    call — no D3, no global CSS class selectors. This avoids the branca
    default template which uses d3.select('.legend.leaflet-control') and can
    attach the SVG outside the iframe causing dead space above the map.
    """
    vmin = colormap.vmin
    vmax = colormap.vmax
    # Sample 8 colour stops for the gradient bar
    n = 8
    stops = []
    for i in range(n):
        val = vmin + (vmax - vmin) * i / (n - 1)
        colour = colormap(val)
        pct = round(i / (n - 1) * 100)
        stops.append(f"{colour} {pct}%")
    gradient = ", ".join(stops)

    # Gradient bar is 156px wide (180px box minus 2×8px padding = 164px,
    # minus 8px right clearance from the Leaflet corner = 156px).
    bar_width = 156
    legend_html = (
        # Outer card: fixed 180px, box-sizing so padding doesn't add width.
        f'<div style="'
        f'width:180px;box-sizing:border-box;'
        f'background:white;padding:8px;border-radius:6px;'
        f'box-shadow:0 1px 6px rgba(0,0,0,0.35);'
        f'font-family:sans-serif;">'
        # Title row — explicit dark colour so it isn't muted by inherited rules.
        f'<div style="font-size:12px;font-weight:700;color:#1a1a1a;'
        f'margin-bottom:5px;white-space:nowrap;">{label} ({unit})</div>'
        # Gradient bar
        f'<div style="height:12px;width:{bar_width}px;'
        f'background:linear-gradient(to right,{gradient});'
        f'border-radius:3px;margin-bottom:3px;"></div>'
        # Min / max tick labels — explicit colour + nowrap
        f'<div style="display:flex;justify-content:space-between;'
        f'width:{bar_width}px;font-size:10px;color:#1a1a1a;white-space:nowrap;">'
        f'<span>{vmin:.1f}</span><span>{vmax:.1f}</span>'
        f'</div>'
        f'</div>'
    )
    # Escape backticks and backslashes for JS template literal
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


def build_folium_map(summary_df, geojson, variable):
    # Do NOT pass width= or height= to folium.Map — those set the Leaflet
    # canvas size inside the HTML which must match the iframe. Instead let
    # st_folium(width="stretch", height=<px>) control all sizing.
    m = folium.Map(
        tiles="OpenStreetMap",
        min_zoom=6,
        max_bounds=True,
        zoom_control=True,
        zoomDelta=0.25,
        zoomSnap=0.25,
    )
    # Fit to Maharashtra's full extent; called here so the initial viewport is
    # correct before the iframe even renders.
    # padding=(5,5): tight crop so Leaflet chooses a higher initial zoom,
    # reproducing the "80% browser zoom" look at true 100% zoom.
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

    # --- clickable, colored district polygons ---
    colormap = get_colormap(variable, summary_df)
    label, unit = VARIABLE_LABELS[variable]

    def style_function(feature):
        name = feature["properties"]["district"]
        row = summary_df[summary_df.district == name]
        value = row[variable].values[0] if not row.empty else None
        return {
            "fillColor": colormap(value) if value is not None else "#cccccc",
            "color": "#1a1a1a",
            "weight": 2,
            "fillOpacity": 0.75,
        }

    for feature in geojson["features"]:
        name = feature["properties"]["district"]
        row = summary_df[summary_df.district == name]
        if row.empty:
            popup_html = f"<b>{name.title()}</b><br>No data"
        else:
            predicted_val = row[variable].values[0]
            actual_col = f"actual_{variable}"
            has_actual = (
                actual_col in row.columns
                and not row[actual_col].isna().values[0]
            )
            actual_line = (
                f"<br>Observed: {row[actual_col].values[0]:.1f} {unit}"
                if has_actual
                else ""
            )
            popup_html = (
                f"<b>{name.title()}</b><br>"
                f"<b>{label}: {predicted_val:.1f} {unit}</b>"
                f"{actual_line}"
            )
        folium.GeoJson(
            feature,
            style_function=style_function,
            highlight_function=lambda x: {"weight": 3, "fillOpacity": 0.9},
            tooltip=folium.Tooltip(name.title()),
            popup=folium.Popup(popup_html, max_width=250, keep_in_view=True),
        ).add_to(m)

    # --- floating legend (L.control, not D3 global selector) ---
    _build_legend_control(colormap, label, unit).add_to(m)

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