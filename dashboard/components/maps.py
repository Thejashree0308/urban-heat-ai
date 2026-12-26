"""PyDeck map builders.

The dashboard maps **city centroids only**. The source tables have no pixel
coordinates, so a finer map would invent geometry. Marker colour encodes a
city-level statistic; marker size is deliberately constant so colour is the
only encoding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pydeck as pdk

CARTO_LIGHT = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"

# Sequential palettes expressed as hex stops, interpolated per value.
_SEQUENTIAL = {
    "lst": ["#fff5eb", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"],
    "rmse": ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    "bias": ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"],
    "anomaly": ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"],
}

DRIVER_RGB = {
    "NDBI": [217, 95, 2],
    "MNDWI": [27, 158, 119],
    "DEM": [117, 112, 179],
    "Albedo": [231, 41, 138],
    "NDVI": [102, 166, 30],
    "Built_Fraction": [230, 171, 2],
    "Pop_Density": [102, 102, 102],
}


def _hex_to_rgb(value: str) -> list[int]:
    value = value.lstrip("#")
    return [int(value[i : i + 2], 16) for i in (0, 2, 4)]


def _lerp_colors(stops: list[str], values: np.ndarray, vmin: float, vmax: float) -> list[list[int]]:
    palette = [_hex_to_rgb(stop) for stop in stops]
    if vmax <= vmin:
        vmax = vmin + 1.0
    out: list[list[int]] = []
    for value in values:
        position = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
        scaled = position * (len(palette) - 1)
        left = int(np.floor(scaled))
        right = min(left + 1, len(palette) - 1)
        fraction = scaled - left
        colour = [
            int(round(palette[left][channel] * (1 - fraction) + palette[right][channel] * fraction))
            for channel in range(3)
        ]
        out.append(colour + [205])
    return out


def _frame(cities: pd.DataFrame) -> pd.DataFrame:
    frame = cities.copy()
    frame["lst_txt"] = frame["lst_mean"].map(lambda v: f"{v:.1f} °C")
    frame["bias_txt"] = frame["bias_c"].map(lambda v: f"{v:+.1f} °C")
    frame["rmse_txt"] = frame["rmse_c"].map(lambda v: f"{v:.1f} °C")
    frame["n_txt"] = frame["n"].map(lambda v: f"{int(v):,}")
    return frame


def city_map(
    cities: pd.DataFrame,
    field: str,
    label: str,
    diverging: bool = False,
    zoom: float = 0.40,
) -> pdk.Deck:
    """Build a light basemap with one coloured city marker per row.

    field must be a numeric column. ``diverging`` centres the palette on zero.
    """
    frame = _frame(cities)
    values = frame[field].astype(float).to_numpy()
    if diverging:
        limit = float(np.nanmax(np.abs(values))) or 1.0
        colours = _lerp_colors(_SEQUENTIAL["bias"], values, -limit, limit)
    elif field == "lst_mean":
        colours = _lerp_colors(_SEQUENTIAL["lst"], values, float(np.nanmin(values)), float(np.nanmax(values)))
    else:
        colours = _lerp_colors(_SEQUENTIAL["rmse"], values, float(np.nanmin(values)), float(np.nanmax(values)))
    frame["color"] = colours

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=frame,
        get_position=["longitude", "latitude"],
        get_fill_color="color",
        get_line_color=[35, 31, 28],
        get_radius=42000,
        radius_min_pixels=6,
        radius_max_pixels=16,
        line_width_min_pixels=1,
        stroked=True,
        filled=True,
        pickable=True,
        auto_highlight=True,
    )
    tooltip = {
        "html": (
            "<div style='font-family:Segoe UI,sans-serif;font-size:12px;line-height:1.5'>"
            "Saved model seen city: {model_seen_city}<br/>"
            "<b>{City}</b> · {country}<br/>"
            f"{label}: <b>{{{field}}}</b><br/>"
            "Mean LST {lst_txt} · bias {bias_txt}<br/>"
            "Within-city RMSE {rmse_txt} · n = {n_txt}<br/>"
            "Dominant driver: {driver_transfer}"
            "</div>"
        ),
        "style": {
            "backgroundColor": "#fffdf9",
            "color": "#1c1917",
            "border": "1px solid #e7e0d8",
            "borderRadius": "8px",
        },
    }
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=14.0,
            longitude=16.0,
            zoom=zoom,
            pitch=0,
            bearing=0,
        ),
        map_style=CARTO_LIGHT,
        tooltip=tooltip,
    )


def driver_map(cities: pd.DataFrame, zoom: float = 0.40) -> pdk.Deck:
    frame = _frame(cities)
    frame["color"] = [
        DRIVER_RGB.get(feature, [153, 153, 153]) + [225]
        for feature in frame["driver_transfer"]
    ]
    frame["share_txt"] = frame["driver_transfer_share"].map(lambda v: f"{v:.0%}")
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=frame,
        get_position=["longitude", "latitude"],
        get_fill_color="color",
        get_line_color=[35, 31, 28],
        get_radius=42000,
        radius_min_pixels=6,
        radius_max_pixels=16,
        line_width_min_pixels=1,
        stroked=True,
        filled=True,
        pickable=True,
        auto_highlight=True,
    )
    tooltip = {
        "html": (
            "<div style='font-family:Segoe UI,sans-serif;font-size:12px;line-height:1.5'>"
            "Saved model seen city: {model_seen_city}<br/>"
            "<b>{City}</b> · {country}<br/>"
            "Dominant driver: <b>{driver_transfer}</b> ({share_txt} of mean |SHAP|)<br/>"
            "Direction: {driver_transfer_direction}<br/>"
            "Mean LST {lst_txt} · n = {n_txt}"
            "</div>"
        ),
        "style": {
            "backgroundColor": "#fffdf9",
            "color": "#1c1917",
            "border": "1px solid #e7e0d8",
            "borderRadius": "8px",
        },
    }
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=14.0,
            longitude=16.0,
            zoom=zoom,
            pitch=0,
            bearing=0,
        ),
        map_style=CARTO_LIGHT,
        tooltip=tooltip,
    )
