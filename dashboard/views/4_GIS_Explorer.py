"""GIS Explorer - 30-city point layer, spatial diagnostics and static maps.

The Phase 9 Geospatial page is preserved and now uses the shared read-only GIS
service for layer validation and summaries.  Maps remain city-level only: no
pixel, raster, neighbourhood or fabricated city-polygon layer is shown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components import charts, config as cfg, data, maps, ui  # noqa: E402
from dashboard.services import gis_service  # noqa: E402
from dashboard.services import provenance as prov  # noqa: E402

LAYERS = {
    "Mean LST (°C)": "lst",
    "LST anomaly (°C)": "anomaly",
    "Prediction bias (°C)": "bias",
    "Within-city RMSE (°C)": "rmse",
    "GroupKFold OOF prediction (°C)": "pred_mean",
    "NDVI (unitless)": "ndvi_mean",
    "NDBI (unitless)": "ndbi_mean",
    "MNDWI (unitless)": "mndwi_mean",
    "Albedo (unitless)": "albedo_mean",
    "DEM (m)": "dem_mean",
    "GHSL population (count per 100 m cell)": "pop_density_mean",
    "GHSL built surface (m² per 100 m cell)": "built_fraction_mean",
    "Dominant SHAP driver": "driver",
}
PALETTES = {
    "lst": ["#fff5eb", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"],
    "rmse": ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    "bias": ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"],
    "anomaly": ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"],
}


def _gis_layer_status() -> tuple[pd.DataFrame | None, str | None, str | None]:
    """Read-only validation of the packaged GIS layers via ``gis_service``."""
    capability = gis_service.capability_report()
    if not capability["available"]:
        return (
            None,
            "GIS Python packages are not available",
            "Layer validation requires geopandas + pyproj (and pyogrio or fiona). "
            "The city table, static figures and downloads on this page remain available.",
        )
    loaders = [
        ("City master (30 points)", "outputs/gis/urban_heat_cities.gpkg · city_master", gis_service.load_city_master),
        ("City predictions (evaluation fields)", "outputs/gis/urban_heat_predictions.gpkg · city_predictions", gis_service.load_city_predictions_layer),
        ("Spatial analysis (exploratory)", "outputs/spatial_analysis/spatial_analysis.gpkg · city_spatial_analysis", gis_service.load_spatial_analysis_layer),
        ("Legacy QGIS layer", "qgis/layers/city_ml_integration.gpkg · city_ml_integration", gis_service.load_legacy_city_layer),
        ("City GeoJSON", "outputs/maps/city_ml_integration.geojson", gis_service.load_city_geojson),
        ("Country basemap (context only)", "outputs/gis/urban_heat_cities.gpkg · countries_basemap", gis_service.load_countries_basemap),
    ]
    rows: list[dict[str, object]] = []
    try:
        for label, source, loader in loaders:
            layer = loader()
            summary = gis_service.layer_summary(layer)
            rows.append(
                {
                    "Layer": label,
                    "Source": source,
                    "Rows": summary["row_count"],
                    "Cities": str(summary.get("city_count", "n/a")),
                    "CRS": f"EPSG:{summary['epsg']}" if summary.get("epsg") else str(summary.get("crs")),
                    "Geometry": ", ".join(summary["geometry_types"]),
                    "Level": summary["geometry_level"],
                    "Status": "Validated",
                }
            )
    except gis_service.GisDependencyError as exc:
        return None, "GIS dependency missing", str(exc)
    except gis_service.GisServiceError as exc:
        return None, "GIS layer validation failed", str(exc)
    return pd.DataFrame(rows), None, None


def main() -> None:
    ui.setup_page("GIS Explorer")
    problems = data.preflight()
    if problems:
        ui.error_state(
            "Required exports are missing.",
            "Run the listed remediation commands from the project root, then reload.",
            problems,
        )
        st.stop()

    cities = data.load_cities()
    integration = data.load_integration_metadata()
    moran = charts.moran_table(integration)

    ui.page_header('GIS Explorer')

    ui.kpis(
        [
            {
                "label": "Cities mapped",
                "value": "30",
                "tone": "accent",
            },
            {
                "label": "Median nearest city",
                "value": f"{integration['moran']['median_nearest_km']:,.0f} km",
                "note": "Sparse global point pattern",
            },
            {
                "label": "Moran's I (OOF bias)",
                "value": f"{integration['moran']['moran_i']:.2f}",
                "note": f"Exploratory; k = 4 neighbours, p = {integration['moran']['p_sim']:.3f}",
                "tone": "teal",
            },
            {
                "label": "Without London",
                "value": f"{integration['moran']['without_london']['moran_i']:.2f}",
                "note": f"Exploratory; p = {integration['moran']['without_london']['p_sim']:.3f}",
            },
            {
                "label": "Driver agreement",
                "value": f"{integration['driver_agreement_count']}/30",
                "note": "Random vs transfer top feature",
            },
        ]
    )

    choice = st.radio(
        "Map layer",
        list(LAYERS),
        horizontal=True,
        key="geo_layer",
    )
    layer = LAYERS[choice]

    background = st.selectbox("Map background", ["Local country outlines", "Points only", "CARTO (internet required)"])

    def draw(deck):
        if not background.startswith("CARTO"):
            deck.map_style = {
                "version": 8, "sources": {},
                "layers": [{"id": "paper", "type": "background",
                            "paint": {"background-color": "#f8fafc"}}],
            }
            deck.map_provider = None
            if background == "Local country outlines":
                try:
                    import pydeck as pdk
                    countries = gis_service.load_countries_basemap()
                    deck.layers.insert(0, pdk.Layer(
                        "GeoJsonLayer", countries[["geometry"]].__geo_interface__,
                        get_fill_color=[226, 234, 238, 170], get_line_color=[110, 130, 145],
                        line_width_min_pixels=1, pickable=False,
                    ))
                except (ImportError, gis_service.GisServiceError, ValueError, OSError) as exc:
                    st.warning(f"Showing points only. Local outlines unavailable ({type(exc).__name__}).")
        st.pydeck_chart(deck, use_container_width=True)

    if layer == "driver":
        draw(maps.driver_map(cities))
        ui.chip_legend(
            [(name, cfg.DRIVER_COLORS[name]) for name in cfg.DRIVER_COLORS if name in set(cities["driver_transfer"])]
        )
    else:
        field, label, diverging = {
            "lst": ("lst_mean", "Mean LST (°C)", False),
            "anomaly": ("lst_anomaly", "LST anomaly (°C)", True),
            "bias": ("bias_c", "Prediction bias (°C)", True),
            "rmse": ("rmse_c", "Within-city RMSE (°C)", False),
        }.get(layer, (layer, choice, False))
        valid = cities.dropna(subset=[field])
        if len(valid) < len(cities):
            st.warning("Missing values omitted for " + ", ".join(cities.loc[cities[field].isna(), "City"]))
        if not valid.empty:
            draw(maps.city_map(valid, field=field, label=label, diverging=diverging))
            low, high = valid[field].min(), valid[field].max()
            if diverging:
                high = max(abs(low), abs(high))
                low = -high
            ui.color_legend(f"{low:.4g}", f"{high:.4g}", PALETTES.get(layer, PALETTES["rmse"]))
    ui.section(
        "Spatial diagnostics",
    )
    st.dataframe(
        moran.round(3),
        hide_index=True,
        use_container_width=True,
        column_config={
            "moran_i": st.column_config.NumberColumn("Moran's I", format="%.3f"),
            "p_sim": st.column_config.NumberColumn("p (simulation)", format="%.3f"),
            "median_nearest_km": st.column_config.NumberColumn("Median nearest (km)", format="%.0f"),
        },
    )
    with st.expander("Layer validation"):
        ui.section(
            "Read-only layer validation",
        )
        status_frame, status_title, status_message = _gis_layer_status()
        if status_frame is not None:
            st.dataframe(status_frame, hide_index=True, use_container_width=True)
        elif status_title == "GIS dependency missing":
            ui.empty_state(
                status_title or "GIS dependency missing",
                status_message or "Optional GIS packages are not installed.",
                "The interactive city maps, tables, static maps and file downloads do not require geopandas.",
            )
        else:
            ui.error_state(
                status_title or "GIS layer validation failed",
                status_message or "A packaged GIS layer failed validation.",
            )

    from dashboard.components.qgis_project import project_panel
    from dashboard.components.release import gallery
    published = sorted(p.stem for p in (ROOT / "outputs/maps").glob("Urban_Heat_*.png"))
    default = "Urban_Heat_LST_World_Map"
    if published:
        selected = st.selectbox(
            "Published layout", published, index=published.index(default) if default in published else 0,
            format_func=lambda name: "Surface Reflectance (Mean Albedo)" if name == "Urban_Heat_Albedo_Map"
            else name.removeprefix("Urban_Heat_").replace("_", " "),
        )
        project_panel(draw, selected.removeprefix("Urban_Heat_"))
        with st.expander("Published print layout and downloads"):
            gallery(ROOT, compact=True, selected=selected)
    else:
        st.warning("No published layouts are available.")


    ui.section('Published maps')
    left, right = st.columns(2, gap="large")
    with left:
        ui.figure(cfg.FIGURES['bias_map'])
    with right:
        ui.figure(cfg.FIGURES['driver_map'])
    left, right = st.columns(2, gap="large")
    with left:
        ui.figure(cfg.FIGURES['calibration'])
    with right:
        ui.figure(cfg.FIGURES['shap_heatmap'])

    ui.section(
        "Downloads",
    )
    columns = st.columns(4)
    with columns[0]:
        st.download_button(
            "City table (CSV)",
            cfg.CITIES_CSV.read_bytes(),
            file_name="city_ml_integration.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with columns[1]:
        st.download_button(
            "City layer (GeoJSON)",
            cfg.GEOJSON.read_bytes(),
            file_name="city_ml_integration.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )
    with columns[2]:
        st.download_button(
            "QGIS layer (GPKG)",
            cfg.GPKG.read_bytes(),
            file_name="city_ml_integration.gpkg",
            mime="application/geopackage+sqlite3",
            use_container_width=True,
        )
    with columns[3]:
        st.download_button(
            "Integration report",
            cfg.INTEGRATION_REPORT.read_bytes(),
            file_name="integration_report.md",
            mime="text/markdown",
            use_container_width=True,
        )



main()
