"""03 - Build the final QGIS project (qgis/projects/urban_heat_final.qgz).

Run with QGIS Python:
    python-qgis-ltr.bat qgis/scripts/03_build_final_project.py

The project is built from the canonical GeoPackages:
  outputs/gis/urban_heat_cities.gpkg
  outputs/gis/urban_heat_predictions.gpkg
  outputs/spatial_analysis/spatial_analysis.gpkg
Existing projects (urban_heat_phase7.qgz, urban_heat_phase8.qgz) are never modified.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgis_env import (  # noqa: E402
    AUTHOR, CITIES_GPKG, FINAL_PROJECT, PRED_GPKG, PROJECTS_DIR, PROJECT_ID,
    ROOT, SPATIAL_GPKG, STYLES_DIR, configure_stdout, init_qgis, rel_source,
)
from themes import (  # noqa: E402
    COUNTRIES_LAYER_NAME, GROUP_ORDER_TOP_DOWN, LOCATIONS_LAYER_NAME,
    OSM_LAYER_NAME, OSM_SOURCE, SEQUENTIAL_RAMPS, THEME_BY_KEY, THEMES,
)

from qgis.core import (  # noqa: E402
    QgsClassificationJenks, QgsCoordinateReferenceSystem, QgsFillSymbol,
    QgsGradientColorRamp, QgsGradientStop, QgsGraduatedSymbolRenderer,
    QgsMarkerSymbol, QgsPalLayerSettings, QgsProject, QgsRasterLayer,
    QgsSingleSymbolRenderer, QgsTextBufferSettings, QgsTextFormat,
    QgsVectorLayer, QgsVectorLayerSimpleLabeling, Qgis,
)
from qgis.PyQt.QtGui import QColor, QFont  # noqa: E402


def make_ramp(colors: list[str]) -> QgsGradientColorRamp:
    ramp = QgsGradientColorRamp(QColor(colors[0]), QColor(colors[-1]))
    if len(colors) > 2:
        n = len(colors)
        stops = [QgsGradientStop(i / (n - 1), QColor(c)) for i, c in enumerate(colors[1:-1], start=1)]
        ramp.setStops(stops)
    return ramp


def marker_symbol(size: float, color: str, outline: str = "#2b2b2b", outline_width: str = "0.35") -> QgsMarkerSymbol:
    return QgsMarkerSymbol.createSimple(
        {
            "name": "circle",
            "size": str(size),
            "color": color,
            "outline_color": outline,
            "outline_width": outline_width,
            "outline_style": "solid",
        }
    )


def fmt_value(value: float, decimals: int) -> str:
    if abs(value) < 0.5 * 10 ** (-decimals):
        value = 0.0
    return f"{value:.{decimals}f}"


def apply_city_labels(layer: QgsVectorLayer, font_size: float = 7.2) -> None:
    settings = QgsPalLayerSettings()
    settings.fieldName = "City"
    settings.isExpression = False
    settings.placement = QgsPalLayerSettings.OrderedPositionsAroundPoint
    text_format = QgsTextFormat()
    font = QFont("Arial")
    font.setBold(True)
    text_format.setFont(font)
    text_format.setSize(font_size)
    text_format.setColor(QColor("#1b1b1b"))
    buffer = QgsTextBufferSettings()
    buffer.setEnabled(True)
    buffer.setSize(0.85)
    buffer.setColor(QColor("#ffffff"))
    text_format.setBuffer(buffer)
    settings.setFormat(text_format)
    try:
        settings.displayAll = True
    except Exception:
        pass
    try:
        settings.priority = 10
    except Exception:
        pass
    layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
    layer.setLabelsEnabled(True)


def make_graduated(layer: QgsVectorLayer, theme: dict) -> QgsGraduatedSymbolRenderer:
    field = theme["field"]
    colors = SEQUENTIAL_RAMPS[theme["ramp"]]
    renderer = QgsGraduatedSymbolRenderer(field)
    renderer.setClassificationMethod(QgsClassificationJenks())
    renderer.setSourceSymbol(marker_symbol(theme["size"], colors[0]))
    renderer.setSourceColorRamp(make_ramp(colors))
    renderer.updateClasses(layer, 5)
    if len(renderer.ranges()) != 5:
        raise RuntimeError(f"Expected 5 classes for {theme['key']}, got {len(renderer.ranges())}")
    method = renderer.classificationMethod()
    if not isinstance(method, QgsClassificationJenks):
        raise RuntimeError(f"Jenks classification failed for {theme['key']}: {type(method).__name__}")
    decimals = theme["decimals"]
    for idx, rng in enumerate(renderer.ranges()):
        lo, hi = rng.lowerValue(), rng.upperValue()
        if abs(hi - lo) < 1e-9:
            label = f"{fmt_value(lo, decimals)} (single value)"
        else:
            label = f"{fmt_value(lo, decimals)} to {fmt_value(hi, decimals)}"
        renderer.updateRangeLabel(idx, label)
    return renderer


def add_to_group(group, layer, index: int) -> None:
    node = group.insertLayer(index, layer)
    if node is None:
        raise RuntimeError(f"Could not insert {layer.name()} into {group.name()}")


def build_project_in_memory():
    """Create all layers and groups in QgsProject.instance() with relative sources.

    Shared by 03 (save project without layouts) and 04 (add layouts, then save)
    so the project is written from an in-memory state whose layer sources and
    layout map layer sets are all relative (never machine-specific paths).
    """
    if True:
        if not CITIES_GPKG.exists() or not PRED_GPKG.exists() or not SPATIAL_GPKG.exists():
            raise FileNotFoundError(
                "Canonical GeoPackages missing. Run Phase B/G/F scripts first: "
                f"{CITIES_GPKG}, {PRED_GPKG}, {SPATIAL_GPKG}"
            )

        STYLES_DIR.mkdir(parents=True, exist_ok=True)
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        project = QgsProject.instance()
        project.clear()
        project.setTitle(f"{PROJECT_ID}")
        project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
        project.setFilePathStorage(Qgis.FilePathType.Relative)
        try:
            md = project.metadata()
            md.setTitle(PROJECT_ID)
            md.setAuthor(AUTHOR)
            md.setIdentifier("urban-heat-ai-qgis-final-v1")
            project.setMetadata(md)
        except Exception as exc:
            print("metadata warning:", exc)

        os.chdir(PROJECTS_DIR)

        # ---------------- layers from themes registry ----------------
        layer_by_key: dict[str, QgsVectorLayer] = {}
        for theme in THEMES:
            gpkg = theme["gpkg"]
            source = rel_source(gpkg, theme["source_layer"])
            layer = QgsVectorLayer(source, theme["layer_name"], "ogr")
            if not layer.isValid():
                raise RuntimeError(f"Layer invalid: {theme['layer_name']} <- {source}")
            if layer.fields().indexOf(theme["field"]) < 0:
                raise RuntimeError(f"Field {theme['field']} missing in {theme['layer_name']}")
            renderer = make_graduated(layer, theme)
            layer.setRenderer(renderer)
            if theme.get("labels", True):
                apply_city_labels(layer, 7.2)
            else:
                layer.setLabelsEnabled(False)
            qml_path = STYLES_DIR / theme["qml"]
            result = layer.saveNamedStyle(str(qml_path))
            if not qml_path.exists():
                raise RuntimeError(f"QML not written: {qml_path} ({result})")
            layer_by_key[theme["key"]] = layer
            print(f"style saved: {theme['qml']} | field={theme['field']} | classes={len(layer.renderer().ranges())}")

        # ---------------- city locations layer ----------------
        locations = QgsVectorLayer(rel_source(CITIES_GPKG, "city_locations"), LOCATIONS_LAYER_NAME, "ogr")
        if not locations.isValid():
            raise RuntimeError("City locations layer invalid")
        loc_symbol = marker_symbol(3.3, "#16324f", outline="#ffffff", outline_width="0.5")
        locations.setRenderer(QgsSingleSymbolRenderer(loc_symbol))
        apply_city_labels(locations, 7.8)
        result = locations.saveNamedStyle(str(STYLES_DIR / "final_city_locations.qml"))
        print(f"style saved: final_city_locations.qml ({result})")

        # ---------------- basemap layers ----------------
        countries = QgsVectorLayer(
            rel_source(CITIES_GPKG, "countries_basemap"), COUNTRIES_LAYER_NAME, "ogr"
        )
        if not countries.isValid():
            raise RuntimeError("Countries outline layer invalid")
        countries_symbol = QgsFillSymbol.createSimple(
            {
                "color": "#f0ede8",
                "outline_color": "#7c8b91",
                "outline_width": "0.22",
                "outline_style": "solid",
            }
        )
        countries.setRenderer(QgsSingleSymbolRenderer(countries_symbol))
        countries.setLabelsEnabled(False)
        countries.saveNamedStyle(str(STYLES_DIR / "final_countries_outline.qml"))

        osm = QgsRasterLayer(OSM_SOURCE, OSM_LAYER_NAME, "wms")
        if not osm.isValid():
            raise RuntimeError(f"OSM XYZ basemap layer invalid: {OSM_SOURCE}")
        osm.setOpacity(1.0)

        # ---------------- tree structure (top -> bottom) ----------------
        root = project.layerTreeRoot()
        groups = {}
        for i, name in enumerate(GROUP_ORDER_TOP_DOWN):
            groups[name] = root.insertGroup(i, name)

        group_layers_top_down = {
            "Spatial Analysis": [layer_by_key["lst_distribution"]],
            "ML Predictions": [layer_by_key["predicted_lst"], layer_by_key["prediction_error"], layer_by_key["prediction_rmse"]],
            "Built-up Environment": [layer_by_key["ndbi_mean"], layer_by_key["built_fraction_ratio_mean"], layer_by_key["pop_density_mean"]],
            "Thermal Analysis": [layer_by_key["lst_mean"], layer_by_key["lst_anomaly"]],
            "Vegetation": [layer_by_key["ndvi_mean"]],
            "Water and Terrain": [layer_by_key["mndwi_mean"], layer_by_key["albedo_mean"], layer_by_key["dem_mean"]],
            "City Locations": [locations],
            "Basemap": [osm, countries],
        }
        theme_visibility = {t["key"]: bool(t.get("visible", False)) for t in THEMES}
        key_by_layer_id = {layer.id(): key for key, layer in layer_by_key.items()}

        for group_name in GROUP_ORDER_TOP_DOWN:
            group = groups[group_name]
            for idx, layer in enumerate(group_layers_top_down[group_name]):
                project.addMapLayer(layer, False)
                add_to_group(group, layer, idx)
                node = group.findLayer(layer.id())
                if node is None:
                    raise RuntimeError(f"Layer node missing after insert: {layer.name()}")
                if layer.id() in key_by_layer_id:
                    checked = theme_visibility[key_by_layer_id[layer.id()]]
                elif layer is locations or layer is countries or layer is osm:
                    checked = True
                else:
                    checked = False
                node.setItemVisibilityChecked(checked)
            group.setItemVisibilityChecked(True)
            group.setExpanded(group_name in ("City Locations", "Basemap"))

        # verify no orphan layers and compute order
        in_tree_ids = {n.layerId() for n in root.findLayers()}
        project_ids = set(project.mapLayers().keys())
        orphans = [project.mapLayer(lid).name() for lid in project_ids - in_tree_ids]
        if orphans:
            raise RuntimeError(f"Orphan layers found: {orphans}")
        top_to_bottom = [n.name() for n in root.findLayers()]
        print("layer tree top->bottom:")
        for n in root.findLayers():
            print("   ", n.name(), "| visible:", n.isVisible())
        # Bottom-most is the Natural Earth countries fill, then the contextual OSM layer above it,
        # and every city layer above both. (Print layouts use only Natural Earth + thematic layer.)
        assert top_to_bottom[-2] == OSM_LAYER_NAME, "OSM must sit directly above the bottom country layer"
        assert top_to_bottom.index(LOCATIONS_LAYER_NAME) < top_to_bottom.index(OSM_LAYER_NAME)
        assert layer_by_key["lst_mean"].name() in top_to_bottom
        assert top_to_bottom.index(layer_by_key["lst_mean"].name()) < top_to_bottom.index(OSM_LAYER_NAME)

        return project


def main() -> None:
    app, prefix = init_qgis()
    try:
        project = build_project_in_memory()
        written = project.write(str(FINAL_PROJECT))
        if not written or not FINAL_PROJECT.exists():
            raise RuntimeError("QgsProject.write returned False")
        print(f"project written: {FINAL_PROJECT.relative_to(ROOT)} ({FINAL_PROJECT.stat().st_size} bytes)")
        print("layers:", len(project.mapLayers()), "| groups:", len(project.layerTreeRoot().findGroups()),
              "| layouts:", len(project.layoutManager().layouts()))
    finally:
        app.exitQgis()


if __name__ == "__main__":
    configure_stdout()
    main()
