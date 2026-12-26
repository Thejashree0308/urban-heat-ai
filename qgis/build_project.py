"""Build the Phase 7 QGIS project from the generated GeoPackage layers.

Run with QGIS's own Python (not the project venv):

    "C:\\Program Files\\QGIS 3.44.15\\bin\\python-qgis-ltr.bat" qgis\\build_project.py

The script is also invoked automatically by `python -m src.geospatial` when
QGIS is installed.
"""

from __future__ import annotations

import os
from pathlib import Path

from qgis.core import (
    QgsApplication,
    QgsClassificationQuantile,
    QgsCoordinateReferenceSystem,
    QgsFillSymbol,
    QgsGradientColorRamp,
    QgsGraduatedSymbolRenderer,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProject,
    QgsSingleSymbolRenderer,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtGui import QColor, QFont

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ROOT / "qgis" / "layers"
PROJECTS = ROOT / "qgis" / "projects"
STYLES = ROOT / "qgis" / "styles"

QGIS_PREFIX = r"C:\Program Files\QGIS 3.44.15\apps\qgis-ltr"
PROJECT_PATH = PROJECTS / "urban_heat_phase7.qgz"


def layer_source(path: Path, layer: str) -> str:
    """Project-relative OGR source for the saved .qgz.

    QGIS resolves relative OGR sources against the *working directory* when a
    layer is constructed, so `build()` changes into the project folder first.
    The stored source then stays relative and the project remains portable.
    """
    relative = os.path.relpath(path, PROJECT_PATH.parent).replace("\\", "/")
    return f"{relative}|layername={layer}"


def graduated_renderer(layer, field: str, color_from: str, color_to: str,
                       size: str = "3.4"):
    ramp = QgsGradientColorRamp(QColor(color_from), QColor(color_to))
    symbol = QgsMarkerSymbol.createSimple(
        {
            "name": "circle",
            "size": size,
            "color": color_from,
            "outline_color": "#222222",
            "outline_width": "0.2",
        }
    )
    renderer = QgsGraduatedSymbolRenderer(field)
    renderer.setClassificationMethod(QgsClassificationQuantile())
    renderer.setSourceSymbol(symbol)
    renderer.setSourceColorRamp(ramp)
    renderer.updateClasses(layer, 5)
    return renderer


def save_style(layer, renderer, filename: str) -> None:
    STYLES.mkdir(parents=True, exist_ok=True)
    layer.setRenderer(renderer)
    result = layer.saveNamedStyle(str(STYLES / filename))
    print(f"style {filename}: {result}")


def build() -> None:
    QgsApplication.setPrefixPath(QGIS_PREFIX, True)
    app = QgsApplication([], False)
    app.initQgis()
    try:
        if not (LAYERS / "city_aggregates.gpkg").exists():
            raise FileNotFoundError("Run `python -m src.geospatial` first.")

        project = QgsProject.instance()
        project.clear()
        project.setTitle("Urban Heat AI - Phase 7")
        project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
        try:
            project.setFilePathStorage(QgsProject.FileRelative)
        except Exception:
            pass

        # Relative OGR sources are resolved against the working directory when
        # the layer is created, so build them from the project folder.
        PROJECTS.mkdir(parents=True, exist_ok=True)
        os.chdir(PROJECT_PATH.parent)

        countries = QgsVectorLayer(
            layer_source(LAYERS / "countries_basemap.gpkg", "countries_basemap"),
            "Countries (Natural Earth)",
            "ogr",
        )
        cities = QgsVectorLayer(
            layer_source(LAYERS / "city_aggregates.gpkg", "city_aggregates"),
            "City aggregates",
            "ogr",
        )
        if not countries.isValid():
            raise RuntimeError(f"Countries layer invalid: {countries.source()}")
        if not cities.isValid():
            raise RuntimeError(f"City layer invalid: {cities.source()}")

        fill = QgsFillSymbol.createSimple(
            {"color": "#ececec", "outline_color": "#ffffff", "outline_width": "0.2"}
        )
        countries.setRenderer(QgsSingleSymbolRenderer(fill))

        # Reusable styles for the four thematic views.
        save_style(cities, graduated_renderer(cities, "lst_mean", "#000004", "#fcfdbf"),
                   "city_aggregates_lst.qml")
        save_style(cities, graduated_renderer(cities, "ndbi_mean", "#ffffe5", "#7f2704"),
                   "city_aggregates_ndbi.qml")
        save_style(cities, graduated_renderer(cities, "xgboost_oof_rmse", "#440154", "#fde725"),
                   "city_aggregates_error.qml")
        save_style(cities, graduated_renderer(cities, "lst_anomaly", "#2166ac", "#b2182b"),
                   "city_aggregates_anomaly.qml")

        # The project opens with the LST style.
        cities.setRenderer(graduated_renderer(cities, "lst_mean", "#000004", "#fcfdbf"))

        settings = QgsPalLayerSettings()
        settings.fieldName = "City"
        settings.isExpression = False
        settings.placement = QgsPalLayerSettings.OrderedPositionsAroundPoint
        text_format = QgsTextFormat()
        text_format.setFont(QFont("Arial", 8))
        text_format.setSize(8)
        text_format.setColor(QColor("#222222"))
        buffer = QgsTextBufferSettings()
        buffer.setEnabled(True)
        buffer.setSize(1.0)
        buffer.setColor(QColor("white"))
        text_format.setBuffer(buffer)
        settings.setFormat(text_format)
        cities.setLabeling(QgsVectorLayerSimpleLabeling(settings))
        cities.setLabelsEnabled(True)
        cities.triggerRepaint()

        project.addMapLayer(countries, False)
        project.addMapLayer(cities, True)

        PROJECTS.mkdir(parents=True, exist_ok=True)
        written = project.write(str(PROJECT_PATH))
        print(f"project written: {written} ({PROJECT_PATH})")
        print(f"layers in project: {len(project.mapLayers())}")
        if not written:
            raise RuntimeError("QgsProject.write returned False")
    finally:
        app.exitQgis()


if __name__ == "__main__":
    build()
