"""Build the Phase 8 ML + GIS QGIS project.

Run with QGIS's own Python (not the project venv):

    "C:\\Program Files\\QGIS 3.44.15\\bin\\python-qgis-ltr.bat" qgis\\build_integration_project.py

Invoked automatically by `python -m src.integration` when QGIS is installed.
"""

from __future__ import annotations

import os
from pathlib import Path

from qgis.core import (
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsClassificationQuantile,
    QgsCoordinateReferenceSystem,
    QgsFillSymbol,
    QgsGradientColorRamp,
    QgsGraduatedSymbolRenderer,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProject,
    QgsRendererCategory,
    QgsRendererRange,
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
PROJECT_PATH = PROJECTS / "urban_heat_phase8.qgz"

DRIVER_COLORS = {
    "NDBI": "#d95f02",
    "MNDWI": "#1b9e77",
    "DEM": "#7570b3",
    "Albedo": "#e7298a",
    "NDVI": "#66a61e",
    "Built_Fraction": "#e6ab02",
    "Pop_Density": "#666666",
}

BIAS_BINS = [
    (-1000.0, -15.0, "#2166ac", "<= -15 °C"),
    (-15.0, -5.0, "#67a9cf", "-15 to -5 °C"),
    (-5.0, 0.0, "#d1e5f0", "-5 to 0 °C"),
    (0.0, 5.0, "#fddbc7", "0 to 5 °C"),
    (5.0, 15.0, "#ef8a62", "5 to 15 °C"),
    (15.0, 1000.0, "#b2182b", "> 15 °C"),
]


def layer_source(path: Path, layer: str) -> str:
    relative = os.path.relpath(path, PROJECT_PATH.parent).replace("\\", "/")
    return f"{relative}|layername={layer}"


def marker(size: str, color: str) -> QgsMarkerSymbol:
    return QgsMarkerSymbol.createSimple(
        {
            "name": "circle",
            "size": size,
            "color": color,
            "outline_color": "#222222",
            "outline_width": "0.2",
        }
    )


def bias_renderer() -> QgsGraduatedSymbolRenderer:
    renderer = QgsGraduatedSymbolRenderer("bias_c")
    try:
        renderer.setMode(QgsGraduatedSymbolRenderer.Custom)
    except Exception:
        pass
    for lower, upper, color, label in BIAS_BINS:
        renderer.addClassRange(
            QgsRendererRange(lower, upper, marker("3.4", color), label)
        )
    return renderer


def rmse_renderer(layer) -> QgsGraduatedSymbolRenderer:
    ramp = QgsGradientColorRamp(QColor("#440154"), QColor("#fde725"))
    renderer = QgsGraduatedSymbolRenderer("rmse_c")
    renderer.setClassificationMethod(QgsClassificationQuantile())
    renderer.setSourceSymbol(marker("3.4", "#440154"))
    renderer.setSourceColorRamp(ramp)
    renderer.updateClasses(layer, 5)
    return renderer


def driver_renderer(layer) -> QgsCategorizedSymbolRenderer:
    renderer = QgsCategorizedSymbolRenderer("driver_transfer")
    values = sorted({feature["driver_transfer"] for feature in layer.getFeatures()})
    for value in values:
        color = DRIVER_COLORS.get(value, "#999999")
        renderer.addCategory(QgsRendererCategory(value, marker("4.0", color), value))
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
        if not (LAYERS / "city_ml_integration.gpkg").exists():
            raise FileNotFoundError("Run `python -m src.integration` first.")

        project = QgsProject.instance()
        project.clear()
        project.setTitle("Urban Heat AI - Phase 8")
        project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
        try:
            project.setFilePathStorage(QgsProject.FileRelative)
        except Exception:
            pass

        PROJECTS.mkdir(parents=True, exist_ok=True)
        os.chdir(PROJECT_PATH.parent)

        countries = QgsVectorLayer(
            layer_source(LAYERS / "countries_basemap.gpkg", "countries_basemap"),
            "Countries (Natural Earth)",
            "ogr",
        )
        cities = QgsVectorLayer(
            layer_source(LAYERS / "city_ml_integration.gpkg", "city_ml_integration"),
            "City ML + GIS integration",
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

        save_style(cities, bias_renderer(), "city_integration_bias.qml")
        save_style(cities, rmse_renderer(cities), "city_integration_rmse.qml")
        save_style(cities, driver_renderer(cities), "city_integration_driver.qml")

        cities.setRenderer(bias_renderer())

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

        written = project.write(str(PROJECT_PATH))
        print(f"project written: {written} ({PROJECT_PATH})")
        print(f"layers in project: {len(project.mapLayers())}")
        if not written:
            raise RuntimeError("QgsProject.write returned False")
    finally:
        app.exitQgis()


if __name__ == "__main__":
    build()
