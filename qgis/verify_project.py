"""Reopen a saved Urban Heat QGIS project and verify its layers.

Run with QGIS Python:

    "C:\\Program Files\\QGIS 3.44.15\\bin\\python-qgis-ltr.bat" qgis\\verify_project.py [project.qgz]

Without an argument it verifies the Phase 7 project.
"""

from __future__ import annotations

import sys
from pathlib import Path

from qgis.core import QgsApplication, QgsProject

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PATH = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else ROOT / "qgis" / "projects" / "urban_heat_phase7.qgz"
)
QGIS_PREFIX = r"C:\Program Files\QGIS 3.44.15\apps\qgis-ltr"

CITY_LAYER_NAMES = {"City aggregates", "City ML + GIS integration"}


def main() -> None:
    QgsApplication.setPrefixPath(QGIS_PREFIX, True)
    app = QgsApplication([], False)
    app.initQgis()
    try:
        project = QgsProject.instance()
        loaded = project.read(str(PROJECT_PATH))
        print("project:", PROJECT_PATH.name)
        print("project read:", loaded)
        print("title:", project.title())
        print("crs:", project.crs().authid())
        layers = list(project.mapLayers().values())
        print("layer count:", len(layers))

        for layer in layers:
            print(
                f"- {layer.name()}: valid={layer.isValid()} type={layer.type()}"
                f" features={layer.featureCount()} crs={layer.crs().authid()}"
            )
            print(f"    source={layer.source()}")
            renderer = layer.renderer()
            if renderer is None:
                continue
            print(f"    renderer={renderer.type()}")
            try:
                print(f"    field={renderer.classAttribute()}")
            except Exception:
                pass
            try:
                print(f"    categories={len(renderer.categories())}")
            except Exception:
                pass
            try:
                print(f"    ranges={len(renderer.ranges())}")
            except Exception:
                pass

        cities = next((layer for layer in layers if layer.name() in CITY_LAYER_NAMES), None)
        if cities is not None:
            print("city fields:", [field.name() for field in cities.fields()])
            print("labeling enabled:", cities.labelsEnabled())
            print("label field:", cities.labeling().settings().fieldName)
    finally:
        app.exitQgis()


if __name__ == "__main__":
    main()
