"""Isolated, read-only QGIS renderer. Run only with the QGIS Python launcher."""
import base64
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def city_points(layers, project):
    """Read the selected layout's graduated city field and saved class colours."""
    from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsGraduatedSymbolRenderer
    for layer in layers:
        renderer = layer.renderer()
        if not isinstance(renderer, QgsGraduatedSymbolRenderer):
            continue
        field = renderer.classAttribute()
        if field not in layer.fields().names() or "City" not in layer.fields().names():
            continue
        transform = QgsCoordinateTransform(layer.crs(), QgsCoordinateReferenceSystem("EPSG:4326"), project)
        points = []
        for feature in layer.getFeatures():
            geometry = feature.geometry()
            if geometry.isEmpty() or geometry.isMultipart() or geometry.type() != 0:
                continue
            try:
                value = float(feature[field])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            symbol = renderer.symbolForValue(value)
            if symbol is None:
                continue
            point = transform.transform(geometry.asPoint())
            points.append(dict(city=str(feature["City"]), layer=layer.name(),
                               value=f"{value:.6g}", position=[point.x(), point.y()],
                               colour=list(symbol.color().getRgb())))
        return points
    return []


def render():
    import faulthandler
    faulthandler.dump_traceback_later(90, exit=True)
    sys.path.insert(0, str(ROOT / "qgis/scripts"))
    from qgis_env import FINAL_PROJECT, init_qgis
    from qgis.core import QgsProject, QgsLayoutExporter, QgsLayoutItemMap
    from qgis.PyQt.QtCore import QBuffer, QIODevice

    app, _ = init_qgis()
    project = QgsProject.instance()
    try:
        if not project.read(str(FINAL_PROJECT)):
            raise RuntimeError("Project could not be opened")
        layout = project.layoutManager().layoutByName(os.environ["URBAN_LAYOUT"])
        if layout is None:
            raise ValueError("Layout no longer exists")
        points = []
        for item in layout.items():
            if isinstance(item, QgsLayoutItemMap):
                layers = item.layers() or project.layerTreeRoot().checkedLayers()
                local = [layer for layer in layers if layer.providerType() == "ogr"]
                if not local or not all(layer.isValid() for layer in local):
                    raise ValueError("Missing local layers")
                points = points or city_points(local, project)
                item.setLayers(local)
                item.setKeepLayerSet(True)
            if hasattr(item, "id") and item.id() in {"subtitle", "footer_left", "footer_right", "info_box"}:
                item.setVisible(False)
        image = QgsLayoutExporter(layout).renderPageToImage(0, dpi=140)
        buffer = QBuffer()
        buffer.open(QIODevice.WriteOnly)
        if image.isNull() or not image.save(buffer, "PNG"):
            raise RuntimeError("No image returned")
        print("URBAN_POINTS=" + json.dumps(points, allow_nan=False), flush=True)
        print("URBAN_PNG=" + base64.b64encode(bytes(buffer.data())).decode("ascii"), flush=True)
    finally:
        project.clear()
        app.exitQgis()


if __name__ == "__main__":
    render()

