"""04 - Build A4 landscape print layouts in the final QGIS project.

Run with QGIS Python:
    python-qgis-ltr.bat qgis/scripts/04_build_layouts.py

Layouts are added to qgis/projects/urban_heat_final.qgz only (existing
urban_heat_phase7.qgz / urban_heat_phase8.qgz are never touched).
Every layout:
  * is A4 landscape (297 x 210 mm);
  * has a map item with an explicit layer set (thematic layer above the
    Natural Earth country outlines; deterministic, offline export);
  * has exactly one legend (filtered to the thematic layer, 5 Jenks classes);
  * has a title, subtitle, north arrow, scale bar, method/reading notes,
    data source, basemap attribution, CRS, author/project ID and date.

The map item itself is rendered in EPSG:8857 (Equal Earth Greenwich) so the
metric scale bar is meaningful; the project CRS remains EPSG:4326.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgis_env import (  # noqa: E402
    AUTHOR, FINAL_PROJECT, GENERATED_DATE, PROJECTS_DIR, PROJECT_ID, ROOT,
    STYLES_DIR, configure_stdout, init_qgis,
)
from themes import (  # noqa: E402
    COMMON_FOOTER, COUNTRIES_LAYER_NAME, LAYOUT_THEMES, OSM_LAYER_NAME,
)

from qgis.core import (  # noqa: E402
    Qgis, QgsCoordinateReferenceSystem, QgsLayoutItemLabel, QgsLayoutItemLegend,
    QgsLayoutItemMap, QgsLayoutItemPicture, QgsLayoutItemScaleBar,
    QgsLayoutMeasurement, QgsLayoutPoint, QgsLayoutSize, QgsLegendStyle,
    QgsPrintLayout, QgsProject, QgsRectangle,
)
from qgis.PyQt.QtCore import Qt  # noqa: E402
from qgis.PyQt.QtGui import QColor, QFont  # noqa: E402

# --- page geometry (mm) ----------------------------------------------------
PAGE_W, PAGE_H = 297.0, 210.0
MAP_X, MAP_Y, MAP_W, MAP_H = 8.0, 22.0, 198.0, 134.0
PANEL_X, PANEL_W = 210.5, 78.5
LEGEND_H = 50.0
FOOTER_Y, FOOTER_H = 160.0, 46.0

# --- Equal Earth (EPSG:8857) extent covering all 30 cities with margin ------
MAP_CRS = "EPSG:8857"
EXTENT = QgsRectangle(-11_100_000.0, -8_390_000.0, 13_800_000.0, 8_390_000.0)

INK = "#16303c"
BODY = "#24363e"
MUTED = "#4a5d66"
OCEAN_BG = "#dbe9f2"


def font(size: float, bold: bool = False, family: str = "DejaVu Sans") -> QFont:
    f = QFont(family)
    f.setPointSizeF(size)
    f.setBold(bold)
    return f


def add_label(layout, item_id: str, x, y, w, h, text, *, size=7.0, bold=False,
              color=BODY, html=False, bg=None, h_align=Qt.AlignLeft):
    label = QgsLayoutItemLabel(layout)
    layout.addLayoutItem(label)
    label.setId(item_id)
    if html:
        label.setMode(QgsLayoutItemLabel.ModeHtml)
    label.setText(text)
    label.setFont(font(size, bold))
    label.setFontColor(QColor(color))
    label.setMargin(0.0)
    label.setHAlign(h_align)
    label.setVAlign(Qt.AlignTop)
    if bg is not None:
        label.setBackgroundEnabled(True)
        label.setBackgroundColor(QColor(bg))
    label.attemptMove(QgsLayoutPoint(x, y, Qgis.LayoutUnit.Millimeters))
    label.attemptResize(QgsLayoutSize(w, h, Qgis.LayoutUnit.Millimeters))
    return label


def strip_prefix(text: str, prefix: str) -> str:
    return text[len(prefix):].strip() if text.startswith(prefix) else text.strip()


def legend_fonts(legend) -> None:
    legend.setStyleFont(QgsLegendStyle.Title, font(7.6, bold=True))
    legend.setStyleFont(QgsLegendStyle.Group, font(6.8, bold=True))
    legend.setStyleFont(QgsLegendStyle.Subgroup, font(6.6, bold=True))
    legend.setStyleFont(QgsLegendStyle.SymbolLabel, font(6.6))
    legend.setStyleFont(QgsLegendStyle.Symbol, font(6.6))
    for style in (QgsLegendStyle.Title, QgsLegendStyle.Group, QgsLegendStyle.Subgroup,
                  QgsLegendStyle.SymbolLabel):
        try:
            legend.rstyle(style).setMargin(QgsLegendStyle.Side, 0.8)
        except Exception:
            pass


def build_legend(layout, map_item, theme, thematic_layer):
    raw_title = theme["legend_title"]
    title = raw_title if "Jenks" in raw_title else f"{raw_title} - 5 Jenks classes"
    legend = QgsLayoutItemLegend(layout)
    layout.addLayoutItem(legend)
    legend.setId("legend")
    legend.setLinkedMap(map_item)
    legend.setTitle(title)
    legend.setColumnCount(1)
    legend.setSplitLayer(False)
    legend.setEqualColumnWidth(True)
    legend.setLegendFilterByMapEnabled(False)
    legend.setWrapString("")
    legend.setSymbolWidth(6.5)
    legend.setSymbolHeight(4.2)
    legend.setBoxSpace(1.5)
    legend.setColumnSpace(2.0)
    legend.setLineSpacing(0.9)
    legend.setBackgroundEnabled(True)
    legend.setBackgroundColor(QColor(255, 255, 255, 235))
    legend.setFrameEnabled(False)
    legend_fonts(legend)
    legend.setAutoUpdateModel(True)
    legend.updateLegend()
    # Freeze a copy of the model, then drop every layer except the thematic one
    # so the legend contains one layer with its 5 Jenks class entries.
    legend.setAutoUpdateModel(False)
    # Keep only the thematic layer node, reparented to the root, so the legend
    # shows exactly one layer with its five class entries.
    root = legend.model().rootGroup()
    keep_node = None
    for node in root.findLayers():
        if node.layerId() == thematic_layer.id():
            keep_node = node.clone()
            break
    if keep_node is None:
        raise RuntimeError(f"Thematic layer {thematic_layer.name()} not found in legend model")
    for child in list(root.children()):
        root.removeChildNode(child)
    root.addChildNode(keep_node)
    # Hide the layer-name heading: the legend title already names the variable + units.
    from qgis.core import QgsLegendRenderer
    QgsLegendRenderer.setNodeLegendStyle(keep_node, QgsLegendStyle.Hidden)
    legend.setResizeToContents(False)
    legend.updateLegend()
    legend.attemptMove(QgsLayoutPoint(PANEL_X, MAP_Y, Qgis.LayoutUnit.Millimeters))
    legend.attemptResize(QgsLayoutSize(PANEL_W, LEGEND_H, Qgis.LayoutUnit.Millimeters))
    return legend


def build_layout(project, theme, thematic_layer, countries_layer):
    layout_name = theme["layout"]
    layout = QgsPrintLayout(project)
    layout.initializeDefaults()
    layout.setName(layout_name)
    page = layout.pageCollection().page(0)
    page.setPageSize(QgsLayoutSize(PAGE_W, PAGE_H, Qgis.LayoutUnit.Millimeters))

    # ---- header ----------------------------------------------------------
    add_label(layout, "title", 8.0, 4.2, 281.0, 8.0, theme["title"],
              size=14.5, bold=True, color=INK)
    add_label(layout, "subtitle", 8.0, 12.4, 281.0, 7.0, theme["subtitle"],
              size=8.3, color=MUTED)

    # ---- map item --------------------------------------------------------
    map_item = QgsLayoutItemMap(layout)
    layout.addLayoutItem(map_item)
    map_item.setId("map")
    map_item.setCrs(QgsCoordinateReferenceSystem(MAP_CRS))
    map_item.attemptMove(QgsLayoutPoint(MAP_X, MAP_Y, Qgis.LayoutUnit.Millimeters))
    map_item.attemptResize(QgsLayoutSize(MAP_W, MAP_H, Qgis.LayoutUnit.Millimeters))
    map_item.setBackgroundEnabled(True)
    map_item.setBackgroundColor(QColor(OCEAN_BG))
    map_item.setFrameEnabled(True)
    map_item.setFrameStrokeColor(QColor("#5d7078"))
    map_item.setFrameStrokeWidth(QgsLayoutMeasurement(0.3, Qgis.LayoutUnit.Millimeters))
    # Explicit top -> bottom layer set: thematic points above Natural Earth countries.
    map_item.setLayers([thematic_layer, countries_layer])
    map_item.setKeepLayerSet(True)
    map_item.setExtent(EXTENT)

    # ---- north arrow (built-in QGIS Qt resource; never a machine path) ---
    arrow = QgsLayoutItemPicture(layout)
    layout.addLayoutItem(arrow)
    arrow.setId("north_arrow")
    arrow.setPicturePath(
        ":/images/north_arrows/layout_default_north_arrow.svg",
        QgsLayoutItemPicture.FormatSVG,
    )
    arrow.setResizeMode(QgsLayoutItemPicture.Zoom)
    arrow.attemptMove(QgsLayoutPoint(MAP_X + 3.0, MAP_Y + 2.5, Qgis.LayoutUnit.Millimeters))
    arrow.attemptResize(QgsLayoutSize(8.5, 11.5, Qgis.LayoutUnit.Millimeters))

    # ---- scale bar -------------------------------------------------------
    scale_bar = QgsLayoutItemScaleBar(layout)
    layout.addLayoutItem(scale_bar)
    scale_bar.setId("scale_bar")
    scale_bar.setLinkedMap(map_item)
    scale_bar.setStyle("Single Box")
    scale_bar.setUnits(Qgis.DistanceUnit.Kilometers)
    scale_bar.setUnitsPerSegment(3000.0)
    scale_bar.setNumberOfSegments(2)
    scale_bar.setNumberOfSegmentsLeft(0)
    scale_bar.setUnitLabel("km")
    scale_bar.setHeight(1.8)
    scale_bar.setLabelBarSpace(1.0)
    scale_bar.setBoxContentSpace(1.2)
    scale_bar.setFont(font(6.5))
    scale_bar.setBackgroundEnabled(True)
    scale_bar.setBackgroundColor(QColor(255, 255, 255, 190))
    scale_bar.setFrameEnabled(False)
    scale_bar.attemptMove(QgsLayoutPoint(MAP_X + 3.5, MAP_Y + MAP_H - 10.5, Qgis.LayoutUnit.Millimeters))

    # ---- legend (single, thematic layer only) ----------------------------
    legend = build_legend(layout, map_item, theme, thematic_layer)
    legend_bottom = MAP_Y + LEGEND_H
    map_bottom = map_item.positionWithUnits().y() + map_item.sizeWithUnits().height()
    info_y = legend_bottom + 3.0
    info_h = map_bottom - info_y - 1.0

    # ---- right-hand explanatory panel -------------------------------------
    reading = strip_prefix(theme["reading"], "Ranking:")
    reading = strip_prefix(reading, "Provenance:")
    method = strip_prefix(theme["method"], "Method:")
    info_html = (
        "<div style='color:#24363e;'>"
        "<p style='margin:0 0 2px 0;'><b style='color:#16303c;'>How to read this map</b></p>"
        f"<p style='margin:0 0 5px 0;'>{reading}</p>"
        "<p style='margin:0 0 2px 0;'><b style='color:#16303c;'>Method</b></p>"
        f"<p style='margin:0 0 5px 0;'>{method}</p>"
        "<p style='margin:0 0 2px 0;'><b style='color:#16303c;'>Provenance</b></p>"
        "<p style='margin:0;'>City-level aggregate only. Raw CSVs carry no pixel coordinates, "
        "so this map shows Natural Earth city centres and never plots pixels, rasters or "
        "fabricated city polygons.</p>"
        "</div>"
    )
    add_label(layout, "info_box", PANEL_X, info_y, PANEL_W, info_h, info_html,
              size=6.6, html=True)

    # ---- footer ------------------------------------------------------------
    left_html = (
        f"<p style='margin:0 0 2px 0;'><b>Data source:</b> {COMMON_FOOTER['source']}</p>"
        f"<p style='margin:0 0 2px 0;'><b>City locations:</b> {COMMON_FOOTER['locations']}</p>"
        f"<p style='margin:0 0 2px 0;'><b>Method:</b> {method}</p>"
        f"<p style='margin:0;'><b>Reading the map:</b> {reading}</p>"
    )
    right_html = (
        "<p style='margin:0 0 2px 0;'><b>Basemap (this map):</b> Natural Earth 1:110m admin-0 "
        "countries (public domain) over an ocean-coloured background. The interactive project also "
        "contains one contextual OpenStreetMap XYZ layer (© OpenStreetMap contributors, ODbL); "
        "it is not rendered in these print maps.</p>"
        "<p style='margin:0 0 2px 0;'><b>CRS:</b> Project EPSG:4326 (WGS 84); map display EPSG:8857 "
        "(Equal Earth, Greenwich) so the scale bar is metric.</p>"
        f"<p style='margin:0 0 2px 0;'><b>Author:</b> {AUTHOR} &nbsp;|&nbsp; <b>Project ID:</b> "
        f"{PROJECT_ID} &nbsp;|&nbsp; <b>Generated:</b> {GENERATED_DATE}</p>"
        "<p style='margin:0;'><b>Dataset period:</b> not stated in the source (static snapshot; "
        "no acquisition dates given). <b>Target:</b> land surface temperature (LST), not air temperature.</p>"
    )
    add_label(layout, "footer_left", 8.0, FOOTER_Y, 137.0, FOOTER_H, left_html,
              size=6.0, html=True)
    add_label(layout, "footer_right", 148.0, FOOTER_Y, 141.0, FOOTER_H, right_html,
              size=6.0, html=True)

    project.layoutManager().addLayout(layout)
    print(
        f"layout: {layout_name:28s} items={len(layout.items()):2d} "
        f"legend_bottom={legend_bottom:.1f}mm info_h={info_h:.1f}mm"
    )
    return layout


def main() -> None:
    app, prefix = init_qgis()
    try:
        # Rebuild the project in memory with relative layer sources, then add the
        # layouts, and save once. Writing from the in-memory state keeps every
        # path in the .qgz relative (including layout map layer sets).
        import importlib
        builder = importlib.import_module("03_build_final_project")
        project = builder.build_project_in_memory()

        layers_by_name = {layer.name(): layer for layer in project.mapLayers().values()}
        countries = layers_by_name[COUNTRIES_LAYER_NAME]

        for theme in LAYOUT_THEMES:
            layer = layers_by_name[theme["layer_name"]]
            build_layout(project, theme, layer, countries)

        if not project.write(str(FINAL_PROJECT)) or not FINAL_PROJECT.exists():
            raise RuntimeError("QgsProject.write returned False")
        print(f"project written: {FINAL_PROJECT.relative_to(ROOT)} ({FINAL_PROJECT.stat().st_size} bytes)")
        print("layouts:", sorted(l.name() for l in project.layoutManager().layouts()))
    finally:
        app.exitQgis()


if __name__ == "__main__":
    configure_stdout()
    main()
