"""05 - Export every print layout to PDF + high-resolution PNG.

Run with QGIS Python:
    python-qgis-ltr.bat qgis/scripts/05_export_maps.py

Outputs go to outputs/maps/Urban_Heat_*.pdf and .png (300 dpi, A4 landscape).
Writes outputs/reports/gis_export_log.json. Existing phase 7/8 PNG maps are
never overwritten (all new files use the Urban_Heat_* layout output names).
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgis_env import (  # noqa: E402
    FINAL_PROJECT, MAPS_DIR, REPORTS_DIR, ROOT, configure_stdout, init_qgis,
    write_json,
)
from themes import LAYOUT_THEMES  # noqa: E402

from qgis.core import QgsLayoutExporter, QgsProject  # noqa: E402

DPI = 300


def main() -> dict:
    app, prefix = init_qgis()
    try:
        if not FINAL_PROJECT.exists():
            raise FileNotFoundError(f"Final project missing: {FINAL_PROJECT}. Run 04_build_layouts.py first.")
        MAPS_DIR.mkdir(parents=True, exist_ok=True)
        project = QgsProject.instance()
        if not project.read(str(FINAL_PROJECT)):
            raise RuntimeError(f"Could not read {FINAL_PROJECT}")
        layouts = {layout.name(): layout for layout in project.layoutManager().layouts()}

        log = {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "project": str(FINAL_PROJECT.relative_to(ROOT)).replace("\\", "/"),
            "dpi": DPI,
            "basemap_note": "Print maps render the thematic city layer above Natural Earth 1:110m country outlines on an ocean-coloured background (offline, deterministic); the contextual OSM XYZ layer is not included in print exports.",
            "exports": [],
            "failures": [],
        }
        expected = []
        for theme in LAYOUT_THEMES:
            layout_name = theme["layout"]
            output_base = theme["output_base"]
            expected.append(output_base)
            if layout_name not in layouts:
                raise RuntimeError(f"Layout missing from project: {layout_name}")
            layout = layouts[layout_name]
            pdf_path = MAPS_DIR / f"{output_base}.pdf"
            png_path = MAPS_DIR / f"{output_base}.png"
            exporter = QgsLayoutExporter(layout)

            pdf_settings = QgsLayoutExporter.PdfExportSettings()
            for attr, value in (("dpi", DPI), ("forceVectorOutput", True), ("rasterizeWholeImage", False),
                                ("appendGeoreference", False), ("exportMetadata", True)):
                try:
                    setattr(pdf_settings, attr, value)
                except Exception:
                    pass
            pdf_result = exporter.exportToPdf(str(pdf_path), pdf_settings)

            image_settings = QgsLayoutExporter.ImageExportSettings()
            image_settings.dpi = DPI
            png_result = exporter.exportToImage(str(png_path), image_settings)

            entry = {
                "layout": layout_name,
                "output_base": output_base,
                "pdf": str(pdf_path.relative_to(ROOT)).replace("\\", "/"),
                "png": str(png_path.relative_to(ROOT)).replace("\\", "/"),
                "pdf_result": int(pdf_result),
                "png_result": int(png_result),
                "pdf_bytes": pdf_path.stat().st_size if pdf_path.exists() else 0,
                "png_bytes": png_path.stat().st_size if png_path.exists() else 0,
            }
            ok = int(pdf_result) == 0 and int(png_result) == 0 and pdf_path.exists() and png_path.exists()
            entry["ok"] = bool(ok)
            log["exports"].append(entry)
            print(f"{'OK ' if ok else 'FAIL'} {output_base}: pdf={entry['pdf_bytes']:,} bytes, png={entry['png_bytes']:,} bytes (results {pdf_result}/{png_result})")
            if not ok:
                log["failures"].append(entry)

        log["expected_output_bases"] = expected
        log["all_ok"] = not log["failures"]
        write_json(REPORTS_DIR / "gis_export_log.json", log)
        if log["failures"]:
            raise RuntimeError(f"{len(log['failures'])} layout export(s) failed: {[f['layout'] for f in log['failures']]}")
        return log
    finally:
        app.exitQgis()


if __name__ == "__main__":
    configure_stdout()
    main()
