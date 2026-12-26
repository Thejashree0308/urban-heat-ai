"""Shared helpers for the numbered Urban Heat PyQGIS scripts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QGIS_DIR = ROOT / "qgis"
PROJECTS_DIR = QGIS_DIR / "projects"
STYLES_DIR = QGIS_DIR / "styles"
BACKUP_DIR = QGIS_DIR / "_backup"
OUTPUTS_DIR = ROOT / "outputs"
GIS_DIR = OUTPUTS_DIR / "gis"
MAPS_DIR = OUTPUTS_DIR / "maps"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PRED_DIR = OUTPUTS_DIR / "predictions"
SPATIAL_DIR = OUTPUTS_DIR / "spatial_analysis"
ML_DIR = OUTPUTS_DIR / "ml_results"
CITIES_GPKG = GIS_DIR / "urban_heat_cities.gpkg"
PRED_GPKG = GIS_DIR / "urban_heat_predictions.gpkg"
SPATIAL_GPKG = SPATIAL_DIR / "spatial_analysis.gpkg"
FINAL_PROJECT = PROJECTS_DIR / "urban_heat_final.qgz"

GENERATED_DATE = "2026-12-19"
PROJECT_ID = "Urban Heat AI - QGIS Final v1.0"
AUTHOR = "Thejashree0308"


def configure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def find_qgis_prefix() -> Path:
    """Locate the QGIS application prefix without hardcoding the project path."""
    candidates: list[Path] = []
    env_prefix = os.environ.get("QGIS_PREFIX_PATH")
    if env_prefix:
        candidates.append(Path(env_prefix))
    exe = Path(sys.executable).resolve()
    for parent in (exe.parent, exe.parent.parent, exe.parent.parent.parent):
        candidates.append(parent / "apps" / "qgis-ltr")
        candidates.append(parent / "apps" / "qgis")
    program_files = [Path(os.environ.get("ProgramFiles", r"C:\Program Files"))]
    for pf in program_files:
        candidates.append(pf / "QGIS 3.44.15" / "apps" / "qgis-ltr")
        if pf.exists():
            for qdir in sorted(pf.glob("QGIS 3.*"), reverse=True):
                candidates.append(qdir / "apps" / "qgis-ltr")
                candidates.append(qdir / "apps" / "qgis")
    for cand in candidates:
        try:
            if (cand / "python" / "qgis" / "core").exists() or (cand / "python" / "qgis" / "core.py").exists() or (cand / "python" / "qgis" / "__init__.py").exists():
                return cand
        except OSError:
            continue
    # Last resort: let QGIS find its own resources (works when launched via python-qgis bat).
    return Path(env_prefix) if env_prefix else Path(r"C:\Program Files\QGIS 3.44.15\apps\qgis-ltr")


def init_qgis():
    from qgis.core import QgsApplication

    configure_stdout()
    prefix = find_qgis_prefix()
    QgsApplication.setPrefixPath(str(prefix), True)
    app = QgsApplication([], False)
    app.initQgis()
    return app, prefix


def rel_source(gpkg_path: Path, layer_name: str, project_dir: Path = PROJECTS_DIR) -> str:
    """Datasource string relative to the project folder (no machine paths)."""
    rel = os.path.relpath(Path(gpkg_path), Path(project_dir)).replace("\\", "/")
    return f"{rel}|layername={layer_name}"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
