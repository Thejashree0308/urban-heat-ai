"""Run the complete final QGIS/GIS pipeline in a controlled order.

Usage (from the project root, using the project venv):
    .\\.venv\\Scripts\\python.exe qgis\\scripts\\run_all.py

Stages:
    1. src.prediction_export      (venv)  -> outputs/predictions/* + outputs/gis/urban_heat_predictions.gpkg
    2. src.spatial_analysis       (venv)  -> outputs/spatial_analysis/*
    3. 01_audit_inputs.py         (QGIS)  -> outputs/reports/gis_input_audit.json
    4. 02_build_city_geopackage.py(QGIS)  -> outputs/gis/urban_heat_cities.gpkg
    5. 03_build_final_project.py  (QGIS)  -> qgis/projects/urban_heat_final.qgz (no layouts)
    6. 04_build_layouts.py        (QGIS)  -> final project with 12 A4 landscape layouts
    7. 05_export_maps.py          (QGIS)  -> outputs/maps/Urban_Heat_*.pdf/.png
    8. 06_validate_deliverables.py(QGIS)  -> outputs/reports/gis_validation_report.json
    9. tests.test_gis_deliverables(venv)  -> independent unittest suite

The pipeline stops at the first failing stage, is safe to re-run, and never
modifies the existing phase 7/8 projects, layers, styles or matplotlib maps.
The QGIS executable is located via the QGIS_PYTHON_BAT environment variable or
auto-discovered under Program Files; no project or machine path is hardcoded.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "qgis" / "scripts"


def find_qgis_python_bat() -> Path:
    override = os.environ.get("QGIS_PYTHON_BAT")
    if override:
        p = Path(override)
        if p.exists():
            return p
        raise FileNotFoundError(f"QGIS_PYTHON_BAT points to a missing file: {p}")
    candidates: list[Path] = []
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    for qdir in sorted(program_files.glob("QGIS 3.*")):
        for bat in ("python-qgis-ltr.bat", "python-qgis.bat"):
            p = qdir / "bin" / bat
            if p.exists():
                candidates.append(p)
    if not candidates:
        raise FileNotFoundError(
            "QGIS Python launcher not found. Install QGIS LTR or set QGIS_PYTHON_BAT to the full path of "
            "python-qgis-ltr.bat (for example <QGIS>/bin/python-qgis-ltr.bat)."
        )
    return candidates[-1]


def child_env() -> dict:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_step(index: int, total: int, name: str, cmd: list[str], cwd: Path, timeout: int = 3600) -> float:
    print(f"\n[{index}/{total}] {name}")
    print("    " + " ".join(str(c) for c in cmd))
    start = time.time()
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd),
        env=child_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    elapsed = time.time() - start
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    lines = [ln for ln in (stdout + ("\n" + stderr if stderr.strip() else "")).splitlines() if ln.strip()]
    tail = lines[-6:]
    for ln in tail:
        print("    | " + ln[:220])
    if proc.returncode != 0:
        print(f"    FAILED (exit code {proc.returncode}) after {elapsed:.1f}s")
        print("    ---- full stdout tail ----")
        for ln in stdout.splitlines()[-30:]:
            print("    " + ln)
        if stderr.strip():
            print("    ---- full stderr tail ----")
            for ln in stderr.splitlines()[-20:]:
                print("    " + ln)
        raise SystemExit(proc.returncode or 1)
    print(f"    OK ({elapsed:.1f}s)")
    return elapsed


def main() -> int:
    if not (ROOT / "qgis" / "projects").exists():
        print(f"Unexpected project root: {ROOT}")
        return 2
    qgis_bat = find_qgis_python_bat()
    python = Path(sys.executable)
    print(f"project root : {ROOT}")
    print(f"venv python  : {python}")
    print(f"QGIS launcher: {qgis_bat}")

    steps: list[tuple[str, list[str]]] = [
        ("ML prediction export (venv, no retraining)", [python, "-m", "src.prediction_export"]),
        ("Spatial analysis (venv)", [python, "-m", "src.spatial_analysis"]),
        ("QGIS input audit", [qgis_bat, SCRIPTS / "01_audit_inputs.py"]),
        ("QGIS build city GeoPackage", [qgis_bat, SCRIPTS / "02_build_city_geopackage.py"]),
        ("QGIS build final project (layers/groups/styles)", [qgis_bat, SCRIPTS / "03_build_final_project.py"]),
        ("QGIS build print layouts", [qgis_bat, SCRIPTS / "04_build_layouts.py"]),
        ("QGIS export maps (PDF + 300 dpi PNG)", [qgis_bat, SCRIPTS / "05_export_maps.py"]),
        ("QGIS validate deliverables", [qgis_bat, SCRIPTS / "06_validate_deliverables.py"]),
        ("Independent GIS unittest suite", [python, "-m", "unittest", "discover", "-s", "tests", "-p", "test_gis_deliverables.py", "-v"]),
    ]
    total_start = time.time()
    for i, (name, cmd) in enumerate(steps, start=1):
        run_step(i, len(steps), name, cmd, ROOT)
    print(f"\nALL STAGES PASSED in {time.time() - total_start:.1f}s")
    print("Key outputs:")
    for rel in [
        "outputs/gis/urban_heat_cities.gpkg",
        "outputs/gis/urban_heat_predictions.gpkg",
        "qgis/projects/urban_heat_final.qgz",
        "outputs/maps/Urban_Heat_LST_World_Map.pdf",
        "outputs/maps/Urban_Heat_NDBI_Map.pdf",
        "outputs/maps/Urban_Heat_NDVI_Map.pdf",
        "outputs/spatial_analysis/spatial_analysis_summary.json",
        "outputs/predictions/city_predictions.csv",
        "outputs/reports/gis_validation_report.json",
        "outputs/reports/gis_final_implementation_report.md",
    ]:
        print(f"  - {rel} ({'present' if (ROOT / rel).exists() else 'MISSING'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
