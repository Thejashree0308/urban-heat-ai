"""
Phase 1 environment verification - Urban Heat AI.

Run from the repository root with the project interpreter:

    .\.venv\Scripts\python.exe src\verify_environment.py

Checks:
  * Python 3.10 and that the interpreter belongs to this project's .venv,
  * every required package imports,
  * the expected project directories exist,
  * the 30 raw city CSVs and GEE_Codes.txt are present, read-only,
  * QGIS LTR is installed and launchable.

Exit code 0 = ready. Anything else = at least one hard requirement failed.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("sklearn", "scikit-learn"),
    ("xgboost", "xgboost"),
    ("joblib", "joblib"),
    ("shap", "shap"),
    ("geopandas", "geopandas"),
    ("shapely", "shapely"),
    ("pyproj", "pyproj"),
    ("pyogrio", "pyogrio"),
    ("rasterio", "rasterio"),
    ("streamlit", "streamlit"),
    ("jupyterlab", "jupyterlab"),
    ("ipykernel", "ipykernel"),
]

REQUIRED_DIRS = [
    "data/raw",
    "data/processed",
    "data/external",
    "data/spatial",
    "notebooks",
    "src",
    "models/saved_models",
    "explainability",
    "qgis/boundaries",
    "qgis/layers",
    "qgis/projects",
    "qgis/styles",
    "dashboard/components",
    "outputs/figures",
    "outputs/reports",
    "outputs/maps",
    "outputs/ml_results",
    "docs",
]

QGIS_CANDIDATES = [
    Path(r"C:\Program Files\QGIS 3.44.15\bin\qgis-ltr-bin.exe"),
    Path(r"C:\Program Files\QGIS 3.44.15\bin\qgis-bin.exe"),
    Path(r"C:\Program Files\QGIS 3.44.15\bin\qgis.exe"),
    Path(r"C:\OSGeo4W\bin\qgis-ltr-bin.exe"),
    Path(r"C:\OSGeo4W\bin\qgis-bin.exe"),
]


def find_qgis() -> Path | None:
    exe = shutil.which("qgis") or shutil.which("qgis-ltr")
    if exe:
        return Path(exe)
    for candidate in QGIS_CANDIDATES:
        if candidate.exists():
            return candidate
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    matches = sorted(program_files.glob("QGIS*/bin/qgis-ltr-bin.exe"))
    return matches[0] if matches else None


def installed_version(dist_name: str) -> str:
    try:
        from importlib.metadata import version

        return version(dist_name)
    except Exception:  # noqa: BLE001 - reporting only
        return "unknown"


def main() -> int:
    failures: list[str] = []

    print("=" * 68)
    print("Urban Heat AI - Phase 1 environment check")
    print("=" * 68)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Interpreter  : {sys.executable}")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"Virtual env  : {'yes' if sys.prefix != sys.base_prefix else 'NO'}")

    if sys.version_info[:2] != (3, 10):
        failures.append(f"Python 3.10 required, found {sys.version.split()[0]}")
    if sys.prefix == sys.base_prefix:
        failures.append("Interpreter is not running inside a virtual environment")
    elif Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv").resolve():
        failures.append("Virtual environment is not this project's .venv")

    print("\n--- Packages " + "-" * 55)
    for import_name, dist_name in PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", None) or installed_version(dist_name)
            print(f"[ OK ] {dist_name:<14} {version}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            print(f"[FAIL] {dist_name:<14} {type(exc).__name__}: {exc}")
            failures.append(f"cannot import {import_name}")

    print("\n--- Project directories " + "-" * 44)
    for rel in REQUIRED_DIRS:
        if (PROJECT_ROOT / rel).is_dir():
            print(f"[ OK ] {rel}")
        else:
            print(f"[FAIL] missing directory: {rel}")
            failures.append(f"missing directory {rel}")

    print("\n--- Raw dataset (read-only check) " + "-" * 33)
    raw_dir = PROJECT_ROOT / "data" / "raw"
    csv_files = sorted(raw_dir.glob("City_*.csv"))
    gee_code = raw_dir / "GEE_Codes.txt"
    print(f"City CSV files : {len(csv_files)} (expected 30)")
    print(f"GEE_Codes.txt  : {'present' if gee_code.exists() else 'MISSING'}")
    if len(csv_files) != 30:
        failures.append(f"expected 30 city CSVs, found {len(csv_files)}")
    if not gee_code.exists():
        failures.append("GEE_Codes.txt missing from data/raw")
    if csv_files:
        total_bytes = sum(p.stat().st_size for p in csv_files)
        print(f"Raw CSV size   : {total_bytes / 1024 / 1024:.1f} MB")
        print("Raw files are treated as read-only inputs; nothing is modified here.")

    print("\n--- QGIS " + "-" * 60)
    qgis = find_qgis()
    if qgis:
        print(f"[ OK ] QGIS found: {qgis}")
        try:
            out = subprocess.run(
                [str(qgis), "--version"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            lines = (out.stdout or out.stderr).strip().splitlines()
            if lines:
                print(f"       {lines[0][:120]}")
        except Exception:  # noqa: BLE001 - version probe is optional
            pass
    else:
        print("[WARN] QGIS executable not found (needed from Phase 7 onward).")

    print("\n" + "=" * 68)
    if failures:
        print("RESULT: NOT READY")
        for failure in failures:
            print(f"  - {failure}")
        print("=" * 68)
        return 1

    print("RESULT: environment verified. Ready for Phase 2.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
