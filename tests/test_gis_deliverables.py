"""Automated validation tests for the final QGIS/GIS deliverables.

Run with the project virtual environment (Python 3.10, stdlib unittest):

    python -m unittest tests.test_gis_deliverables -v

The tests are independent of the PyQGIS validator: they read the GeoPackages,
CSVs, JSON, PNG/PDF files, saved joblib pipelines (read-only, no retraining) and
the .qgz XML directly, then additionally invoke the QGIS validator script and
require its report (outputs/reports/gis_validation_report.json) to pass.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import unittest
import zipfile
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
GIS = OUT / "gis"
MAPS = OUT / "maps"
PRED = OUT / "predictions"
SPATIAL = OUT / "spatial_analysis"
ML = OUT / "ml_results"
REPORTS = OUT / "reports"
QGIS = ROOT / "qgis"
STYLES = QGIS / "styles"
FINAL_PROJECT = QGIS / "projects" / "urban_heat_final.qgz"
VALIDATOR = QGIS / "scripts" / "06_validate_deliverables.py"

FEATURES = ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"]
LAYOUT_OUTPUTS = [
    "Urban_Heat_LST_World_Map", "Urban_Heat_NDBI_Map", "Urban_Heat_NDVI_Map",
    "Urban_Heat_MNDWI_Map", "Urban_Heat_Albedo_Map", "Urban_Heat_DEM_Map",
    "Urban_Heat_Pop_Density_Map", "Urban_Heat_Built_Fraction_Map",
    "Urban_Heat_Predicted_LST_Map", "Urban_Heat_Prediction_Error_Map",
    "Urban_Heat_Prediction_RMSE_Map", "Urban_Heat_LST_Distribution_Map",
]
UNSEEN = ["Istanbul", "Jakarta", "Manila", "Moscow", "Riyadh", "Sydney"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_qgis_python_bat() -> Path | None:
    override = os.environ.get("QGIS_PYTHON_BAT")
    if override and Path(override).exists():
        return Path(override)
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    candidates: list[Path] = []
    for qdir in sorted(program_files.glob("QGIS 3.*")):
        for bat in ("python-qgis-ltr.bat", "python-qgis.bat", "python-qgis-ltr-dev.bat"):
            p = qdir / "bin" / bat
            if p.exists():
                candidates.append(p)
    return candidates[-1] if candidates else None


def run_qgis_script(bat: Path, script: Path, timeout: int = 1800) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return subprocess.run(
        [str(bat), str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


class GisDeliverablesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = None
        cls.bat = find_qgis_python_bat()
        cls.validator_rc = None
        cls.validator_stdout = ""
        cls.validator_stderr = ""
        if cls.bat is not None and VALIDATOR.exists():
            proc = run_qgis_script(cls.bat, VALIDATOR)
            cls.validator_rc = proc.returncode
            cls.validator_stdout = proc.stdout
            cls.validator_stderr = proc.stderr
        report_path = REPORTS / "gis_validation_report.json"
        cls.report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    # ------------------------------------------------------------------ files
    def test_required_deliverables_exist(self) -> None:
        required = [
            GIS / "urban_heat_cities.gpkg", GIS / "urban_heat_predictions.gpkg",
            SPATIAL / "spatial_analysis.gpkg", FINAL_PROJECT,
            QGIS / "README.md", REPORTS / "gis_final_implementation_report.md",
            REPORTS / "gis_input_audit.json", REPORTS / "gis_export_log.json",
            REPORTS / "gis_validation_report.json",
            PRED / "city_predictions.csv", PRED / "prediction_summary.json",
            SPATIAL / "lst_correlations.csv", SPATIAL / "moran_global.json",
            SPATIAL / "local_moran.csv", SPATIAL / "lst_distribution.png",
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing deliverable: {p.relative_to(ROOT)}")
            self.assertGreater(p.stat().st_size, 100, f"Deliverable is unexpectedly small: {p}")
        for base in LAYOUT_OUTPUTS:
            for ext in ("pdf", "png"):
                p = MAPS / f"{base}.{ext}"
                self.assertTrue(p.exists(), f"Missing map export: {p.name}")
                self.assertGreater(p.stat().st_size, 50_000, f"Map export too small: {p.name}")
        for script in ["01_audit_inputs.py", "02_build_city_geopackage.py", "03_build_final_project.py",
                       "04_build_layouts.py", "05_export_maps.py", "06_validate_deliverables.py",
                       "run_all.py", "qgis_env.py", "themes.py"]:
            self.assertTrue((QGIS / "scripts" / script).exists(), f"Missing script qgis/scripts/{script}")
        self.assertFalse((MAPS / "Urban_Heat_Local_Moran_Map.png").exists(),
                         "Local Moran map must not exist without FDR-significant clusters")

    def test_existing_phase7_phase8_and_styles_preserved(self) -> None:
        backups = sorted((QGIS / "_backup").glob("baseline_*"))
        self.assertTrue(backups, "Audit baseline backup folder missing")
        backup = backups[0]
        self.assertNotEqual(FINAL_PROJECT, backup / "urban_heat_phase7.qgz")
        for name in ("urban_heat_phase7.qgz", "urban_heat_phase8.qgz"):
            cur = QGIS / "projects" / name
            old = backup / name
            self.assertTrue(cur.exists(), f"Existing {name} was removed")
            self.assertEqual(sha256(old), sha256(cur), f"Existing {name} was modified")
        old_qmls = sorted((backup / "styles").glob("*.qml"))
        self.assertGreaterEqual(len(old_qmls), 7, "Expected the 7 original QML styles in the baseline")
        for old in old_qmls:
            cur = STYLES / old.name
            self.assertTrue(cur.exists(), f"Original QML removed: {old.name}")
            self.assertEqual(sha256(old), sha256(cur), f"Original QML modified: {old.name}")
        for old_png in ["phase7_map_lst.png", "phase7_map_ndbi.png", "phase7_map_anomaly.png",
                        "phase7_map_error.png", "phase8_map_bias.png", "phase8_map_driver.png",
                        "phase8_calibration.png", "phase8_ndbi_vs_lst.png", "phase8_shap_city_heatmap.png"]:
            self.assertTrue((MAPS / old_png).exists(), f"Existing map missing: {old_png}")
        self.assertNotEqual(sha256(FINAL_PROJECT), sha256(backup / "urban_heat_phase7.qgz"))

    # ------------------------------------------------------------------ geopackages
    def test_city_geopackage_schema_geometry_and_ranges(self) -> None:
        layers = gpd.list_layers(GIS / "urban_heat_cities.gpkg")["name"].tolist()
        self.assertEqual(set(layers), {"city_master", "city_locations", "countries_basemap"})
        cm = gpd.read_file(GIS / "urban_heat_cities.gpkg", layer="city_master")
        self.assertEqual(len(cm), 30)
        self.assertEqual(str(cm.crs).upper(), "EPSG:4326")
        self.assertEqual(set(cm.geometry.geom_type), {"Point"})
        self.assertTrue(cm.geometry.is_valid.all() and not cm.geometry.is_empty.any() and cm.geometry.notna().all())
        self.assertTrue(cm["City"].is_unique)
        self.assertTrue(cm["latitude"].between(-90, 90).all() and cm["longitude"].between(-180, 180).all())
        self.assertTrue(np.allclose(cm.geometry.y, cm["latitude"]) and np.allclose(cm.geometry.x, cm["longitude"]))
        self.assertEqual(int(cm.isna().sum().sum()), 0)
        expected_ranges = {
            "lst_mean": (5.0, 52.7), "ndbi_mean": (-0.14, 0.05), "ndvi_mean": (0.03, 0.28),
            "mndwi_mean": (-0.21, -0.02), "albedo_mean": (0.07, 0.32), "dem_mean": (5.0, 2360.0),
            "pop_density_mean": (20.0, 153.0), "built_fraction_mean": (760.0, 3130.0),
            "built_fraction_ratio_mean": (0.076, 0.314),
        }
        for col, (lo, hi) in expected_ranges.items():
            self.assertIn(col, cm.columns)
            self.assertTrue(cm[col].between(lo, hi).all(), f"{col} outside [{lo}, {hi}]")
        self.assertTrue(np.allclose(cm["built_fraction_ratio_mean"], cm["built_fraction_mean"] / 10000.0))
        for col in ("ne_name", "country", "iso3", "population", "match_candidates", "pop_missing_pct"):
            self.assertIn(col, cm.columns)
            self.assertTrue(cm[col].notna().all(), f"{col} has missing values")

        cl = gpd.read_file(GIS / "urban_heat_cities.gpkg", layer="city_locations")
        self.assertEqual(len(cl), 30)
        self.assertEqual(set(cl.geometry.geom_type), {"Point"})
        self.assertTrue(cl.geometry.is_valid.all())

        cb = gpd.read_file(GIS / "urban_heat_cities.gpkg", layer="countries_basemap")
        self.assertEqual(len(cb), 177)
        self.assertEqual(str(cb.crs).upper(), "EPSG:4326")
        self.assertTrue(cb.geometry.is_valid.all())
        self.assertTrue(set(cb.geometry.geom_type) <= {"MultiPolygon", "Polygon"})

    # ------------------------------------------------------------------ predictions
    def test_predictions_geopackage_matches_oof_csv(self) -> None:
        cp = gpd.read_file(GIS / "urban_heat_predictions.gpkg", layer="city_predictions")
        self.assertEqual(len(cp), 30)
        self.assertEqual(str(cp.crs).upper(), "EPSG:4326")
        self.assertEqual(set(cp.geometry.geom_type), {"Point"})
        self.assertTrue(cp.geometry.is_valid.all())
        self.assertTrue(cp["City"].is_unique)
        self.assertTrue(np.allclose(cp.geometry.y, cp["latitude"]) and np.allclose(cp.geometry.x, cp["longitude"]))
        for col in ("lst_mean_c_observed", "pred_mean_oof_c", "bias_c", "mae_c", "rmse_c", "r2_c", "model_seen_city"):
            self.assertIn(col, cp.columns)
        self.assertTrue(np.allclose(cp["bias_c"], cp["pred_mean_oof_c"] - cp["lst_mean_c_observed"], atol=1e-9))
        self.assertFalse(np.allclose(cp["lst_mean_c_observed"], cp["pred_mean_oof_c"]),
                         "Observed and predicted must be distinct columns/values")
        self.assertEqual(int(cp["model_seen_city"].sum()), 24)
        self.assertEqual(sorted(cp.loc[~cp["model_seen_city"], "City"]), UNSEEN)

        csv = pd.read_csv(PRED / "city_predictions.csv")
        merged = cp.merge(csv, on="City", suffixes=("_gpkg", "_csv"))
        self.assertEqual(len(merged), 30)
        for col in ("pred_mean_oof_c", "lst_mean_c_observed", "bias_c", "rmse_c"):
            self.assertTrue(np.allclose(merged[f"{col}_gpkg"], merged[f"{col}_csv"], atol=1e-9), col)

        # Recompute the OOF city means from the pixel-level GroupKFold predictions.
        oof = pd.read_csv(ML / "groupkfold_oof_predictions.csv")
        self.assertFalse(any(c.lower() in {"x", "y", "lat", "lon", "latitude", "longitude"} for c in oof.columns))
        grouped = oof.groupby("City").agg(pred=("pred_xgboost", "mean"), true=("y_true", "mean"))
        joined = cp.set_index("City").join(grouped)
        self.assertLess(float((joined["pred_mean_oof_c"] - joined["pred"]).abs().max()), 1e-8)
        self.assertLess(float((joined["lst_mean_c_observed"] - joined["true"]).abs().max()), 1e-8)
        unreal = (joined["pred"] - joined["true"]).abs()
        self.assertTrue(np.allclose(joined["bias_c"], joined["pred"] - joined["true"], atol=1e-8))
        self.assertGreater(float(unreal.max()), 10.0, "Sanity: transfer OOF errors should be non-trivial")

    def test_prediction_outputs_and_saved_pipelines(self) -> None:
        summary = json.loads((PRED / "prediction_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["n_cities"], 30)
        self.assertEqual(summary["seed"], 42)
        self.assertIn("predicted minus observed", summary["sign_convention"].lower())
        self.assertIn("out-of-fold", summary["primary_prediction_source"].lower())
        self.assertEqual(sorted(summary["model_unseen_cities"]), UNSEEN)
        self.assertEqual(len(summary["model_seen_cities"]), 24)
        self.assertLessEqual(summary["oof_recomputation_check"]["max_abs_pred_mean_diff_c"], 1e-8)
        self.assertEqual(summary["largest_positive_bias"]["City"], "London")
        self.assertEqual(summary["largest_negative_bias"]["City"], "Tokyo")

        # Saved pipelines are read-only: check feature order and steps; no retraining.
        models_dir = ROOT / "models" / "saved_models"
        for name in ("xgboost_group.joblib", "xgboost_random.joblib", "random_forest_random.joblib", "linear_random.joblib"):
            p = models_dir / name
            self.assertTrue(p.exists(), f"Saved pipeline missing: {name}")
            pipe = joblib.load(p)
            self.assertEqual(list(pipe.feature_names_in_), FEATURES, f"{name} feature order changed")
            steps = list(pipe.named_steps.keys())
            self.assertEqual(steps[0], "imputer", f"{name} first step")
            self.assertEqual(steps[-1], "model", f"{name} last step")
            self.assertGreaterEqual(len(steps), 2)

        meta = json.loads((ML / "model_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["seed"], 42)
        self.assertEqual(meta["features"], FEATURES)

        check = pd.read_csv(PRED / "saved_pipeline_citymean_check.csv")
        self.assertEqual(len(check), 30)
        self.assertTrue(check["use"].str.contains("verification only", case=False).all())
        self.assertIn("direct_xgboost_group_citymean_c", check.columns)
        self.assertIn("oof_pred_mean_c", check.columns)
        # The direct saved-pipeline city-mean inference is NOT the primary OOF prediction.
        self.assertGreater(float(check["direct_minus_oof_c"].abs().mean()), 1.0)

        # Charts exist and are non-blank
        for name in ("actual_vs_predicted.png", "prediction_residuals.png"):
            with Image.open(PRED / name) as im:
                arr = np.asarray(im.convert("RGB"))
                self.assertGreater(im.size[0], 1000)
                self.assertGreater(float(arr.std()), 5.0)

    # ------------------------------------------------------------------ spatial
    def test_spatial_analysis_results(self) -> None:
        summary = json.loads((SPATIAL / "spatial_analysis_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["n_cities"], 30)
        dist = summary["lst_distribution"]
        self.assertEqual(dist["max_city"], "Riyadh")
        self.assertEqual(dist["min_city"], "London")
        self.assertAlmostEqual(dist["max_c"], 52.614, places=2)

        corr = pd.read_csv(SPATIAL / "lst_correlations.csv").set_index("predictor")
        for predictor in ("NDBI", "NDVI", "Pop_Density"):
            self.assertIn(predictor, corr.index)
            self.assertIn("pearson_r", corr.columns)
        self.assertAlmostEqual(float(corr.loc["NDBI", "pearson_r"]), 0.620679, places=4)
        self.assertGreater(float(corr.loc["Albedo", "pearson_r"]), 0.0)
        self.assertLess(float(corr.loc["NDVI", "pearson_r"]), 0.0)

        moran = json.loads((SPATIAL / "moran_global.json").read_text(encoding="utf-8"))
        bias_main = moran["variables"]["bias_c"]
        self.assertAlmostEqual(bias_main["moran_i"], 0.181906, places=5)
        self.assertAlmostEqual(bias_main["p_sim"], 0.077, places=3)
        self.assertAlmostEqual(bias_main["without_london"]["moran_i"], 0.112502, places=5)
        self.assertTrue(moran["phase8_crosscheck"]["matches"])
        lst_main = moran["variables"]["lst_mean"]
        self.assertEqual(lst_main["n"], 30)
        self.assertEqual(moran["seed"], 42)
        self.assertEqual(moran["permutations"], 999)
        self.assertIn("lst_mean", moran["variables"])
        self.assertGreaterEqual(len(moran["assumptions"]), 4)

        local = pd.read_csv(SPATIAL / "local_moran.csv")
        self.assertEqual(len(local), 60)
        self.assertEqual(set(local["variable"]), {"lst_mean", "bias_c"})
        self.assertFalse(local["significant_fdr_0_05"].astype(bool).any())
        self.assertGreaterEqual(float(local["q_fdr_bh"].min()), 0.05)
        self.assertFalse(moran["local_moran"]["any_significant_fdr_0_05"])

        sa_gpkg = gpd.read_file(SPATIAL / "spatial_analysis.gpkg", layer="city_spatial_analysis")
        self.assertEqual(len(sa_gpkg), 30)
        self.assertEqual(str(sa_gpkg.crs).upper(), "EPSG:4326")
        self.assertTrue(sa_gpkg.geometry.is_valid.all())
        for fname in ("lst_distribution.png", "lst_vs_ndbi.png", "lst_vs_ndvi.png", "lst_vs_pop_density.png",
                      "lst_vs_environment_panel.png"):
            with Image.open(SPATIAL / fname) as im:
                arr = np.asarray(im.convert("RGB"))
                self.assertGreater(float(arr.std()), 5.0, fname)

    # ------------------------------------------------------------------ project XML
    def test_saved_project_is_relative_and_structured(self) -> None:
        with zipfile.ZipFile(FINAL_PROJECT) as zf:
            qgs_name = [n for n in zf.namelist() if n.endswith(".qgs")][0]
            xml = zf.read(qgs_name).decode("utf-8")
        datasources = re.findall(r"<datasource>([^<]+)</datasource>", xml)
        vector_ds = [d for d in datasources if not d.startswith("crs=")]
        self.assertGreaterEqual(len(vector_ds), 15)
        self.assertTrue(all(d.startswith("../../outputs/") for d in vector_ds),
                        f"Non-relative vector datasources: {[d for d in vector_ds if not d.startswith('../../outputs/')]}")
        self.assertEqual(len(re.findall(r"(?<![A-Za-z])[A-Za-z]:[\\/]", xml)), 0,
                         "Saved project contains a drive-letter absolute path")
        osm = [d for d in datasources if "openstreetmap.org" in d]
        self.assertEqual(len(osm), 1, "Exactly one contextual OSM XYZ source expected")
        self.assertIn("type=xyz", osm[0])
        self.assertIn("EPSG:4326", re.search(r"<projectCrs>.*?</projectCrs>", xml, re.S).group(0) if re.search(r"<projectCrs>.*?</projectCrs>", xml, re.S) else xml[:2000])
        for group in ["Spatial Analysis", "ML Predictions", "Built-up Environment", "Thermal Analysis",
                      "Vegetation", "Water and Terrain", "City Locations", "Basemap"]:
            self.assertIn(f'name="{group}"', xml)
        self.assertIn(":/images/north_arrows/layout_default_north_arrow.svg", xml)
        for layout in ("LST_World_Map", "NDBI_Map", "NDVI_Map", "MNDWI_Map", "Albedo_Map", "DEM_Map",
                       "Pop_Density_Map", "Built_Fraction_Map", "Predicted_LST_Map", "Prediction_Error_Map",
                       "Prediction_RMSE_Map", "LST_Distribution_Map"):
            self.assertIn(f'name="{layout}"', xml)
        self.assertNotIn('name="Local_Moran_Map"', xml)

    # ------------------------------------------------------------------ exports
    def test_exported_maps_pdf_and_png_valid(self) -> None:
        for base in LAYOUT_OUTPUTS:
            pdf = MAPS / f"{base}.pdf"
            data = pdf.read_bytes()
            self.assertTrue(data.startswith(b"%PDF-"), f"{base}.pdf header")
            self.assertIn(b"%%EOF", data[-2048:], f"{base}.pdf trailer")
            self.assertGreater(len(data), 100_000, f"{base}.pdf size")
            png = MAPS / f"{base}.png"
            with Image.open(png) as im:
                self.assertEqual(im.format, "PNG")
                self.assertLessEqual(abs(im.size[0] - 3508), 3, f"{base} width {im.size}")
                self.assertLessEqual(abs(im.size[1] - 2480), 3, f"{base} height {im.size}")
                arr = np.asarray(im.convert("RGB"))
                self.assertGreater(float(arr.std()), 12.0, f"{base}.png looks blank")
                self.assertGreater(len(np.unique(arr.reshape(-1, 3), axis=0)), 200, f"{base}.png limited colours")
        export_log = json.loads((REPORTS / "gis_export_log.json").read_text(encoding="utf-8"))
        self.assertTrue(export_log["all_ok"])
        self.assertEqual(len(export_log["exports"]), len(LAYOUT_OUTPUTS))
        self.assertTrue(all(e["ok"] for e in export_log["exports"]))

    # ------------------------------------------------------------------ QGIS validator
    def test_qgis_validator_report_passed(self) -> None:
        self.assertIsNotNone(self.bat, "QGIS python launcher not found (set QGIS_PYTHON_BAT)")
        self.assertEqual(self.validator_rc, 0,
                         f"QGIS validator exit code {self.validator_rc}\nSTDOUT:\n{self.validator_stdout[-2500:]}\nSTDERR:\n{self.validator_stderr[-1500:]}")
        report = self.report
        self.assertTrue(report.get("ok"), f"Validator failures: {report.get('failures')}")
        self.assertEqual(report.get("failed"), 0)
        self.assertGreaterEqual(report.get("total_checks", 0), 500)
        categories = set(report.get("by_category", {}).keys())
        for cat in ("exports", "project", "layouts", "styles", "geopackage", "predictions", "spatial", "preservation"):
            self.assertIn(cat, categories)
        ids = {c["id"] for c in report["checks"]}
        for expected_id in ("canvas_points_visible_over_basemap", "no_machine_paths_in_saved_project",
                            "existing_project_unchanged::urban_heat_phase7.qgz",
                            "existing_project_unchanged::urban_heat_phase8.qgz",
                            "local_moran_map_not_produced_without_significance"):
            self.assertIn(expected_id, ids)
            self.assertTrue(next(c["ok"] for c in report["checks"] if c["id"] == expected_id), expected_id)

    # ------------------------------------------------------------------ portability smoke test
    def test_portable_relative_sources_resolve_when_copied(self) -> None:
        """Copy project + outputs + styles to a temp tree; relative sources must still resolve."""
        tmp_root = Path(os.environ.get("TEMP", str(Path.home()))) / "urban_heat_portable_check"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        (tmp_root / "qgis" / "projects").mkdir(parents=True)
        (tmp_root / "qgis" / "styles").mkdir(parents=True)
        shutil.copy2(FINAL_PROJECT, tmp_root / "qgis" / "projects" / FINAL_PROJECT.name)
        # only the GeoPackages are required for relative source resolution + a few QMLs
        (tmp_root / "outputs" / "gis").mkdir(parents=True)
        (tmp_root / "outputs" / "spatial_analysis").mkdir(parents=True)
        for gp in (GIS / "urban_heat_cities.gpkg", GIS / "urban_heat_predictions.gpkg"):
            shutil.copy2(gp, tmp_root / "outputs" / "gis" / gp.name)
        shutil.copy2(SPATIAL / "spatial_analysis.gpkg", tmp_root / "outputs" / "spatial_analysis" / "spatial_analysis.gpkg")
        # Test pure path resolution without invoking QGIS twice: relative calculation must land on existing files.
        project_dir = tmp_root / "qgis" / "projects"
        with zipfile.ZipFile(tmp_root / "qgis" / "projects" / FINAL_PROJECT.name) as zf:
            xml = zf.read([n for n in zf.namelist() if n.endswith(".qgs")][0]).decode("utf-8")
        ds = [d for d in re.findall(r"<datasource>([^<]+)</datasource>", xml) if "|layername=" in d]
        self.assertGreaterEqual(len(ds), 15)
        for d in ds:
            rel = d.split("|", 1)[0]
            target = (project_dir / rel).resolve()
            self.assertTrue(target.exists(), f"Relative datasource does not resolve after relocation: {rel} -> {target}")
        for qml in sorted(STYLES.glob("final_*.qml")):
            shutil.copy2(qml, tmp_root / "qgis" / "styles" / qml.name)
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
