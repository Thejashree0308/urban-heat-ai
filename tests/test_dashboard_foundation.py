"""Phase 10.5B foundation tests: service layer (config, units, provenance,
data, prediction, explanation, GIS).

Run from the project root with the project virtual environment:

    python -m unittest tests.test_dashboard_foundation -v

The tests are read-only with respect to the repository: synthetic fixtures are
created in temporary directories and removed afterwards.  No model is retrained,
no SHAP archive is rewritten, no LLM is imported or called, and no existing ML
test file is modified.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.services import config  # noqa: E402
from dashboard.services import data_service  # noqa: E402
from dashboard.services import explanation_service  # noqa: E402
from dashboard.services import gis_service  # noqa: E402
from dashboard.services import prediction_service  # noqa: E402
from dashboard.services import provenance  # noqa: E402
from dashboard.services import units  # noqa: E402

SAMPLE_VALUES = {
    "NDVI": 0.20,
    "NDBI": -0.05,
    "MNDWI": -0.15,
    "Albedo": 0.18,
    "DEM": 100.0,
    "Pop_Density": 50.0,
    "Built_Fraction": 3000.0,
}

FEATURE_COLUMNS = ["City", *config.MODEL_FEATURES]


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _cleaned_rows(n: int = 3) -> pd.DataFrame:
    rows = []
    for index in range(n):
        rows.append(
            {
                "City": f"Synthetic City {index}",
                "LST": 30.0 + index,
                "NDVI": 0.2,
                "NDBI": -0.05,
                "MNDWI": -0.15,
                "Albedo": 0.18,
                "DEM": 100.0,
                "Pop_Density": np.nan if index == 0 else 50.0,
                "Built_Fraction": 3000.0,
                "Built_Fraction_ratio": 0.3,
                "Pop_Density_missing": 1 if index == 0 else 0,
                "LST_fill": 0,
                "LST_below_zero": 0,
                "Albedo_out_of_range": 0,
                "is_exact_duplicate": 0,
            }
        )
    return pd.DataFrame(rows, columns=list(data_service.CLEANED_REQUIRED_COLUMNS))


def _geojson_payload(cities: list[str]) -> dict:
    features = []
    for index, city in enumerate(cities):
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [10.0 + index * 0.1, 20.0 + index * 0.1]},
                "properties": {"City": city},
            }
        )
    return {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------------------
# Config / path resolution
# ---------------------------------------------------------------------------
class ConfigPathTests(unittest.TestCase):
    def test_real_project_paths_resolve(self) -> None:
        paths = config.PROJECT_PATHS
        self.assertEqual(paths.root, config.PROJECT_ROOT.resolve())
        for attribute in (
            "cleaned_csv",
            "city_ml_csv",
            "city_aggregates_csv",
            "city_predictions_csv",
            "saved_pipeline_check_csv",
            "oof_predictions_csv",
            "shap_long_csv",
            "integration_metadata_json",
            "model_metadata_json",
            "shap_metadata_json",
            "geojson",
            "cities_gpkg",
            "predictions_gpkg",
            "spatial_analysis_gpkg",
            "qgis_project",
        ):
            target = getattr(paths, attribute)
            self.assertTrue(target.is_file(), f"{attribute} does not resolve to a file: {target}")
        self.assertEqual(paths.qgis_project.name, "urban_heat_final.qgz")
        self.assertTrue(paths.qgis_project.as_posix().endswith("qgis/projects/urban_heat_final.qgz"))
        self.assertEqual(paths.data_dir.name.lower(), "data")
        self.assertEqual(paths.processed_dir.name.lower(), "processed")
        self.assertEqual(paths.models_dir.name, "saved_models")
        self.assertEqual(len(paths.figures), 21)
        self.assertTrue(all(isinstance(value, Path) for value in paths.figures.values()))

    def test_real_preflight_is_clean(self) -> None:
        self.assertEqual(data_service.preflight(), [])

    def test_case_insensitive_data_directory_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cleaned = root / "data" / "processed" / "urban_heat_cleaned.csv"
            _write_csv(cleaned, _cleaned_rows(2))
            (root / "OUTPUTS" / "ml_results").mkdir(parents=True)

            resolved = config.resolve_case_insensitive(root, "Data", "processed", "urban_heat_cleaned.csv")
            self.assertTrue(resolved.is_file())
            self.assertEqual(resolved.resolve(), cleaned.resolve())

            # Public path builder resolves the uppercase request to the existing
            # lowercase directory, and the uppercase OUTPUTS directory.
            paths = config.build_project_paths(root)
            self.assertTrue(paths.cleaned_csv.is_file())
            self.assertEqual(paths.cleaned_csv.resolve(), cleaned.resolve())
            self.assertEqual(paths.processed_dir.name, "processed")
            self.assertEqual(paths.ml_dir.name, "ml_results")
            self.assertTrue(paths.ml_dir.is_dir())

            # And the data service actually reads through the case-tolerant path.
            frame = data_service.load_cleaned_data(root)
            self.assertEqual(len(frame), 2)
            self.assertIn("LST", frame.columns)
            data_service.clear_data_cache()

    def test_path_traversal_and_absolute_segments_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(config.PathResolutionError):
                config.resolve_case_insensitive(tmp, "..", "outside")
            with self.assertRaises(config.PathResolutionError):
                config.resolve_case_insensitive(tmp, "Data", "..", "outside")
            with self.assertRaises(config.PathResolutionError):
                config.resolve_case_insensitive(tmp, str(Path(tmp).resolve()))

    def test_missing_root_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_root = Path(tmp) / "does-not-exist"
            with self.assertRaises(config.PathResolutionError):
                config.build_project_paths(missing_root)
            with self.assertRaises(config.PathResolutionError):
                config.resolve_project_path(missing_root, "Data/processed/urban_heat_cleaned.csv")

            missing_file = Path(tmp) / "nope.csv"
            with self.assertRaises(config.MissingAssetError) as ctx:
                config.require_file(missing_file, hint="run the producer", description="synthetic table")
            self.assertIn("synthetic table", str(ctx.exception))
            self.assertIn("run the producer", str(ctx.exception))
            self.assertEqual(ctx.exception.path, missing_file)

            existing = Path(tmp) / "present.csv"
            existing.write_text("a\n1\n", encoding="utf-8")
            self.assertEqual(config.require_file(existing), existing)

    def test_empty_synthetic_project_reports_missing_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            problems = data_service.preflight(tmp)
            self.assertGreaterEqual(len(problems), 10)
            joined = "\n".join(problems)
            self.assertIn("urban_heat_cleaned.csv", joined)
            self.assertIn("city_ml_integration.csv", joined)
            self.assertIn("python -m src.", joined)

            with self.assertRaises(config.MissingAssetError):
                data_service.load_cities(tmp)
            with self.assertRaises(config.MissingAssetError):
                data_service.load_integration_metadata(tmp)

    def test_saved_model_filenames_and_features(self) -> None:
        self.assertEqual(len(config.MODEL_FILENAMES), 5)
        self.assertEqual(config.MODEL_FILENAMES["xgboost_group"], "xgboost_group.joblib")
        self.assertEqual(
            list(config.MODEL_FEATURES),
            ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"],
        )
        self.assertNotIn("LST", config.MODEL_FEATURES)
        self.assertNotIn("City", config.MODEL_FEATURES)
        self.assertEqual(
            list(config.EXPLAINABLE_MODEL_KEYS),
            ["linear_random", "random_forest_random", "xgboost_group", "xgboost_random"],
        )

    def test_page_registry(self) -> None:
        pages = config.navigation_pages()
        self.assertEqual(
            [page.title for page in pages],
            [
                "Overview",
                "City Explorer",
                "AI Explainability",
                "City Comparison",
                "GIS Explorer",
                "Model Evaluation",
            ],
        )
        self.assertEqual(len({page.key for page in pages}), 6)
        self.assertEqual(len({page.file for page in pages}), 6)
        self.assertEqual(sum(1 for page in pages if page.default), 1)
        self.assertEqual(pages[0].key, "overview")
        self.assertEqual([page.key for page in pages if page.foundation_placeholder], [])
        for page in pages:
            self.assertTrue(page.description.strip(), page.key)
            self.assertTrue((ROOT / "dashboard" / page.file).is_file(), page.file)
            self.assertTrue(page.file.startswith("views/"))
        self.assertEqual(config.page_spec("city_comparison").title, "City Comparison")
        self.assertIs(config.PAGE_BY_KEY["gis_explorer"], config.page_spec("gis_explorer"))
        with self.assertRaises(KeyError):
            config.page_spec("not_a_page")


# ---------------------------------------------------------------------------
# Unit registry
# ---------------------------------------------------------------------------
class UnitRegistryTests(unittest.TestCase):
    def test_authoritative_units(self) -> None:
        self.assertEqual(units.unit_for("LST"), "°C")
        self.assertEqual(units.unit_for("NDVI"), "Unitless")
        self.assertEqual(units.unit_for("NDBI"), "Unitless")
        self.assertEqual(units.unit_for("MNDWI"), "Unitless")
        self.assertEqual(units.unit_for("Albedo"), "Unitless reflectance fraction")
        self.assertEqual(units.unit_for("DEM"), "Metres")
        self.assertEqual(units.unit_for("Pop_Density"), "GHSL population count per 100 m cell")
        self.assertEqual(units.unit_for("Built_Fraction"), "Built surface area in m² per 100 m cell")

        self.assertEqual(units.LST_UNIT.field, "LST")
        self.assertIn("land surface temperature", units.get_unit_definition("LST").description.lower())
        self.assertIn("not air temperature", units.get_unit_definition("LST").description.lower())
        self.assertIn("GHSL", units.get_unit_definition("Pop_Density").description)
        self.assertIn("m²", units.get_unit_definition("Built_Fraction").description)

        with self.assertRaises(units.UnknownUnitError):
            units.unit_for("Not_A_Field")
        with self.assertRaises(units.UnknownUnitError):
            units.get_unit_definition("lst_mean")

    def test_feature_units_match_ai_insights_authority(self) -> None:
        from src import ai_insights

        self.assertEqual(units.FEATURE_UNITS, ai_insights.FEATURE_UNITS)
        self.assertEqual(set(units.FEATURE_UNIT_REGISTRY), set(config.MODEL_FEATURES))
        self.assertEqual(set(units.FEATURE_UNITS), set(config.MODEL_FEATURES))
        self.assertEqual(set(units.FEATURE_INFO), set(config.MODEL_FEATURES))
        for feature in config.MODEL_FEATURES:
            self.assertIn("name", units.FEATURE_INFO[feature])
            self.assertIn("long", units.FEATURE_INFO[feature])
            self.assertIn("hint", units.FEATURE_INFO[feature])
            self.assertTrue(units.FEATURE_INFO[feature]["unit"].startswith(units.unit_for(feature)))

    def test_unit_table_covers_lst_and_predictors(self) -> None:
        table = units.unit_table()
        self.assertEqual(len(table), 8)
        self.assertEqual([row["field"] for row in table], ["LST", *config.MODEL_FEATURES])
        by_field = {row["field"]: row for row in table}
        for row in table:
            for key in ("field", "display_name", "long_name", "unit", "short_unit", "description", "hint"):
                self.assertIn(key, row)
                self.assertIsInstance(row[key], str)
        self.assertEqual(by_field["LST"]["unit"], "°C")
        self.assertEqual(by_field["Pop_Density"]["unit"], "GHSL population count per 100 m cell")
        self.assertEqual(by_field["Built_Fraction"]["unit"], "Built surface area in m² per 100 m cell")
        self.assertEqual(by_field["Albedo"]["unit"], "Unitless reflectance fraction")

    def test_formatting_respects_units_and_signs(self) -> None:
        self.assertEqual(units.format_measurement("LST", 32.956, decimals=2), "32.96 °C")
        self.assertEqual(units.format_measurement("LST", 32.956, decimals=2, include_unit=False), "32.96")
        self.assertTrue(units.format_measurement("LST", 32.956, decimals=2, signed=True).startswith("+"))
        self.assertTrue(units.format_measurement("LST", -12.3, decimals=2, signed=True).startswith("-"))
        self.assertEqual(units.format_temperature(32.956, decimals=2), "32.96 °C")
        self.assertEqual(units.format_temperature(32.956, decimals=2, signed=True), "+32.96 °C")
        self.assertIn("°C", units.format_temperature(0.0, decimals=1))

        pop = units.format_feature_value("Pop_Density", 50.0)
        built = units.format_feature_value("Built_Fraction", 3000.0)
        albedo = units.format_feature_value("Albedo", 0.18)
        self.assertIn("GHSL", pop)
        self.assertNotIn("persons/km", pop)
        self.assertIn("m²", built)
        self.assertNotIn("0-1", built)
        self.assertIn("unitless", albedo.lower())
        self.assertEqual(units.field_label("LST"), "LST (°C)")
        self.assertEqual(units.field_label("DEM"), "DEM (m)")
        self.assertIn("GHSL", units.unit_description("Pop_Density"))


# ---------------------------------------------------------------------------
# Provenance registry
# ---------------------------------------------------------------------------
class ProvenanceRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = provenance.provenance_table_snapshot()

    def test_source_types_are_complete(self) -> None:
        self.assertEqual(
            {member.value for member in provenance.SourceType},
            {
                "observed",
                "direct_prediction",
                "oof_prediction",
                "saved_metric",
                "static_shap",
                "dynamic_shap",
                "deterministic_ai_explanation",
                "gis_value",
                "reference_cohort",
                "data_quality_flag",
                "dataset_metadata",
            },
        )

    def test_static_field_classification(self) -> None:
        expected = {
            "lst_mean": provenance.SourceType.OBSERVED,
            "lst_anomaly": provenance.SourceType.OBSERVED,
            "pred_mean": provenance.SourceType.OOF_PREDICTION,
            "pred_xgboost": provenance.SourceType.OOF_PREDICTION,
            "pred_mean_oof_c": provenance.SourceType.OOF_PREDICTION,
            "bias_c": provenance.SourceType.OOF_PREDICTION,
            "oof_pred_mean_c": provenance.SourceType.OOF_PREDICTION,
            "mean_abs_shap": provenance.SourceType.STATIC_SHAP,
            "mean_shap": provenance.SourceType.STATIC_SHAP,
            "driver_transfer": provenance.SourceType.STATIC_SHAP,
            "driver_agreement": provenance.SourceType.STATIC_SHAP,
            "lst_mean_c_observed": provenance.SourceType.OBSERVED,
            "direct_xgboost_group_citymean_c": provenance.SourceType.DIRECT_PREDICTION,
            "direct_xgboost_random_citymean_c": provenance.SourceType.DIRECT_PREDICTION,
            "population": provenance.SourceType.GIS_VALUE,
            "geometry": provenance.SourceType.GIS_VALUE,
            "latitude": provenance.SourceType.GIS_VALUE,
            "longitude": provenance.SourceType.GIS_VALUE,
            "use": provenance.SourceType.DATASET_METADATA,
            "evaluation": provenance.SourceType.DATASET_METADATA,
            "pop_missing_pct": provenance.SourceType.DATA_QUALITY_FLAG,
        }
        for key, source_type in expected.items():
            with self.subTest(key=key):
                item = provenance.get_provenance(key)
                self.assertIs(item.source_type, source_type)

    def test_column_provenance(self) -> None:
        self.assertIs(
            provenance.provenance_for_column("model_comparison_random", "rmse").source_type,
            provenance.SourceType.SAVED_METRIC,
        )
        self.assertIs(
            provenance.provenance_for_column("groupkfold_summary", "rmse_mean").source_type,
            provenance.SourceType.SAVED_METRIC,
        )
        self.assertIs(
            provenance.provenance_for_column("city_ml_integration", "driver_transfer").source_type,
            provenance.SourceType.STATIC_SHAP,
        )
        self.assertIs(
            provenance.provenance_for_column("gis_city_master", "geometry").source_type,
            provenance.SourceType.GIS_VALUE,
        )
        self.assertIs(
            provenance.provenance_for_column("countries_basemap", "geometry").source_type,
            provenance.SourceType.GIS_VALUE,
        )
        saved = provenance.provenance_for_column(
            "saved_pipeline_citymean_check", "direct_xgboost_group_citymean_c"
        )
        self.assertIs(saved.source_type, provenance.SourceType.DIRECT_PREDICTION)
        self.assertEqual(saved.artifact, "outputs/predictions/saved_pipeline_citymean_check.csv")
        self.assertEqual(saved.column, "direct_xgboost_group_citymean_c")
        oof = provenance.provenance_for_column("saved_pipeline_citymean_check", "oof_pred_mean_c")
        self.assertIs(oof.source_type, provenance.SourceType.OOF_PREDICTION)
        self.assertIsNot(saved.source_type, oof.source_type)
        self.assertIs(
            provenance.provenance_for_column("city_predictions", "pred_mean_oof_c").source_type,
            provenance.SourceType.OOF_PREDICTION,
        )

    def test_direct_and_oof_are_never_conflated(self) -> None:
        direct = provenance.get_provenance("direct_xgboost_group_citymean_c")
        oof = provenance.get_provenance("oof_pred_mean_c")
        self.assertIsNot(direct.source_type, oof.source_type)
        self.assertEqual(direct.source_type.value, "direct_prediction")
        self.assertEqual(oof.source_type.value, "oof_prediction")
        self.assertTrue(direct.caveats)
        self.assertTrue(any("never" in caveat.lower() for caveat in direct.caveats))
        self.assertEqual(direct.caveats, oof.caveats)
        self.assertIn("Direct", provenance.DIRECT_VS_OOF_CAVEAT)
        self.assertIn("GroupKFold", provenance.DIRECT_VS_OOF_CAVEAT)
        self.assertIn("never", provenance.DIRECT_VS_OOF_CAVEAT.lower())

    def test_dynamic_provenance_helpers(self) -> None:
        pred = provenance.dynamic_prediction_provenance("xgboost_group", city_label="Bangkok")
        self.assertIs(pred.source_type, provenance.SourceType.DIRECT_PREDICTION)
        self.assertIn("xgboost_group.joblib", pred.artifact or "")
        self.assertIn("Bangkok", pred.description)
        self.assertTrue(pred.caveats)

        shap = provenance.dynamic_shap_provenance("xgboost_group", "tree", city_label="Bangkok")
        self.assertIs(shap.source_type, provenance.SourceType.DYNAMIC_SHAP)
        self.assertIn("xgboost_group", shap.label)
        self.assertTrue(any("causal" in c.lower() for c in shap.caveats))

        ai = provenance.deterministic_ai_provenance("xgboost_group")
        self.assertIs(ai.source_type, provenance.SourceType.DETERMINISTIC_AI_EXPLANATION)
        self.assertTrue(any("24" in c and "6" in c and "relative" in c for c in ai.caveats))

        cohort = provenance.reference_cohort_provenance()
        self.assertIs(cohort.source_type, provenance.SourceType.REFERENCE_COHORT)
        self.assertIn("saved_pipeline_citymean_check.csv", cohort.artifact or "")
        self.assertTrue(any("relative context only" in c for c in cohort.caveats))

    def test_caveat_constants(self) -> None:
        self.assertIn("land surface temperature", provenance.LST_CAVEAT.lower())
        self.assertIn("not air temperature", provenance.LST_CAVEAT.lower())
        self.assertIn("city-level", provenance.CITY_LEVEL_CAVEAT.lower())
        self.assertIn("not pixel-level", provenance.CITY_LEVEL_CAVEAT.lower())
        self.assertIn("causal", provenance.SHAP_NON_CAUSAL_CAVEAT.lower())
        self.assertIn("24", provenance.COHORT_CAVEAT)
        self.assertIn("6 unseen", provenance.COHORT_CAVEAT)
        self.assertIn("relative context only", provenance.COHORT_CAVEAT)
        self.assertIn("not an independent validation benchmark", provenance.COHORT_CAVEAT)
        self.assertIn("Ollama", provenance.OLLAMA_DISABLED_STATEMENT)
        self.assertIn("disabled", provenance.OLLAMA_DISABLED_STATEMENT.lower())
        self.assertIn("no pixel", provenance.GIS_CAVEAT.lower())
        self.assertIn("GHSL", provenance.GHSL_UNIT_CAVEAT)
        self.assertIn("not a 0-1 fraction", provenance.GHSL_UNIT_CAVEAT)
        self.assertIn("not an official heat-risk", provenance.RANKING_NOT_RISK_CAVEAT)

    def test_unknown_keys_never_invent_provenance(self) -> None:
        with self.assertRaises(KeyError):
            provenance.get_provenance("definitely_not_registered")
        with self.assertRaises(KeyError):
            provenance.provenance_for_column("city_ml_integration", "definitely_not_a_column")
        with self.assertRaises(KeyError):
            provenance.provenance_for_column("not_a_table", "lst_mean")
        with self.assertRaises(KeyError):
            provenance.provenance_for_column("city_ml_integration", "not_a_column", fallback_to_base=False)

    def test_table_registry_covers_every_registered_table_and_column(self) -> None:
        self.assertEqual(tuple(self.snapshot), provenance.PROVENANCE_TABLES)
        self.assertEqual(len(self.snapshot), 19)
        for table, columns in self.snapshot.items():
            self.assertGreater(len(columns), 0, table)
            for column, entry in columns.items():
                with self.subTest(table=table, column=column):
                    self.assertIn("source_type", entry)
                    resolved = provenance.provenance_for_column(table, column)
                    self.assertEqual(resolved.source_type.value, entry["source_type"])
        self.assertIn("lst_group", self.snapshot["gis_city_spatial_analysis"])
        self.assertIn("direct_xgboost_group_citymean_c", self.snapshot["saved_pipeline_citymean_check"])

    def test_provenance_to_dict_shape(self) -> None:
        payload = provenance.get_provenance("lst_mean").to_dict()
        for key in ("key", "source_type", "label", "description", "artifact", "column", "caveats"):
            self.assertIn(key, payload)
        self.assertEqual(payload["source_type"], "observed")
        self.assertIn("land surface temperature", " ".join(payload["caveats"]).lower())


# ---------------------------------------------------------------------------
# Data service
# ---------------------------------------------------------------------------
class DataServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._real_cities = data_service.load_cities()
        cls._real_cleaned = None

    def tearDown(self) -> None:
        data_service.clear_data_cache()

    def test_real_export_contracts(self) -> None:
        cities = data_service.load_cities()
        self.assertEqual(cities.shape, (30, 45))
        self.assertEqual(int(cities["City"].nunique()), 30)
        self.assertEqual(list(cities["City"]), sorted(cities["City"].tolist()))
        self.assertEqual(data_service.load_city_aggregates().shape, (30, 22))
        self.assertEqual(data_service.load_city_predictions().shape, (30, 25))
        self.assertEqual(data_service.load_saved_pipeline_check().shape, (30, 7))
        self.assertEqual(data_service.load_city_residuals().shape, (30, 10))
        oof = data_service.load_oof()
        self.assertEqual(list(oof.columns), list(data_service.OOF_REQUIRED_COLUMNS))
        self.assertEqual(len(oof), 85573)
        self.assertEqual(len(data_service.load_folds()), 20)
        self.assertEqual(data_service.load_group_summary().shape, (4, 8))
        self.assertEqual(data_service.load_model_comparison("random").shape[0], 4)
        self.assertEqual(data_service.load_model_comparison("group").shape[0], 4)
        self.assertEqual(data_service.load_shap_long().shape, (420, 5))
        self.assertEqual(data_service.load_shap_global().shape[0], len(config.MODEL_FEATURES))
        self.assertEqual(data_service.load_shap_model_comparison().shape[0], 21)
        local_cases, unseen_case = data_service.load_local_cases()
        self.assertIsInstance(local_cases, pd.DataFrame)
        self.assertIsInstance(unseen_case, pd.DataFrame)
        self.assertGreater(len(data_service.load_eda_correlations()), 0)
        self.assertGreater(len(data_service.load_eda_feature_summary()), 0)
        self.assertEqual(data_service.load_city_locations().shape[0], 30)

        cleaned = data_service.load_cleaned_data(ROOT)
        self.assertEqual(len(cleaned), 85575)
        self.assertEqual(len(cleaned.columns), 15)
        self.assertEqual(list(cleaned.columns), list(data_service.CLEANED_REQUIRED_COLUMNS))

        with self.assertRaises(data_service.DataServiceError):
            data_service.load_model_comparison("does_not_exist")

    def test_real_metadata_contracts(self) -> None:
        integration = data_service.load_integration_metadata()
        self.assertEqual(set(integration["shap_base_value_c"]), {"random", "transfer"})
        self.assertEqual(integration["cities"], 30)
        model_meta = data_service.load_model_metadata()
        self.assertEqual(model_meta["seed"], 42)
        self.assertEqual(model_meta["rows"], 85573)
        self.assertEqual(set(model_meta["features"]), set(config.MODEL_FEATURES))
        self.assertEqual(model_meta["target"], "LST")
        self.assertEqual(model_meta["selected_transfer_model"], "xgboost")
        shap_meta = data_service.load_shap_metadata()
        self.assertEqual(shap_meta["global_sample_rows"], 3000)
        self.assertEqual(shap_meta["comparison_sample_rows"], 600)
        summary = data_service.load_prediction_summary()
        self.assertTrue(summary["target"].startswith("LST"))
        self.assertIn("not air temperature", summary["target"])
        self.assertEqual(summary["n_cities"], 30)
        report = data_service.load_gis_validation_report()
        self.assertIn("ok", report)

    def test_real_loaders_return_defensive_copies(self) -> None:
        first_cities = data_service.load_cities()
        first_cities.loc[0, "City"] = "MUTATED"
        first_cities.loc[0, "lst_mean"] = -999.0
        second_cities = data_service.load_cities()
        self.assertNotEqual(second_cities.loc[0, "City"], "MUTATED")
        self.assertNotEqual(float(second_cities.loc[0, "lst_mean"]), -999.0)
        self.assertEqual(data_service.load_cities().shape, (30, 45))

        first_meta = data_service.load_integration_metadata()
        original_slope = first_meta["calibration"]["slope"]
        first_meta["calibration"]["slope"] = 999.0
        first_meta["cities"] = -1
        second_meta = data_service.load_integration_metadata()
        self.assertEqual(second_meta["calibration"]["slope"], original_slope)
        self.assertEqual(second_meta["cities"], 30)

        first_shap = data_service.load_shap_long()
        first_shap.loc[0, "mean_abs_shap"] = -123.0
        second_shap = data_service.load_shap_long()
        self.assertGreaterEqual(float(second_shap.loc[0, "mean_abs_shap"]), 0.0)

        check = data_service.load_saved_pipeline_check()
        check.loc[0, "direct_xgboost_group_citymean_c"] = -999.0
        self.assertNotEqual(float(data_service.load_saved_pipeline_check().loc[0, "direct_xgboost_group_citymean_c"]), -999.0)

    def test_city_features_exclude_target_and_match_values(self) -> None:
        features = data_service.load_city_features()
        self.assertEqual(features.shape, (30, 8))
        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        lowered = {column.lower() for column in features.columns}
        self.assertNotIn("lst", lowered)
        self.assertFalse(any(column.startswith("lst_") for column in lowered))
        self.assertNotIn("City", config.MODEL_FEATURES)

        values = data_service.city_feature_values("Bangkok")
        self.assertEqual(set(values), set(config.MODEL_FEATURES))
        self.assertTrue(all(isinstance(value, float) for value in values.values()))
        self.assertAlmostEqual(values["NDVI"], 0.2, places=1)
        row = data_service.city_row("Bangkok")
        self.assertEqual(str(row["City"]), "Bangkok")
        self.assertAlmostEqual(float(row["ndvi_mean"]), values["NDVI"])
        self.assertNotIn("LST", values)
        self.assertNotIn("lst_mean", values)
        with self.assertRaises(data_service.DataServiceError):
            data_service.city_feature_values("Atlantis")

        shap = data_service.city_shap("Bangkok", "transfer")
        self.assertEqual(len(shap), 7)
        self.assertEqual(set(shap["feature"]), set(config.MODEL_FEATURES))
        self.assertTrue(shap["mean_abs_shap"].ge(0).all())

    def test_synthetic_city_table_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "outputs" / "ml_results" / "city_ml_integration.csv"

            # Valid synthetic fixture: a modified marker proves the temp root is used.
            frame = self._real_cities.copy(deep=True)
            frame.loc[0, "City"] = "Synthetic City"
            _write_csv(target, frame)
            loaded = data_service.load_cities(root)
            self.assertIn("Synthetic City", set(loaded["City"]))
            self.assertEqual(len(loaded), 30)

            bad_cases = {}
            missing_col = frame.drop(columns=["driver_transfer"])
            bad_cases["missing column"] = (missing_col, "missing required column")
            bad_cases["too few rows"] = (frame.iloc[:29], "30 rows")
            dup = frame.copy()
            dup.loc[1, "City"] = dup.loc[0, "City"]
            bad_cases["duplicate city"] = (dup, "30 unique cities")
            blank = frame.copy()
            blank.loc[0, "City"] = "   "
            bad_cases["blank city"] = (blank, "empty City")
            bad_lat = frame.copy()
            bad_lat.loc[0, "latitude"] = 123.0
            bad_cases["bad latitude"] = (bad_lat, "coordinates outside valid bounds")
            non_numeric = frame.copy()
            non_numeric["lst_mean"] = non_numeric["lst_mean"].astype(object)
            non_numeric.loc[0, "lst_mean"] = "not-a-number"
            bad_cases["non-numeric lst"] = (non_numeric, "non-numeric/missing/infinite")

            for label, (bad_frame, expected) in bad_cases.items():
                with self.subTest(case=label):
                    _write_csv(target, bad_frame)
                    data_service.clear_data_cache()
                    with self.assertRaises(data_service.DataServiceError) as ctx:
                        data_service.load_cities(root)
                    self.assertIn(expected, str(ctx.exception))

            target.unlink()
            data_service.clear_data_cache()
            with self.assertRaises(config.MissingAssetError):
                data_service.load_cities(root)

    def test_synthetic_cleaned_table_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "data" / "processed" / "urban_heat_cleaned.csv"
            _write_csv(target, _cleaned_rows(3))
            frame = data_service.load_cleaned_data(root)
            self.assertEqual(len(frame), 3)
            self.assertTrue(pd.isna(frame.loc[0, "Pop_Density"]))
            self.assertEqual(int(frame.loc[0, "Pop_Density_missing"]), 1)

            # Missing required column
            _write_csv(target, _cleaned_rows(3).drop(columns=["LST_below_zero"]))
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_cleaned_data(root)
            self.assertIn("missing required column", str(ctx.exception))

            # Invalid flag encoding
            bad_flags = _cleaned_rows(3)
            bad_flags.loc[1, "Pop_Density_missing"] = 2
            _write_csv(target, bad_flags)
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_cleaned_data(root)
            self.assertIn("flag column", str(ctx.exception))

            # Non-numeric predictor
            bad_numeric = _cleaned_rows(3)
            bad_numeric["NDVI"] = bad_numeric["NDVI"].astype(object)
            bad_numeric.loc[0, "NDVI"] = "wet"
            _write_csv(target, bad_numeric)
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_cleaned_data(root)
            self.assertIn("must be numeric", str(ctx.exception))

    def test_synthetic_metadata_validation_and_copies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "outputs" / "ml_results" / "integration_metadata.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "rows": 10,
                "cities": 30,
                "calibration": {"slope": 0.5},
                "moran": {"moran_i": 0.1},
                "shap_base_value_c": {"xgboost": 35.0},
                "additivity_max_error_c": {"xgboost": 1e-6},
                "driver_agreement_count": 26,
                "qgis_project": True,
            }
            target.write_text(json.dumps(payload), encoding="utf-8")
            loaded = data_service.load_integration_metadata(root)
            self.assertEqual(loaded["rows"], 10)
            loaded["calibration"]["slope"] = 123.0
            self.assertEqual(data_service.load_integration_metadata(root)["calibration"]["slope"], 0.5)

            incomplete = dict(payload)
            incomplete.pop("calibration")
            target.write_text(json.dumps(incomplete), encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_integration_metadata(root)
            self.assertIn("missing required key", str(ctx.exception))

            target.write_text("{not valid json", encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_integration_metadata(root)
            self.assertIn("Could not parse", str(ctx.exception))

            target.write_text("[]", encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_integration_metadata(root)
            self.assertIn("JSON object", str(ctx.exception))

            # A model metadata fixture missing required keys also fails loudly.
            model_target = root / "outputs" / "ml_results" / "model_metadata.json"
            model_target.write_text("{}", encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_model_metadata(root)
            self.assertIn("missing required key", str(ctx.exception))

    def test_synthetic_geojson_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "outputs" / "maps" / "city_ml_integration.geojson"
            target.parent.mkdir(parents=True, exist_ok=True)
            names = [f"Synthetic City {i:02d}" for i in range(30)]
            target.write_text(json.dumps(_geojson_payload(names)), encoding="utf-8")
            loaded = data_service.load_geojson(root)
            self.assertEqual(len(loaded["features"]), 30)
            loaded["features"].clear()
            self.assertEqual(len(data_service.load_geojson(root)["features"]), 30)

            bad = _geojson_payload(names)
            bad["features"][1]["properties"]["City"] = names[0]
            target.write_text(json.dumps(bad), encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_geojson(root)
            self.assertIn("duplicate City", str(ctx.exception))

            bad = _geojson_payload(names)
            bad["features"][0]["properties"].pop("City")
            target.write_text(json.dumps(bad), encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_geojson(root)
            self.assertIn("missing City", str(ctx.exception))

            bad = _geojson_payload(names)
            bad["features"][0]["geometry"]["type"] = "Polygon"
            target.write_text(json.dumps(bad), encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_geojson(root)
            self.assertIn("Point", str(ctx.exception))

            bad = _geojson_payload(names[:29])
            target.write_text(json.dumps(bad), encoding="utf-8")
            data_service.clear_data_cache()
            with self.assertRaises(data_service.DataServiceError) as ctx:
                data_service.load_geojson(root)
            self.assertIn("30 city features", str(ctx.exception))


# ---------------------------------------------------------------------------
# Prediction service
# ---------------------------------------------------------------------------
class PredictionServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bangkok_values = data_service.city_feature_values("Bangkok")

    def test_model_catalog_and_resolution(self) -> None:
        catalog = prediction_service.model_catalog()
        self.assertEqual(catalog["recommended_model"], "xgboost_group")
        self.assertEqual(catalog["selected_transfer_model"], "xgboost")
        self.assertEqual(catalog["random_best_model"], "random_forest")
        self.assertFalse(catalog["ollama_enabled"])
        self.assertEqual(catalog["seed"], 42)
        self.assertEqual(
            catalog["available_models"],
            ["dummy_random", "linear_random", "random_forest_random", "xgboost_group", "xgboost_random"],
        )
        self.assertEqual(
            catalog["explainable_models"],
            ["linear_random", "random_forest_random", "xgboost_group", "xgboost_random"],
        )
        self.assertEqual(catalog["cohort"]["in_sample_cities"], 24)
        self.assertEqual(catalog["cohort"]["unseen_cities"], 6)
        self.assertEqual(
            catalog["cohort"]["unseen_city_names"],
            ["Istanbul", "Jakarta", "Manila", "Moscow", "Riyadh", "Sydney"],
        )
        self.assertTrue(all(entry["exists"] for entry in catalog["model_files"].values()))

        self.assertEqual(prediction_service.resolve_model(None), "xgboost_group")
        self.assertEqual(prediction_service.resolve_model("xgboost"), "xgboost_group")
        self.assertEqual(prediction_service.resolve_model("xgboost_group"), "xgboost_group")
        self.assertEqual(prediction_service.resolve_model("random_forest"), "random_forest_random")
        self.assertEqual(prediction_service.resolve_model("linear"), "linear_random")
        self.assertEqual(prediction_service.resolve_model("dummy"), "dummy_random")
        with self.assertRaises(Exception):
            prediction_service.resolve_model("not_a_model")

    def test_predict_single_success_and_provenance(self) -> None:
        values = dict(self.bangkok_values)
        snapshot = copy.deepcopy(values)
        envelope = prediction_service.predict_single("Bangkok", values, model="xgboost_group")
        self.assertTrue(envelope["ok"])
        self.assertIsNone(envelope["error"])
        self.assertEqual(values, snapshot)
        data = envelope["data"]
        self.assertEqual(data["City"], "Bangkok")
        self.assertEqual(data["model"], "xgboost_group")
        self.assertAlmostEqual(data["lst_pred_c"], 39.563, places=2)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["pop_density_missing"], 0)
        self.assertEqual(data["albedo_clipped"], 0)
        for feature in config.MODEL_FEATURES:
            self.assertIn(feature, data)
        prov = envelope["provenance"]
        self.assertEqual(prov["source_type"], "direct_prediction")
        self.assertIsInstance(prov["caveats"], list)
        self.assertTrue(prov["caveats"])

        # Default model resolves to the selected transfer model.
        default_env = prediction_service.predict_single("Bangkok", values)
        self.assertTrue(default_env["ok"])
        self.assertEqual(default_env["data"]["model"], "xgboost_group")
        self.assertAlmostEqual(default_env["data"]["lst_pred_c"], data["lst_pred_c"], places=6)

        # City-mean helper uses the same seven observed city predictors and gives
        # the same direct prediction.
        city_env = prediction_service.predict_city_mean("Bangkok", model="xgboost_group")
        self.assertTrue(city_env["ok"])
        self.assertAlmostEqual(city_env["data"]["lst_pred_c"], data["lst_pred_c"], places=6)
        self.assertEqual(city_env["provenance"]["source_type"], "direct_prediction")
        self.assertEqual(city_env["warnings"], [])

        # All five saved pipelines are loadable through the adapter.
        for model in prediction_service.model_catalog()["available_models"]:
            with self.subTest(model=model):
                env = prediction_service.predict_single("Bangkok", values, model=model)
                self.assertTrue(env["ok"], env["error"])
                self.assertEqual(env["provenance"]["source_type"], "direct_prediction")

    def test_predict_single_cleaning_warnings(self) -> None:
        dirty = dict(self.bangkok_values)
        dirty["Pop_Density"] = -200.0
        dirty["Albedo"] = 1.4
        envelope = prediction_service.predict_single("Bangkok", dirty, model="xgboost_group")
        self.assertTrue(envelope["ok"], envelope["error"])
        self.assertEqual(len(envelope["warnings"]), 2)
        self.assertTrue(any("GHSL" in warning and "-200" in warning for warning in envelope["warnings"]))
        self.assertTrue(any("Albedo" in warning and "clipped" in warning for warning in envelope["warnings"]))
        self.assertEqual(envelope["data"]["pop_density_missing"], 1)
        self.assertEqual(envelope["data"]["albedo_clipped"], 1)
        self.assertEqual(envelope["data"]["status"], "ok")

    def test_predict_single_structured_errors(self) -> None:
        missing = prediction_service.predict_single("Test", {"NDVI": 0.2}, model="xgboost_group")
        self.assertFalse(missing["ok"])
        self.assertIsNone(missing["data"])
        self.assertIsNone(missing["provenance"])
        self.assertEqual(missing["error"]["type"], "validation_error")
        self.assertEqual(missing["error"]["operation"], "predict_single")
        self.assertIn("Missing required predictor", missing["error"]["message"])
        self.assertIn("context", missing["error"])

        unknown = prediction_service.predict_single("Test", self.bangkok_values, model="not_a_model")
        self.assertFalse(unknown["ok"])
        self.assertEqual(unknown["error"]["type"], "model_load_error")
        self.assertIsNone(unknown["data"])

        # Even unexpected inputs never raise out of the adapter: they are
        # returned as a structured envelope with an error block.
        weird = dict(self.bangkok_values)
        weird["NDVI"] = "not-a-number"
        mixed = prediction_service.predict_single("Test", weird, model="xgboost_group")
        self.assertIn("ok", mixed)
        self.assertIn("error", mixed)
        self.assertIn("provenance", mixed)
        if not mixed["ok"]:
            self.assertIsNotNone(mixed["error"])
            self.assertTrue(mixed["error"]["type"])
        self.assertIsInstance(mixed.get("warnings", []), list)

    def test_predict_single_missing_assets_in_empty_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            envelope = prediction_service.predict_single(
                "Test", SAMPLE_VALUES, model="xgboost_group", project_root=tmp
            )
            self.assertFalse(envelope["ok"])
            self.assertIsNone(envelope["data"])
            self.assertIsNone(envelope["provenance"])
            self.assertIn(
                envelope["error"]["type"],
                {"missing_asset_error", "model_load_error", "path_resolution_error", "prediction_error"},
            )
            self.assertTrue(envelope["error"]["message"])

    def test_predict_batch_no_input_mutation_and_flags(self) -> None:
        frame = pd.DataFrame(
            [
                {"City": "Bangkok", **self.bangkok_values},
                {"City": "Second City", **{**self.bangkok_values, "Pop_Density": -200.0, "NDVI": float("nan")}},
            ]
        )
        before = frame.copy(deep=True)
        envelope = prediction_service.predict_batch(frame, model="xgboost_group")
        self.assertTrue(envelope["ok"], envelope["error"])
        self.assertTrue(frame.equals(before))
        self.assertEqual(list(frame.columns), list(before.columns))
        data = envelope["data"]
        self.assertEqual(data["row_count"], 2)
        self.assertEqual(len(data["frame"]), 2)
        self.assertEqual(data["models"], ["xgboost_group"])
        self.assertEqual(data["cities"], ["Bangkok", "Second City"])
        self.assertEqual(data["flag_summary"]["pop_density_missing"], 1)
        self.assertEqual(data["flag_summary"]["albedo_clipped"], 0)
        self.assertEqual(list(data["frame"]["City"]), ["Bangkok", "Second City"])
        self.assertEqual(envelope["provenance"]["source_type"], "direct_prediction")
        self.assertAlmostEqual(float(data["frame"].loc[0, "lst_pred_c"]), 39.563, places=2)

        # A non-mutating comparison across every model.
        compare = prediction_service.compare_models(frame.head(1))
        self.assertTrue(compare["ok"], compare["error"])
        self.assertEqual(compare["data"]["row_count"], 5)
        self.assertEqual(
            compare["data"]["models"],
            ["dummy_random", "linear_random", "random_forest_random", "xgboost_group", "xgboost_random"],
        )
        self.assertEqual(len(compare["data"]["frame"]), 5)
        self.assertTrue(frame.equals(before))

        # Missing predictor columns fail loudly through the envelope.
        bad = prediction_service.predict_batch(pd.DataFrame([{"City": "Bangkok", "NDVI": 0.2}]))
        self.assertFalse(bad["ok"])
        self.assertIsNone(bad["data"])
        self.assertEqual(bad["error"]["type"], "validation_error")


# ---------------------------------------------------------------------------
# Explanation service
# ---------------------------------------------------------------------------
class ExplanationServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bangkok_values = data_service.city_feature_values("Bangkok")

    def test_capabilities_are_deterministic_only(self) -> None:
        caps = explanation_service.capabilities()
        self.assertTrue(caps["deterministic_only"])
        self.assertFalse(caps["ollama_enabled"])
        self.assertFalse(caps["llm_used"])
        self.assertEqual(
            caps["explainable_models"],
            ["linear_random", "random_forest_random", "xgboost_group", "xgboost_random"],
        )
        self.assertEqual(caps["unsupported_models"], ["dummy_random"])
        self.assertAlmostEqual(caps["reconciliation_tolerance_c"], 1e-6)
        self.assertIn("AIInsightsEngine", caps["narrative_source"])
        self.assertIn("Ollama", caps["governance_statement"])
        self.assertEqual(set(caps["feature_units"]), set(config.MODEL_FEATURES))
        for feature in config.MODEL_FEATURES:
            self.assertTrue(
                caps["feature_units"][feature].startswith(units.unit_for(feature)),
                (feature, caps["feature_units"][feature], units.unit_for(feature)),
            )
        self.assertIn("land surface temperature", caps["disclosure"].lower())
        self.assertIn("not causal", caps["disclosure"].lower())
        self.assertEqual(
            caps["reference_cohort_column"], "direct_xgboost_group_citymean_c"
        )
        self.assertTrue(caps["reference_cohort_path"].endswith("saved_pipeline_citymean_check.csv"))
        self.assertTrue(all(entry["exists"] for entry in caps["saved_model_files"].values()))

    def test_explain_single_success_contract(self) -> None:
        values = dict(self.bangkok_values)
        snapshot = copy.deepcopy(values)
        envelope = explanation_service.explain_single("Bangkok", values, model="xgboost_group")
        self.assertTrue(envelope["ok"], envelope["error"])
        self.assertIsNone(envelope["error"])
        self.assertEqual(values, snapshot)
        data = envelope["data"]

        prediction = data["prediction"]
        explanation = data["explanation"]
        insight = data["insight"]
        self.assertEqual(data["city"], "Bangkok")
        self.assertEqual(data["model"], "xgboost_group")
        self.assertAlmostEqual(prediction["lst_pred_c"], 39.563, places=2)
        self.assertAlmostEqual(explanation["lst_pred_c"], prediction["lst_pred_c"], places=6)
        self.assertAlmostEqual(insight["predicted_lst_c"], prediction["lst_pred_c"], places=6)
        self.assertEqual(explanation["model"], prediction["model"])
        self.assertEqual(explanation["City"], prediction["City"])

        # Contributions: every model feature, finite signed values, °C scale.
        contributions = data["contributions"]
        self.assertEqual(set(contributions), set(config.MODEL_FEATURES))
        for feature, value in contributions.items():
            self.assertIsInstance(value, float, feature)
            self.assertTrue(np.isfinite(value), feature)
        self.assertIsInstance(data["feature_contributions"], list)
        self.assertEqual(len(data["feature_contributions"]), len(config.MODEL_FEATURES))
        self.assertEqual(
            {row["feature"] for row in data["feature_contributions"]},
            set(config.MODEL_FEATURES),
        )
        self.assertIn("base_value_c", explanation)
        self.assertIn("reconstructed_pred_c", explanation)

        # Deterministic summary / recommendations / limitations.
        self.assertIsInstance(data["summary"], str)
        self.assertIn("Bangkok", data["summary"])
        self.assertIn("land surface temperature", data["summary"].lower())
        self.assertIn("°C", data["summary"])
        self.assertIsInstance(data["recommendations"], list)
        self.assertGreater(len(data["recommendations"]), 0)
        for item in data["recommendations"]:
            self.assertIn("title", item)
            self.assertIn("recommendation_id", item)
        self.assertIsInstance(data["model_limitations"], list)
        self.assertGreater(len(data["model_limitations"]), 0)
        self.assertIsNotNone(data["temperature_comparison"])
        self.assertIn("comparison_dataset", data["temperature_comparison"])
        self.assertIn("30-city", str(data["temperature_comparison"]))
        self.assertIsInstance(data["temperature_category"], str)

        # Provenance separates prediction, SHAP and deterministic insight.
        prov = envelope["provenance"]
        self.assertEqual(set(prov), {"prediction", "shap", "insight"})
        self.assertEqual(prov["prediction"]["source_type"], "direct_prediction")
        self.assertEqual(prov["shap"]["source_type"], "dynamic_shap")
        self.assertEqual(prov["insight"]["source_type"], "deterministic_ai_explanation")
        for part in prov.values():
            self.assertTrue(part["caveats"])

    def test_explain_single_linear_and_random_forest(self) -> None:
        for model in ("linear_random", "random_forest_random", "xgboost_random"):
            with self.subTest(model=model):
                envelope = explanation_service.explain_single(
                    "Bangkok", self.bangkok_values, model=model
                )
                self.assertTrue(envelope["ok"], envelope["error"])
                data = envelope["data"]
                self.assertEqual(data["model"], model)
                self.assertAlmostEqual(
                    data["explanation"]["lst_pred_c"], data["prediction"]["lst_pred_c"], places=5
                )
                self.assertEqual(set(data["contributions"]), set(config.MODEL_FEATURES))

    def test_explain_single_dummy_model_is_cleanly_unsupported(self) -> None:
        envelope = explanation_service.explain_single(
            "Bangkok", self.bangkok_values, model="dummy_random"
        )
        self.assertFalse(envelope["ok"])
        self.assertIsNone(envelope["data"])
        self.assertIsNone(envelope["provenance"])
        error = envelope["error"]
        self.assertEqual(error["type"], "unsupported_model_error")
        self.assertEqual(error["stage"], "explanation")
        self.assertEqual(error["operation"], "explain_single")
        self.assertIn("dummy", error["message"].lower())

    def test_explain_single_prediction_errors_propagate(self) -> None:
        envelope = explanation_service.explain_single(
            "Bangkok", {"NDVI": 0.2}, model="xgboost_group"
        )
        self.assertFalse(envelope["ok"])
        self.assertIsNone(envelope["data"])
        self.assertEqual(envelope["error"]["stage"], "prediction")
        self.assertEqual(envelope["error"]["type"], "validation_error")

    def test_explain_single_reconciliation_error(self) -> None:
        fake_engine = mock.Mock()
        fake_engine.explain_single.return_value = {
            "City": "Bangkok",
            "model": "xgboost_group",
            "lst_pred_c": 999.0,
            "contributions": {feature: 0.0 for feature in config.MODEL_FEATURES},
        }
        with mock.patch.object(explanation_service, "_get_shap_engine", return_value=fake_engine):
            envelope = explanation_service.explain_single(
                "Bangkok", self.bangkok_values, model="xgboost_group"
            )
        self.assertFalse(envelope["ok"])
        self.assertIsNone(envelope["data"])
        self.assertIsNone(envelope["provenance"])
        self.assertEqual(envelope["error"]["type"], "reconciliation_error")
        self.assertEqual(envelope["error"]["exception"], "ExplanationReconciliationError")
        self.assertEqual(envelope["error"]["stage"], "explanation")
        self.assertIn("disagree", envelope["error"]["message"].lower())

    def test_explain_single_reconciliation_model_mismatch(self) -> None:
        fake_engine = mock.Mock()
        fake_engine.explain_single.return_value = {
            "City": "Bangkok",
            "model": "xgboost_random",
            "lst_pred_c": 32.957,
            "contributions": {feature: 0.0 for feature in config.MODEL_FEATURES},
        }
        with mock.patch.object(explanation_service, "_get_shap_engine", return_value=fake_engine):
            envelope = explanation_service.explain_single(
                "Bangkok", self.bangkok_values, model="xgboost_group"
            )
        self.assertFalse(envelope["ok"])
        self.assertEqual(envelope["error"]["type"], "reconciliation_error")
        self.assertIn("different models", envelope["error"]["message"].lower())

    def test_explain_single_city_mismatch(self) -> None:
        expected_pred = prediction_service.predict_single(
            "Bangkok", self.bangkok_values, model="xgboost_group"
        )["data"]["lst_pred_c"]
        fake_engine = mock.Mock()
        fake_engine.explain_single.return_value = {
            "City": "Not Bangkok",
            "model": "xgboost_group",
            "lst_pred_c": expected_pred,
            "contributions": {feature: 0.0 for feature in config.MODEL_FEATURES},
        }
        with mock.patch.object(explanation_service, "_get_shap_engine", return_value=fake_engine):
            envelope = explanation_service.explain_single(
                "Bangkok", self.bangkok_values, model="xgboost_group"
            )
        self.assertFalse(envelope["ok"])
        self.assertEqual(envelope["error"]["type"], "reconciliation_error")
        self.assertIn("City", envelope["error"]["message"])

    def test_explain_batch_success_and_errors(self) -> None:
        frame = pd.DataFrame(
            [
                {"City": "Bangkok", **self.bangkok_values},
                {"City": "Synthetic City", **self.bangkok_values},
            ]
        )
        before = frame.copy(deep=True)
        envelope = explanation_service.explain_batch(frame, model="xgboost_group")
        self.assertTrue(envelope["ok"], envelope["error"])
        self.assertTrue(frame.equals(before))
        data = envelope["data"]
        self.assertEqual(data["row_count"], 2)
        self.assertEqual(data["models"], ["xgboost_group"])
        self.assertIsInstance(data["predictions"], pd.DataFrame)
        self.assertEqual(len(data["predictions"]), 2)
        self.assertEqual(list(data["predictions"]["City"]), ["Bangkok", "Synthetic City"])
        self.assertEqual(len(data["explanations"]), 2)
        self.assertEqual(len(data["insights"]), 2)
        self.assertEqual(data["explanations"][0]["City"], "Bangkok")
        self.assertEqual(set(data["explanations"][0]["contributions"]), set(config.MODEL_FEATURES))
        prov = envelope["provenance"]
        self.assertEqual(set(prov), {"predictions", "shap", "insights"})
        self.assertIsInstance(prov["predictions"], list)
        self.assertGreaterEqual(len(prov["predictions"]), 1)
        self.assertEqual(prov["predictions"][0]["source_type"], "direct_prediction")
        self.assertEqual(prov["shap"][0]["source_type"], "dynamic_shap")
        self.assertEqual(prov["insights"][0]["source_type"], "deterministic_ai_explanation")
        self.assertEqual(prov["shap"][0]["source_type"], "dynamic_shap")
        self.assertEqual(prov["insights"][0]["source_type"], "deterministic_ai_explanation")

        bad_frame = explanation_service.explain_batch(pd.DataFrame([{"City": "Bangkok"}]))
        self.assertFalse(bad_frame["ok"])
        self.assertIsNone(bad_frame["data"])
        self.assertIsNotNone(bad_frame["error"])

        dummy = explanation_service.explain_batch(frame, model="dummy_random")
        self.assertFalse(dummy["ok"])
        self.assertEqual(dummy["error"]["type"], "unsupported_model_error")

        with tempfile.TemporaryDirectory() as tmp:
            missing = explanation_service.explain_single(
                "Bangkok", self.bangkok_values, model="xgboost_group", project_root=tmp
            )
            self.assertFalse(missing["ok"])
            self.assertIsNone(missing["data"])

    def test_ollama_is_never_imported_in_a_fresh_interpreter(self) -> None:
        script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "root = Path(sys.argv[1])\n"
            "sys.path.insert(0, str(root))\n"
            "from dashboard.services import explanation_service as es\n"
            "from dashboard.services import data_service as ds\n"
            "values = ds.city_feature_values('Bangkok')\n"
            "env = es.explain_single('Bangkok', values, model='xgboost_group')\n"
            "assert env['ok'], env['error']\n"
            "env2 = es.explain_single('Bangkok', values, model='dummy_random')\n"
            "assert env2['ok'] is False\n"
            "bad = sorted(\n"
            "    name for name in sys.modules\n"
            "    if name == 'ollama' or name.startswith('ollama.') or name == 'src.ollama_explainer'\n"
            "    or name.endswith('.ollama_explainer')\n"
            ")\n"
            "print(json.dumps({'ok': env['ok'], 'ollama_modules': bad}))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script, str(ROOT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=240,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"},
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        last_line = [line for line in completed.stdout.splitlines() if line.startswith("{")][-1]
        payload = json.loads(last_line)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["ollama_modules"], [])

    def test_dashboard_source_never_imports_an_llm_or_plotly(self) -> None:
        import ast

        dashboard = ROOT / "dashboard"
        files = (
            list((dashboard / "services").glob("*.py"))
            + list((dashboard / "views").glob("*.py"))
            + list((dashboard / "components").glob("*.py"))
            + [dashboard / "app.py", dashboard / "check_dashboard.py"]
        )
        forbidden = ("ollama", "langchain", "openai", "plotly", "anthropic")
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    root_module = name.split(".")[0].lower()
                    for token in forbidden:
                        self.assertNotEqual(
                            root_module,
                            token,
                            f"{path.name}:{node.lineno}: imports {name}",
                        )


# ---------------------------------------------------------------------------
# GIS service
# ---------------------------------------------------------------------------
GIS_AVAILABLE = bool(gis_service.capability_report().get("available"))


class GisServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.real_cities = sorted(data_service.load_cities()["City"].astype(str).tolist())
        cls.capability = gis_service.capability_report()

    def test_capability_report_shape(self) -> None:
        caps = self.capability
        self.assertIn("available", caps)
        self.assertIn("packages", caps)
        self.assertIn("errors", caps)
        self.assertEqual(caps["expected_epsg"], 4326)
        self.assertIn("city", caps["city_geometry_level"].lower())
        for package in ("geopandas", "pyproj", "shapely", "pyogrio", "fiona"):
            self.assertIn(package, caps["packages"])

    @unittest.skipUnless(GIS_AVAILABLE, "GIS dependencies (geopandas/pyproj) are not installed")
    def test_real_gis_layers_are_validated_read_only(self) -> None:
        paths = config.PROJECT_PATHS
        self.assertEqual(
            gis_service.list_layers(paths.cities_gpkg),
            ["city_master", "city_locations", "countries_basemap"],
        )
        with self.assertRaises(gis_service.GisDataError):
            gis_service.read_layer(paths.cities_gpkg, "not_a_layer", description="bad layer")

        master = gis_service.load_city_master()
        self.assertEqual(len(master), 30)
        self.assertEqual(master.crs.to_epsg(), 4326)
        self.assertEqual(set(master["City"].astype(str)), set(self.real_cities))
        self.assertEqual(set(master.geometry.geom_type.astype(str)), {"Point"})

        summary = gis_service.layer_summary(master)
        self.assertEqual(summary["row_count"], 30)
        self.assertEqual(summary["city_count"], 30)
        self.assertEqual(summary["epsg"], 4326)
        self.assertEqual(summary["geometry_types"], ["Point"])
        self.assertIn("city", summary["geometry_level"].lower())

        # Mutation safety: returned layers are defensive copies.
        master.loc[0, "City"] = "MUTATED"
        master.geometry = master.geometry.buffer(1.0)
        fresh = gis_service.load_city_master()
        self.assertNotIn("MUTATED", set(fresh["City"]))
        self.assertEqual(set(fresh.geometry.geom_type.astype(str)), {"Point"})

        locations = gis_service.load_city_locations()
        self.assertEqual(len(locations), 30)
        self.assertEqual(locations.crs.to_epsg(), 4326)
        self.assertEqual(set(locations["City"].astype(str)), set(self.real_cities))

        countries = gis_service.load_countries_basemap()
        self.assertEqual(len(countries), 177)
        self.assertEqual(countries.crs.to_epsg(), 4326)
        self.assertTrue(set(countries.geometry.geom_type.astype(str)).issubset({"MultiPolygon", "Polygon"}))

        predictions = gis_service.load_city_predictions_layer()
        self.assertEqual(len(predictions), 30)
        self.assertEqual(predictions.crs.to_epsg(), 4326)
        self.assertEqual(set(predictions["City"].astype(str)), set(self.real_cities))
        self.assertIn("pred_mean_oof_c", predictions.columns)

        spatial = gis_service.load_spatial_analysis_layer()
        self.assertEqual(len(spatial), 30)
        self.assertEqual(spatial.crs.to_epsg(), 4326)
        self.assertEqual(set(spatial["City"].astype(str)), set(self.real_cities))
        self.assertIn("lst_rank_hot", spatial.columns)

        legacy = gis_service.load_legacy_city_layer()
        self.assertEqual(len(legacy), 30)
        self.assertEqual(legacy.crs.to_epsg(), 4326)

        geojson = gis_service.load_city_geojson()
        self.assertEqual(len(geojson), 30)
        self.assertEqual(set(geojson["City"].astype(str)), set(self.real_cities))
        self.assertEqual(set(geojson.geometry.geom_type.astype(str)), {"Point"})
        self.assertEqual(geojson.crs.to_epsg(), 4326)

    @unittest.skipUnless(GIS_AVAILABLE, "GIS dependencies (geopandas/pyproj) are not installed")
    def test_expected_city_mismatch_is_rejected(self) -> None:
        with self.assertRaises(gis_service.GisDataError) as ctx:
            gis_service.load_city_master(expected_cities=self.real_cities[:-1] + ["Atlantis"])
        self.assertIn("City IDs differ", str(ctx.exception))
        self.assertIn("Atlantis", str(ctx.exception))

    @unittest.skipUnless(GIS_AVAILABLE, "GIS dependencies (geopandas/pyproj) are not installed")
    def test_synthetic_gis_fixture_validation(self) -> None:
        import geopandas as gpd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layer_path = root / "synthetic.gpkg"

            def frame(cities: list[str], *, crs: str = "EPSG:4326", extra: dict | None = None) -> "gpd.GeoDataFrame":
                rows = {
                    "City": cities,
                    "lst_mean": [30.0 + i for i in range(len(cities))],
                    "geometry": gpd.points_from_xy(range(len(cities)), range(len(cities))),
                }
                if extra:
                    rows.update(extra)
                return gpd.GeoDataFrame(rows, crs=crs)

            # Valid synthetic 30-city point layer.
            valid = frame(self.real_cities)
            valid.to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            loaded = gis_service.read_layer(
                layer_path,
                "cities",
                description="synthetic city layer",
                required_columns=("City", "lst_mean"),
                city_column="City",
                expected_cities=self.real_cities,
                geometry_types=("Point",),
            )
            self.assertEqual(len(loaded), 30)
            self.assertEqual(loaded.crs.to_epsg(), 4326)
            self.assertEqual(set(loaded["City"]), set(self.real_cities))
            self.assertEqual(list(gis_service.list_layers(layer_path)), ["cities"])

            # Missing required field
            layer_path.unlink()
            frame(self.real_cities).drop(columns=["lst_mean"]).to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            with self.assertRaises(gis_service.GisDataError) as ctx:
                gis_service.read_layer(
                    layer_path, "cities", description="synthetic city layer", required_columns=("City", "lst_mean")
                )
            self.assertIn("missing required field", str(ctx.exception))

            # Wrong CRS: never implicitly reprojected.
            layer_path.unlink()
            frame(self.real_cities, crs="EPSG:3857").to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            with self.assertRaises(gis_service.GisCrsError) as ctx:
                gis_service.read_layer(layer_path, "cities", description="synthetic city layer")
            self.assertIn("EPSG:3857", str(ctx.exception))
            self.assertIn("Refusing implicit reprojection", str(ctx.exception))

            # City ID mismatch and duplicate IDs.
            layer_path.unlink()
            swapped = list(self.real_cities)
            swapped[0] = "Atlantis"
            frame(swapped).to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            with self.assertRaises(gis_service.GisDataError) as ctx:
                gis_service.read_layer(
                    layer_path, "cities", description="synthetic city layer", expected_cities=self.real_cities
                )
            self.assertIn("City IDs differ", str(ctx.exception))

            layer_path.unlink()
            duplicated = list(self.real_cities)
            duplicated[1] = duplicated[0]
            frame(duplicated).to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            with self.assertRaises(gis_service.GisDataError) as ctx:
                gis_service.read_layer(layer_path, "cities", description="synthetic city layer")
            self.assertIn("duplicate City IDs", str(ctx.exception))

            # Wrong geometry type
            from shapely.geometry import Polygon

            layer_path.unlink()
            polygons = gpd.GeoDataFrame(
                {
                    "City": self.real_cities,
                    "geometry": [
                        Polygon([(i, 0), (i + 1, 0), (i + 1, 1), (i, 1), (i, 0)])
                        for i in range(30)
                    ],
                },
                crs="EPSG:4326",
            )
            polygons.to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            with self.assertRaises(gis_service.GisDataError) as ctx:
                gis_service.read_layer(
                    layer_path, "cities", description="synthetic city layer", geometry_types=("Point",)
                )
            self.assertIn("geometry type", str(ctx.exception))

            # Layer not found
            layer_path.unlink()
            frame(self.real_cities).to_file(layer_path, layer="cities", driver="GPKG")
            gis_service.clear_gis_cache()
            with self.assertRaises(gis_service.GisDataError) as ctx:
                gis_service.read_layer(layer_path, "missing_layer", description="synthetic city layer")
            self.assertIn("not found", str(ctx.exception))
        gis_service.clear_gis_cache()

    def test_missing_component_and_layer_files_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.gpkg"
            with self.assertRaises(config.MissingAssetError):
                gis_service.read_layer(missing, "cities", description="synthetic city layer")
            with self.assertRaises(config.MissingAssetError):
                gis_service.list_layers(missing)

    def test_lazy_dependency_error_is_structured(self) -> None:
        with mock.patch.object(
            gis_service,
            "_import_geopandas",
            side_effect=gis_service.GisDependencyError("geopandas is required for GIS layers"),
        ):
            with self.assertRaises(gis_service.GisDependencyError) as ctx:
                gis_service.read_layer(
                    config.PROJECT_PATHS.cities_gpkg, "city_master", description="city master"
                )
            self.assertIn("geopandas", str(ctx.exception))
            with self.assertRaises(gis_service.GisDependencyError):
                gis_service.list_layers(config.PROJECT_PATHS.cities_gpkg)
        self.assertTrue(issubclass(gis_service.GisDependencyError, gis_service.GisServiceError))
        self.assertTrue(issubclass(gis_service.GisCrsError, gis_service.GisServiceError))
        self.assertTrue(issubclass(gis_service.GisDataError, gis_service.GisServiceError))


if __name__ == "__main__":
    unittest.main(verbosity=2)
