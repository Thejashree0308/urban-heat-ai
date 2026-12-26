from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction_engine import (
    InputValidationError,
    ModelLoadError,
    ModelPredictionError,
    PredictionEngine,
    PredictionError,
)
from src.preprocessing import FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _RaisingPipeline:
    def predict(self, X):
        raise RuntimeError("simulated scoring failure")


class _NonFinitePipeline:
    def predict(self, X):
        return np.full(len(X), np.nan, dtype=float)


class PredictionEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = PredictionEngine(PROJECT_ROOT)

    def sample_values(self) -> dict:
        return {
            "NDVI": 0.20,
            "NDBI": -0.05,
            "MNDWI": -0.15,
            "Albedo": 0.18,
            "DEM": 100,
            "Pop_Density": 50.0,
            "Built_Fraction": 3000,
        }

    def two_city_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"City": "Alpha", **self.sample_values()},
                {
                    **self.sample_values(),
                    "City": "Beta",
                    "NDVI": 0.45,
                    "Pop_Density": 120.0,
                },
            ]
        )

    def metadata_payload(self) -> dict:
        return {
            "features": list(FEATURES),
            "target": "LST",
            "random_best_model": "random_forest",
            "selected_transfer_model": "xgboost",
        }

    def test_default_model_is_best_transfer_model_from_metadata(self) -> None:
        self.assertEqual(self.engine.model, "xgboost_group")
        self.assertEqual(
            self.engine.best_validated_models()["unseen_city"],
            "xgboost",
        )

    def test_saved_pipeline_feature_order(self) -> None:
        expected = [
            "NDVI",
            "NDBI",
            "MNDWI",
            "Albedo",
            "DEM",
            "Pop_Density",
            "Built_Fraction",
        ]
        self.assertEqual(self.engine.features, expected)

    def test_single_prediction_contains_city_model_and_feature_order(self) -> None:
        result = self.engine.predict_single("Test City", self.sample_values())
        self.assertEqual(result["City"], "Test City")
        self.assertEqual(result["model"], "xgboost_group")
        self.assertIsInstance(result["lst_pred_c"], float)

    def test_batch_prediction_preserves_city_identifiers(self) -> None:
        frame = pd.DataFrame(
            [
                {"City": "Alpha", **self.sample_values()},
                {"City": "Beta", **self.sample_values()},
            ]
        )
        result = self.engine.predict_batch(frame)
        self.assertEqual(result["City"].tolist(), ["Alpha", "Beta"])
        self.assertEqual(len(result), 2)
        self.assertTrue(result["lst_pred_c"].map(float).notna().all())

    def test_missing_population_sentinel_is_handled(self) -> None:
        values = self.sample_values()
        values["Pop_Density"] = -200
        result = self.engine.predict_single("Missing Population", values)
        self.assertTrue(pd.isna(result["Pop_Density"]))

    def test_missing_feature_is_rejected(self) -> None:
        values = self.sample_values()
        del values["DEM"]
        with self.assertRaises(PredictionError):
            self.engine.predict_single("Incomplete", values)

    def test_empty_city_is_rejected(self) -> None:
        with self.assertRaises(PredictionError):
            self.engine.predict_single("  ", self.sample_values())

    def test_non_numeric_feature_is_rejected(self) -> None:
        values = self.sample_values()
        values["NDVI"] = "not-a-number"
        with self.assertRaises(PredictionError):
            self.engine.predict_single("Bad Input", values)

    def test_unknown_model_is_rejected(self) -> None:
        with self.assertRaises(PredictionError):
            PredictionEngine(PROJECT_ROOT, model="not-a-model")

    def test_model_comparison_produces_available_models(self) -> None:
        frame = pd.DataFrame([{"City": "Compare", **self.sample_values()}])
        result = self.engine.compare_models(
            frame,
            models=["xgboost_group", "random_forest_random", "linear_random"],
        )
        self.assertEqual(
            set(result["model"]),
            {"xgboost_group", "random_forest_random", "linear_random"},
        )

    def test_csv_input_and_output(self) -> None:
        frame = pd.DataFrame([{"City": "CSV City", **self.sample_values()}])
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.csv"
            output_path = Path(directory) / "output.csv"
            frame.to_csv(input_path, index=False)

            result = self.engine.predict_csv(
                input_path,
                output_csv=output_path,
                model="xgboost_random",
            )
            persisted = pd.read_csv(output_path)

        self.assertEqual(result["City"].tolist(), ["CSV City"])
        self.assertEqual(persisted["City"].tolist(), ["CSV City"])
        self.assertEqual(persisted["model"].tolist(), ["xgboost_random"])

    # ------------------------------------------------------------------
    # Phase 10.1 audit coverage
    # ------------------------------------------------------------------
    def test_available_models_match_files_on_disk(self) -> None:
        expected = [
            "dummy_random",
            "linear_random",
            "random_forest_random",
            "xgboost_group",
            "xgboost_random",
        ]
        self.assertEqual(self.engine.available_models, expected)
        for key in expected:
            model_path = PROJECT_ROOT / "models" / "saved_models" / f"{key}.joblib"
            self.assertTrue(model_path.is_file(), model_path)

    def test_recommended_model_is_derived_from_metadata(self) -> None:
        self.assertEqual(self.engine.recommended_model, "xgboost_group")
        self.assertEqual(self.engine.resolve_model(None), "xgboost_group")
        self.assertEqual(self.engine.resolve_model("best_transfer"), "xgboost_group")
        self.assertEqual(self.engine.resolve_model("recommended"), "xgboost_group")
        self.assertEqual(
            self.engine.best_validated_models(),
            {"random_split": "random_forest", "unseen_city": "xgboost"},
        )

    def test_missing_or_invalid_metadata_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.subTest(case="missing metadata file"):
                with self.assertRaisesRegex(ModelLoadError, "metadata not found"):
                    PredictionEngine(root)

            metadata_path = root / "outputs" / "ml_results" / "model_metadata.json"
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text("{not valid json", encoding="utf-8")
            with self.subTest(case="malformed JSON"):
                with self.assertRaisesRegex(ModelLoadError, "not valid JSON"):
                    PredictionEngine(root)

            payload = self.metadata_payload()
            invalid_cases = [
                (
                    "missing selected transfer model",
                    {key: value for key, value in payload.items() if key != "selected_transfer_model"},
                    "selected_transfer_model",
                ),
                (
                    "reordered metadata features",
                    {**payload, "features": list(reversed(FEATURES))},
                    "feature order",
                ),
                (
                    "wrong target",
                    {**payload, "target": "AIR_TEMPERATURE"},
                    "target must be 'LST'",
                ),
                (
                    "unsupported transfer model",
                    {**payload, "selected_transfer_model": "random_forest"},
                    "no matching saved group-split pipeline",
                ),
                (
                    "missing feature list",
                    {key: value for key, value in payload.items() if key != "features"},
                    "missing a valid 'features' list",
                ),
            ]
            for name, bad_payload, pattern in invalid_cases:
                with self.subTest(case=name):
                    metadata_path.write_text(json.dumps(bad_payload), encoding="utf-8")
                    with self.assertRaisesRegex(ModelLoadError, pattern):
                        PredictionEngine(root)

            metadata_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.subTest(case="missing saved pipeline file"):
                with self.assertRaisesRegex(ModelLoadError, "Saved model not found"):
                    PredictionEngine(root)

    def test_cleaning_flags_reflect_applied_transformations(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    **self.sample_values(),
                    "City": "Sentinel and high albedo",
                    "Pop_Density": -200,
                    "Albedo": 1.5,
                },
                {**self.sample_values(), "City": "Normal"},
                {
                    **self.sample_values(),
                    "City": "Missing and low albedo",
                    "Pop_Density": np.nan,
                    "Albedo": -0.25,
                },
            ]
        )
        result = self.engine.predict_batch(frame)

        self.assertEqual(
            result["City"].tolist(),
            ["Sentinel and high albedo", "Normal", "Missing and low albedo"],
        )
        self.assertEqual(result["pop_density_missing"].tolist(), [1, 0, 0])
        self.assertEqual(result["albedo_clipped"].tolist(), [1, 0, 1])
        self.assertTrue(pd.isna(result.loc[0, "Pop_Density"]))
        self.assertTrue(pd.isna(result.loc[2, "Pop_Density"]))
        self.assertEqual(result.loc[0, "Albedo"], 1.0)
        self.assertEqual(result.loc[1, "Albedo"], 0.18)
        self.assertEqual(result.loc[2, "Albedo"], 0.0)
        self.assertTrue(result["lst_pred_c"].notna().all())

    def test_nan_features_are_imputed_by_saved_pipeline(self) -> None:
        frame = pd.DataFrame([{**self.sample_values(), "City": "NaNs"}])
        frame.loc[0, "NDVI"] = np.nan
        frame.loc[0, "DEM"] = np.nan
        frame.loc[0, "Built_Fraction"] = np.nan

        result = self.engine.predict_batch(frame)
        pipeline = self.engine._load_pipeline(self.engine.model)
        direct = np.asarray(
            pipeline.predict(result[list(FEATURES)]),
            dtype=float,
        ).reshape(-1)

        np.testing.assert_allclose(
            result["lst_pred_c"].to_numpy(dtype=float),
            direct,
            rtol=0,
            atol=1e-9,
        )
        self.assertEqual(result["pop_density_missing"].tolist(), [0])
        self.assertEqual(result["albedo_clipped"].tolist(), [0])
        self.assertTrue(result[["NDVI", "DEM", "Built_Fraction"]].isna().all().all())

    def test_feature_order_metadata_passthrough_and_output_prefix(self) -> None:
        base = self.two_city_frame()
        baseline = self.engine.predict_batch(base)

        with_metadata = base.copy()
        with_metadata["note"] = ["site A", "site B"]
        with_metadata["external_id"] = ["A-01", "B-02"]
        with_metadata["observed_lst"] = [31.5, 40.0]
        with_metadata["model_hint"] = ["ignore", "ignore"]

        reordered = with_metadata[
            [
                "note",
                "Built_Fraction",
                "Pop_Density",
                "DEM",
                "Albedo",
                "MNDWI",
                "NDBI",
                "NDVI",
                "external_id",
                "observed_lst",
                "model_hint",
                "City",
            ]
        ]
        result = self.engine.predict_batch(reordered)

        np.testing.assert_allclose(
            result["lst_pred_c"].to_numpy(dtype=float),
            baseline["lst_pred_c"].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        )
        pd.testing.assert_frame_equal(
            result[list(FEATURES)],
            baseline[list(FEATURES)],
        )
        self.assertEqual(result["note"].tolist(), ["site A", "site B"])
        self.assertEqual(result["external_id"].tolist(), ["A-01", "B-02"])
        self.assertEqual(result["observed_lst"].tolist(), [31.5, 40.0])
        self.assertEqual(result["model_hint"].tolist(), ["ignore", "ignore"])
        self.assertEqual(result["status"].tolist(), ["ok", "ok"])

        expected_prefix = ["City", "model", "lst_pred_c", *FEATURES]
        prefix_length = len(expected_prefix)
        self.assertEqual(list(result.columns[:prefix_length]), expected_prefix)
        self.assertEqual(
            list(result.columns[prefix_length:]),
            [
                "status",
                "pop_density_missing",
                "albedo_clipped",
                "note",
                "external_id",
                "observed_lst",
                "model_hint",
            ],
        )
        pipeline = self.engine._load_pipeline(self.engine.model)
        self.assertEqual(int(pipeline.n_features_in_), len(FEATURES))

    def test_all_models_match_saved_pipeline_predictions(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    **self.sample_values(),
                    "City": "Sentinel",
                    "Pop_Density": -200,
                    "Albedo": 1.75,
                },
                {
                    **self.sample_values(),
                    "City": "NaN features",
                    "NDVI": np.nan,
                    "MNDWI": np.nan,
                    "Albedo": -0.1,
                },
            ]
        )
        for model_key in self.engine.available_models:
            with self.subTest(model=model_key):
                result = self.engine.predict_batch(frame, model=model_key)
                self.assertEqual(len(result), 2)
                self.assertTrue(result["status"].eq("ok").all())
                self.assertEqual(result["pop_density_missing"].tolist(), [1, 0])
                self.assertEqual(result["albedo_clipped"].tolist(), [1, 1])

                pipeline = self.engine._load_pipeline(model_key)
                X = result[list(FEATURES)].copy()
                self.assertEqual(list(X.columns), list(FEATURES))
                direct = np.asarray(pipeline.predict(X), dtype=float).reshape(-1)
                np.testing.assert_allclose(
                    result["lst_pred_c"].to_numpy(dtype=float),
                    direct,
                    rtol=0,
                    atol=1e-9,
                )

    def test_single_prediction_status_and_flags(self) -> None:
        values = {
            **self.sample_values(),
            "Pop_Density": -200,
            "Albedo": 2.0,
        }
        result = self.engine.predict_single("  Flagged City  ", values)
        self.assertEqual(result["City"], "Flagged City")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["model"], self.engine.recommended_model)
        self.assertEqual(result["pop_density_missing"], 1)
        self.assertEqual(result["albedo_clipped"], 1)
        self.assertTrue(pd.isna(result["Pop_Density"]))
        self.assertEqual(result["Albedo"], 1.0)

        normal = self.engine.predict_single("Normal City", self.sample_values())
        self.assertEqual(normal["status"], "ok")
        self.assertEqual(normal["pop_density_missing"], 0)
        self.assertEqual(normal["albedo_clipped"], 0)

    def test_negative_population_other_than_sentinel_is_rejected(self) -> None:
        values = self.sample_values()
        values["Pop_Density"] = -5
        with self.assertRaisesRegex(InputValidationError, "Pop_Density"):
            self.engine.predict_single("Bad Population", values)

    def test_metadata_column_collisions_are_rejected(self) -> None:
        for column in [
            "status",
            "model",
            "lst_pred_c",
            "pop_density_missing",
            "albedo_clipped",
        ]:
            with self.subTest(column=column):
                frame = self.two_city_frame()
                frame[column] = ["x", "y"]
                with self.assertRaisesRegex(
                    InputValidationError,
                    "reserved output columns",
                ):
                    self.engine.predict_batch(frame)

        with self.subTest(column="City collision with custom city column"):
            frame = self.two_city_frame().rename(columns={"City": "city_id"})
            frame["City"] = ["legacy", "legacy"]
            with self.assertRaisesRegex(
                InputValidationError,
                "reserved output columns",
            ):
                self.engine.predict_batch(frame, city_column="city_id")

        with self.subTest(case="custom city column works"):
            frame = self.two_city_frame().rename(columns={"City": "city_id"})
            result = self.engine.predict_batch(frame, city_column="city_id")
            self.assertEqual(result["City"].tolist(), ["Alpha", "Beta"])

    def test_invalid_input_variants_raise_validation_error(self) -> None:
        base = self.two_city_frame()

        with self.subTest(case="non-mapping single values"):
            with self.assertRaises(InputValidationError):
                self.engine.predict_single("Bad Values", None)  # type: ignore[arg-type]

        with self.subTest(case="infinite feature"):
            values = self.sample_values()
            values["DEM"] = np.inf
            with self.assertRaisesRegex(InputValidationError, "infinity"):
                self.engine.predict_single("Infinite", values)

        with self.subTest(case="duplicate columns"):
            duplicated = pd.concat([base, base[["NDVI"]]], axis=1)
            with self.assertRaisesRegex(InputValidationError, "duplicate column"):
                self.engine.predict_batch(duplicated)

        with self.subTest(case="empty frame"):
            with self.assertRaisesRegex(InputValidationError, "no rows"):
                self.engine.predict_batch(base.iloc[0:0])

        with self.subTest(case="blank city in batch"):
            blank = base.copy()
            blank.loc[0, "City"] = "   "
            with self.assertRaisesRegex(InputValidationError, "City identifiers"):
                self.engine.predict_batch(blank)

        with self.subTest(case="missing city column"):
            with self.assertRaisesRegex(InputValidationError, "city identifier"):
                self.engine.predict_batch(base.drop(columns="City"))

        with self.subTest(case="missing input CSV"):
            with self.assertRaisesRegex(InputValidationError, "Input CSV not found"):
                self.engine.predict_csv("does_not_exist_phase10_1.csv")

    def test_error_types_are_distinct_and_backward_compatible(self) -> None:
        self.assertTrue(issubclass(InputValidationError, PredictionError))
        self.assertTrue(issubclass(ModelLoadError, PredictionError))
        self.assertTrue(issubclass(ModelPredictionError, PredictionError))
        self.assertTrue(issubclass(PredictionError, ValueError))

        frame = self.two_city_frame()
        with self.assertRaises(InputValidationError):
            self.engine.predict_batch(frame.drop(columns="DEM"))

        with self.assertRaises(ModelLoadError) as context:
            self.engine.predict_batch(frame, model="does_not_exist")
        self.assertNotIsInstance(context.exception, InputValidationError)

        local_engine = PredictionEngine(PROJECT_ROOT)
        local_engine._pipelines[local_engine.model] = _RaisingPipeline()
        with self.assertRaisesRegex(
            ModelPredictionError,
            "simulated scoring failure",
        ):
            local_engine.predict_batch(frame)

        local_engine._pipelines[local_engine.model] = _NonFinitePipeline()
        with self.assertRaisesRegex(ModelPredictionError, "non-finite"):
            local_engine.predict_batch(frame)

    def test_csv_prediction_with_metadata_flags_and_output(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    **self.sample_values(),
                    "City": "CSV Sentinel",
                    "Site_ID": "S-1",
                    "Pop_Density": -200,
                    "Albedo": 1.25,
                    "note": "batch",
                }
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.csv"
            output_path = Path(directory) / "output.csv"
            frame.to_csv(input_path, index=False)

            result = self.engine.predict_csv(
                input_path,
                output_csv=output_path,
                model="linear_random",
            )
            persisted = pd.read_csv(output_path)

        self.assertEqual(result["City"].tolist(), ["CSV Sentinel"])
        self.assertEqual(persisted["City"].tolist(), ["CSV Sentinel"])
        self.assertEqual(persisted["model"].tolist(), ["linear_random"])
        self.assertEqual(persisted["status"].tolist(), ["ok"])
        self.assertEqual(int(persisted.loc[0, "pop_density_missing"]), 1)
        self.assertEqual(int(persisted.loc[0, "albedo_clipped"]), 1)
        self.assertEqual(persisted.loc[0, "Site_ID"], "S-1")
        self.assertEqual(persisted.loc[0, "note"], "batch")
        self.assertTrue(pd.isna(persisted.loc[0, "Pop_Density"]))
        self.assertAlmostEqual(float(persisted.loc[0, "Albedo"]), 1.0)
        np.testing.assert_allclose(
            result["lst_pred_c"].to_numpy(dtype=float),
            persisted["lst_pred_c"].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
