from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction_engine import (
    InputValidationError,
    ModelLoadError,
    PredictionEngine,
    PredictionError,
)
from src.preprocessing import FEATURES
from src.shap_inference import ShapInferenceEngine, ShapInferenceError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ShapInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = ShapInferenceEngine(PROJECT_ROOT, model="xgboost_group")

    def sample_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "City": "Test City",
                    "NDVI": 0.20,
                    "NDBI": -0.05,
                    "MNDWI": -0.15,
                    "Albedo": 0.18,
                    "DEM": 100,
                    "Pop_Density": 50.0,
                    "Built_Fraction": 3000,
                }
            ]
        )

    def test_explainer_initialization(self) -> None:
        self.engine.initialize_explainer()
        self.assertIsNotNone(self.engine.explainer)
        self.assertEqual(self.engine.explainer_kind, "tree")

    def test_feature_order_matches_prediction_engine(self) -> None:
        prediction_engine = PredictionEngine(PROJECT_ROOT, model="xgboost_group")
        self.assertEqual(self.engine.features, prediction_engine.features)

    def test_single_row_explanation(self) -> None:
        values = self.sample_frame().iloc[0].drop(labels="City").to_dict()
        explanation = self.engine.explain_single("Test City", values)
        self.assertEqual(explanation["City"], "Test City")
        self.assertEqual(set(explanation["contributions"]), set(self.engine.features))
        self.assertIsInstance(explanation["base_value_c"], float)
        self.assertIsInstance(explanation["lst_pred_c"], float)

    def test_batch_explanation_and_prediction_consistency(self) -> None:
        frame = pd.concat(
            [
                self.sample_frame(),
                self.sample_frame().assign(City="Second City", NDVI=0.35),
            ],
            ignore_index=True,
        )
        explanations = self.engine.explain_batch(frame)
        self.assertEqual(len(explanations), 2)
        for explanation in explanations:
            self.assertLessEqual(
                explanation["reconciliation_error_c"],
                self.engine.reconciliation_tolerance,
            )

    def test_missing_value_handling(self) -> None:
        frame = self.sample_frame()
        frame.loc[0, "Pop_Density"] = None
        explanations = self.engine.explain_batch(frame)
        self.assertEqual(len(explanations), 1)
        self.assertTrue(explanations[0]["lst_pred_c"] >= -100)

    def test_most_influential_positive_and_negative_are_structured(self) -> None:
        explanation = self.engine.explain_single(
            "Test City",
            self.sample_frame().iloc[0].drop(labels="City").to_dict(),
        )
        for key in (
            "most_influential_positive",
            "most_influential_negative",
        ):
            value = explanation[key]
            self.assertTrue(value is None or isinstance(value, tuple))

    def test_invalid_input_is_rejected(self) -> None:
        frame = self.sample_frame().drop(columns="NDBI")
        with self.assertRaises(Exception):
            self.engine.explain_batch(frame)

    def test_linear_model_is_supported(self) -> None:
        engine = ShapInferenceEngine(PROJECT_ROOT, model="linear_random")
        engine.initialize_explainer()
        explanations = engine.explain_batch(self.sample_frame())
        self.assertEqual(len(explanations), 1)

    def test_random_forest_model_is_supported(self) -> None:
        engine = ShapInferenceEngine(PROJECT_ROOT, model="random_forest_random")
        explanations = engine.explain_batch(self.sample_frame())
        self.assertEqual(len(explanations), 1)

    def test_dummy_model_is_rejected(self) -> None:
        with self.assertRaises(ShapInferenceError):
            ShapInferenceEngine(PROJECT_ROOT, model="dummy_random")

    def test_csv_export_and_chart_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "explanation.csv"
            chart_path = Path(directory) / "contributions.png"

            frame = self.sample_frame()
            table = self.engine.save_explanation_csv(frame, csv_path)
            persisted = pd.read_csv(csv_path)
            explanation = self.engine.explain_single(
                "Test City",
                frame.iloc[0].drop(labels="City").to_dict(),
            )
            saved_chart = self.engine.save_contribution_chart(
                explanation,
                chart_path,
            )

        self.assertEqual(len(table), 1)
        self.assertEqual(len(persisted), 1)
        self.assertEqual(saved_chart.name, "contributions.png")

    # ------------------------------------------------------------------
    # Phase 10.2 dynamic explanation coverage
    # ------------------------------------------------------------------
    def sample_values(self) -> dict:
        return self.sample_frame().iloc[0].drop(labels="City").to_dict()

    def test_default_model_is_metadata_selected_transfer_pipeline(self) -> None:
        engine = ShapInferenceEngine(PROJECT_ROOT)
        self.assertEqual(engine.model, "xgboost_group")
        self.assertEqual(engine.model, engine.prediction_engine.recommended_model)
        self.assertEqual(engine.explainer_kind, "tree")
        self.assertIsNone(engine._base_value)
        engine.initialize_explainer()
        self.assertEqual(type(engine.explainer).__name__, "TreeExplainer")

        explanation = engine.explain_single("Default Model City", self.sample_values())
        self.assertEqual(explanation["model"], "xgboost_group")
        self.assertEqual(explanation["explainer_kind"], "tree")
        prediction = PredictionEngine(PROJECT_ROOT).predict_single(
            "Default Model City", self.sample_values()
        )
        self.assertAlmostEqual(
            explanation["lst_pred_c"], prediction["lst_pred_c"], places=12
        )

    def test_model_alias_and_override_resolution(self) -> None:
        self.assertEqual(
            ShapInferenceEngine(PROJECT_ROOT, model="best_transfer").model,
            "xgboost_group",
        )
        aliased = self.engine.explain_batch(self.sample_frame(), model="best_transfer")
        self.assertEqual(aliased[0]["model"], "xgboost_group")
        legacy = self.engine.explain_batch(self.sample_frame(), model="xgboost")
        self.assertEqual(legacy[0]["model"], "xgboost_group")

        linear = self.engine.explain_batch(self.sample_frame(), model="linear")
        self.assertEqual(linear[0]["model"], "linear_random")
        self.assertEqual(linear[0]["explainer_kind"], "linear")
        self.assertEqual(self.engine.model, "xgboost_group")

    def test_single_explanation_structure_ranking_and_wording(self) -> None:
        values = self.sample_values()
        explanation = self.engine.explain_single("Test City", values)
        expected_keys = {
            "City",
            "model",
            "base_value_c",
            "lst_pred_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "contributions",
            "most_influential_positive",
            "most_influential_negative",
            "status",
            "pop_density_missing",
            "albedo_clipped",
            "total_positive_c",
            "total_negative_c",
            "feature_contributions",
            "summary",
            "input_metadata",
            "explainer_kind",
        }
        self.assertTrue(expected_keys.issubset(explanation))
        self.assertEqual(explanation["City"], "Test City")
        self.assertEqual(explanation["status"], "ok")
        self.assertEqual(explanation["pop_density_missing"], 0)
        self.assertEqual(explanation["albedo_clipped"], 0)
        self.assertEqual(explanation["input_metadata"], {})
        self.assertEqual(
            list(explanation["contributions"].keys()),
            self.engine.features,
        )

        records = explanation["feature_contributions"]
        self.assertEqual(len(records), len(FEATURES))
        self.assertEqual([item["rank"] for item in records], list(range(1, 8)))
        absolute_values = [item["abs_shap_c"] for item in records]
        self.assertEqual(absolute_values, sorted(absolute_values, reverse=True))
        self.assertEqual(
            [item["feature"] for item in records],
            sorted(
                self.engine.features,
                key=lambda feature: -abs(explanation["contributions"][feature]),
            ),
        )
        for item in records:
            feature = item["feature"]
            self.assertAlmostEqual(
                item["shap_value_c"], explanation["contributions"][feature], places=12
            )
            self.assertAlmostEqual(
                item["abs_shap_c"], abs(item["shap_value_c"]), places=12
            )
            self.assertAlmostEqual(item["original_value"], float(values[feature]))
            self.assertAlmostEqual(item["cleaned_value"], float(values[feature]))
            self.assertAlmostEqual(item["explained_value"], float(values[feature]))
            self.assertEqual(item["explained_value_space"], "imputed_feature")
            if item["shap_value_c"] > 0:
                self.assertEqual(item["direction"], "increases")
            elif item["shap_value_c"] < 0:
                self.assertEqual(item["direction"], "decreases")
            else:
                self.assertEqual(item["direction"], "no effect")

        positive = [
            (feature, amount)
            for feature, amount in explanation["contributions"].items()
            if amount > 0
        ]
        negative = [
            (feature, amount)
            for feature, amount in explanation["contributions"].items()
            if amount < 0
        ]
        self.assertEqual(
            explanation["most_influential_positive"],
            max(positive, key=lambda item: item[1]) if positive else None,
        )
        self.assertEqual(
            explanation["most_influential_negative"],
            min(negative, key=lambda item: item[1]) if negative else None,
        )
        self.assertAlmostEqual(
            explanation["total_positive_c"],
            sum(amount for _, amount in positive),
            places=12,
        )
        self.assertAlmostEqual(
            explanation["total_negative_c"],
            sum(amount for _, amount in negative),
            places=12,
        )
        summary = explanation["summary"].lower()
        self.assertIn("predicts lst", summary)
        self.assertIn("largest positive contribution", summary)
        self.assertIn("largest negative contribution", summary)
        self.assertIn("not causal effects", summary)
        self.assertNotIn("causes", summary)

    def test_batch_and_single_match_phase10_1_predictions(self) -> None:
        frame = pd.concat(
            [
                self.sample_frame(),
                self.sample_frame().assign(City="Second City", NDVI=0.35),
            ],
            ignore_index=True,
        )
        explanations = self.engine.explain_batch(frame)
        prediction_engine = PredictionEngine(PROJECT_ROOT, model="xgboost_group")
        predictions = prediction_engine.predict_batch(frame)
        self.assertEqual(
            [explanation["City"] for explanation in explanations],
            ["Test City", "Second City"],
        )
        for explanation, (_, prediction_row) in zip(explanations, predictions.iterrows()):
            self.assertAlmostEqual(
                explanation["lst_pred_c"],
                float(prediction_row["lst_pred_c"]),
                places=12,
            )
            contribution_sum = sum(explanation["contributions"].values())
            self.assertAlmostEqual(
                explanation["base_value_c"] + contribution_sum,
                explanation["reconstructed_pred_c"],
                places=12,
            )
            self.assertAlmostEqual(
                explanation["reconciliation_error_c"],
                abs(explanation["reconstructed_pred_c"] - explanation["lst_pred_c"]),
                places=12,
            )
            self.assertLessEqual(
                explanation["reconciliation_error_c"],
                self.engine.reconciliation_tolerance,
            )

        single = self.engine.explain_single("Test City", self.sample_values())
        single_prediction = prediction_engine.predict_single(
            "Test City", self.sample_values()
        )
        self.assertAlmostEqual(
            single["lst_pred_c"], single_prediction["lst_pred_c"], places=12
        )

    def test_missing_and_cleaned_values_are_reported_separately(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "City": "Sentinel High Albedo",
                    **self.sample_values(),
                    "Pop_Density": -200,
                    "Albedo": 1.5,
                    "NDVI": np.nan,
                },
                {
                    "City": "Missing Low Albedo",
                    **self.sample_values(),
                    "Pop_Density": np.nan,
                    "Albedo": -0.25,
                },
            ]
        )
        explanations = self.engine.explain_batch(frame)
        predictions = PredictionEngine(PROJECT_ROOT, model="xgboost_group").predict_batch(
            frame
        )
        imputer = self.engine.pipeline.named_steps["imputer"]
        imputer_medians = dict(zip(FEATURES, np.asarray(imputer.statistics_, dtype=float)))

        first, second = explanations
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["pop_density_missing"], 1)
        self.assertEqual(first["albedo_clipped"], 1)
        self.assertEqual(second["status"], "ok")
        self.assertEqual(second["pop_density_missing"], 0)
        self.assertEqual(second["albedo_clipped"], 1)

        first_records = {
            item["feature"]: item for item in first["feature_contributions"]
        }
        pop = first_records["Pop_Density"]
        self.assertEqual(pop["original_value"], -200.0)
        self.assertTrue(np.isnan(pop["cleaned_value"]))
        self.assertAlmostEqual(pop["explained_value"], imputer_medians["Pop_Density"])
        albedo = first_records["Albedo"]
        self.assertEqual(albedo["original_value"], 1.5)
        self.assertEqual(albedo["cleaned_value"], 1.0)
        self.assertEqual(albedo["explained_value"], 1.0)
        ndvi = first_records["NDVI"]
        self.assertTrue(np.isnan(ndvi["original_value"]))
        self.assertTrue(np.isnan(ndvi["cleaned_value"]))
        self.assertAlmostEqual(ndvi["explained_value"], imputer_medians["NDVI"])

        second_records = {
            item["feature"]: item for item in second["feature_contributions"]
        }
        self.assertTrue(np.isnan(second_records["Pop_Density"]["original_value"]))
        self.assertTrue(np.isnan(second_records["Pop_Density"]["cleaned_value"]))
        self.assertAlmostEqual(
            second_records["Pop_Density"]["explained_value"],
            imputer_medians["Pop_Density"],
        )
        self.assertEqual(second_records["Albedo"]["original_value"], -0.25)
        self.assertEqual(second_records["Albedo"]["cleaned_value"], 0.0)
        self.assertEqual(second_records["Albedo"]["explained_value"], 0.0)

        for explanation, (_, prediction_row) in zip(explanations, predictions.iterrows()):
            self.assertAlmostEqual(
                explanation["lst_pred_c"],
                float(prediction_row["lst_pred_c"]),
                places=12,
            )
            self.assertLessEqual(
                explanation["reconciliation_error_c"],
                self.engine.reconciliation_tolerance,
            )

    def test_metadata_is_preserved_and_never_used_as_a_predictor(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    **self.sample_values(),
                    "City": "Meta One",
                    "Site_ID": "S-1",
                    "note": "first",
                },
                {
                    **self.sample_values(),
                    "City": "Meta Two",
                    "Site_ID": "S-2",
                    "note": "second",
                },
            ]
        )
        baseline = self.engine.explain_batch(frame[["City", *FEATURES]])
        with_metadata = self.engine.explain_batch(frame)
        for base, explained in zip(baseline, with_metadata):
            self.assertAlmostEqual(
                base["lst_pred_c"], explained["lst_pred_c"], places=12
            )
            self.assertEqual(
                base["contributions"], explained["contributions"]
            )
        self.assertEqual(
            with_metadata[0]["input_metadata"],
            {"Site_ID": "S-1", "note": "first"},
        )
        self.assertEqual(
            with_metadata[1]["input_metadata"],
            {"Site_ID": "S-2", "note": "second"},
        )
        summary = self.engine.explanation_summary_frame(frame)
        self.assertEqual(summary["Site_ID"].tolist(), ["S-1", "S-2"])
        self.assertEqual(summary["note"].tolist(), ["first", "second"])

    def test_invalid_inputs_raise_phase10_1_validation_errors(self) -> None:
        frame = self.sample_frame()
        values = self.sample_values()

        cases = [
            (
                "missing batch feature",
                lambda: self.engine.explain_batch(frame.drop(columns="NDBI")),
            ),
            (
                "missing single feature",
                lambda: self.engine.explain_single(
                    "Incomplete", {key: value for key, value in values.items() if key != "DEM"}
                ),
            ),
            (
                "non-mapping single values",
                lambda: self.engine.explain_single("Bad Values", None),  # type: ignore[arg-type]
            ),
            (
                "non-numeric feature",
                lambda: self.engine.explain_batch(frame.assign(NDVI="not-a-number")),
            ),
            (
                "infinite feature",
                lambda: self.engine.explain_single("Infinite", {**values, "DEM": np.inf}),
            ),
            (
                "negative population other than sentinel",
                lambda: self.engine.explain_single(
                    "Bad Population", {**values, "Pop_Density": -5}
                ),
            ),
            (
                "empty single city",
                lambda: self.engine.explain_single("   ", values),
            ),
            (
                "blank batch city",
                lambda: self.engine.explain_batch(frame.assign(City="  ")),
            ),
            (
                "duplicate feature columns",
                lambda: self.engine.explain_batch(
                    pd.concat([frame, frame[["NDVI"]]], axis=1)
                ),
            ),
            (
                "non-DataFrame batch",
                lambda: self.engine.explain_batch("not a frame"),  # type: ignore[arg-type]
            ),
        ]
        for column in [
            "model",
            "lst_pred_c",
            "status",
            "pop_density_missing",
            "albedo_clipped",
        ]:
            bad = frame.copy()
            bad[column] = "collision"
            cases.append(
                (
                    f"reserved metadata collision: {column}",
                    lambda bad=bad: self.engine.explain_batch(bad),
                )
            )
        custom_city = frame.rename(columns={"City": "city_id"})
        custom_city["City"] = "legacy"
        cases.append(
            (
                "reserved metadata collision: City with custom city column",
                lambda: self.engine.explain_batch(custom_city, city_column="city_id"),
            )
        )
        for name, call in cases:
            with self.subTest(case=name):
                with self.assertRaises(InputValidationError):
                    call()

    def test_model_errors_are_typed_and_dummy_is_rejected(self) -> None:
        self.assertTrue(issubclass(InputValidationError, PredictionError))
        self.assertTrue(issubclass(ModelLoadError, PredictionError))
        frame = self.sample_frame()
        with self.assertRaises(ModelLoadError):
            ShapInferenceEngine(PROJECT_ROOT, model="not-a-model")
        with self.assertRaises(ModelLoadError):
            self.engine.explain_batch(frame, model="not-a-model")
        with self.assertRaises(ShapInferenceError):
            ShapInferenceEngine(PROJECT_ROOT, model="dummy_random")
        with self.assertRaises(ShapInferenceError):
            self.engine.explain_batch(frame, model="dummy_random")
        with self.assertRaises(ShapInferenceError):
            ShapInferenceEngine(
                PROJECT_ROOT,
                model="xgboost_group",
                reconciliation_tolerance=-1,
            )

    def test_reconstruction_and_phase10_1_consistency_for_supported_models(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    **self.sample_values(),
                    "City": "Normal City",
                },
                {
                    **self.sample_values(),
                    "City": "Flagged City",
                    "NDVI": np.nan,
                    "Pop_Density": -200,
                    "Albedo": 1.5,
                },
            ]
        )
        prediction_engine = PredictionEngine(PROJECT_ROOT)
        model_kinds = {
            "xgboost_group": "tree",
            "random_forest_random": "tree",
            "linear_random": "linear",
        }
        for model_key, expected_kind in model_kinds.items():
            with self.subTest(model=model_key):
                engine = ShapInferenceEngine(PROJECT_ROOT, model=model_key)
                self.assertEqual(engine.explainer_kind, expected_kind)
                explanations = engine.explain_batch(frame)
                predictions = prediction_engine.predict_batch(frame, model=model_key)
                self.assertEqual(len(explanations), 2)
                for explanation, (_, prediction_row) in zip(
                    explanations, predictions.iterrows()
                ):
                    self.assertEqual(explanation["model"], model_key)
                    self.assertEqual(explanation["explainer_kind"], expected_kind)
                    self.assertAlmostEqual(
                        explanation["lst_pred_c"],
                        float(prediction_row["lst_pred_c"]),
                        places=12,
                    )
                    contribution_sum = sum(explanation["contributions"].values())
                    self.assertAlmostEqual(
                        explanation["reconstructed_pred_c"],
                        explanation["base_value_c"] + contribution_sum,
                        places=10,
                    )
                    self.assertAlmostEqual(
                        explanation["reconciliation_error_c"],
                        abs(
                            explanation["lst_pred_c"]
                            - explanation["reconstructed_pred_c"]
                        ),
                        places=12,
                    )
                    self.assertLessEqual(
                        explanation["reconciliation_error_c"],
                        engine.reconciliation_tolerance,
                    )
                    self.assertEqual(
                        [item["rank"] for item in explanation["feature_contributions"]],
                        list(range(1, len(FEATURES) + 1)),
                    )
                    self.assertAlmostEqual(
                        sum(
                            item["shap_value_c"]
                            for item in explanation["feature_contributions"]
                        ),
                        contribution_sum,
                        places=10,
                    )

    def test_linear_reference_background_is_deterministic_and_imputed_then_scaled(
        self,
    ) -> None:
        engine_one = ShapInferenceEngine(PROJECT_ROOT, model="linear_random")
        engine_one.initialize_explainer()
        self.assertEqual(type(engine_one.explainer).__name__, "LinearExplainer")
        first = engine_one.explain_single("Linear City", self.sample_values())
        self.assertEqual(first["explainer_kind"], "linear")
        self.assertEqual(
            first["feature_contributions"][0]["explained_value_space"],
            "imputed_standardized",
        )

        engine_two = ShapInferenceEngine(PROJECT_ROOT, model="linear_random")
        second = engine_two.explain_single("Linear City", self.sample_values())
        self.assertAlmostEqual(first["base_value_c"], second["base_value_c"], places=12)
        self.assertAlmostEqual(first["lst_pred_c"], second["lst_pred_c"], places=12)
        self.assertEqual(first["contributions"], second["contributions"])
        self.assertEqual(
            tuple(engine_one.explainer.masker.data.shape),
            (engine_one.REFERENCE_BACKGROUND_ROWS, len(FEATURES)),
        )

        cleaned = pd.read_csv(
            PROJECT_ROOT / "data" / "processed" / "urban_heat_cleaned.csv",
            usecols=list(FEATURES),
        )
        reference_sample = cleaned.sample(
            n=min(engine_one.REFERENCE_BACKGROUND_ROWS, len(cleaned)),
            random_state=engine_one.REFERENCE_BACKGROUND_SEED,
        ).reset_index(drop=True)
        self.assertTrue(reference_sample["Pop_Density"].isna().any())
        steps = engine_one.pipeline.named_steps
        imputed = steps["imputer"].transform(reference_sample)
        scaled = steps["scaler"].transform(imputed)
        expected_base = float(np.mean(steps["model"].predict(scaled)))
        self.assertAlmostEqual(first["base_value_c"], expected_base, places=10)
        self.assertLessEqual(
            first["reconciliation_error_c"], engine_one.reconciliation_tolerance
        )

        custom_background = pd.DataFrame(
            [{feature: 0.0 for feature in FEATURES}]
        )
        engine_one.initialize_explainer(background=custom_background)
        custom = engine_one.explain_single("Linear City", self.sample_values())
        custom_imputed = steps["imputer"].transform(custom_background)
        custom_scaled = steps["scaler"].transform(custom_imputed)
        expected_custom_base = float(steps["model"].predict(custom_scaled)[0])
        self.assertAlmostEqual(custom["base_value_c"], expected_custom_base, places=10)
        self.assertLessEqual(
            custom["reconciliation_error_c"], engine_one.reconciliation_tolerance
        )

    def test_linear_reference_background_failures_are_clear(self) -> None:
        engine = ShapInferenceEngine(PROJECT_ROOT, model="linear_random")
        original_path = engine.reference_data_path
        missing_frame = pd.DataFrame([{feature: 1.0 for feature in FEATURES}])
        try:
            with tempfile.TemporaryDirectory() as directory:
                temp = Path(directory)
                cases: list[tuple[str, Path]] = []
                cases.append(("missing file", temp / "does_not_exist.csv"))

                empty_frame = pd.DataFrame(columns=FEATURES)
                empty_path = temp / "empty.csv"
                empty_frame.to_csv(empty_path, index=False)
                cases.append(("empty file", empty_path))

                missing_column = missing_frame.drop(columns=["DEM"])
                missing_column_path = temp / "missing_column.csv"
                missing_column.to_csv(missing_column_path, index=False)
                cases.append(("missing feature column", missing_column_path))

                non_numeric = missing_frame.copy()
                non_numeric["NDVI"] = "not numeric"
                non_numeric_path = temp / "non_numeric.csv"
                non_numeric.to_csv(non_numeric_path, index=False)
                cases.append(("non-numeric dtype", non_numeric_path))

                infinite = missing_frame.copy()
                infinite["DEM"] = np.inf
                infinite_path = temp / "infinite.csv"
                infinite.to_csv(infinite_path, index=False)
                cases.append(("infinite value", infinite_path))

                all_missing = missing_frame.copy()
                all_missing["Pop_Density"] = np.nan
                all_missing_path = temp / "all_missing.csv"
                all_missing.to_csv(all_missing_path, index=False)
                cases.append(("all-missing column", all_missing_path))

                for name, path in cases:
                    with self.subTest(case=name):
                        engine.reference_data_path = path
                        with self.assertRaises(ShapInferenceError) as context:
                            engine.initialize_explainer()
                        message = str(context.exception)
                        self.assertIn("explicit", message.lower())
                        self.assertIn("background=", message)
        finally:
            engine.reference_data_path = original_path

        with self.subTest(case="invalid explicit background"):
            with self.assertRaises(ShapInferenceError):
                engine.initialize_explainer(background="not a DataFrame")
            with self.assertRaises(ShapInferenceError):
                engine.initialize_explainer(
                    background=missing_frame.drop(columns=["NDVI"])
                )

    def test_dashboard_frames_and_charts(self) -> None:
        frame = pd.concat(
            [
                self.sample_frame().assign(Site_ID="S-1"),
                self.sample_frame().assign(
                    City="Second City",
                    NDVI=0.35,
                    Site_ID="S-2",
                ),
            ],
            ignore_index=True,
        )
        explanations = self.engine.explain_batch(frame)

        tidy = self.engine.feature_contribution_frame(frame)
        self.assertEqual(len(tidy), 2 * len(FEATURES))
        for column in [
            "City",
            "model",
            "status",
            "base_value_c",
            "lst_pred_c",
            "rank",
            "feature",
            "original_value",
            "cleaned_value",
            "explained_value",
            "explained_value_space",
            "shap_value_c",
            "abs_shap_c",
            "direction",
        ]:
            self.assertIn(column, tidy.columns)
        self.assertEqual(
            tidy.loc[tidy["City"] == "Test City", "rank"].tolist(),
            list(range(1, len(FEATURES) + 1)),
        )
        test_city_rows = tidy.loc[tidy["City"] == "Test City"].sort_values("rank")
        self.assertEqual(
            test_city_rows["feature"].tolist(),
            [item["feature"] for item in explanations[0]["feature_contributions"]],
        )
        np.testing.assert_allclose(
            test_city_rows["shap_value_c"].to_numpy(),
            [item["shap_value_c"] for item in explanations[0]["feature_contributions"]],
        )

        summary = self.engine.explanation_summary_frame(frame)
        self.assertEqual(len(summary), 2)
        for column in [
            "City",
            "model",
            "base_value_c",
            "lst_pred_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "total_positive_c",
            "total_negative_c",
            "most_influential_positive_feature",
            "most_influential_positive_c",
            "most_influential_negative_feature",
            "most_influential_negative_c",
            "summary",
            "Site_ID",
        ]:
            self.assertIn(column, summary.columns)
        self.assertTrue(
            summary["summary"].str.contains("not causal effects").all()
        )
        self.assertEqual(summary["Site_ID"].tolist(), ["S-1", "S-2"])

        comparison = self.engine.batch_comparison_frame(frame)
        self.assertEqual(len(comparison), 2)
        self.assertEqual(
            list(comparison.columns[-len(FEATURES):]),
            self.engine.features,
        )
        self.assertEqual(comparison["City"].tolist(), ["Test City", "Second City"])
        np.testing.assert_allclose(
            comparison.loc[0, self.engine.features].to_numpy(dtype=float),
            [explanations[0]["contributions"][feature] for feature in self.engine.features],
        )

        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            paths = [
                self.engine.save_contribution_chart(
                    explanations[0], temp / "feature_contributions.png"
                ),
                self.engine.save_positive_negative_chart(
                    explanations[0], temp / "positive_negative.png"
                ),
                self.engine.save_batch_comparison_chart(
                    explanations, temp / "batch_from_explanations.png"
                ),
                self.engine.save_batch_comparison_chart(
                    frame, temp / "batch_from_frame.png"
                ),
            ]
            for path in paths:
                self.assertTrue(path.is_file(), path)
                self.assertGreater(path.stat().st_size, 1000)

            with self.assertRaises(ShapInferenceError):
                self.engine.save_positive_negative_chart(
                    {"City": "No contributions"}, temp / "invalid.png"
                )
            with self.assertRaises(ShapInferenceError):
                self.engine.save_batch_comparison_chart([], temp / "empty_batch.png")

    def test_legacy_output_keys_and_helpers_remain_compatible(self) -> None:
        frame = self.sample_frame()
        table = self.engine.explanation_frame(frame)
        self.assertEqual(
            list(table.columns),
            [
                "City",
                "model",
                "base_value_c",
                "lst_pred_c",
                "reconstructed_pred_c",
                "reconciliation_error_c",
                *self.engine.features,
            ],
        )
        explanation = self.engine.explain_single("Test City", self.sample_values())
        for key in [
            "City",
            "model",
            "base_value_c",
            "lst_pred_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "contributions",
            "most_influential_positive",
            "most_influential_negative",
        ]:
            self.assertIn(key, explanation)
        self.assertIsInstance(explanation["contributions"], dict)
        self.assertIsInstance(explanation["base_value_c"], float)
        self.assertIsInstance(explanation["lst_pred_c"], float)
        self.assertTrue(
            explanation["most_influential_positive"] is None
            or isinstance(explanation["most_influential_positive"], tuple)
        )
        self.assertTrue(
            explanation["most_influential_negative"] is None
            or isinstance(explanation["most_influential_negative"], tuple)
        )


if __name__ == "__main__":
    unittest.main()
