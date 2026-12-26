"""Tests for Phase 10.3 deterministic, evidence-linked AI insights."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.ai_insights import (
    AIInsightsEngine,
    AIInsightsError,
    BATCH_COMPARISON_COLUMNS,
    CITY_INSIGHTS_COLUMNS,
    DEFAULT_REFERENCE_COLUMN,
    DEFAULT_REFERENCE_MODEL,
    FEATURE_CATEGORIES,
    FEATURE_INSIGHT_COLUMNS,
    RECOMMENDATION_COLUMNS,
    TEMPERATURE_DIFFERENCE_COLUMNS,
    batch_comparison_frame,
    city_insights_frame,
    feature_insights_frame,
    recommendation_summary_frame,
    temperature_differences_frame,
)
from src.prediction_engine import InputValidationError, PredictionEngine
from src.preprocessing import FEATURES
from src.shap_inference import ShapInferenceEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_VALUES = {
    "NDVI": 0.20,
    "NDBI": -0.05,
    "MNDWI": -0.15,
    "Albedo": 0.18,
    "DEM": 100.0,
    "Pop_Density": 50.0,
    "Built_Fraction": 3000.0,
}

DEFAULT_CONTRIBUTIONS = {
    "NDVI": -2.0,
    "NDBI": 1.25,
    "MNDWI": 0.4,
    "Albedo": 0.3,
    "DEM": -1.5,
    "Pop_Density": -0.2,
    "Built_Fraction": 0.55,
}

ZERO_SUM_CONTRIBUTIONS = {
    "NDVI": 1.0,
    "NDBI": -1.0,
    "MNDWI": 0.0,
    "Albedo": 0.0,
    "DEM": 0.0,
    "Pop_Density": 0.0,
    "Built_Fraction": 0.0,
}


def _direction(value: float) -> str:
    if value > 0:
        return "increases"
    if value < 0:
        return "decreases"
    return "no effect"


def make_explanation(
    city: str = "Synthetic City",
    model: str = "xgboost_group",
    base_value_c: float = 35.0,
    predicted_lst_c: float | None = None,
    contributions: dict[str, float] | None = None,
    values: dict[str, float] | None = None,
    pop_sentinel: bool = False,
    pop_missing: bool = False,
    albedo_clipped: bool = False,
    pop_imputed_value: float = 14.085877,
    albedo_clipped_value: float = 1.0,
    missing_features: tuple[str, ...] = (),
    missing_imputed_values: dict[str, float] | None = None,
    explained_space: str = "imputed_feature",
    input_metadata: dict | None = None,
    status: str = "ok",
    explainer_kind: str | None = None,
) -> dict:
    """Build a Phase 10.2 explanation-shaped mapping for synthetic tests."""
    contribs = dict(DEFAULT_CONTRIBUTIONS if contributions is None else contributions)
    for feature in FEATURES:
        contribs.setdefault(feature, 0.0)
    base_values = dict(DEFAULT_VALUES if values is None else values)
    original = {feature: float(base_values[feature]) for feature in FEATURES}
    cleaned = {feature: float(base_values[feature]) for feature in FEATURES}
    imputed = {feature: float(base_values[feature]) for feature in FEATURES}
    overrides = dict(missing_imputed_values or {})

    for feature in missing_features:
        original[feature] = float("nan")
        cleaned[feature] = float("nan")
        imputed[feature] = float(overrides.get(feature, DEFAULT_VALUES[feature]))
    if pop_sentinel:
        original["Pop_Density"] = -200.0
        cleaned["Pop_Density"] = float("nan")
        imputed["Pop_Density"] = float(pop_imputed_value)
    if pop_missing:
        original["Pop_Density"] = float("nan")
        cleaned["Pop_Density"] = float("nan")
        imputed["Pop_Density"] = float(pop_imputed_value)
    if albedo_clipped:
        original["Albedo"] = 1.5
        cleaned["Albedo"] = float(albedo_clipped_value)
        imputed["Albedo"] = float(albedo_clipped_value)

    if explained_space == "imputed_standardized":
        explained = {
            feature: float((index + 1) * 0.25 - 0.75)
            for index, feature in enumerate(FEATURES)
        }
    else:
        explained = dict(imputed)

    ranked = sorted(
        FEATURES,
        key=lambda feature: (-abs(contribs[feature]), FEATURES.index(feature)),
    )
    feature_contributions = []
    for rank, feature in enumerate(ranked, start=1):
        value = float(contribs[feature])
        feature_contributions.append(
            {
                "rank": rank,
                "feature": feature,
                "original_value": original[feature],
                "cleaned_value": cleaned[feature],
                "explained_value": explained[feature],
                "explained_value_space": explained_space,
                "shap_value_c": value,
                "abs_shap_c": abs(value),
                "direction": _direction(value),
            }
        )

    reconstructed = float(base_value_c + sum(contribs.values()))
    prediction = (
        float(predicted_lst_c)
        if predicted_lst_c is not None
        else reconstructed
    )
    positive = sorted(
        ((feature, value) for feature, value in contribs.items() if value > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    negative = sorted(
        ((feature, value) for feature, value in contribs.items() if value < 0),
        key=lambda item: item[1],
    )
    pop_flag = 1 if (pop_sentinel or pop_missing) else 0
    albedo_flag = 1 if albedo_clipped else 0
    kind = explainer_kind or (
        "linear" if explained_space == "imputed_standardized" else "tree"
    )
    return {
        "City": city,
        "model": model,
        "base_value_c": float(base_value_c),
        "lst_pred_c": prediction,
        "reconstructed_pred_c": reconstructed,
        "reconciliation_error_c": abs(reconstructed - prediction),
        "contributions": {feature: float(contribs[feature]) for feature in FEATURES},
        "most_influential_positive": positive[0] if positive else None,
        "most_influential_negative": negative[0] if negative else None,
        "status": status,
        "pop_density_missing": pop_flag,
        "albedo_clipped": albedo_flag,
        "total_positive_c": float(sum(value for _, value in positive)),
        "total_negative_c": float(sum(value for _, value in negative)),
        "feature_contributions": feature_contributions,
        "summary": "Synthetic Phase 10.2 explanation fixture.",
        "input_metadata": dict(input_metadata or {}),
        "explainer_kind": kind,
    }


def make_prediction(explanation: dict, **overrides) -> dict:
    record = {
        "City": explanation["City"],
        "model": explanation["model"],
        "lst_pred_c": explanation["lst_pred_c"],
        "status": explanation["status"],
        "pop_density_missing": explanation["pop_density_missing"],
        "albedo_clipped": explanation["albedo_clipped"],
    }
    for item in explanation["feature_contributions"]:
        record[item["feature"]] = item["cleaned_value"]
    record.update(overrides)
    return record


def zero_sum_explanation(city: str, predicted: float, **kwargs) -> dict:
    return make_explanation(
        city=city,
        base_value_c=predicted,
        contributions=dict(ZERO_SUM_CONTRIBUTIONS),
        **kwargs,
    )


def all_strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        output: list[str] = []
        for item in value.values():
            output.extend(all_strings(item))
        return output
    if isinstance(value, (list, tuple)):
        output = []
        for item in value:
            output.extend(all_strings(item))
        return output
    return []


class AIInsightsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = AIInsightsEngine(
            PROJECT_ROOT,
            comparison_predictions=[10.0, 20.0, 30.0, 40.0, 50.0],
        )

    # 1. Single-city insight generation and required output structure.
    def test_single_city_insight_required_structure(self) -> None:
        explanation = make_explanation()
        prediction = make_prediction(explanation)
        result = self.engine.generate_city_insight(
            explanation, prediction=prediction
        )
        expected_keys = {
            "City",
            "model",
            "predicted_lst_c",
            "base_value_c",
            "overall_summary",
            "temperature_category",
            "temperature_category_code",
            "key_positive_contributions",
            "key_negative_contributions",
            "environmental_insights",
            "recommendations",
            "data_quality_warnings",
            "model_limitations",
            "temperature_insights",
            "temperature_comparison",
            "input_metadata",
            "reconciliation",
            "feature_units",
        }
        self.assertTrue(expected_keys.issubset(result.keys()))
        self.assertEqual(result["City"], "Synthetic City")
        self.assertEqual(result["model"], "xgboost_group")
        self.assertAlmostEqual(result["predicted_lst_c"], 33.8)
        self.assertAlmostEqual(result["base_value_c"], 35.0)
        self.assertTrue(result["prediction_matches_explanation"])
        self.assertEqual(len(result["environmental_insights"]), 7)
        self.assertEqual(len(result["temperature_insights"]), 1)
        self.assertTrue(result["model_limitations"])
        self.assertIsInstance(result["overall_summary"], str)
        self.assertGreater(len(result["overall_summary"]), 100)
        categories = [
            item["insight_category"]
            for item in result["environmental_insights"]
        ]
        self.assertEqual(
            sorted(categories),
            sorted(
                [
                    "vegetation",
                    "built_up_environment",
                    "built_up_environment",
                    "water_related",
                    "albedo",
                    "terrain",
                    "population_density",
                ]
            ),
        )
        self.assertNotIn("confidence", result)
        self.assertNotIn("confidence_score", result)

    def test_explanation_only_matches_prediction_supplied_insights(self) -> None:
        explanation = make_explanation(input_metadata={"Site_ID": "S-1"})
        without_prediction = self.engine.generate_city_insight(explanation)
        with_prediction = self.engine.generate_city_insight(
            explanation, prediction=make_prediction(explanation)
        )
        self.assertFalse(without_prediction["prediction_matches_explanation"])
        self.assertTrue(with_prediction["prediction_matches_explanation"])
        self.assertEqual(
            without_prediction["overall_summary"],
            with_prediction["overall_summary"],
        )
        self.assertEqual(
            without_prediction["key_positive_contributions"],
            with_prediction["key_positive_contributions"],
        )
        self.assertEqual(
            dict(without_prediction["input_metadata"]),
            {"Site_ID": "S-1"},
        )

    def test_prediction_mismatches_are_rejected(self) -> None:
        explanation = make_explanation()
        prediction = make_prediction(explanation)
        bad_cases = [
            {"City": "Other City"},
            {"model": "linear_random"},
            {"lst_pred_c": explanation["lst_pred_c"] + 0.01},
            {"pop_density_missing": 1},
            {"albedo_clipped": 1},
            {"status": "failed"},
            {"NDVI": 0.99},
        ]
        for override in bad_cases:
            with self.subTest(override=override):
                bad_prediction = dict(prediction)
                bad_prediction.update(override)
                with self.assertRaises(AIInsightsError):
                    self.engine.generate_city_insight(
                        explanation, prediction=bad_prediction
                    )
        wrong_city = {**prediction, "City": "Other City"}
        with self.assertRaises(AIInsightsError) as context:
            self.engine.generate_city_insight(explanation, prediction=wrong_city)
        self.assertIn("different cities", str(context.exception))

    # 2. Batch insights and batch comparison.
    def test_batch_insights_and_batch_comparison(self) -> None:
        explanations = [
            zero_sum_explanation("City A", 40.0),
            zero_sum_explanation("City B", 30.0),
            zero_sum_explanation("City C", 35.0),
        ]
        engine = AIInsightsEngine(
            PROJECT_ROOT, comparison_predictions=[20, 25, 30, 35, 40]
        )
        results = engine.generate_batch_insights(explanations)
        self.assertEqual([item["City"] for item in results], ["City A", "City B", "City C"])
        ranks = [item["batch_comparison"]["supplied_rank_warmest"] for item in results]
        self.assertEqual(ranks, [1, 3, 2])
        for item in results:
            batch = item["batch_comparison"]
            self.assertEqual(batch["supplied_n_cities"], 3)
            self.assertEqual(batch["supplied_warmest_city"], "City A")
            self.assertEqual(batch["supplied_coolest_city"], "City B")
            self.assertAlmostEqual(batch["supplied_warmest_lst_c"], 40.0)
            self.assertAlmostEqual(batch["supplied_coolest_lst_c"], 30.0)
            self.assertAlmostEqual(batch["supplied_batch_median_c"], 35.0)
        city_a = results[0]["batch_comparison"]
        city_b = results[1]["batch_comparison"]
        city_c = results[2]["batch_comparison"]
        self.assertAlmostEqual(city_a["difference_from_supplied_median_c"], 5.0)
        self.assertAlmostEqual(city_a["difference_from_supplied_warmest_c"], 0.0)
        self.assertAlmostEqual(city_a["difference_from_supplied_coolest_c"], 10.0)
        self.assertAlmostEqual(city_b["difference_from_supplied_median_c"], -5.0)
        self.assertAlmostEqual(city_b["difference_from_supplied_warmest_c"], -10.0)
        self.assertAlmostEqual(city_b["difference_from_supplied_coolest_c"], 0.0)
        self.assertAlmostEqual(city_c["difference_from_supplied_median_c"], 0.0)
        self.assertAlmostEqual(city_c["difference_from_supplied_warmest_c"], -5.0)
        self.assertAlmostEqual(city_c["difference_from_supplied_coolest_c"], 5.0)
        self.assertEqual(results[0]["temperature_category_code"], "above_q3")
        self.assertEqual(results[1]["temperature_category_code"], "median_to_q3")
        self.assertEqual(results[2]["temperature_category_code"], "median_to_q3")
        self.assertIn("supplied batch of 3 cities", results[0]["overall_summary"])
        self.assertIn("not a global city ranking", results[0]["batch_comparison"]["note"])

    def test_batch_ties_share_minimum_rank(self) -> None:
        explanations = [
            zero_sum_explanation("City A", 30.0),
            zero_sum_explanation("City B", 30.0),
            zero_sum_explanation("City C", 20.0),
        ]
        results = self.engine.generate_batch_insights(explanations)
        ranks = [item["batch_comparison"]["supplied_rank_warmest"] for item in results]
        self.assertEqual(ranks, [1, 1, 3])

    def test_batch_predictions_alignment_and_mismatch(self) -> None:
        explanations = [
            zero_sum_explanation("City A", 40.0),
            zero_sum_explanation("City B", 30.0),
        ]
        predictions = [
            make_prediction(explanations[0]),
            make_prediction(explanations[1]),
        ]
        results = self.engine.generate_batch_insights(
            explanations, predictions=list(reversed(predictions))
        )
        self.assertTrue(all(item["prediction_matches_explanation"] for item in results))

        with self.assertRaises(AIInsightsError):
            self.engine.generate_batch_insights(
                explanations, predictions=[predictions[0]]
            )
        with self.assertRaises(AIInsightsError) as context:
            self.engine.generate_batch_insights(
                explanations,
                predictions=[
                    make_prediction(explanations[0], City="Wrong A"),
                    make_prediction(explanations[1], City="Wrong B"),
                ],
            )
        self.assertIn("do not align", str(context.exception))

    # 3. Temperature categories, percentiles, fences, cohort metadata.
    def test_temperature_category_quartiles_percentile_and_fences(self) -> None:
        expected_categories = {
            15.0: ("below_q1", 0.2),
            20.0: ("q1_to_median", 0.4),
            30.0: ("median_to_q3", 0.6),
            35.0: ("median_to_q3", 0.6),
            40.0: ("median_to_q3", 0.8),
            45.0: ("above_q3", 0.8),
            65.0: ("above_q3", 1.0),
            75.0: ("above_q3", 1.0),
            -5.0: ("below_q1", 0.0),
            -15.0: ("below_q1", 0.0),
        }
        for predicted, (code, percentile) in expected_categories.items():
            with self.subTest(predicted=predicted):
                result = self.engine.generate_city_insight(
                    zero_sum_explanation("Category City", predicted)
                )
                comparison = result["temperature_comparison"]
                self.assertEqual(comparison["code"], code)
                self.assertEqual(result["temperature_category_code"], code)
                self.assertAlmostEqual(comparison["cohort_q1_c"], 20.0)
                self.assertAlmostEqual(comparison["cohort_median_c"], 30.0)
                self.assertAlmostEqual(comparison["cohort_q3_c"], 40.0)
                self.assertAlmostEqual(comparison["cohort_iqr_c"], 20.0)
                self.assertAlmostEqual(comparison["percentile_rank"], percentile)
                self.assertAlmostEqual(
                    comparison["difference_from_cohort_median_c"],
                    predicted - 30.0,
                )
                self.assertEqual(
                    result["temperature_category"],
                    comparison["label"],
                )

        high = self.engine.generate_city_insight(
            zero_sum_explanation("High City", 75.0)
        )["temperature_comparison"]
        self.assertEqual(high["unusual_status"], "unusually_high")
        self.assertTrue(high["is_unusually_high"])
        self.assertFalse(high["is_unusually_low"])
        low = self.engine.generate_city_insight(
            zero_sum_explanation("Low City", -15.0)
        )["temperature_comparison"]
        self.assertEqual(low["unusual_status"], "unusually_low")
        self.assertTrue(low["is_unusually_low"])
        normal = self.engine.generate_city_insight(
            zero_sum_explanation("Normal City", 65.0)
        )["temperature_comparison"]
        self.assertEqual(normal["unusual_status"], "not_unusual")
        self.assertIn("not official heat-risk", normal["interpretation_note"])

    def test_small_and_insufficient_comparison_cohorts(self) -> None:
        small_values = [10.0, 20.0, 30.0]
        cases = {
            15.0: "below_cohort_median",
            20.0: "at_cohort_median",
            25.0: "above_cohort_median",
        }
        for predicted, code in cases.items():
            with self.subTest(predicted=predicted):
                result = self.engine.generate_city_insight(
                    zero_sum_explanation("Small Cohort", predicted),
                    comparison_predictions=small_values,
                )
                comparison = result["temperature_comparison"]
                self.assertEqual(comparison["code"], code)
                self.assertEqual(
                    comparison["unusual_status"],
                    "not_assessed_small_sample",
                )
                self.assertIn("n=3", comparison["reason"])

        single = self.engine.generate_city_insight(
            zero_sum_explanation("Single Cohort", 30.0),
            comparison_predictions=[30.0],
        )["temperature_comparison"]
        self.assertEqual(single["code"], "insufficient_comparison_data")
        self.assertEqual(single["unusual_status"], "not_assessed_insufficient_data")
        self.assertIsNone(single["percentile_rank"])
        self.assertIn("Fewer than two", single["reason"])

        zero_iqr = self.engine.generate_city_insight(
            zero_sum_explanation("Zero IQR", 30.0),
            comparison_predictions=[30.0, 30.0, 30.0, 30.0],
        )["temperature_comparison"]
        self.assertEqual(zero_iqr["unusual_status"], "not_assessed_zero_iqr")
        self.assertIn("IQR is zero", zero_iqr["reason"])

    def test_default_reference_cohort_metadata_and_disclosures(self) -> None:
        engine = AIInsightsEngine(PROJECT_ROOT)
        result = engine.generate_city_insight(make_explanation())
        comparison = result["temperature_comparison"]
        dataset = comparison["comparison_dataset"]
        self.assertTrue(dataset["is_default_reference"])
        self.assertEqual(dataset["name"], "30-city saved-pipeline reference cohort")
        self.assertEqual(
            dataset["source_path"],
            "outputs/predictions/saved_pipeline_citymean_check.csv",
        )
        self.assertEqual(dataset["column"], DEFAULT_REFERENCE_COLUMN)
        self.assertEqual(dataset["n"], 30)
        self.assertEqual(dataset["reference_model"], DEFAULT_REFERENCE_MODEL)
        self.assertTrue(dataset["model_matches_reference"])
        self.assertEqual(dataset["in_sample_cities"], 24)
        self.assertEqual(dataset["unseen_cities"], 6)
        self.assertTrue(dataset["relative_context_only"])
        self.assertFalse(dataset["independent_validation_benchmark"])
        provenance = dataset["provenance_note"]
        self.assertIn("24 cities were in the model's training cities", provenance)
        self.assertIn("6 were unseen-city held-out cities", provenance)
        self.assertIn("not an independent validation benchmark", provenance)
        self.assertIn("relative context only", provenance)
        self.assertIn("not an independent validation benchmark", result["overall_summary"])
        self.assertIn("24 in-sample and 6 unseen-city predictions", result["overall_summary"])
        self.assertIn("not official heat-risk classifications", result["overall_summary"])
        self.assertIn("global city rankings", result["overall_summary"])
        self.assertTrue(
            any(
                "not an independent validation benchmark" in limitation
                for limitation in result["model_limitations"]
            )
        )
        self.assertEqual(
            [warning["warning_code"] for warning in result["data_quality_warnings"]],
            [],
        )

    def test_default_reference_model_mismatch_warning(self) -> None:
        engine = AIInsightsEngine(PROJECT_ROOT)
        explanation = make_explanation(
            model="linear_random", explained_space="imputed_standardized"
        )
        result = engine.generate_city_insight(explanation)
        dataset = result["temperature_comparison"]["comparison_dataset"]
        self.assertFalse(dataset["model_matches_reference"])
        codes = [
            warning["warning_code"] for warning in result["data_quality_warnings"]
        ]
        self.assertIn("comparison_model_mismatch", codes)
        self.assertIn("differs from", result["overall_summary"])
        self.assertIn("not model-matched", result["overall_summary"])
        self.assertTrue(
            any(
                "not model-matched" in limitation
                for limitation in result["model_limitations"]
            )
        )
        self.assertTrue(
            any(
                "standardized feature space" in limitation
                for limitation in result["model_limitations"]
            )
        )

    def test_missing_default_reference_raises_clear_error(self) -> None:
        engine = AIInsightsEngine(
            PROJECT_ROOT,
            reference_path=PROJECT_ROOT / "missing_reference_file.csv",
        )
        with self.assertRaises(AIInsightsError) as context:
            engine.generate_city_insight(make_explanation())
        self.assertIn("comparison_predictions", str(context.exception))
        configured = AIInsightsEngine(
            PROJECT_ROOT,
            reference_path=PROJECT_ROOT / "missing_reference_file.csv",
            comparison_predictions=[30.0, 31.0, 32.0, 33.0],
        )
        result = configured.generate_city_insight(make_explanation())
        self.assertFalse(
            result["temperature_comparison"]["comparison_dataset"][
                "is_default_reference"
            ]
        )

    # 4. Strongest contributions and evidence traceability.
    def test_strongest_positive_negative_and_evidence_traceability(self) -> None:
        explanation = make_explanation()
        result = self.engine.generate_city_insight(explanation)
        positive = result["key_positive_contributions"]
        negative = result["key_negative_contributions"]
        self.assertEqual(
            [item["feature"] for item in positive],
            ["NDBI", "Built_Fraction", "MNDWI"],
        )
        self.assertEqual(
            [item["feature"] for item in negative],
            ["NDVI", "DEM", "Pop_Density"],
        )
        self.assertEqual(
            [item["shap_contribution_c"] for item in positive],
            [1.25, 0.55, 0.4],
        )
        self.assertEqual(
            [item["shap_contribution_c"] for item in negative],
            [-2.0, -1.5, -0.2],
        )
        self.assertTrue(
            all(item["contribution_direction"] == "increases" for item in positive)
        )
        self.assertTrue(
            all(item["contribution_direction"] == "decreases" for item in negative)
        )
        items_by_feature = {
            item["feature"]: item
            for item in explanation["feature_contributions"]
        }
        for contribution in positive + negative:
            feature = contribution["feature"]
            items = contribution["evidence_fields"]
            self.assertAlmostEqual(
                items[f"feature_contributions[{feature}].shap_value_c"],
                explanation["contributions"][feature],
            )
            self.assertAlmostEqual(
                items[f"contributions.{feature}"],
                explanation["contributions"][feature],
            )
            self.assertAlmostEqual(
                items[f"feature_contributions[{feature}].original_value"],
                items_by_feature[feature]["original_value"],
            )
            self.assertAlmostEqual(
                items[f"feature_contributions[{feature}].explained_value"],
                items_by_feature[feature]["explained_value"],
            )
        for insight in result["environmental_insights"]:
            feature = insight["supporting_feature"]
            items = insight["evidence_fields"]
            self.assertAlmostEqual(
                insight["shap_contribution_c"],
                explanation["contributions"][feature],
            )
            self.assertAlmostEqual(
                items[f"feature_contributions[{feature}].shap_value_c"],
                explanation["contributions"][feature],
            )
            self.assertAlmostEqual(
                items[f"feature_contributions[{feature}].explained_value"],
                items_by_feature[feature]["explained_value"],
            )
            self.assertEqual(
                items[f"feature_contributions[{feature}].explained_value_space"],
                items_by_feature[feature]["explained_value_space"],
            )
            self.assertEqual(
                items[f"contributions.{feature}"],
                explanation["contributions"][feature],
            )
            self.assertIn("feature_contributions[feature=", insight["evidence_source"])
            self.assertEqual(insight["value_status"], "observed")
            for required in (
                "insight_category",
                "title",
                "description",
                "supporting_feature",
                "original_input_value",
                "cleaned_value",
                "explained_value",
                "explained_value_space",
                "shap_contribution_c",
                "contribution_direction",
                "evidence_source",
                "limitation_note",
            ):
                self.assertIn(required, insight)
        limited = self.engine.generate_city_insight(explanation, top_n=1)
        self.assertEqual(len(limited["key_positive_contributions"]), 1)
        self.assertEqual(len(limited["key_negative_contributions"]), 1)
        self.assertEqual(limited["key_positive_contributions"][0]["feature"], "NDBI")
        self.assertEqual(limited["key_negative_contributions"][0]["feature"], "NDVI")

    # 5. Categories, feature units and cautious feature descriptions.
    def test_environmental_insight_categories_and_units(self) -> None:
        explanation = make_explanation()
        result = self.engine.generate_city_insight(explanation)
        insights = {
            item["supporting_feature"]: item
            for item in result["environmental_insights"]
        }
        self.assertEqual(set(insights), set(FEATURES))
        for feature, (category, _) in FEATURE_CATEGORIES.items():
            self.assertEqual(insights[feature]["insight_category"], category)
        self.assertEqual(insights["NDBI"]["insight_category"], "built_up_environment")
        self.assertEqual(
            insights["Built_Fraction"]["insight_category"],
            "built_up_environment",
        )
        self.assertIn("GHSL population count per 100 m cell", insights["Pop_Density"]["description"])
        self.assertIn("not persons/km²", insights["Pop_Density"]["description"])
        self.assertIn("m² per 100 m cell", insights["Built_Fraction"]["description"])
        self.assertIn("does not measure actual water availability", insights["MNDWI"]["description"])
        self.assertIn("water availability", insights["MNDWI"]["limitation_note"])
        self.assertIn("not evidence that elevation", insights["DEM"]["limitation_note"].lower())
        self.assertIn("non-causal", insights["NDVI"]["limitation_note"].lower())
        self.assertIn("NDVI", insights["NDVI"]["description"])
        self.assertEqual(insights["NDVI"]["contribution_direction"], "decreases")
        self.assertAlmostEqual(insights["NDVI"]["explained_value"], 0.2)
        self.assertEqual(insights["NDVI"]["explained_value_space"], "imputed_feature")
        self.assertEqual(insights["DEM"]["insight_category"], "terrain")
        self.assertEqual(insights["Albedo"]["insight_category"], "albedo")
        self.assertEqual(insights["MNDWI"]["insight_category"], "water_related")
        self.assertEqual(result["feature_units"]["Pop_Density"], "GHSL population count per 100 m cell (not persons/km²)")
        self.assertIn("m² per 100 m cell", result["feature_units"]["Built_Fraction"])
        self.assertIn("°C", result["overall_summary"])

    # 6. Missing population sentinel / NaN handling.
    def test_population_sentinel_and_explicit_missing_handling(self) -> None:
        sentinel = make_explanation(pop_sentinel=True)
        result = self.engine.generate_city_insight(sentinel)
        pop = next(
            item
            for item in result["environmental_insights"]
            if item["supporting_feature"] == "Pop_Density"
        )
        self.assertEqual(pop["value_status"], "sentinel_imputed")
        self.assertEqual(pop["original_input_value"], -200.0)
        self.assertIsNone(pop["cleaned_value"])
        self.assertAlmostEqual(pop["explained_value"], 14.085877)
        self.assertIn("GHSL no-data sentinel", pop["description"])
        self.assertIn("median-imputed", pop["description"])
        self.assertIn("not persons/km²", pop["description"])
        self.assertIn("not an observed measurement", pop["limitation_note"])
        self.assertEqual(pop["contribution_direction"], "decreases")
        warnings = result["data_quality_warnings"]
        self.assertEqual([w["warning_code"] for w in warnings], ["pop_density_missing_sentinel"])
        self.assertEqual(warnings[0]["feature"], "Pop_Density")
        self.assertIsNone(warnings[0]["evidence_fields"]["feature_contributions[Pop_Density].cleaned_value"])
        self.assertEqual(warnings[0]["evidence_fields"]["feature_contributions[Pop_Density].original_value"], -200.0)
        rec = next(
            item
            for item in result["recommendations"]
            if item["recommendation_id"] == "REC-POPULATION-DATA-01"
        )
        self.assertIn("not persons/km²", rec["rationale"])
        self.assertEqual(rec["supporting_features"], ["Pop_Density"])
        self.assertEqual(rec["evidence"][0]["value_status"], "sentinel_imputed")
        self.assertNotIn("REC-POPULATION-CONTEXT-01", [r["recommendation_id"] for r in result["recommendations"]])
        self.assertIn("no-data sentinel (-200)", result["overall_summary"])

        explicit_missing = make_explanation(pop_missing=True)
        missing_result = self.engine.generate_city_insight(explicit_missing)
        missing_pop = next(
            item
            for item in missing_result["environmental_insights"]
            if item["supporting_feature"] == "Pop_Density"
        )
        self.assertEqual(missing_pop["value_status"], "missing_imputed")
        self.assertIsNone(missing_pop["original_input_value"])
        self.assertIsNone(missing_pop["cleaned_value"])
        self.assertIn("was missing in the input", missing_pop["description"])
        self.assertEqual(
            [w["warning_code"] for w in missing_result["data_quality_warnings"]],
            ["pop_density_missing_imputed"],
        )

    def test_observed_population_material_contribution_recommendation(self) -> None:
        result = self.engine.generate_city_insight(make_explanation())
        ids = [item["recommendation_id"] for item in result["recommendations"]]
        self.assertIn("REC-POPULATION-CONTEXT-01", ids)
        self.assertNotIn("REC-POPULATION-DATA-01", ids)
        rec = next(
            item
            for item in result["recommendations"]
            if item["recommendation_id"] == "REC-POPULATION-CONTEXT-01"
        )
        self.assertIn("not persons/km²", rec["rationale"])
        self.assertIn("not evidence that population density is a causal driver", rec["rationale"])
        self.assertEqual(result["data_quality_warnings"], [])

    # 7. Albedo clipping and missing-albedo handling.
    def test_albedo_clipping_disclosure_and_recommendation(self) -> None:
        explanation = make_explanation(albedo_clipped=True)
        result = self.engine.generate_city_insight(explanation)
        albedo = next(
            item
            for item in result["environmental_insights"]
            if item["supporting_feature"] == "Albedo"
        )
        self.assertEqual(albedo["value_status"], "clipped")
        self.assertEqual(albedo["original_input_value"], 1.5)
        self.assertEqual(albedo["cleaned_value"], 1.0)
        self.assertEqual(albedo["explained_value"], 1.0)
        self.assertIn("outside the valid [0, 1] reflectance range", albedo["description"])
        self.assertIn("clipped to 1", albedo["description"])
        self.assertIn("clipped by Phase 10.1", albedo["limitation_note"])
        self.assertIn("(clipped)", albedo["title"])
        warnings = {
            w["warning_code"]: w for w in result["data_quality_warnings"]
        }
        self.assertIn("albedo_clipped", warnings)
        self.assertEqual(
            warnings["albedo_clipped"]["evidence_fields"][
                "feature_contributions[Albedo].original_value"
            ],
            1.5,
        )
        self.assertEqual(
            warnings["albedo_clipped"]["evidence_fields"][
                "feature_contributions[Albedo].cleaned_value"
            ],
            1.0,
        )
        rec = next(
            item
            for item in result["recommendations"]
            if item["recommendation_id"] == "REC-ALBEDO-01"
        )
        self.assertIn("clipped", rec["recommendation"])
        self.assertEqual(rec["evidence"][0]["value_status"], "clipped")
        self.assertIn("clipped (albedo_clipped=1)", result["overall_summary"])

    def test_missing_albedo_and_other_feature_imputation(self) -> None:
        explanation = make_explanation(
            missing_features=("Albedo", "NDVI"),
            missing_imputed_values={"Albedo": 0.25, "NDVI": 0.3},
        )
        result = self.engine.generate_city_insight(explanation)
        insights = {
            item["supporting_feature"]: item
            for item in result["environmental_insights"]
        }
        for feature, imputed_value in (("Albedo", 0.25), ("NDVI", 0.3)):
            insight = insights[feature]
            self.assertEqual(insight["value_status"], "missing_imputed")
            self.assertIsNone(insight["original_input_value"])
            self.assertIsNone(insight["cleaned_value"])
            self.assertAlmostEqual(insight["explained_value"], imputed_value)
            self.assertIn("median-imputed", insight["description"])
        warning_features = [
            (w["warning_code"], w["feature"])
            for w in result["data_quality_warnings"]
        ]
        self.assertIn(("feature_missing_imputed", "Albedo"), warning_features)
        self.assertIn(("feature_missing_imputed", "NDVI"), warning_features)
        ids = [r["recommendation_id"] for r in result["recommendations"]]
        self.assertIn("REC-ALBEDO-02", ids)
        self.assertIn("REC-VEGETATION-01", ids)
        vegetation = next(
            r for r in result["recommendations"] if r["recommendation_id"] == "REC-VEGETATION-01"
        )
        self.assertIn("imputed", vegetation["rationale"])

    # 8. Metadata preservation and exclusion from feature logic.
    def test_metadata_preserved_and_not_used_for_feature_logic(self) -> None:
        base = make_explanation()
        with_metadata = make_explanation(
            input_metadata={
                "Site_ID": "SITE-42",
                "source_file": "City_Example.csv",
                "year": 2020,
            }
        )
        result_base = self.engine.generate_city_insight(base)
        result_meta = self.engine.generate_city_insight(with_metadata)
        self.assertEqual(
            result_meta["input_metadata"],
            {
                "Site_ID": "SITE-42",
                "source_file": "City_Example.csv",
                "year": 2020,
            },
        )
        self.assertEqual(result_base["input_metadata"], {})
        self.assertEqual(result_base["overall_summary"], result_meta["overall_summary"])
        self.assertEqual(
            result_base["environmental_insights"],
            result_meta["environmental_insights"],
        )
        self.assertEqual(
            result_base["recommendations"],
            result_meta["recommendations"],
        )
        metadata_text = " ".join(
            all_strings(result_meta["environmental_insights"])
            + all_strings(result_meta["recommendations"])
            + [result_meta["overall_summary"]]
        )
        self.assertNotIn("SITE-42", metadata_text)
        self.assertNotIn("City_Example.csv", metadata_text)

    # 9. Recommendation rules and cautious wording.
    def test_recommendation_rules_cover_feature_patterns(self) -> None:
        explanation = make_explanation(
            contributions={
                "NDVI": 0.8,
                "NDBI": 1.1,
                "Built_Fraction": -0.7,
                "MNDWI": -0.5,
                "Albedo": 0.4,
                "DEM": 0.6,
                "Pop_Density": 0.05,
            }
        )
        result = self.engine.generate_city_insight(explanation)
        recs = {item["recommendation_id"]: item for item in result["recommendations"]}
        self.assertIn("REC-VEGETATION-DATA-01", recs)
        self.assertIn("REC-BUILT-01", recs)
        self.assertIn("REC-BUILT-DATA-01", recs)
        self.assertIn("REC-WATER-01", recs)
        self.assertIn("REC-ALBEDO-01", recs)
        self.assertIn("REC-TERRAIN-01", recs)
        self.assertNotIn("REC-POPULATION-CONTEXT-01", recs)
        self.assertEqual(recs["REC-BUILT-01"]["supporting_features"], ["NDBI"])
        self.assertEqual(
            recs["REC-BUILT-DATA-01"]["supporting_features"],
            ["Built_Fraction"],
        )
        for rec in result["recommendations"]:
            self.assertIn("not a causal claim", rec["caveat"])
            self.assertIn("not an estimate of the real-world temperature change", rec["caveat"])
            self.assertIn("SHAP contributions describe the saved model's behaviour", rec["caveat"])
            for feature in rec["supporting_features"]:
                self.assertIn(feature, FEATURES)
            for evidence in rec["evidence"]:
                self.assertIn("shap_contribution_c", evidence)
                self.assertIn("value_status", evidence)
                self.assertIn("evidence_fields", evidence)
                self.assertIn(
                    f"feature_contributions[{evidence['feature']}].shap_value_c",
                    evidence["evidence_fields"],
                )

    def test_unusual_value_recommendation_and_general_fallback(self) -> None:
        engine = AIInsightsEngine(
            PROJECT_ROOT, comparison_predictions=[10.0, 20.0, 30.0, 40.0, 50.0]
        )
        unusual = engine.generate_city_insight(
            zero_sum_explanation("Unusual City", 75.0)
        )
        self.assertIn(
            "REC-VERIFY-UNUSUAL-01",
            [item["recommendation_id"] for item in unusual["recommendations"]],
        )
        unusual_rec = next(
            item for item in unusual["recommendations"] if item["recommendation_id"] == "REC-VERIFY-UNUSUAL-01"
        )
        self.assertIn("not a safety or danger classification", unusual_rec["recommendation"])
        self.assertIn("not an official heat-risk classification", unusual_rec["rationale"])

        fallback_result = self.engine.generate_city_insight(
            make_explanation(
                city="Quiet City",
                base_value_c=30.0,
                contributions={feature: 0.0 for feature in FEATURES},
            ),
            comparison_predictions=[30.0, 30.0, 30.0, 30.0],
        )
        self.assertEqual(
            [item["recommendation_id"] for item in fallback_result["recommendations"]],
            ["REC-GENERAL-01"],
        )
        self.assertEqual(fallback_result["recommendations"][0]["evidence"], [])
        self.assertIn("materiality threshold", fallback_result["recommendations"][0]["rationale"])

    # 10. Validation and error handling.
    def test_invalid_explanations_are_rejected(self) -> None:
        explanation = make_explanation()
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight("not a mapping")

        missing_key = dict(explanation)
        missing_key.pop("base_value_c")
        with self.assertRaises(AIInsightsError) as context:
            self.engine.generate_city_insight(missing_key)
        self.assertIn("base_value_c", str(context.exception))

        missing_feature = dict(explanation)
        missing_feature["contributions"] = {
            key: value
            for key, value in explanation["contributions"].items()
            if key != "NDVI"
        }
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(missing_feature)

        duplicate_item = dict(explanation)
        duplicate_item["feature_contributions"] = list(
            explanation["feature_contributions"]
        ) + [dict(explanation["feature_contributions"][0])]
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(duplicate_item)

        wrong_direction = dict(explanation)
        wrong_direction["feature_contributions"] = [
            dict(item) for item in explanation["feature_contributions"]
        ]
        wrong_direction["feature_contributions"][0]["direction"] = "increases"
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(wrong_direction)

        wrong_shap = dict(explanation)
        wrong_shap["feature_contributions"] = [
            dict(item) for item in explanation["feature_contributions"]
        ]
        wrong_shap["feature_contributions"][0]["shap_value_c"] = 99.0
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(wrong_shap)

        wrong_reconstruction = dict(explanation)
        wrong_reconstruction["reconstructed_pred_c"] = (
            explanation["reconstructed_pred_c"] + 1.0
        )
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(wrong_reconstruction)

        wrong_error = dict(explanation)
        wrong_error["reconciliation_error_c"] = 0.5
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(wrong_error)

        bad_flag = dict(explanation)
        bad_flag["pop_density_missing"] = 2
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(bad_flag)

        bad_explained = dict(explanation)
        bad_explained["feature_contributions"] = [
            dict(item) for item in explanation["feature_contributions"]
        ]
        bad_explained["feature_contributions"][0]["explained_value"] = float("nan")
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(bad_explained)

    def test_invalid_batch_and_comparison_inputs_are_rejected(self) -> None:
        explanation = make_explanation()
        with self.assertRaises(AIInsightsError):
            self.engine.generate_batch_insights([])
        with self.assertRaises(AIInsightsError):
            self.engine.generate_batch_insights(explanation)
        with self.assertRaises(AIInsightsError):
            self.engine.generate_batch_insights("not a batch")
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(
                explanation, comparison_predictions=[]
            )
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(
                explanation, comparison_predictions=[30.0, float("nan")]
            )
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(
                explanation, comparison_predictions=["not numeric"]
            )
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(
                explanation,
                comparison_predictions=pd.DataFrame(
                    {"a": [1.0, 2.0], "b": [3.0, 4.0]}
                ),
            )
        with self.assertRaises(AIInsightsError):
            AIInsightsEngine(PROJECT_ROOT, material_contribution_c=-0.1)
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(explanation, top_n=0)
        with self.assertRaises(AIInsightsError):
            self.engine.generate_city_insight(explanation, top_n=True)
        with self.assertRaises(AIInsightsError):
            self.engine.analyze_city("Bad Values", ["not", "a", "mapping"])
        with self.assertRaises(AIInsightsError):
            self.engine.analyze_batch(pd.DataFrame())

    # 11. No causal or unsupported claims in generated text.
    def test_generated_text_is_cautious_and_non_causal(self) -> None:
        engine = AIInsightsEngine(PROJECT_ROOT)
        results = [
            engine.generate_city_insight(make_explanation()),
            engine.generate_city_insight(
                make_explanation(
                    city="Flagged City",
                    pop_sentinel=True,
                    albedo_clipped=True,
                )
            ),
            engine.generate_city_insight(
                make_explanation(
                    model="linear_random",
                    explained_space="imputed_standardized",
                )
            ),
        ]
        banned_patterns = [
            r"\bwill\s+(?:reduce|lower|cool|decrease|cut)\b",
            r"\bguarantee(?:s|d)?\b",
            r"\bproven\b",
            r"\bcauses?\b",
            r"\bproves?\b",
            r"\b(?:reduce|lower|cool|decrease)s?\s+(?:the\s+)?temperature\s+by\s+\d",
            r"\b(?:will|would)\s+reduce\s+.{0,30}\bby\s+\d",
        ]
        for result in results:
            text = "\n".join(all_strings(result))
            for pattern in banned_patterns:
                with self.subTest(pattern=pattern, city=result["City"]):
                    self.assertIsNone(
                        re.search(pattern, text, flags=re.IGNORECASE),
                        f"Unsupported claim pattern {pattern!r} found in text",
                    )
            self.assertIn("non-causal", result["overall_summary"])
            self.assertIn("not air temperature", result["overall_summary"])
            self.assertIn(
                "not official heat-risk classifications or global city rankings",
                result["overall_summary"],
            )
            self.assertIn(
                "not an independent validation benchmark",
                result["overall_summary"],
            )
            for recommendation in result["recommendations"]:
                self.assertIn("not a causal claim", recommendation["caveat"])
                self.assertNotIn("°C reduction", recommendation["recommendation"])
                self.assertNotRegex(
                    recommendation["recommendation"],
                    r"\b\d+(?:\.\d+)?\s*°C\b",
                )
            self.assertEqual(len(result["model_limitations"]), len(set(result["model_limitations"])))
            self.assertTrue(
                any(
                    "No numeric confidence score is assigned" in limitation
                    for limitation in result["model_limitations"]
                )
            )

    # 12. Reusable DataFrame helpers and Streamlit-compatible schemas.
    def test_dataframe_helpers_schema_and_values(self) -> None:
        explanations = [
            zero_sum_explanation("City A", 40.0),
            zero_sum_explanation("City B", 30.0),
            zero_sum_explanation("City C", 35.0),
        ]
        engine = AIInsightsEngine(
            PROJECT_ROOT, comparison_predictions=[20, 25, 30, 35, 40]
        )
        results = engine.generate_batch_insights(explanations)

        cities = city_insights_frame(results)
        self.assertEqual(list(cities.columns), CITY_INSIGHTS_COLUMNS)
        self.assertEqual(cities.shape, (3, len(CITY_INSIGHTS_COLUMNS)))
        self.assertEqual(cities["City"].tolist(), ["City A", "City B", "City C"])
        self.assertEqual(cities["supplied_rank_warmest"].tolist(), [1, 3, 2])
        self.assertEqual(cities["comparison_cohort_n"].tolist(), [5, 5, 5])
        self.assertEqual(cities["warning_count"].tolist(), [0, 0, 0])
        self.assertTrue((cities["recommendation_count"] > 0).all())
        self.assertEqual(
            city_insights_frame(results[0]).shape,
            (1, len(CITY_INSIGHTS_COLUMNS)),
        )

        batch = batch_comparison_frame(results)
        self.assertEqual(list(batch.columns), BATCH_COMPARISON_COLUMNS)
        self.assertEqual(batch.shape, (3, len(BATCH_COMPARISON_COLUMNS)))
        self.assertEqual(batch["supplied_warmest_city"].tolist(), ["City A", "City A", "City A"])
        single_batch = batch_comparison_frame(results[0])
        self.assertEqual(single_batch.shape, (1, len(BATCH_COMPARISON_COLUMNS)))

        features = feature_insights_frame(results)
        self.assertEqual(list(features.columns), FEATURE_INSIGHT_COLUMNS)
        self.assertEqual(features.shape, (21, len(FEATURE_INSIGHT_COLUMNS)))
        self.assertEqual(
            features["City"].value_counts().to_dict(),
            {"City A": 7, "City C": 7, "City B": 7},
        )
        self.assertEqual(
            set(features["insight_category"]),
            {
                "vegetation",
                "built_up_environment",
                "water_related",
                "albedo",
                "terrain",
                "population_density",
            },
        )

        recs = recommendation_summary_frame(results)
        self.assertEqual(list(recs.columns), RECOMMENDATION_COLUMNS)
        self.assertGreater(len(recs), 0)
        self.assertTrue(recs["evidence_summary"].str.contains("SHAP").any())
        self.assertTrue(recs["supporting_features"].str.len().gt(0).any())
        single_recs = recommendation_summary_frame(results[0])
        self.assertEqual(list(single_recs.columns), RECOMMENDATION_COLUMNS)
        self.assertEqual(len(single_recs), len(results[0]["recommendations"]))

        diffs = temperature_differences_frame(results)
        self.assertEqual(list(diffs.columns), TEMPERATURE_DIFFERENCE_COLUMNS)
        self.assertEqual(len(diffs), 3)
        pair_ab = diffs[
            (diffs["City_A"] == "City A") & (diffs["City_B"] == "City B")
        ].iloc[0]
        self.assertAlmostEqual(pair_ab["difference_a_minus_b_c"], 10.0)
        self.assertEqual(pair_ab["warmer_city"], "City A")
        pair_bc = diffs[
            (diffs["City_A"] == "City B") & (diffs["City_B"] == "City C")
        ].iloc[0]
        self.assertAlmostEqual(pair_bc["difference_a_minus_b_c"], -5.0)
        self.assertEqual(pair_bc["warmer_city"], "City C")

    def test_dataframe_helpers_reject_invalid_results(self) -> None:
        for helper in (
            city_insights_frame,
            batch_comparison_frame,
            feature_insights_frame,
            recommendation_summary_frame,
            temperature_differences_frame,
        ):
            with self.subTest(helper=helper.__name__):
                with self.assertRaises(AIInsightsError):
                    helper([])
                with self.assertRaises(AIInsightsError):
                    helper("not results")
                with self.assertRaises(AIInsightsError):
                    helper([123])
        malformed = {"City": "Only City", "predicted_lst_c": 30.0}
        with self.assertRaises(AIInsightsError):
            feature_insights_frame(malformed)
        with self.assertRaises(AIInsightsError):
            recommendation_summary_frame(malformed)

    def test_linear_explained_space_and_limitation_disclosure(self) -> None:
        explanation = make_explanation(
            model="linear_random",
            explained_space="imputed_standardized",
        )
        result = self.engine.generate_city_insight(explanation)
        self.assertEqual(result["explainer_kind"], "linear")
        for insight in result["environmental_insights"]:
            self.assertEqual(insight["explained_value_space"], "imputed_standardized")
            self.assertIn("standardized feature space", insight["limitation_note"])
        self.assertTrue(
            any(
                "standardized feature space" in limitation
                for limitation in result["model_limitations"]
            )
        )


class AIInsightsRealIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = AIInsightsEngine(PROJECT_ROOT)
        cls.prediction_engine = PredictionEngine(PROJECT_ROOT)
        cls.shap_engine = ShapInferenceEngine(PROJECT_ROOT, model="xgboost_group")
        cls.values = {
            "NDVI": 0.20,
            "NDBI": -0.05,
            "MNDWI": -0.15,
            "Albedo": 0.18,
            "DEM": 100.0,
            "Pop_Density": 50.0,
            "Built_Fraction": 3000.0,
        }

    def test_real_xgboost_single_integration(self) -> None:
        explanation = self.shap_engine.explain_single(
            "Example City", self.values
        )
        prediction = self.prediction_engine.predict_single(
            "Example City", self.values
        )
        result = self.engine.analyze_city(
            "Example City",
            self.values,
            metadata={"Site_ID": "EX-1"},
        )
        self.assertEqual(result["City"], "Example City")
        self.assertEqual(result["model"], "xgboost_group")
        self.assertAlmostEqual(
            result["predicted_lst_c"], explanation["lst_pred_c"], places=9
        )
        self.assertAlmostEqual(
            result["predicted_lst_c"], prediction["lst_pred_c"], places=9
        )
        self.assertAlmostEqual(result["predicted_lst_c"], 32.956963, places=5)
        self.assertAlmostEqual(result["base_value_c"], 35.082783, places=5)
        self.assertAlmostEqual(
            result["base_value_c"], explanation["base_value_c"], places=9
        )
        self.assertAlmostEqual(
            result["reconciliation"]["reconstructed_pred_c"], 32.962202, places=5
        )
        self.assertAlmostEqual(
            result["reconciliation"]["reconciliation_error_c"], 0.005239, places=5
        )
        self.assertTrue(result["prediction_matches_explanation"])
        self.assertEqual(result["input_metadata"], {"Site_ID": "EX-1"})
        expected_shap = {
            "NDVI": -2.961963,
            "DEM": -2.023039,
            "NDBI": 1.275826,
            "MNDWI": 0.659172,
            "Albedo": 0.508180,
            "Built_Fraction": 0.459502,
            "Pop_Density": -0.038257,
        }
        insights = {
            item["supporting_feature"]: item
            for item in result["environmental_insights"]
        }
        for feature, expected in expected_shap.items():
            self.assertAlmostEqual(
                insights[feature]["shap_contribution_c"], expected, places=5
            )
            self.assertAlmostEqual(
                insights[feature]["shap_contribution_c"],
                explanation["contributions"][feature],
                places=9,
            )
            self.assertEqual(
                insights[feature]["value_status"],
                "observed",
            )
        self.assertEqual(
            [item["feature"] for item in result["key_positive_contributions"]],
            ["NDBI", "MNDWI", "Albedo"],
        )
        self.assertEqual(
            [item["feature"] for item in result["key_negative_contributions"]],
            ["NDVI", "DEM", "Pop_Density"],
        )
        dataset = result["temperature_comparison"]["comparison_dataset"]
        self.assertTrue(dataset["is_default_reference"])
        self.assertEqual(dataset["n"], 30)
        self.assertEqual(dataset["in_sample_cities"], 24)
        self.assertEqual(dataset["unseen_cities"], 6)
        self.assertTrue(dataset["model_matches_reference"])
        self.assertEqual(result["data_quality_warnings"], [])
        self.assertIn("not an independent validation benchmark", result["overall_summary"])
        self.assertIn("24 in-sample and 6 unseen-city predictions", result["overall_summary"])
        self.assertIn("non-causal", result["overall_summary"])
        self.assertIn("not air temperature", result["overall_summary"])
        self.assertTrue(
            any(
                "24 in-sample and 6 unseen-city" in limitation
                for limitation in result["model_limitations"]
            )
        )
        self.assertEqual(result["explainer_kind"], "tree")

    def test_real_xgboost_flagged_inputs_integration(self) -> None:
        flagged_values = {
            **self.values,
            "Pop_Density": -200,
            "Albedo": 1.5,
        }
        explanation = self.shap_engine.explain_single(
            "Sentinel Row", flagged_values
        )
        result = self.engine.analyze_city(
            "Sentinel Row",
            flagged_values,
            metadata={"Site_ID": "SENT-1"},
        )
        self.assertAlmostEqual(result["predicted_lst_c"], 22.839258, places=5)
        self.assertAlmostEqual(
            result["predicted_lst_c"], explanation["lst_pred_c"], places=9
        )
        self.assertEqual(result["pop_density_missing"], 1)
        self.assertEqual(result["albedo_clipped"], 1)
        self.assertEqual(result["input_metadata"], {"Site_ID": "SENT-1"})
        insights = {
            item["supporting_feature"]: item
            for item in result["environmental_insights"]
        }
        pop = insights["Pop_Density"]
        self.assertEqual(pop["value_status"], "sentinel_imputed")
        self.assertEqual(pop["original_input_value"], -200.0)
        self.assertIsNone(pop["cleaned_value"])
        self.assertAlmostEqual(pop["explained_value"], 14.085877, places=5)
        self.assertAlmostEqual(pop["shap_contribution_c"], -0.219686, places=5)
        albedo = insights["Albedo"]
        self.assertEqual(albedo["value_status"], "clipped")
        self.assertEqual(albedo["original_input_value"], 1.5)
        self.assertEqual(albedo["cleaned_value"], 1.0)
        self.assertEqual(albedo["explained_value"], 1.0)
        self.assertAlmostEqual(albedo["shap_contribution_c"], -8.722828, places=5)
        codes = [
            warning["warning_code"] for warning in result["data_quality_warnings"]
        ]
        self.assertEqual(codes, ["pop_density_missing_sentinel", "albedo_clipped"])
        recommendation_ids = [
            item["recommendation_id"] for item in result["recommendations"]
        ]
        self.assertIn("REC-POPULATION-DATA-01", recommendation_ids)
        self.assertIn("REC-ALBEDO-01", recommendation_ids)
        self.assertIn("REC-VERIFY-UNUSUAL-01", recommendation_ids)
        self.assertIn("no-data sentinel (-200)", result["overall_summary"])
        self.assertIn("clipped (albedo_clipped=1)", result["overall_summary"])
        for insight in result["environmental_insights"]:
            self.assertIn(
                insight["supporting_feature"],
                explanation["contributions"],
            )

    def test_real_batch_integration_with_actual_phase10_outputs(self) -> None:
        frame = pd.DataFrame(
            [
                {"City": "Example City", "Site_ID": "B-1", **self.values},
                {
                    "City": "Sentinel Row",
                    "Site_ID": "B-2",
                    **{**self.values, "Pop_Density": -200, "Albedo": 1.5},
                },
                {
                    "City": "Third City",
                    "Site_ID": "B-3",
                    **{**self.values, "NDVI": 0.40, "Albedo": 0.20},
                },
            ]
        )
        predictions = self.prediction_engine.predict_batch(frame)
        explanations = self.shap_engine.explain_batch(frame)
        results = self.engine.analyze_batch(frame)
        self.assertEqual(len(results), 3)
        self.assertEqual(
            [item["City"] for item in results],
            ["Example City", "Sentinel Row", "Third City"],
        )
        for index, result in enumerate(results):
            self.assertAlmostEqual(
                result["predicted_lst_c"],
                predictions.at[index, "lst_pred_c"],
                places=9,
            )
            self.assertAlmostEqual(
                result["predicted_lst_c"],
                explanations[index]["lst_pred_c"],
                places=9,
            )
            self.assertAlmostEqual(
                result["base_value_c"],
                explanations[index]["base_value_c"],
                places=9,
            )
            self.assertEqual(
                result["input_metadata"]["Site_ID"],
                frame.at[index, "Site_ID"],
            )
            self.assertTrue(result["prediction_matches_explanation"])
            self.assertIsNotNone(result["batch_comparison"])
            self.assertEqual(result["batch_comparison"]["supplied_n_cities"], 3)
            ndvi_insight = next(
                item
                for item in result["environmental_insights"]
                if item["supporting_feature"] == "NDVI"
            )
            self.assertAlmostEqual(
                ndvi_insight["shap_contribution_c"],
                explanations[index]["contributions"]["NDVI"],
                places=9,
            )
        predicted_values = predictions["lst_pred_c"].astype(float).tolist()
        expected_ranks = (
            pd.Series(predicted_values)
            .rank(method="min", ascending=False)
            .astype(int)
            .tolist()
        )
        self.assertEqual(
            [
                item["batch_comparison"]["supplied_rank_warmest"]
                for item in results
            ],
            expected_ranks,
        )
        self.assertAlmostEqual(
            sum(item["batch_comparison"]["supplied_batch_median_c"] for item in results) / 3.0,
            float(np.median(predicted_values)),
        )
        cities = city_insights_frame(results)
        self.assertEqual(list(cities.columns), CITY_INSIGHTS_COLUMNS)
        self.assertEqual(cities.shape, (3, len(CITY_INSIGHTS_COLUMNS)))
        features = feature_insights_frame(results)
        self.assertEqual(features.shape, (21, len(FEATURE_INSIGHT_COLUMNS)))
        recs = recommendation_summary_frame(results)
        self.assertGreater(len(recs), 0)
        batch = batch_comparison_frame(results)
        self.assertEqual(batch.shape, (3, len(BATCH_COMPARISON_COLUMNS)))
        diffs = temperature_differences_frame(results)
        self.assertEqual(diffs.shape, (3, len(TEMPERATURE_DIFFERENCE_COLUMNS)))

    def test_real_linear_model_integration(self) -> None:
        linear_engine = AIInsightsEngine(PROJECT_ROOT)
        linear_predictions = PredictionEngine(PROJECT_ROOT, model="linear_random")
        linear_shap = ShapInferenceEngine(PROJECT_ROOT, model="linear_random")
        prediction = linear_predictions.predict_single(
            "Linear City", self.values
        )
        explanation = linear_shap.explain_single("Linear City", self.values)
        result = linear_engine.analyze_city(
            "Linear City", self.values, model="linear_random"
        )
        self.assertEqual(result["model"], "linear_random")
        self.assertEqual(result["explainer_kind"], "linear")
        self.assertAlmostEqual(
            result["predicted_lst_c"], prediction["lst_pred_c"], places=9
        )
        self.assertAlmostEqual(
            result["predicted_lst_c"], 36.615719283887756, places=6
        )
        self.assertAlmostEqual(
            result["base_value_c"], explanation["base_value_c"], places=9
        )
        self.assertAlmostEqual(
            result["reconciliation"]["reconciliation_error_c"],
            explanation["reconciliation_error_c"],
            places=9,
        )
        self.assertAlmostEqual(
            result["reconciliation"]["reconciliation_error_c"], 0.0, places=9
        )
        dataset = result["temperature_comparison"]["comparison_dataset"]
        self.assertFalse(dataset["model_matches_reference"])
        self.assertIn(
            "comparison_model_mismatch",
            [warning["warning_code"] for warning in result["data_quality_warnings"]],
        )
        for insight in result["environmental_insights"]:
            self.assertEqual(
                insight["explained_value_space"], "imputed_standardized"
            )
            self.assertAlmostEqual(
                insight["shap_contribution_c"],
                explanation["contributions"][insight["supporting_feature"]],
                places=9,
            )
            self.assertIn("standardized feature space", insight["limitation_note"])
        self.assertTrue(
            any(
                "not model-matched" in limitation
                for limitation in result["model_limitations"]
            )
        )
        self.assertTrue(
            any(
                "1,000-row reference background" in limitation
                for limitation in result["model_limitations"]
            )
        )

    def test_real_analyze_city_validation_passthrough(self) -> None:
        with self.assertRaises(InputValidationError):
            self.engine.analyze_city("Broken", {"NDVI": 0.2})
        with self.assertRaises(InputValidationError):
            self.engine.analyze_city(
                "Broken",
                {**self.values, "Pop_Density": -5.0},
            )


if __name__ == "__main__":
    unittest.main()
