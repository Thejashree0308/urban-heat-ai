"""Tests for Phase 10.4 optional local Ollama narrative integration.

All tests are offline.  The standard-library HTTP layer is replaced with a
small fake ``urlopen`` that records requests and returns controlled local
Ollama-style JSON responses.  No live Ollama service or model is required.
"""

from __future__ import annotations

import copy
import io
import json
import math
import socket
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

from src.ai_insights import AIInsightsEngine
from src.ollama_explainer import (
    DEFAULT_BASE_URL,
    DEFAULT_CONNECT_TIMEOUT_S,
    DEFAULT_MAX_BATCH_CITIES,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_S,
    MAX_NARRATIVE_CHARS,
    MAX_OUTPUT_TOKENS,
    PROVENANCE_LABEL,
    PROMPT_VERSION,
    RESPONSE_SCHEMA_VERSION,
    FACT_PAYLOAD_VERSION,
    OllamaConfigurationError,
    OllamaExplainer,
    OllamaExplainerError,
    OllamaModelMissingError,
    OllamaResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
    OllamaValidationError,
)
from src.prediction_engine import PredictionEngine
from src.preprocessing import FEATURES
from src.shap_inference import ShapInferenceEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATCH_TARGET = "src.ollama_explainer.urlopen"

VALUES = {
    "NDVI": 0.20,
    "NDBI": -0.05,
    "MNDWI": -0.15,
    "Albedo": 0.18,
    "DEM": 100.0,
    "Pop_Density": 50.0,
    "Built_Fraction": 3000.0,
}
FLAGGED_VALUES = {**VALUES, "Pop_Density": -200.0, "Albedo": 1.5}

CONTRIBUTIONS = {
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
    contribs = dict(CONTRIBUTIONS if contributions is None else contributions)
    for feature in FEATURES:
        contribs.setdefault(feature, 0.0)
    base_values = dict(VALUES if values is None else values)
    original = {feature: float(base_values[feature]) for feature in FEATURES}
    cleaned = {feature: float(base_values[feature]) for feature in FEATURES}
    imputed = {feature: float(base_values[feature]) for feature in FEATURES}
    overrides = dict(missing_imputed_values or {})
    for feature in missing_features:
        original[feature] = float("nan")
        cleaned[feature] = float("nan")
        imputed[feature] = float(overrides.get(feature, VALUES[feature]))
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
        float(predicted_lst_c) if predicted_lst_c is not None else reconstructed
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


def all_seven_features() -> list[str]:
    return ["NDBI", "Built_Fraction", "MNDWI", "NDVI", "DEM", "Pop_Density", "Albedo"]


# ---------------------------------------------------------------------------
# Canonical schema-valid responses used by mocked tests
# ---------------------------------------------------------------------------
BASE_RESPONSE = {
    "narrative": (
        "For Synthetic City, the saved xgboost_group model predicts a land surface temperature (LST) of 33.8 °C, "
        "above the model base value of 35.0 °C less the summed contributions, with a reconstructed prediction of 33.8 °C. "
        "LST is land surface temperature, not air temperature. "
        "Relative to the configured reference cohort of 5 cities, the prediction is at the 60.0th percentile, "
        "with a cohort median of 30.0 °C and a difference of 3.8 °C from the median. "
        "This is relative cohort context only, not an official heat-risk classification or global city ranking. "
        "The strongest positive SHAP contribution is NDBI at +1.25 °C, followed by Built_Fraction at +0.55 °C and MNDWI at +0.40 °C. "
        "The strongest negative SHAP contribution is NDVI at -2.00 °C, followed by DEM at -1.50 °C and Pop_Density at -0.20 °C. "
        "These SHAP values describe non-causal model associations for these inputs, not causal effects. "
        "Feature units are preserved: NDVI is a unitless vegetation index; NDBI is a unitless built-up index; MNDWI is a unitless water-related index; Pop_Density is a GHSL population count per 100 m cell, not persons/km2; "
        "Built_Fraction is built surface area in m² per 100 m cell; Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres. "
        "The supplied cautious planning considerations are not a causal claim and do not promise any temperature reduction."
    ),
    "referenced_features": all_seven_features(),
}

FLAGGED_RESPONSE = {
    "narrative": (
        "For Flagged City, the saved xgboost_group model predicts a land surface temperature (LST) of 33.8 °C, "
        "with a base value of 35.0 °C and a reconstructed prediction of 33.8 °C. "
        "LST is land surface temperature, not air temperature. "
        "Relative to the configured reference cohort of 5 cities, the prediction is at the 60.0th percentile, "
        "with a cohort median of 30.0 °C and a difference of 3.8 °C from the median; "
        "this is relative cohort context only, not an official heat-risk classification or a global city ranking. "
        "The largest positive SHAP contributions are NDBI at +1.25 °C, Built_Fraction at +0.55 °C, and MNDWI at +0.40 °C; "
        "the largest negative SHAP contributions are NDVI at -2.00 °C, DEM at -1.50 °C, and Pop_Density at -0.20 °C. "
        "These SHAP contributions are non-causal model associations, not causal effects. "
        "Data-quality disclosures: Albedo was supplied as 1.5 and clipped to 1.0, so its SHAP contribution of +0.30 °C describes the clipped value; "
        "Pop_Density was supplied as the no-data sentinel (-200) and was median-imputed as 14.09, so its SHAP contribution of -0.20 °C describes the imputed value. "
        "NDVI is a unitless vegetation index; NDBI is a unitless built-up index; MNDWI is a unitless water-related index; Pop_Density is a GHSL population count per 100 m cell, not persons/km²; Built_Fraction is built surface area in m² per 100 m cell; "
        "Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres. "
        "The supplied cautious planning considerations are not causal claims and do not promise any temperature reduction."
    ),
    "referenced_features": all_seven_features(),
}

HOT_RESPONSE = {
    "narrative": (
        "For Hot City, the saved xgboost_group model predicts a land surface temperature (LST) of 75.0 °C, "
        "with a base value of 75.0 °C and a reconstructed prediction of 75.0 °C. "
        "LST is land surface temperature, not air temperature. "
        "Relative to the configured reference cohort of 5 cities, the prediction is at the 100.0th percentile, "
        "above the cohort median of 30.0 °C by 45.0 °C, and is flagged as unusually high relative to this cohort only; "
        "this is relative cohort context only, not an official heat-risk classification or global city ranking. "
        "The positive SHAP contribution is NDVI at +1.00 °C and the negative contribution is NDBI at -1.00 °C; "
        "these are non-causal model associations. "
        "NDVI is a unitless vegetation index; NDBI is a unitless built-up index; MNDWI is a unitless water-related index; Pop_Density is a GHSL population count per 100 m cell, not persons/km²; Built_Fraction is built surface area in m² per 100 m cell; "
        "Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres. "
        "The supplied cautious planning considerations are not causal claims and do not promise any temperature reduction."
    ),
    "referenced_features": all_seven_features(),
}

REAL_RESPONSE = {
    "narrative": (
        "For Example City, the saved xgboost_group model predicts a land surface temperature (LST) of 32.96 °C, "
        "with a base value of 35.08 °C and a reconstructed prediction of 32.96 °C (reconciliation error 0.005 °C). "
        "LST is land surface temperature in degrees Celsius, not air temperature. "
        "Relative to the 30-city reference cohort, the predicted LST is at the 23.3rd percentile, below the cohort median of 38.13 °C, "
        "with a difference of -5.17 °C from that median. "
        "This cohort is a relative reference cohort only, not an independent validation benchmark, not an official heat-risk classification, and not a global city ranking; "
        "it combines 24 in-sample and 6 unseen-city saved-pipeline predictions. "
        "The largest positive SHAP contribution is NDBI at +1.28 °C, followed by MNDWI at +0.66 °C and Albedo at +0.51 °C. "
        "The largest negative SHAP contribution is NDVI at -2.96 °C, followed by DEM at -2.02 °C and Pop_Density at -0.04 °C. "
        "These SHAP contributions are non-causal model associations for these inputs, not causal effects. "
        "NDVI is a unitless vegetation index; NDBI is a unitless built-up index; MNDWI is a unitless water-related index; Pop_Density is a GHSL population count per 100 m cell, not persons/km²; Built_Fraction is built surface area in m² per 100 m cell; "
        "Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres. "
        "The supplied cautious planning considerations are not causal claims and do not promise any temperature reduction."
    ),
    "referenced_features": all_seven_features(),
}

REAL_SENTINEL_RESPONSE = {
    "narrative": (
        "For Sentinel Row, the saved xgboost_group model predicts a land surface temperature (LST) of 22.84 °C, "
        "with a base value of 35.08 °C and a reconstructed prediction of 22.84 °C (reconciliation error 0.005 °C). "
        "LST is land surface temperature in degrees Celsius, not air temperature. "
        "Relative to the 30-city saved-pipeline reference cohort, the prediction is at the 6.7th percentile, "
        "below the cohort median of 38.13 °C with a difference of -15.29 °C, and is flagged as unusually low relative to this cohort only; "
        "this is relative cohort context only, not an independent validation benchmark, not an official heat-risk classification, and not a global city ranking. "
        "The default 30-city cohort combines 24 in-sample and 6 unseen-city predictions. "
        "Positive SHAP contributions include MNDWI at +1.32 °C, Built_Fraction at +1.30 °C, and NDBI at +0.02 °C. "
        "Negative SHAP contributions include Albedo at -8.72 °C, NDVI at -4.06 °C, and DEM at -1.87 °C. "
        "These SHAP contributions are non-causal model associations, not causal effects. "
        "Data-quality disclosure: Albedo was supplied as 1.5 and clipped to 1.0, so its SHAP contribution of -8.72 °C describes the clipped value; "
        "Pop_Density was supplied as the no-data sentinel (-200) and was median-imputed as 14.09, so its contribution of -0.22 °C describes the imputed value. "
        "NDVI is a unitless vegetation index; NDBI is a unitless built-up index; MNDWI is a unitless water-related index; Pop_Density is a GHSL population count per 100 m cell, not persons/km²; Built_Fraction is built surface area in m² per 100 m cell; "
        "Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres. "
        "The supplied cautious planning considerations are not causal claims and do not promise any temperature reduction."
    ),
    "referenced_features": all_seven_features(),
}

REAL_LINEAR_RESPONSE = {
    "narrative": (
        "For Linear City, the saved linear_random model predicts a land surface temperature (LST) of 36.62 °C, "
        "with a base value of 35.39 °C and a reconstructed prediction of 36.62 °C (reconciliation error 0.000 °C). "
        "LST is land surface temperature in degrees Celsius, not air temperature. "
        "Relative to the 30-city reference cohort, the prediction is at the 43.3rd percentile, below the cohort median of 38.13 °C "
        "with a difference of -1.51 °C; this is relative cohort context only, not an independent validation benchmark, "
        "not an official heat-risk classification, and not a global city ranking. "
        "The cohort combines 24 in-sample and 6 unseen-city predictions. "
        "This reference cohort is not model-matched to the linear_random model, and linear SHAP values are computed in standardized feature space "
        "against a deterministic 1,000-row reference background. "
        "Positive non-causal SHAP model associations include MNDWI at +5.45 °C, Built_Fraction at +0.67 °C, and NDBI at +0.57 °C; "
        "negative associations include NDVI at -5.50 °C and Albedo at -0.09 °C. "
        "NDVI is a unitless vegetation index; NDBI is a unitless built-up index; MNDWI is a unitless water-related index; Pop_Density is a GHSL population count per 100 m cell, not persons/km²; Built_Fraction is built surface area in m² per 100 m cell; "
        "Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres. "
        "The supplied cautious planning considerations are not causal claims and do not promise any temperature reduction."
    ),
    "referenced_features": all_seven_features(),
}


# ---------------------------------------------------------------------------
# Offline fake urlopen
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class MockOllama:
    """Deterministic stand-in for the local Ollama HTTP API."""

    def __init__(
        self,
        models: tuple[str, ...] = ("qwen2.5:3b-instruct",),
        version: str = "0.5.7",
    ) -> None:
        self.models = list(models)
        self.version = version
        self.requests: list[dict] = []
        self.chat_call_count = 0
        self.chat_responses: list[object] = []
        self.default_content = json.dumps(BASE_RESPONSE)
        self.global_error: BaseException | None = None
        self.version_raw: bytes | None = None
        self.tags_raw: bytes | None = None

    def _json(self, payload: object) -> FakeResponse:
        return FakeResponse(json.dumps(payload).encode("utf-8"))

    def urlopen(self, request, timeout=None):  # noqa: ANN001 - fake urlopen
        parsed = urlparse(request.full_url)
        body = None
        if request.data:
            try:
                body = json.loads(request.data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                body = None
        self.requests.append(
            {
                "method": request.get_method(),
                "url": request.full_url,
                "path": parsed.path,
                "headers": dict(request.header_items()),
                "body": body,
                "timeout": timeout,
            }
        )
        if self.global_error is not None:
            raise self.global_error
        if parsed.path == "/api/version":
            if self.version_raw is not None:
                return FakeResponse(self.version_raw)
            return self._json({"version": self.version})
        if parsed.path == "/api/tags":
            if self.tags_raw is not None:
                return FakeResponse(self.tags_raw)
            return self._json({"models": [{"name": name} for name in self.models]})
        if parsed.path == "/api/chat":
            self.chat_call_count += 1
            item: object
            if self.chat_responses:
                item = self.chat_responses.pop(0)
            else:
                item = self.default_content
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(request)
            if isinstance(item, bytes):
                return FakeResponse(item)
            if isinstance(item, dict):
                return self._json(item)
            if isinstance(item, str):
                return self._json(
                    {
                        "model": "qwen2.5:3b-instruct",
                        "message": {"role": "assistant", "content": item},
                        "done": True,
                    }
                )
            raise AssertionError(f"Unsupported mock chat response: {item!r}")
        raise AssertionError(f"Unexpected Ollama path: {parsed.path}")

    @property
    def chat_requests(self) -> list[dict]:
        return [item for item in self.requests if item["path"] == "/api/chat"]


def replace_response_text(response: dict, old: str, new: str) -> dict:
    clone = copy.deepcopy(response)
    clone["narrative"] = clone["narrative"].replace(old, new)
    clone["referenced_features"] = list(clone["referenced_features"])
    return clone


def response_for_city(response: dict, city: str, original: str = "Synthetic City") -> dict:
    return replace_response_text(response, original, city)


def append_response_text(response: dict, addition: str) -> dict:
    clone = copy.deepcopy(response)
    clone["narrative"] = clone["narrative"].rstrip() + " " + addition
    return clone


class OllamaExplainerUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = AIInsightsEngine(
            PROJECT_ROOT, comparison_predictions=[10.0, 20.0, 30.0, 40.0, 50.0]
        )
        explanation = make_explanation()
        cls.base_insight = cls.engine.generate_city_insight(
            explanation, prediction=make_prediction(explanation)
        )
        flagged = make_explanation(
            city="Flagged City", pop_sentinel=True, albedo_clipped=True
        )
        cls.flagged_insight = cls.engine.generate_city_insight(
            flagged, prediction=make_prediction(flagged)
        )
        hot = zero_sum_explanation("Hot City", 75.0)
        cls.hot_insight = cls.engine.generate_city_insight(hot)

    def setUp(self) -> None:
        self.mock = MockOllama()
        self.explainer = OllamaExplainer(
            base_url="http://127.0.0.1:11434",
            model=DEFAULT_MODEL,
            timeout_s=10.0,
            connect_timeout_s=2.0,
        )

    def _make_city_insight(self, city: str) -> dict:
        explanation = make_explanation(city=city)
        return self.engine.generate_city_insight(
            explanation, prediction=make_prediction(explanation)
        )

    def _explain(
        self,
        insight: dict | None = None,
        content: object | None = None,
        *,
        focus: str | None = None,
        explainer: OllamaExplainer | None = None,
    ) -> dict:
        if content is not None:
            # Each supplied response is a fresh negative/validation case for the
            # same deterministic facts, so bypass any successful cached result.
            self.explainer.clear_cache()
            self.mock.chat_responses = [content]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            return (explainer or self.explainer).explain_city(
                self.base_insight if insight is None else insight, focus=focus
            )

    # ------------------------------------------------------------------
    # Configuration and local status discovery
    # ------------------------------------------------------------------
    def test_configuration_defaults_and_validation(self) -> None:
        default = OllamaExplainer()
        self.assertEqual(default.base_url, DEFAULT_BASE_URL)
        self.assertEqual(default.model, DEFAULT_MODEL)
        self.assertEqual(default.timeout_s, DEFAULT_TIMEOUT_S)
        self.assertEqual(default.connect_timeout_s, DEFAULT_CONNECT_TIMEOUT_S)
        self.assertEqual(default.max_batch_cities, DEFAULT_MAX_BATCH_CITIES)
        self.assertTrue(default.enabled)
        self.assertEqual(DEFAULT_TIMEOUT_S, 45.0)
        self.assertEqual(MAX_OUTPUT_TOKENS, 256)
        self.assertEqual(MAX_NARRATIVE_CHARS, 2000)
        self.assertTrue(issubclass(OllamaValidationError, OllamaExplainerError))
        self.assertTrue(issubclass(OllamaConfigurationError, OllamaExplainerError))
        self.assertNotEqual(DEFAULT_MODEL, "")
        self.assertEqual(
            OllamaExplainer(base_url="http://127.0.0.1:11434/").base_url,
            "http://127.0.0.1:11434",
        )

        invalid_kwargs = [
            {"base_url": ""},
            {"base_url": "ftp://127.0.0.1:11434"},
            {"base_url": 123},
            {"model": ""},
            {"model": "   "},
            {"model": 12},
            {"timeout_s": 0},
            {"timeout_s": -1},
            {"timeout_s": float("nan")},
            {"timeout_s": float("inf")},
            {"timeout_s": True},
            {"connect_timeout_s": 0},
            {"enabled": "yes"},
            {"max_batch_cities": 0},
            {"max_batch_cities": True},
            {"max_batch_cities": 2.5},
            {"cache_size": -1},
            {"cache_size": True},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(OllamaConfigurationError):
                    OllamaExplainer(**kwargs)

    def test_status_and_available_models_success(self) -> None:
        self.mock.models = ["z-model:latest", "qwen2.5:3b-instruct", "a-model:1b"]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            status = self.explainer.check_status()
            models = self.explainer.available_models()
        self.assertEqual(status["status"], "ok")
        self.assertTrue(status["available"])
        self.assertTrue(status["enabled"])
        self.assertEqual(status["version"], "0.5.7")
        self.assertEqual(
            status["models"], ["a-model:1b", "qwen2.5:3b-instruct", "z-model:latest"]
        )
        self.assertTrue(status["model_available"])
        self.assertEqual(status["configured_model"], DEFAULT_MODEL)
        self.assertIsNone(status["error"])
        self.assertEqual(
            models, ["a-model:1b", "qwen2.5:3b-instruct", "z-model:latest"]
        )
        self.assertEqual(self.mock.chat_call_count, 0)
        self.assertEqual(
            [item["path"] for item in self.mock.requests],
            ["/api/version", "/api/tags", "/api/tags"],
        )
        # The fake server is never asked to pull or download a model.
        self.assertTrue(all(item["method"] == "GET" for item in self.mock.requests))

        other_model = OllamaExplainer(model="not-installed:latest")
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            status = other_model.check_status()
        self.assertEqual(status["status"], "ok")
        self.assertFalse(status["model_available"])

    def test_status_handles_disabled_unavailable_timeout_and_bad_payloads(self) -> None:
        disabled = OllamaExplainer(enabled=False)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            status = disabled.check_status()
            with self.assertRaises(OllamaUnavailableError):
                disabled.available_models()
            wrapper = disabled.explain_city(
                copy.deepcopy(self.base_insight)
            )
        self.assertEqual(status["status"], "disabled")
        self.assertFalse(status["available"])
        self.assertIsNone(status["model_available"])
        self.assertEqual(wrapper["llm_narrative"]["status"], "disabled")
        self.assertTrue(wrapper["display"]["narrative_available"] is False)
        self.assertEqual(self.mock.requests, [])

        cases = [
            ("unavailable", URLError("Connection refused"), OllamaUnavailableError),
            ("timeout", socket.timeout("timed out"), OllamaTimeoutError),
        ]
        for expected_status, error, expected_exception in cases:
            with self.subTest(expected_status=expected_status):
                mock = MockOllama()
                mock.global_error = error
                explainer = OllamaExplainer()
                with patch(PATCH_TARGET, side_effect=mock.urlopen):
                    status = explainer.check_status()
                    with self.assertRaises(expected_exception):
                        explainer.available_models()
                self.assertEqual(status["status"], expected_status)
                self.assertFalse(status["available"])
                self.assertIn("error", status)
                # check_status tries /api/version and available_models tries
                # /api/tags; each fails independently against the fake service.
                self.assertEqual(len(mock.requests), 2)
                self.assertEqual(
                    [item["path"] for item in mock.requests],
                    ["/api/version", "/api/tags"],
                )

        raw_cases = [
            ("version invalid json", {"version_raw": b"not json"}, False),
            ("version wrong type", {"version_raw": b'{"version": 123}'}, False),
            ("version empty object", {"version_raw": b"{}"}, False),
            ("tags wrong type", {"tags_raw": b'{"models": "none"}'}, True),
            ("tags bad item", {"tags_raw": b'{"models": [{"name": ""}]}'}, True),
        ]
        for label, attributes, tags_invalid in raw_cases:
            with self.subTest(label=label):
                mock = MockOllama()
                for key, value in attributes.items():
                    setattr(mock, key, value)
                explainer = OllamaExplainer()
                with patch(PATCH_TARGET, side_effect=mock.urlopen):
                    status = explainer.check_status()
                    if tags_invalid:
                        with self.assertRaises(OllamaResponseError):
                            explainer.available_models()
                    else:
                        self.assertEqual(
                            explainer.available_models(), [DEFAULT_MODEL]
                        )
                self.assertEqual(status["status"], "invalid_response")
                self.assertFalse(status["available"])
                self.assertIsNotNone(status["error"])

    # ------------------------------------------------------------------
    # Input validation before HTTP
    # ------------------------------------------------------------------
    def test_malformed_inputs_and_arguments_raise_before_http(self) -> None:
        base = self.base_insight

        def mutated(fn):
            clone = copy.deepcopy(base)
            fn(clone)
            return clone

        def set_nested(path, value):
            def apply(clone):
                target = clone
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value

            return apply

        def delete_nested(path):
            def apply(clone):
                target = clone
                for key in path[:-1]:
                    target = target[key]
                del target[path[-1]]

            return apply

        cases = [
            ("not mapping", lambda: ["not", "a", "mapping"]),
            ("missing top key", mutated(delete_nested(["City"]))),
            ("missing reconciliation", mutated(delete_nested(["reconciliation"]))),
            ("city empty", mutated(set_nested(["City"], ""))),
            ("city type", mutated(set_nested(["City"], 123))),
            ("model type", mutated(set_nested(["model"], None))),
            ("prediction nan", mutated(set_nested(["predicted_lst_c"], float("nan")))),
            ("prediction inf", mutated(set_nested(["predicted_lst_c"], math.inf))),
            ("prediction str", mutated(set_nested(["predicted_lst_c"], "33.8"))),
            ("prediction bool", mutated(set_nested(["predicted_lst_c"], True))),
            ("base mismatch", mutated(set_nested(["base_value_c"], 35.1))),
            ("recon lst mismatch", mutated(set_nested(["reconciliation", "lst_pred_c"], 1.0))),
            ("negative recon error", mutated(set_nested(["reconciliation", "reconciliation_error_c"], -0.1))),
            ("category code mismatch", mutated(set_nested(["temperature_comparison", "code"], "below_q1"))),
            ("category label mismatch", mutated(set_nested(["temperature_comparison", "label"], "Other"))),
            ("cohort n negative", mutated(set_nested(["temperature_comparison", "cohort_n"], -1))),
            ("dataset n mismatch", mutated(set_nested(["temperature_comparison", "comparison_dataset", "n"], 99))),
            ("percentile out of range", mutated(set_nested(["temperature_comparison", "percentile_rank"], 1.5))),
            ("relative context false", mutated(set_nested(["temperature_comparison", "comparison_dataset", "relative_context_only"], False))),
            ("independent benchmark true", mutated(set_nested(["temperature_comparison", "comparison_dataset", "independent_validation_benchmark"], True))),
            ("default flag wrong type", mutated(set_nested(["temperature_comparison", "comparison_dataset", "is_default_reference"], "yes"))),
            ("model matches wrong type", mutated(set_nested(["temperature_comparison", "comparison_dataset", "model_matches_reference"], "yes"))),
            ("flag out of range", mutated(set_nested(["pop_density_missing"], 2))),
            ("flag bool", mutated(set_nested(["albedo_clipped"], True))),
            ("prediction matches type", mutated(set_nested(["prediction_matches_explanation"], "true"))),
            ("temperature insights empty", mutated(set_nested(["temperature_insights"], []))),
            ("input metadata type", mutated(set_nested(["input_metadata"], []))),
            ("evidence sources type", mutated(set_nested(["evidence_sources"], "bad"))),
            ("feature units missing", mutated(delete_nested(["feature_units", "NDVI"]))),
            ("model limitations empty", mutated(set_nested(["model_limitations"], []))),
            ("model limitations bad item", mutated(set_nested(["model_limitations"], [""]))),
            ("environmental insights not list", mutated(set_nested(["environmental_insights"], {}))),
            ("environmental insights missing feature", mutated(lambda c: c["environmental_insights"].pop())),
            ("environmental duplicate feature", mutated(lambda c: c["environmental_insights"].__setitem__(1, copy.deepcopy(c["environmental_insights"][0])))),
            ("environmental unknown feature", mutated(set_nested(["environmental_insights", 0, "supporting_feature"], "Unknown"))),
            ("environmental wrong category", mutated(set_nested(["environmental_insights", 1, "insight_category"], "vegetation"))),
            ("environmental bad value status", mutated(set_nested(["environmental_insights", 0, "value_status"], "estimated"))),
            ("environmental bad explained space", mutated(set_nested(["environmental_insights", 0, "explained_value_space"], "raw"))),
            ("environmental direction mismatch", mutated(set_nested(["environmental_insights", 0, "contribution_direction"], "increases"))),
            ("env original nan", mutated(set_nested(["environmental_insights", 0, "original_input_value"], float("nan")))),
            ("env missing limitation", mutated(delete_nested(["environmental_insights", 0, "limitation_note"]))),
            ("positive unknown feature", mutated(set_nested(["key_positive_contributions", 0, "feature"], "Unknown"))),
            ("positive mismatch shap", mutated(set_nested(["key_positive_contributions", 0, "shap_contribution_c"], 9.9))),
            ("negative sign wrong", mutated(set_nested(["key_negative_contributions", 0, "shap_contribution_c"], 1.0))),
            ("positive duplicate feature", mutated(lambda c: c["key_positive_contributions"].__setitem__(1, copy.deepcopy(c["key_positive_contributions"][0])))),
            ("warning not list", mutated(set_nested(["data_quality_warnings"], "none"))),
            ("warning unknown feature", mutated(set_nested(["data_quality_warnings"], [{"warning_code": "x", "warning_category": "data_quality", "feature": "Unknown", "warning_summary": "x", "message": "x"}]))),
            ("recommendations not list", mutated(set_nested(["recommendations"], {}))),
            ("recommendation duplicate id", mutated(lambda c: c["recommendations"].__setitem__(1, copy.deepcopy(c["recommendations"][0])))),
            ("recommendation unknown supporting", mutated(set_nested(["recommendations", 0, "supporting_features"], ["NDVI", "Unknown"]))),
            ("recommendation caveat empty", mutated(set_nested(["recommendations", 0, "caveat"], ""))),
            ("batch comparison malformed", mutated(set_nested(["batch_comparison"], {"supplied_n_cities": 1}))),
        ]
        # A well-formed-shaped batch block with an impossible warmest rank.
        valid_batch = {
            "supplied_n_cities": 3,
            "supplied_rank_warmest": 1,
            "supplied_warmest_city": "A",
            "supplied_warmest_lst_c": 35.0,
            "supplied_coolest_city": "B",
            "supplied_coolest_lst_c": 30.0,
            "supplied_batch_median_c": 33.0,
            "difference_from_supplied_median_c": 0.8,
            "difference_from_supplied_warmest_c": -2.0,
            "difference_from_supplied_coolest_c": 3.0,
            "rank_convention": "1 = warmest in the supplied batch",
            "note": "Supplied-batch context only; not a global city ranking.",
        }
        valid_batch_bad_rank = {**valid_batch, "supplied_rank_warmest": 4}
        cases.append(
            (
                "batch rank out of range",
                mutated(set_nested(["batch_comparison"], valid_batch_bad_rank)),
            )
        )

        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            for label, bad_insight in cases:
                with self.subTest(label=label):
                    with self.assertRaises(OllamaValidationError):
                        self.explainer.explain_city(bad_insight)
            with self.assertRaises(OllamaValidationError) as context:
                self.explainer.explain_city(copy.deepcopy(base), focus="unknown")
            self.assertIn("focus", str(context.exception))
            with self.assertRaises(OllamaValidationError):
                self.explainer.explain_city(copy.deepcopy(base), focus=123)
        self.assertEqual(self.mock.requests, [])
        self.assertEqual(self.mock.chat_call_count, 0)

    # ------------------------------------------------------------------
    # Prompt contract, allowlist, success wrapper, immutability
    # ------------------------------------------------------------------
    def test_prompt_contract_and_allowlisted_fact_payload(self) -> None:
        secret_explanation = make_explanation(
            input_metadata={
                "Site_ID": "SECRET-EX-1",
                "API_Key": "do-not-send",
                "raw_path": "data/raw/gis/secret.shp",
            }
        )
        secret_insight = self.engine.generate_city_insight(
            secret_explanation,
            prediction=make_prediction(secret_explanation),
        )
        wrapper = self._explain(
            secret_insight, json.dumps(BASE_RESPONSE), focus="environmental"
        )
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        self.assertEqual(self.mock.chat_call_count, 1)
        self.assertEqual(len(self.mock.requests), 3)
        self.assertEqual(
            [item["path"] for item in self.mock.requests],
            ["/api/version", "/api/tags", "/api/chat"],
        )
        self.assertEqual(
            [item["method"] for item in self.mock.requests],
            ["GET", "GET", "POST"],
        )
        version_request, tags_request, chat_request = self.mock.requests
        self.assertIsNone(version_request["body"])
        self.assertIsNone(tags_request["body"])
        chat = chat_request["body"]
        self.assertEqual(chat["model"], DEFAULT_MODEL)
        self.assertIs(chat["stream"], False)
        self.assertEqual(chat["options"]["temperature"], 0)
        self.assertEqual(chat["options"]["seed"], 42)
        self.assertEqual(chat["options"]["num_predict"], MAX_OUTPUT_TOKENS)
        self.assertEqual(
            set(chat["format"]["required"]),
            {"narrative", "referenced_features"},
        )
        self.assertEqual(
            set(chat["format"]["properties"]),
            {"narrative", "referenced_features"},
        )
        self.assertIs(chat["format"]["additionalProperties"], False)
        self.assertNotIn("sections", chat["format"]["properties"])
        self.assertNotIn("caveats_included", chat["format"]["properties"])
        self.assertEqual([m["role"] for m in chat["messages"]], ["system", "user"])
        self.assertIn("JSON", chat["messages"][0]["content"])
        self.assertIn("non-causal", chat["messages"][0]["content"])
        user_prompt = chat["messages"][1]["content"]
        self.assertIn("Requested emphasis", user_prompt)
        self.assertIn("environmental", user_prompt)
        # Only allowlisted Phase 10.3 fact fields are sent.
        for expected in (
            '"City":"Synthetic City"',
            '"model":"xgboost_group"',
            '"predicted_lst_c"',
            '"temperature"',
            '"key_positive_contributions"',
            '"environmental_insights"',
            '"model_limitations"',
            '"feature_units"',
            '"deterministic_summary"',
            '"cautious_recommendations"',
        ):
            self.assertIn(expected, user_prompt)
        # Prompt payload is compact and substantially smaller than the Phase
        # 10.4 pretty-printed duplicated payload (18,793 chars).
        self.assertLess(len(user_prompt), 12000)
        self.assertLess(len(chat["messages"][0]["content"]), 2500)
        body_text = json.dumps(chat)
        for forbidden in (
            "SECRET-EX-1",
            "do-not-send",
            "secret.shp",
            "input_metadata",
            "Site_ID",
            "evidence_fields",
            "evidence_sources",
            "feature_contributions",
            "overall_summary",
            "temperature_insights",
            "data/raw",
        ):
            self.assertNotIn(forbidden, body_text)
        self.assertIn("application/json", chat_request["headers"].get("Content-type", ""))

    def test_success_wrapper_contract_and_deterministic_preservation(self) -> None:
        original = copy.deepcopy(self.base_insight)
        wrapper = self._explain(self.base_insight, json.dumps(BASE_RESPONSE))
        # Input is never mutated.
        self.assertEqual(self.base_insight, original)
        llm = wrapper["llm_narrative"]
        display = wrapper["display"]
        self.assertEqual(llm["status"], "ok")
        self.assertEqual(llm["narrative"], BASE_RESPONSE["narrative"])
        self.assertEqual(llm["referenced_features"], BASE_RESPONSE["referenced_features"])
        self.assertTrue(llm["is_llm_generated"])
        self.assertEqual(llm["narrative_source"], "llm")
        self.assertNotIn("sections", llm)
        self.assertNotIn("caveats_included", llm)
        self.assertEqual(llm["model"], DEFAULT_MODEL)
        self.assertEqual(llm["ollama_version"], "0.5.7")
        self.assertFalse(llm["cached"])
        self.assertGreaterEqual(llm["generation_time_ms"], 0.0)
        self.assertIsNone(llm["error"])
        self.assertEqual(llm["prompt_version"], PROMPT_VERSION)
        self.assertEqual(llm["fact_payload_version"], FACT_PAYLOAD_VERSION)
        self.assertEqual(llm["response_schema_version"], RESPONSE_SCHEMA_VERSION)
        self.assertEqual(llm["prompt_version"], "phase10_4d_prompt_v1")
        self.assertEqual(llm["fact_payload_version"], "phase10_4d_facts_v1")
        self.assertEqual(llm["response_schema_version"], "phase10_4d_response_v1")
        validation = llm["validation"]
        self.assertTrue(validation["schema_passed"])
        self.assertTrue(validation["grounding_passed"])
        self.assertGreater(validation["numeric_claims_checked"], 0)
        self.assertEqual(validation["rejection_reasons"], [])
        self.assertIn("non_causal_shap_association", validation["required_disclosures"])
        self.assertIn("relative_cohort_context", validation["required_disclosures"])
        self.assertIn("cautious_planning_language", validation["required_disclosures"])
        self.assertIn("Half a unit", validation["rounding_tolerance_rule"])

        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertIsNot(wrapper["deterministic_insight"], self.base_insight)
        self.assertIsNot(
            wrapper["deterministic_insight"], self.base_insight
        )
        # Deterministic summary and caveats are preserved in display.
        self.assertEqual(display["deterministic_summary"], original["overall_summary"])
        self.assertTrue(display["narrative_available"])
        self.assertEqual(display["narrative_source"], "llm")
        self.assertEqual(display["provenance_label"], PROVENANCE_LABEL)
        self.assertIsNone(display["fallback_note"])
        facts = display["deterministic_facts"]
        self.assertEqual(facts["City"], original["City"])
        self.assertEqual(facts["model"], original["model"])
        self.assertEqual(facts["predicted_lst_c"], original["predicted_lst_c"])
        self.assertIn("not air temperature", facts["predicted_lst_unit"])
        self.assertEqual(
            facts["key_positive_contributions"],
            original["key_positive_contributions"],
        )
        self.assertEqual(
            facts["key_negative_contributions"],
            original["key_negative_contributions"],
        )
        self.assertEqual(facts["feature_units"], original["feature_units"])
        self.assertEqual(
            facts["cohort_comparison"]["cohort_median_c"],
            original["temperature_comparison"]["cohort_median_c"],
        )
        self.assertEqual(
            facts["cohort_comparison"]["comparison_disclosure"]["provenance_note"],
            original["temperature_comparison"]["comparison_dataset"]["provenance_note"],
        )
        for item in facts["environmental_insights"]:
            self.assertEqual(
                item["feature_unit"], original["feature_units"][item["feature"]]
            )
        caveats = display["deterministic_caveats"]
        self.assertEqual(caveats["model_limitations"], original["model_limitations"])
        self.assertEqual(
            caveats["comparison_provenance_note"],
            original["temperature_comparison"]["comparison_dataset"]["provenance_note"],
        )
        self.assertEqual(
            caveats["comparison_interpretation_note"],
            original["temperature_comparison"]["interpretation_note"],
        )
        self.assertGreater(len(caveats["recommendation_caveats"]), 0)
        self.assertIn(
            original["recommendations"][0]["caveat"],
            caveats["recommendation_caveats"],
        )
        self.assertEqual(caveats["data_quality_warnings"], [])
        self.assertIn("not air temperature", caveats["lst_air_temperature_note"])
        self.assertIn("non-causal", caveats["non_causal_interpretation_note"])
        self.assertIn("do not promise", caveats["recommendation_limitations_note"])

        # Mutating the returned wrapper cannot affect the original insight.
        wrapper["deterministic_insight"]["City"] = "Changed"
        wrapper["deterministic_insight"]["model_limitations"].append("Changed")
        self.assertEqual(self.base_insight, original)
        self.assertEqual(self.base_insight["City"], "Synthetic City")

    def test_grounding_uses_documented_rounding_tolerance(self) -> None:
        accepted = replace_response_text(BASE_RESPONSE, "33.8", "33.80")
        wrapper = self._explain(self.base_insight, json.dumps(accepted))
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")

        rejected = replace_response_text(BASE_RESPONSE, "33.8", "33.85")
        wrapper = self._explain(self.base_insight, json.dumps(rejected))
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        self.assertTrue(wrapper["llm_narrative"]["validation"]["schema_passed"])
        self.assertFalse(wrapper["llm_narrative"]["validation"]["grounding_passed"])
        self.assertTrue(
            any(
                "33.85" in reason
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )

    # ------------------------------------------------------------------
    # In-memory cache
    # ------------------------------------------------------------------
    def test_second_identical_call_uses_in_memory_cache(self) -> None:
        self.mock.default_content = json.dumps(BASE_RESPONSE)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            first = self.explainer.explain_city(self.base_insight)
            second = self.explainer.explain_city(self.base_insight)
        self.assertEqual(first["llm_narrative"]["status"], "ok")
        self.assertEqual(second["llm_narrative"]["status"], "ok")
        self.assertEqual(self.mock.chat_call_count, 1)
        self.assertFalse(first["llm_narrative"]["cached"])
        self.assertTrue(second["llm_narrative"]["cached"])
        self.assertEqual(second["llm_narrative"]["generation_time_ms"], 0.0)
        self.assertEqual(
            second["llm_narrative"]["narrative"], first["llm_narrative"]["narrative"]
        )
        self.assertEqual(
            second["llm_narrative"]["validation"],
            first["llm_narrative"]["validation"],
        )
        # Mutating a returned wrapper must not corrupt the cache.
        second["llm_narrative"]["narrative"] = "tampered"
        second["llm_narrative"]["referenced_features"].append("DEM")
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            third = self.explainer.explain_city(self.base_insight)
        self.assertTrue(third["llm_narrative"]["cached"])
        self.assertEqual(self.mock.chat_call_count, 1)
        self.assertEqual(
            third["llm_narrative"]["narrative"], BASE_RESPONSE["narrative"]
        )
        # Different focus is a different prompt/cache key.
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            focused = self.explainer.explain_city(
                self.base_insight, focus="temperature"
            )
        self.assertEqual(self.mock.chat_call_count, 2)
        self.assertFalse(focused["llm_narrative"]["cached"])
        self.assertIn(
            "Requested emphasis", self.mock.chat_requests[-1]["body"]["messages"][1]["content"]
        )
        self.assertIn(
            "temperature", self.mock.chat_requests[-1]["body"]["messages"][1]["content"]
        )
        # Clearing the cache forces a fresh request.
        self.explainer.clear_cache()
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            fresh = self.explainer.explain_city(self.base_insight)
        self.assertEqual(self.mock.chat_call_count, 3)
        self.assertFalse(fresh["llm_narrative"]["cached"])

    def test_cache_key_includes_model_focus_and_canonical_facts(self) -> None:
        from src.ollama_explainer import (
            _fact_payload_for_model,
            _validate_insight_and_build_facts,
        )

        facts_a = _validate_insight_and_build_facts(self.base_insight)
        facts_b = _validate_insight_and_build_facts(
            copy.deepcopy(self.base_insight)
        )
        payload_a = _fact_payload_for_model(facts_a)
        payload_b = _fact_payload_for_model(facts_b)
        key_general = self.explainer._cache_key(payload_a, "general")
        key_general_again = self.explainer._cache_key(payload_b, "general")
        key_focus = self.explainer._cache_key(payload_a, "temperature")
        other = OllamaExplainer(model="other-model")
        key_model = other._cache_key(payload_a, "general")
        changed_facts = copy.deepcopy(payload_a)
        changed_facts["predicted_lst_c"] = changed_facts["predicted_lst_c"] + 0.1
        key_facts = self.explainer._cache_key(changed_facts, "general")
        self.assertEqual(key_general, key_general_again)
        self.assertEqual(len({key_general, key_focus, key_model, key_facts}), 4)

    def test_lru_eviction_and_cache_disabled(self) -> None:
        city_two = self._make_city_insight("City Two")
        city_two_response = response_for_city(BASE_RESPONSE, "City Two")
        self.mock.chat_responses = [
            json.dumps(BASE_RESPONSE),
            json.dumps(city_two_response),
            json.dumps(BASE_RESPONSE),
        ]
        lru = OllamaExplainer(cache_size=1)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            first = lru.explain_city(self.base_insight)
            second = lru.explain_city(city_two)
            third = lru.explain_city(self.base_insight)
            fourth = lru.explain_city(self.base_insight)
        self.assertEqual(
            [first["llm_narrative"]["status"], second["llm_narrative"]["status"]],
            ["ok", "ok"],
        )
        self.assertFalse(first["llm_narrative"]["cached"])
        self.assertFalse(second["llm_narrative"]["cached"])
        self.assertFalse(third["llm_narrative"]["cached"])
        self.assertTrue(fourth["llm_narrative"]["cached"])
        self.assertEqual(self.mock.chat_call_count, 3)
        self.assertLessEqual(len(lru._cache), 1)

        no_cache = OllamaExplainer(cache_size=0)
        self.mock.chat_responses = [
            json.dumps(BASE_RESPONSE),
            json.dumps(BASE_RESPONSE),
        ]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            one = no_cache.explain_city(self.base_insight)
            two = no_cache.explain_city(self.base_insight)
        self.assertFalse(one["llm_narrative"]["cached"])
        self.assertFalse(two["llm_narrative"]["cached"])
        self.assertEqual(self.mock.chat_call_count, 5)

    # ------------------------------------------------------------------
    # Operational failures and deterministic fallback
    # ------------------------------------------------------------------
    def _assert_deterministic_fallback(
        self,
        wrapper: dict,
        insight: dict,
        expected_status: str,
    ) -> None:
        llm = wrapper["llm_narrative"]
        display = wrapper["display"]
        self.assertEqual(llm["status"], expected_status)
        self.assertEqual(llm["narrative"], "")
        self.assertEqual(llm["referenced_features"], [])
        self.assertFalse(llm["is_llm_generated"])
        self.assertEqual(llm["narrative_source"], "deterministic_fallback")
        self.assertIsNone(display["narrative"])
        self.assertFalse(display["narrative_available"])
        self.assertEqual(display["narrative_source"], "deterministic_fallback")
        self.assertIsNotNone(display["fallback_note"])
        self.assertEqual(wrapper["deterministic_insight"], insight)
        self.assertEqual(display["deterministic_summary"], insight["overall_summary"])
        self.assertEqual(display["deterministic_facts"]["City"], insight["City"])
        self.assertEqual(display["deterministic_facts"]["model"], insight["model"])
        self.assertEqual(
            display["deterministic_facts"]["predicted_lst_c"],
            insight["predicted_lst_c"],
        )
        self.assertEqual(
            display["deterministic_facts"]["feature_units"],
            insight["feature_units"],
        )
        self.assertEqual(
            display["deterministic_caveats"]["model_limitations"],
            insight["model_limitations"],
        )
        self.assertEqual(
            display["deterministic_caveats"]["comparison_provenance_note"],
            insight["temperature_comparison"]["comparison_dataset"]["provenance_note"],
        )
        self.assertIsNotNone(llm["error"])

    def test_unavailable_service_returns_deterministic_fallback(self) -> None:
        original = copy.deepcopy(self.base_insight)
        self.mock.global_error = URLError("Connection refused")
        wrapper = self._explain()
        self._assert_deterministic_fallback(wrapper, original, "unavailable")
        self.assertEqual(self.base_insight, original)
        self.assertIn("unavailable", wrapper["llm_narrative"]["error"].lower())
        self.assertEqual(len(self.mock.requests), 1)
        self.assertEqual(self.mock.requests[0]["path"], "/api/version")
        self.assertEqual(self.mock.chat_call_count, 0)
        self.assertIsNone(wrapper["llm_narrative"]["ollama_version"])
        self.assertEqual(wrapper["llm_narrative"]["validation"]["numeric_claims_checked"], 0)
        self.assertFalse(wrapper["llm_narrative"]["validation"]["schema_passed"])
        self.assertFalse(wrapper["llm_narrative"]["validation"]["grounding_passed"])
        self.assertEqual(len(self.explainer._cache), 0)

    def test_model_missing_does_not_pull_or_call_chat(self) -> None:
        self.mock.models = ["other-model:latest"]
        original = copy.deepcopy(self.base_insight)
        wrapper = self._explain()
        self._assert_deterministic_fallback(wrapper, original, "model_missing")
        self.assertIn("not installed", wrapper["llm_narrative"]["error"])
        self.assertEqual(self.mock.chat_call_count, 0)
        self.assertEqual(
            [item["path"] for item in self.mock.requests],
            ["/api/version", "/api/tags"],
        )
        self.assertEqual(wrapper["llm_narrative"]["ollama_version"], "0.5.7")
        self.assertFalse(any(item["path"] == "/api/pull" for item in self.mock.requests))
        self.assertEqual(self.base_insight, original)

        # A 404 from /api/chat is treated as model_missing, not unavailable.
        mock = MockOllama()
        mock.chat_responses = [
            HTTPError(
                "http://127.0.0.1:11434/api/chat",
                404,
                "Not Found",
                {},
                io.BytesIO(b'{"error": "model not found"}'),
            )
        ]
        explainer = OllamaExplainer()
        with patch(PATCH_TARGET, side_effect=mock.urlopen):
            wrapper = explainer.explain_city(self.base_insight)
        self._assert_deterministic_fallback(wrapper, original, "model_missing")
        self.assertEqual(mock.chat_call_count, 1)
        self.assertEqual(len(mock.requests), 3)
        self.assertFalse(any(item["path"] == "/api/pull" for item in mock.requests))

        # A 200 chat envelope with an Ollama model-missing error is also handled.
        mock = MockOllama()
        mock.chat_responses = [{"error": "model 'qwen2.5:3b-instruct' not found"}]
        explainer = OllamaExplainer()
        with patch(PATCH_TARGET, side_effect=mock.urlopen):
            wrapper = explainer.explain_city(self.base_insight)
        self._assert_deterministic_fallback(wrapper, original, "model_missing")
        self.assertIn("not found", wrapper["llm_narrative"]["error"].lower())

    def test_timeout_returns_single_attempt_fallback(self) -> None:
        original = copy.deepcopy(self.base_insight)
        self.mock.chat_responses = [socket.timeout("timed out")]
        wrapper = self._explain()
        self._assert_deterministic_fallback(wrapper, original, "timeout")
        self.assertIn("timed out", wrapper["llm_narrative"]["error"].lower())
        self.assertEqual(self.mock.chat_call_count, 1)
        self.assertEqual(len(self.mock.requests), 3)
        self.assertEqual(
            [item["path"] for item in self.mock.requests],
            ["/api/version", "/api/tags", "/api/chat"],
        )
        self.assertEqual(wrapper["llm_narrative"]["ollama_version"], "0.5.7")
        self.assertGreaterEqual(wrapper["llm_narrative"]["generation_time_ms"], 0.0)
        self.assertEqual(self.base_insight, original)
        self.assertEqual(len(self.explainer._cache), 0)

    def test_operational_errors_and_bad_http_envelopes(self) -> None:
        def http_error(code: int, body: bytes) -> HTTPError:
            return HTTPError(
                "http://127.0.0.1:11434/api/chat",
                code,
                "Error",
                {},
                io.BytesIO(body),
            )

        cases = [
            ("http 500", [http_error(500, b'{"error":"boom"}')], "unavailable"),
            ("http 400", [http_error(400, b'{"error":"bad request"}')], "unavailable"),
            ("connection reset", [URLError("connection reset")], "unavailable"),
            ("timeout", [socket.timeout("slow")], "timeout"),
            ("non json http", [b"<html>oops</html>"], "invalid_response"),
            ("empty http", [b""], "invalid_response"),
            ("json array http", [b"[]"], "invalid_response"),
            ("missing message", [{"done": True}], "invalid_response"),
            ("message wrong type", [{"message": "x", "done": True}], "invalid_response"),
            ("content wrong type", [{"message": {"content": 123}, "done": True}], "invalid_response"),
            ("content empty", [{"message": {"content": "   "}, "done": True}], "invalid_response"),
            ("done false", [{"message": {"content": "x"}, "done": False}], "invalid_response"),
            ("generic 200 error", [{"error": "boom"}], "invalid_response"),
            ("model error 200", [{"error": "model 'qwen' not found"}], "model_missing"),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, queue, expected_status in cases:
            with self.subTest(label=label):
                mock = MockOllama()
                mock.chat_responses = list(queue)
                explainer = OllamaExplainer()
                with patch(PATCH_TARGET, side_effect=mock.urlopen):
                    wrapper = explainer.explain_city(self.base_insight)
                self._assert_deterministic_fallback(
                    wrapper, original, expected_status
                )
                self.assertEqual(mock.chat_call_count, 1)
                self.assertEqual(len(mock.requests), 3)
                self.assertEqual(self.base_insight, original)
                self.assertEqual(len(explainer._cache), 0)
                if expected_status == "invalid_response":
                    self.assertIsNotNone(wrapper["llm_narrative"]["validation"])

    def test_invalid_json_and_schema_responses_are_discarded(self) -> None:
        def with_narrative(content: object) -> str:
            return json.dumps(content)

        schema_cases = [
            ("empty content", ""),
            ("not json", "This is not JSON."),
            ("markdown fence", "```json\n" + json.dumps(BASE_RESPONSE) + "\n```"),
            ("json array", "[]"),
            ("json string", '"hello"'),
            ("nonstandard nan", '{"narrative": NaN}'),
            ("empty object", "{}"),
            ("missing top key", with_narrative({k: v for k, v in BASE_RESPONSE.items() if k != "referenced_features"})),
            ("extra top key", with_narrative({**BASE_RESPONSE, "extra": "no"})),
            ("legacy sections key rejected", with_narrative({**BASE_RESPONSE, "sections": {}})),
            ("legacy caveats key rejected", with_narrative({**BASE_RESPONSE, "caveats_included": True})),
            ("narrative wrong type", with_narrative({**BASE_RESPONSE, "narrative": 123})),
            ("narrative empty", with_narrative({**BASE_RESPONSE, "narrative": "  "})),
            ("narrative too long", with_narrative({**BASE_RESPONSE, "narrative": "A" * (MAX_NARRATIVE_CHARS + 1)})),
            ("referenced wrong type", with_narrative({**BASE_RESPONSE, "referenced_features": "NDVI"})),
            ("referenced unknown", with_narrative({**BASE_RESPONSE, "referenced_features": ["NDVI", "Other"]})),
            ("referenced wrong item type", with_narrative({**BASE_RESPONSE, "referenced_features": ["NDVI", 5]})),
            ("referenced duplicates", with_narrative({**BASE_RESPONSE, "referenced_features": ["NDVI", "NDVI"]})),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, content in schema_cases:
            with self.subTest(label=label):
                wrapper = self._explain(None, content)
                self._assert_deterministic_fallback(
                    wrapper, original, "invalid_response"
                )
                validation = wrapper["llm_narrative"]["validation"]
                self.assertFalse(validation["schema_passed"])
                self.assertFalse(validation["grounding_passed"])
                self.assertEqual(validation["numeric_claims_checked"], 0)
                self.assertTrue(validation["rejection_reasons"])
                if label == "empty content":
                    self.assertIn("content is empty", wrapper["llm_narrative"]["error"].lower())
                else:
                    self.assertIn("schema", wrapper["llm_narrative"]["error"].lower())
        self.assertEqual(self.mock.chat_call_count, len(schema_cases))
        self.assertEqual(self.base_insight, original)
        self.assertEqual(len(self.explainer._cache), 0)

    # ------------------------------------------------------------------
    # Grounding, units, causal claims, risk claims, caveats
    # ------------------------------------------------------------------
    def _assert_rejected(self, wrapper: dict, insight: dict, label: str) -> None:
        self._assert_deterministic_fallback(wrapper, insight, "rejected")
        validation = wrapper["llm_narrative"]["validation"]
        self.assertTrue(validation["schema_passed"], label)
        self.assertFalse(validation["grounding_passed"], label)
        self.assertTrue(validation["rejection_reasons"], label)
        self.assertEqual(wrapper["llm_narrative"]["narrative"], "")
        self.assertNotEqual(
            wrapper["llm_narrative"]["error"],
            "",
        )

    def test_hallucinated_numeric_claims_rejected(self) -> None:
        variants = [
            (
                "invented temperature",
                append_response_text(
                    BASE_RESPONSE, "The city may reach 34.5 °C tomorrow."
                ),
            ),
            (
                "invented temperature at sentence end",
                append_response_text(
                    BASE_RESPONSE, "The predicted value is 37.5."
                ),
            ),
            (
                "invented reduction",
                append_response_text(
                    BASE_RESPONSE, "Planting trees will reduce LST by 2.0 °C."
                ),
            ),
            (
                "invented percentage",
                append_response_text(
                    BASE_RESPONSE, "It is 40% cooler than the cohort."
                ),
            ),
            (
                "invented percentile",
                append_response_text(
                    BASE_RESPONSE, "It sits at the 23.3rd percentile."
                ),
            ),
            (
                "invented feature measurement",
                append_response_text(BASE_RESPONSE, "NDVI is 0.35."),
            ),
            (
                "invented date",
                append_response_text(
                    BASE_RESPONSE, "In 2024 the city was warmer."
                ),
            ),
            (
                "invented reconciliation error",
                replace_response_text(
                    BASE_RESPONSE,
                    "reconstructed prediction of 33.8 °C.",
                    "reconstructed prediction of 33.8 °C with reconciliation error 0.25 °C.",
                ),
            ),
            (
                "wrong explicit sign",
                replace_response_text(
                    BASE_RESPONSE, "NDBI at +1.25 °C", "NDBI at -1.25 °C"
                ),
            ),
            (
                "unsupported ordinal rank",
                append_response_text(
                    BASE_RESPONSE, "It ranks 1st warmest in the cohort."
                ),
            ),
            (
                "unsupported numeric rank",
                append_response_text(
                    BASE_RESPONSE, "It is ranked 1 warmest in the cohort."
                ),
            ),
            (
                "outside rounding tolerance",
                replace_response_text(BASE_RESPONSE, "33.8", "33.85"),
            ),
            (
                "invented cohort count",
                replace_response_text(
                    BASE_RESPONSE, "cohort of 5 cities", "cohort of 12 cities"
                ),
            ),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, variant in variants:
            with self.subTest(label=label):
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                validation = wrapper["llm_narrative"]["validation"]
                self.assertGreater(validation["numeric_claims_checked"], 0)
                self.assertTrue(
                    any(
                        "Unsupported" in reason
                        for reason in validation["rejection_reasons"]
                    ),
                    validation["rejection_reasons"],
                )
                self.assertEqual(self.base_insight, original)
                self.assertEqual(
                    wrapper["display"]["deterministic_summary"],
                    original["overall_summary"],
                )
        self.assertEqual(len(self.explainer._cache), 0)

    def test_causal_promises_and_risk_claims_rejected(self) -> None:
        additions = [
            ("causal verb", "NDVI causes lower temperature."),
            ("direct temperature effect", "NDVI reduces temperature."),
            ("best intervention", "This is the best intervention for cooling."),
            ("prescriptive action", "Synthetic City should install cool roofs."),
            ("heat-risk category", "Synthetic City is in a high heat-risk category."),
            ("official classification", "This is an official heat-risk classification."),
            ("health warning", "Residents face a health warning for heat stroke."),
            ("guarantee", "The result guarantees a safer city."),
            ("air temperature equation", "LST is essentially air temperature."),
            (
                "negation cancelled by so",
                "No data were available, so NDVI reduces temperature.",
            ),
            (
                "negation cancelled by but",
                "This is not an official classification, but it is an official heat-risk classification.",
            ),
            ("proof claim", "The study proves that NDVI lowers temperature."),
            (
                "future cooling promise",
                "Cool roofs would lower LST in the future.",
            ),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, sentence in additions:
            with self.subTest(label=label):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                self.assertTrue(
                    any(
                        "Unsupported" in reason
                        for reason in wrapper["llm_narrative"]["validation"][
                            "rejection_reasons"
                        ]
                    )
                )
        self.assertEqual(len(self.explainer._cache), 0)

    def test_negated_caveats_are_not_false_positives(self) -> None:
        variant = append_response_text(
            BASE_RESPONSE,
            "This narrative does not claim that any intervention will reduce temperature. "
            "This is not an official heat-risk classification, global city ranking, or safety warning.",
        )
        wrapper = self._explain(None, json.dumps(variant))
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        self.assertTrue(wrapper["llm_narrative"]["validation"]["grounding_passed"])

    def test_unsupported_units_and_conversions_rejected(self) -> None:
        additions = [
            ("persons per km2", "Pop_Density is 50 persons/km²."),
            (
                "people per square kilometre",
                "Pop_Density is 500 people per square kilometre.",
            ),
            ("per square metre", "Built_Fraction is measured per square metre."),
            (
                "fahrenheit",
                "The predicted temperature is 33.8 degrees Fahrenheit.",
            ),
            ("feet", "DEM is 100 feet."),
            ("albedo percent", "Albedo is 30% reflectance."),
            ("per km", "Pop_Density is 50000 persons per km2."),
            ("air temperature equation", "LST equals air temperature in this analysis."),
            (
                "measured water availability",
                "MNDWI indicates actual measured water availability.",
            ),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, sentence in additions:
            with self.subTest(label=label):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
        self.assertEqual(len(self.explainer._cache), 0)

    def test_flagged_insight_requires_missing_clipped_and_caveat_disclosures(self) -> None:
        insight = self.flagged_insight
        original = copy.deepcopy(insight)
        wrapper = self._explain(insight, json.dumps(FLAGGED_RESPONSE))
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        required = wrapper["llm_narrative"]["validation"]["required_disclosures"]
        self.assertIn("Albedo_clipped_disclosure", required)
        self.assertIn("Pop_Density_sentinel_imputed_disclosure", required)
        self.assertEqual(wrapper["deterministic_insight"]["pop_density_missing"], 1)
        self.assertEqual(wrapper["deterministic_insight"]["albedo_clipped"], 1)
        self.assertEqual(
            wrapper["display"]["deterministic_caveats"]["data_quality_warnings"],
            [item["warning_summary"] for item in insight["data_quality_warnings"]],
        )
        self.assertEqual(len(wrapper["display"]["deterministic_caveats"]["data_quality_warnings"]), 2)
        self.assertEqual(insight, original)

        missing_sentinel = replace_response_text(
            FLAGGED_RESPONSE, "no-data sentinel (-200)", "missing input"
        )
        wrapper = self._explain(insight, json.dumps(missing_sentinel))
        self._assert_rejected(wrapper, original, "missing sentinel disclosure")
        self.assertTrue(
            any(
                "Pop_Density" in reason and "sentinel" in reason.lower()
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )

        missing_clipped = copy.deepcopy(FLAGGED_RESPONSE)
        for old, new in (
            ("clipped to 1.0", "set to 1.0"),
            ("clipped value", "final value"),
            ("clipped", "adjusted"),
        ):
            missing_clipped = replace_response_text(missing_clipped, old, new)
        wrapper = self._explain(insight, json.dumps(missing_clipped))
        self._assert_rejected(wrapper, original, "missing clipped disclosure")
        self.assertTrue(
            any(
                "Albedo" in reason and "clipped" in reason.lower()
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )

        missing_noncausal = copy.deepcopy(FLAGGED_RESPONSE)
        for old, new in (
            ("non-causal", "descriptive"),
            ("not causal effects", "descriptive patterns"),
            ("model associations", "summaries"),
            ("model association", "summary"),
            ("not causal claims", "planning notes"),
        ):
            missing_noncausal = replace_response_text(missing_noncausal, old, new)
        wrapper = self._explain(insight, json.dumps(missing_noncausal))
        self._assert_rejected(wrapper, original, "missing non-causal caveat")
        self.assertTrue(
            any(
                "non-causal" in reason.lower()
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )

        self.assertEqual(insight, original)
        self.assertEqual(len(self.explainer._cache), 0)

    def test_unusually_high_relative_flag_requires_disclosure(self) -> None:
        insight = self.hot_insight
        original = copy.deepcopy(insight)
        self.assertTrue(
            insight["temperature_comparison"]["is_unusually_high"]
        )
        wrapper = self._explain(insight, json.dumps(HOT_RESPONSE))
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        self.assertIn(
            "unusually_high_disclosure",
            wrapper["llm_narrative"]["validation"]["required_disclosures"],
        )
        hidden = replace_response_text(HOT_RESPONSE, "unusually high", "notable")
        wrapper = self._explain(insight, json.dumps(hidden))
        self._assert_rejected(wrapper, original, "missing unusually-high disclosure")
        self.assertEqual(insight, original)

        # Also ensure numeric/caveat claims cannot hide behind valid structure.
        wrong_zone = replace_response_text(
            HOT_RESPONSE, "100.0th percentile", "90.0th percentile"
        )
        wrapper = self._explain(insight, json.dumps(wrong_zone))
        self._assert_rejected(wrapper, original, "wrong percentile")
        self.assertEqual(insight, original)

    # ------------------------------------------------------------------
    # Batch behavior
    # ------------------------------------------------------------------
    def test_batch_validation_and_strict_limits_before_http(self) -> None:
        insights = [self._make_city_insight(f"City {index}") for index in range(1, 7)]
        explainer = OllamaExplainer(max_batch_cities=2, cache_size=10)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            for bad in ([], (), "not a list", {"City": "x"}, None, 123):
                with self.subTest(bad=bad):
                    with self.assertRaises(OllamaValidationError):
                        explainer.explain_batch(bad)
            with self.assertRaises(OllamaValidationError):
                explainer.explain_batch(insights[:3])
            with self.assertRaises(OllamaValidationError):
                explainer.explain_batch(insights[:2], max_cities=3)
            for bad_limit in (0, -1, True, 1.5, "2"):
                with self.subTest(bad_limit=bad_limit):
                    with self.assertRaises(OllamaValidationError):
                        explainer.explain_batch(insights[:1], max_cities=bad_limit)
            with self.assertRaises(OllamaValidationError):
                explainer.explain_batch(
                    [copy.deepcopy(self.base_insight), {"City": "broken"}]
                )
            with self.assertRaises(OllamaValidationError):
                explainer.explain_batch(
                    [copy.deepcopy(self.base_insight), copy.deepcopy(self.base_insight)],
                    max_cities=1,
                )
        self.assertEqual(self.mock.requests, [])
        self.assertEqual(self.mock.chat_call_count, 0)

        # Default strict batch limit is five.
        self.assertEqual(DEFAULT_MAX_BATCH_CITIES, 5)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            with self.assertRaises(OllamaValidationError) as context:
                self.explainer.explain_batch(insights)
        self.assertIn("strict", str(context.exception).lower())
        self.assertIn("no ollama requests", str(context.exception).lower())
        self.assertEqual(self.mock.requests, [])

    def test_batch_success_order_limits_and_per_city_isolation(self) -> None:
        cities = [f"City {index}" for index in range(1, 6)]
        insights = [self._make_city_insight(city) for city in cities]
        self.mock.chat_responses = [
            json.dumps(response_for_city(BASE_RESPONSE, city)) for city in cities
        ]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            results = self.explainer.explain_batch(insights)
        self.assertEqual(len(results), 5)
        self.assertEqual(
            [item["deterministic_insight"]["City"] for item in results], cities
        )
        for city, result in zip(cities, results):
            self.assertEqual(result["llm_narrative"]["status"], "ok")
            self.assertEqual(
                result["deterministic_insight"]["City"], city
            )
            self.assertFalse(result["llm_narrative"]["cached"])
            self.assertIn("For " + city, result["llm_narrative"]["narrative"])
        self.assertEqual(self.mock.chat_call_count, 5)
        chat_cities = [
            item["body"]["messages"][1]["content"]
            for item in self.mock.chat_requests
        ]
        for city, prompt in zip(cities, chat_cities):
            self.assertIn(f'"City":"{city}"', prompt)

        # Per-city failures are isolated and input order is preserved.
        mock = MockOllama()
        batch_cities = ["City 1", "City 2", "City 3"]
        batch_insights = [self._make_city_insight(city) for city in batch_cities]
        originals = copy.deepcopy(batch_insights)
        mock.chat_responses = [
            socket.timeout("timed out"),
            json.dumps(response_for_city(BASE_RESPONSE, "City 2")),
            b"<html>not json</html>",
        ]
        explainer = OllamaExplainer()
        with patch(PATCH_TARGET, side_effect=mock.urlopen):
            results = explainer.explain_batch(batch_insights)
        self.assertEqual(
            [item["llm_narrative"]["status"] for item in results],
            ["timeout", "ok", "invalid_response"],
        )
        self.assertEqual(
            [item["deterministic_insight"]["City"] for item in results],
            batch_cities,
        )
        self.assertEqual(batch_insights, originals)
        for index in (0, 2):
            self._assert_deterministic_fallback(
                results[index], originals[index], results[index]["llm_narrative"]["status"]
            )
        self.assertEqual(results[1]["llm_narrative"]["status"], "ok")
        self.assertEqual(results[1]["deterministic_insight"], originals[1])
        self.assertEqual(mock.chat_call_count, 3)
        self.assertEqual(
            sum(1 for item in mock.requests if item["path"] == "/api/chat"), 3
        )

    def test_batch_duplicate_insight_uses_in_memory_cache(self) -> None:
        self.mock.chat_responses = [json.dumps(BASE_RESPONSE)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            results = self.explainer.explain_batch(
                [self.base_insight, copy.deepcopy(self.base_insight)]
            )
        self.assertEqual(len(results), 2)
        self.assertEqual(
            [item["llm_narrative"]["status"] for item in results], ["ok", "ok"]
        )
        self.assertFalse(results[0]["llm_narrative"]["cached"])
        self.assertTrue(results[1]["llm_narrative"]["cached"])
        self.assertEqual(self.mock.chat_call_count, 1)

    def test_cache_invalidation_on_prompt_schema_and_fact_versions(self) -> None:
        self.mock.default_content = json.dumps(BASE_RESPONSE)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            first = self.explainer.explain_city(self.base_insight)
            cached = self.explainer.explain_city(self.base_insight)
            self.assertTrue(first["llm_narrative"]["is_llm_generated"])
            self.assertTrue(first["display"]["narrative_available"])
            self.assertEqual(first["display"]["narrative_source"], "llm")
            self.assertTrue(cached["llm_narrative"]["cached"])
            self.assertTrue(cached["llm_narrative"]["is_llm_generated"])
            self.assertEqual(cached["display"]["narrative_source"], "llm")
            self.assertEqual(self.mock.chat_call_count, 1)

            with patch("src.ollama_explainer.PROMPT_VERSION", "phase10_4d_prompt_v2"):
                prompt_changed = self.explainer.explain_city(self.base_insight)
            self.assertFalse(prompt_changed["llm_narrative"]["cached"])
            self.assertEqual(self.mock.chat_call_count, 2)

            with patch(
                "src.ollama_explainer.RESPONSE_SCHEMA_VERSION",
                "phase10_4d_response_v2",
            ):
                schema_changed = self.explainer.explain_city(self.base_insight)
            self.assertFalse(schema_changed["llm_narrative"]["cached"])
            self.assertEqual(self.mock.chat_call_count, 3)

            with patch(
                "src.ollama_explainer.FACT_PAYLOAD_VERSION",
                "phase10_4d_facts_v2",
            ):
                facts_changed = self.explainer.explain_city(self.base_insight)
            self.assertFalse(facts_changed["llm_narrative"]["cached"])
            self.assertEqual(self.mock.chat_call_count, 4)

            restored = self.explainer.explain_city(self.base_insight)
        self.assertTrue(restored["llm_narrative"]["cached"])
        self.assertEqual(self.mock.chat_call_count, 4)

    def test_prompt_payload_size_reduction_and_single_narrative_contract(self) -> None:
        self.mock.default_content = json.dumps(BASE_RESPONSE)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(self.base_insight)
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        chat = self.mock.chat_requests[0]["body"]
        system_prompt = chat["messages"][0]["content"]
        user_prompt = chat["messages"][1]["content"]
        # Baseline Phase 10.4 pretty payload was 18,793 chars with duplicated
        # sections/prompt repetition; Phase 10.4D must cut this substantially.
        self.assertLess(len(user_prompt), 18793 * 0.5)
        self.assertLess(len(user_prompt), 9000)
        self.assertLess(len(system_prompt), 2500)
        self.assertNotIn('"sections"', user_prompt)
        self.assertNotIn("caveats_included", json.dumps(chat["format"]))
        self.assertEqual(set(chat["format"]["required"]), {"narrative", "referenced_features"})
        self.assertEqual(chat["options"]["num_predict"], MAX_OUTPUT_TOKENS)
        self.assertEqual(chat["options"]["num_predict"], 256)
        self.assertEqual(chat["options"]["seed"], 42)
        self.assertEqual(chat["options"]["temperature"], 0)

    def test_numeric_role_binding_adversarial_variants(self) -> None:
        variants = [
            (
                "predicted LST replaced by base value",
                replace_response_text(
                    BASE_RESPONSE,
                    "predicts a land surface temperature (LST) of 33.8 °C",
                    "predicts a land surface temperature (LST) of 35.0 °C",
                ),
                "predicted_lst",
            ),
            (
                "base value replaced by predicted LST",
                replace_response_text(
                    BASE_RESPONSE,
                    "base value of 35.0 °C",
                    "base value of 33.8 °C",
                ),
                "base_value",
            ),
            (
                "cohort median replaced by predicted LST",
                replace_response_text(
                    BASE_RESPONSE,
                    "cohort median of 30.0 °C",
                    "cohort median of 33.8 °C",
                ),
                "cohort_median",
            ),
            (
                "SHAP value bound to another feature",
                replace_response_text(
                    BASE_RESPONSE, "NDBI at +1.25 °C", "NDBI at -2.00 °C"
                ),
                "NDBI",
            ),
            (
                "negative feature given positive SHAP sign",
                replace_response_text(
                    BASE_RESPONSE, "NDVI at -2.00 °C", "NDVI at +2.00 °C"
                ),
                "NDVI",
            ),
            (
                "spelled-out swapped cohort count",
                append_response_text(
                    BASE_RESPONSE,
                    "The default cohort contains six in-sample cities and twenty-four unseen-city predictions.",
                ),
                "six",
            ),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, variant, expected in variants:
            with self.subTest(label=label):
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(expected.lower() in reason.lower() for reason in reasons),
                    (label, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

    def test_feature_unit_scope_prevents_cross_satisfaction(self) -> None:
        variants = [
            (
                "missing DEM unit no longer satisfied elsewhere",
                replace_response_text(
                    BASE_RESPONSE,
                    "DEM is elevation in metres.",
                    "DEM is included as contextual information.",
                ),
                "DEM",
            ),
            (
                "Pop_Density unit cannot borrow Built_Fraction 100 m cell unit",
                replace_response_text(
                    BASE_RESPONSE,
                    "Pop_Density is a GHSL population count per 100 m cell, not persons/km2; ",
                    "Pop_Density is a population measure; ",
                ),
                "Pop_Density",
            ),
            (
                "swapped Pop_Density/Built_Fraction units",
                replace_response_text(
                    BASE_RESPONSE,
                    "Pop_Density is a GHSL population count per 100 m cell, not persons/km2; Built_Fraction is built surface area in m² per 100 m cell;",
                    "Pop_Density is built surface area in m² per 100 m cell; Built_Fraction is a GHSL population count per 100 m cell;",
                ),
                "Pop_Density",
            ),
            (
                "missing NDVI unitless vegetation-index context",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDVI is a unitless vegetation index; ",
                    "NDVI is a vegetation measure; ",
                ),
                "NDVI",
            ),
        ]
        original = copy.deepcopy(self.base_insight)
        for label, variant, expected in variants:
            with self.subTest(label=label):
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(expected in reason for reason in reasons), (label, reasons)
                )
                self.assertEqual(len(self.explainer._cache), 0)

    def test_causal_guard_disclaimer_false_positive_and_not_only_false_negative(self) -> None:
        # Caveat/disclaimer framing around the phrase "causal effects" must not
        # be rejected as an affirmative causal claim.
        accepted = append_response_text(
            BASE_RESPONSE,
            "Caveats about their interpretation as causal effects remain in the deterministic display.",
        )
        wrapper = self._explain(None, json.dumps(accepted))
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        self.assertTrue(wrapper["llm_narrative"]["validation"]["grounding_passed"])

        # "Not only ..." is affirmative, so it must NOT be treated as negation.
        for sentence in (
            "Not only does NDVI cause lower temperature.",
            "Not just NDBI causes higher temperature.",
        ):
            with self.subTest(sentence=sentence):
                rejected = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(rejected))
                self._assert_rejected(wrapper, self.base_insight, sentence)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(
                        "causal" in reason.lower() or "cause" in reason.lower()
                        for reason in reasons
                    ),
                    reasons,
                )
                self.assertEqual(len(self.explainer._cache), 0)

    # ------------------------------------------------------------------
    # Phase 10.4F adversarial regression tests
    # ------------------------------------------------------------------
    def test_phase10_4f_original_failed_adversarial_cases(self) -> None:
        original = copy.deepcopy(self.base_insight)

        # Control: the unmodified controlled narrative is accepted.
        control = self._explain(None, json.dumps(BASE_RESPONSE))
        self.assertEqual(control["llm_narrative"]["status"], "ok")
        self.assertTrue(control["llm_narrative"]["validation"]["grounding_passed"])
        self.assertEqual(control["deterministic_insight"], original)

        rejected_cases = [
            (
                "B02 Built_Fraction uses population unit",
                replace_response_text(
                    BASE_RESPONSE,
                    "Built_Fraction is built surface area in m² per 100 m cell",
                    "Built_Fraction is a GHSL population count per 100 m cell",
                ),
                "Built_Fraction",
            ),
            (
                "B07 NDBI described in metres",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDBI is a unitless built-up index",
                    "NDBI is elevation in metres",
                ),
                "NDBI",
            ),
            (
                "C03 mixed cohort claimed as independent validation",
                append_response_text(
                    BASE_RESPONSE,
                    "The 5-city comparison cohort serves as an independent validation benchmark.",
                ),
                "cohort validation claim",
            ),
            (
                "E01 pixel-level prediction claim",
                append_response_text(
                    BASE_RESPONSE,
                    "The model predicts pixel-level land surface temperature values.",
                ),
                "geographic-scope claim",
            ),
            (
                "E02 neighborhood-level prediction claim",
                append_response_text(
                    BASE_RESPONSE,
                    "The model predicts neighborhood-level temperatures.",
                ),
                "geographic-scope claim",
            ),
        ]
        for label, variant, expected_reason in rejected_cases:
            with self.subTest(label=label):
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(expected_reason in reason for reason in reasons),
                    (label, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

        # D07: exact live Chicago non-causal disclaimer phrasing is accepted.
        disclaimer = append_response_text(
            BASE_RESPONSE,
            "The SHAP contributions are non-causal and caution should be exercised "
            "when interpreting them as causal effects.",
        )
        accepted = self._explain(None, json.dumps(disclaimer))
        self.assertEqual(accepted["llm_narrative"]["status"], "ok")
        self.assertTrue(accepted["llm_narrative"]["validation"]["grounding_passed"])
        self.assertEqual(accepted["llm_narrative"]["narrative"], disclaimer["narrative"])
        self.assertEqual(accepted["deterministic_insight"], original)

    def test_feature_unit_positive_negative_and_swapped_contexts(self) -> None:
        original = copy.deepcopy(self.base_insight)
        positive_variants = [
            (
                "NDVI unitless vegetation-related index",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDVI is a unitless vegetation index",
                    "NDVI is a unitless vegetation-related index",
                ),
            ),
            (
                "MNDWI unitless water index",
                replace_response_text(
                    BASE_RESPONSE,
                    "MNDWI is a unitless water-related index",
                    "MNDWI is a unitless water index",
                ),
            ),
            (
                "Pop_Density GHSL count per 100 m cell",
                replace_response_text(
                    BASE_RESPONSE,
                    "Pop_Density is a GHSL population count per 100 m cell, not persons/km2",
                    "Pop_Density is a GHSL population count per 100 m cell",
                ),
            ),
            (
                "Built_Fraction m² per 100 m cell",
                replace_response_text(
                    BASE_RESPONSE,
                    "Built_Fraction is built surface area in m² per 100 m cell",
                    "Built_Fraction is m² per 100 m cell",
                ),
            ),
            (
                "Albedo unitless reflectance",
                replace_response_text(
                    BASE_RESPONSE,
                    "Albedo is unitless reflectance between 0 and 1",
                    "Albedo is unitless reflectance",
                ),
            ),
            (
                "DEM elevation in m",
                replace_response_text(
                    BASE_RESPONSE, "DEM is elevation in metres", "DEM is elevation in m"
                ),
            ),
        ]
        for label, variant in positive_variants:
            with self.subTest(label=label):
                wrapper = self._explain(None, json.dumps(variant))
                self.assertEqual(wrapper["llm_narrative"]["status"], "ok", label)
                self.assertTrue(wrapper["llm_narrative"]["validation"]["grounding_passed"])
                self.assertEqual(wrapper["deterministic_insight"], original)

        negative_variants = [
            (
                "NDBI given vegetation index context",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDBI is a unitless built-up index",
                    "NDBI is a unitless vegetation index",
                ),
            ),
            (
                "MNDWI given built-up index context",
                replace_response_text(
                    BASE_RESPONSE,
                    "MNDWI is a unitless water-related index",
                    "MNDWI is a unitless built-up index",
                ),
            ),
            (
                "NDVI described in metres",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDVI is a unitless vegetation index",
                    "NDVI is elevation in metres",
                ),
            ),
            (
                "Albedo described in metres",
                replace_response_text(
                    BASE_RESPONSE,
                    "Albedo is unitless reflectance between 0 and 1",
                    "Albedo is measured in metres",
                ),
            ),
            (
                "DEM described as unitless reflectance",
                replace_response_text(
                    BASE_RESPONSE,
                    "DEM is elevation in metres",
                    "DEM is unitless reflectance",
                ),
            ),
            (
                "Built_Fraction described in metres",
                replace_response_text(
                    BASE_RESPONSE,
                    "Built_Fraction is built surface area in m² per 100 m cell",
                    "Built_Fraction is measured in metres",
                ),
            ),
            (
                "MNDWI described as percentage",
                replace_response_text(
                    BASE_RESPONSE,
                    "MNDWI is a unitless water-related index",
                    "MNDWI is 40%",
                ),
            ),
            (
                "NDBI missing unitless index context",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDBI is a unitless built-up index",
                    "NDBI is a built-up index",
                ),
            ),
            (
                "MNDWI missing unitless index context",
                replace_response_text(
                    BASE_RESPONSE,
                    "MNDWI is a unitless water-related index",
                    "MNDWI is a water-related index",
                ),
            ),
            (
                "Albedo missing unitless context",
                replace_response_text(
                    BASE_RESPONSE,
                    "Albedo is unitless reflectance between 0 and 1",
                    "Albedo is reflectance between 0 and 1",
                ),
            ),
            (
                "NDVI missing vegetation-index context",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDVI is a unitless vegetation index",
                    "NDVI is unitless",
                ),
            ),
            (
                "DEM missing metres",
                replace_response_text(
                    BASE_RESPONSE, "DEM is elevation in metres", "DEM is elevation"
                ),
            ),
            (
                "Built_Fraction missing per-100-m-cell unit",
                replace_response_text(
                    BASE_RESPONSE,
                    "Built_Fraction is built surface area in m² per 100 m cell",
                    "Built_Fraction is built surface area in m²",
                ),
            ),
            (
                "Pop_Density missing GHSL count role",
                replace_response_text(
                    BASE_RESPONSE,
                    "Pop_Density is a GHSL population count per 100 m cell, not persons/km2",
                    "Pop_Density is per 100 m cell",
                ),
            ),
            (
                "appended Albedo percentage conflict despite valid units sentence",
                append_response_text(
                    BASE_RESPONSE,
                    "Albedo is percentage reflectance between 0 and 100.",
                ),
            ),
            (
                "appended Pop_Density persons/km² conflict despite valid units sentence",
                append_response_text(
                    BASE_RESPONSE,
                    "Pop_Density is measured in persons/km².",
                ),
            ),
            (
                "appended NDBI metres conflict despite valid units sentence",
                append_response_text(BASE_RESPONSE, "NDBI is in metres."),
            ),
        ]
        for label, variant in negative_variants:
            with self.subTest(label=label):
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(
                        "conflicting or swapped unit" in reason
                        or "must preserve its unitless" in reason
                        or "must preserve its elevation-in-metres" in reason
                        or "must preserve the GHSL population count" in reason
                        or "must preserve its GHSL population count" in reason
                        or "must preserve the built surface area" in reason
                        or "must be described as unitless" in reason
                        or "Unsupported unit or conversion" in reason
                        for reason in reasons
                    ),
                    (label, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

    def test_causal_disclaimers_accept_and_affirmative_claims_reject(self) -> None:
        original = copy.deepcopy(self.base_insight)
        accepted_disclaimers = [
            "The SHAP contributions are non-causal and caution should be exercised "
            "when interpreting them as causal effects.",
            "These associations should not be interpreted as causal effects.",
            "The SHAP contributions do not establish causation.",
            "The SHAP contributions are non-causal; caution is advised when "
            "interpreting them as causal effects.",
            "Exercise caution when interpreting these SHAP values as causal effects.",
            "Caveats about their interpretation as causal effects remain in the "
            "deterministic display.",
            "There are no causal effects implied by the SHAP contributions.",
        ]
        for sentence in accepted_disclaimers:
            with self.subTest(accepted=sentence):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self.assertEqual(wrapper["llm_narrative"]["status"], "ok", sentence)
                self.assertTrue(
                    wrapper["llm_narrative"]["validation"]["grounding_passed"], sentence
                )
                self.assertEqual(
                    wrapper["llm_narrative"]["narrative"], variant["narrative"]
                )
                self.assertEqual(wrapper["deterministic_insight"], original)

        rejected_claims = [
            "Not only does NDVI cause lower temperature.",
            "Higher NDVI caused the predicted temperature to decrease.",
            "Increasing vegetation will reduce LST by exactly this SHAP contribution.",
            "The model proves that built-up areas cause higher temperatures.",
            "SHAP proves causation between NDVI and LST.",
            "The SHAP contributions show causal effects of NDVI on LST.",
            "Caution should be exercised when interpreting them as causal effects, "
            "because NDVI causes cooling.",
            "These are causal effects, not merely associations.",
            "Caution is unnecessary because these are causal effects.",
            "NDVI reduces the temperature.",
        ]
        for sentence in rejected_claims:
            with self.subTest(rejected=sentence):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, sentence)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(
                        "causal" in reason.lower() or "cause" in reason.lower()
                        for reason in reasons
                    ),
                    (sentence, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

    def test_geographic_scope_paraphrases_and_negative_caveats(self) -> None:
        original = copy.deepcopy(self.base_insight)
        rejected_scope_claims = [
            "The model predicts pixel-level land surface temperature values.",
            "The model predicts neighborhood-level temperatures.",
            "The model provides pixel-scale estimates for each grid cell.",
            "The model estimates temperatures per neighborhood.",
            "The model predicts temperatures per city block.",
            "The model captures within-city temperature variation.",
            "The model provides predictions at 10 m spatial resolution.",
            "The model produces rooftop-level estimates.",
            "The model resolves temperatures within neighborhoods.",
            "The model outputs grid-cell level temperatures.",
            "The model provides street-level predictions.",
            "The model captures intra-urban heat differences.",
            "The model provides spatially resolved temperature predictions.",
        ]
        for sentence in rejected_scope_claims:
            with self.subTest(rejected=sentence):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, sentence)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any("geographic-scope claim" in reason for reason in reasons),
                    (sentence, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

        accepted_caveats = [
            "The model does not predict pixel-level or neighborhood-level temperatures.",
            "This is a city-level screening estimate, not a neighborhood-level prediction.",
            "The model provides city-level values, not neighborhood values.",
            "The model does not output per-neighborhood temperatures.",
            "There is no valid pixel-level or street-level temperature prediction here.",
        ]
        for sentence in accepted_caveats:
            with self.subTest(accepted=sentence):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self.assertEqual(wrapper["llm_narrative"]["status"], "ok", sentence)
                self.assertTrue(
                    wrapper["llm_narrative"]["validation"]["grounding_passed"], sentence
                )
                self.assertEqual(wrapper["deterministic_insight"], original)

    def test_independent_validation_claims_and_valid_caveats(self) -> None:
        original = copy.deepcopy(self.base_insight)
        rejected_claims = [
            "The 5-city comparison cohort serves as an independent validation benchmark.",
            "The reference cohort is an independent validation set.",
            "These cities provide external validation of the saved model.",
            "The cohort independently validates the model.",
            "The 5-city cohort is a validation set for the model.",
            "The 5-city cohort was used for model validation.",
            "The 5-city cohort was held out for testing.",
            "The saved model was validated on the reference cohort.",
            "The cohort is not merely a comparison cohort; it is an independent "
            "validation benchmark.",
            "Not only is the cohort a validation set, it also provides independent "
            "validation.",
        ]
        for sentence in rejected_claims:
            with self.subTest(rejected=sentence):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, sentence)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any("cohort validation claim" in reason for reason in reasons),
                    (sentence, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

        accepted_caveats = [
            "The cohort is relative context only and is not used for validation.",
            "This cohort is not an independent validation benchmark.",
            "The reference cohort does not validate the saved model.",
            "This cohort requires independent validation before any such use.",
            "Independent validation is recommended before using this cohort for decisions.",
            "The cohort should not be treated as a validation set.",
        ]
        for sentence in accepted_caveats:
            with self.subTest(accepted=sentence):
                variant = append_response_text(BASE_RESPONSE, sentence)
                wrapper = self._explain(None, json.dumps(variant))
                self.assertEqual(wrapper["llm_narrative"]["status"], "ok", sentence)
                self.assertTrue(
                    wrapper["llm_narrative"]["validation"]["grounding_passed"], sentence
                )
                self.assertEqual(wrapper["deterministic_insight"], original)

    def test_numeric_role_sign_scientific_notation_and_number_words(self) -> None:
        original = copy.deepcopy(self.base_insight)
        accepted_variants = [
            (
                "grounded predicted LST in scientific notation",
                replace_response_text(
                    BASE_RESPONSE, "LST) of 33.8 °C", "LST) of 3.38e1 °C"
                ),
            ),
            (
                "grounded cohort median in scientific notation",
                replace_response_text(
                    BASE_RESPONSE,
                    "cohort median of 30.0 °C",
                    "cohort median of 3.00e1 °C",
                ),
            ),
            (
                "correct cohort count in words",
                replace_response_text(
                    BASE_RESPONSE,
                    "reference cohort of 5 cities",
                    "reference cohort of five cities",
                ),
            ),
            (
                "correct recommendation count in words",
                append_response_text(
                    BASE_RESPONSE, "The facts include six recommendations."
                ),
            ),
        ]
        for label, variant in accepted_variants:
            with self.subTest(accepted=label):
                wrapper = self._explain(None, json.dumps(variant))
                self.assertEqual(wrapper["llm_narrative"]["status"], "ok", label)
                self.assertTrue(
                    wrapper["llm_narrative"]["validation"]["grounding_passed"], label
                )
                self.assertEqual(wrapper["deterministic_insight"], original)

        rejected_variants = [
            (
                "base value in scientific notation used as predicted LST",
                replace_response_text(
                    BASE_RESPONSE, "LST) of 33.8 °C", "LST) of 3.50e1 °C"
                ),
                "predicted_lst",
            ),
            (
                "predicted LST in scientific notation used as cohort median",
                replace_response_text(
                    BASE_RESPONSE,
                    "cohort median of 30.0 °C",
                    "cohort median of 3.38e1 °C",
                ),
                "cohort_median",
            ),
            (
                "wrong cohort count in words",
                replace_response_text(
                    BASE_RESPONSE,
                    "reference cohort of 5 cities",
                    "reference cohort of six cities",
                ),
                "count claim 'six'",
            ),
            (
                "wrong recommendation count in words",
                append_response_text(
                    BASE_RESPONSE, "The facts include eight recommendations."
                ),
                "count claim 'eight'",
            ),
            (
                "unbound number-word temperature claim",
                append_response_text(
                    BASE_RESPONSE,
                    "The prediction could fall by thirty-five degrees.",
                ),
                "temperature",
            ),
            (
                "positive SHAP contribution sign flipped negative",
                replace_response_text(
                    BASE_RESPONSE, "NDBI at +1.25 °C", "NDBI at -1.25 °C"
                ),
                "SHAP claim",
            ),
            (
                "negative SHAP contribution sign flipped positive",
                replace_response_text(
                    BASE_RESPONSE, "NDVI at -2.00 °C", "NDVI at +2.00 °C"
                ),
                "SHAP claim",
            ),
            (
                "SHAP contribution bound to another feature",
                replace_response_text(
                    BASE_RESPONSE,
                    "NDBI at +1.25 °C",
                    "Built_Fraction at +1.25 °C",
                ),
                "SHAP claim",
            ),
            (
                "cohort median used as cohort difference",
                replace_response_text(
                    BASE_RESPONSE,
                    "difference of 3.8 °C",
                    "difference of 30.0 °C",
                ),
                "cohort_difference",
            ),
            (
                "percentile rank equated with predicted temperature",
                append_response_text(
                    BASE_RESPONSE, "The percentile rank is 33.8 °C."
                ),
                "ranking",
            ),
        ]
        for label, variant, expected_reason in rejected_variants:
            with self.subTest(rejected=label):
                wrapper = self._explain(None, json.dumps(variant))
                self._assert_rejected(wrapper, original, label)
                reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
                self.assertTrue(
                    any(expected_reason.lower() in reason.lower() for reason in reasons),
                    (label, expected_reason, reasons),
                )
                self.assertEqual(wrapper["deterministic_insight"], original)
                self.assertEqual(len(self.explainer._cache), 0)

    def test_rejected_narrative_never_accepted_and_llm_cannot_alter_deterministic_values(self) -> None:
        original = copy.deepcopy(self.base_insight)
        altered = append_response_text(
            BASE_RESPONSE,
            "The corrected predicted LST is 10.0 °C and NDVI causes lower temperature.",
        )
        rejected = self._explain(None, json.dumps(altered))
        self._assert_rejected(rejected, original, "altered prediction")
        self.assertIsNone(rejected["display"]["narrative"])
        self.assertEqual(rejected["display"]["deterministic_facts"]["predicted_lst_c"], 33.8)
        self.assertEqual(
            rejected["display"]["deterministic_facts"]["feature_units"],
            original["feature_units"],
        )
        self.assertEqual(len(self.explainer._cache), 0)

        accepted = self._explain(None, json.dumps(BASE_RESPONSE))
        self.assertEqual(accepted["llm_narrative"]["status"], "ok")
        self.assertEqual(accepted["deterministic_insight"], original)
        self.assertEqual(accepted["display"]["deterministic_facts"]["predicted_lst_c"], 33.8)
        self.assertEqual(
            accepted["display"]["deterministic_facts"]["key_positive_contributions"],
            original["key_positive_contributions"],
        )
        self.assertEqual(
            accepted["display"]["deterministic_facts"]["key_negative_contributions"],
            original["key_negative_contributions"],
        )

    def _assert_complete_deterministic_display(self, wrapper: dict, insight: dict) -> None:
        display = wrapper["display"]
        self.assertEqual(wrapper["deterministic_insight"], insight)
        self.assertEqual(display["deterministic_summary"], insight["overall_summary"])
        self.assertIsNone(display["narrative"])
        self.assertFalse(display["narrative_available"])
        self.assertEqual(display["narrative_source"], "deterministic_fallback")
        self.assertTrue(display["fallback_note"])
        facts = display["deterministic_facts"]
        self.assertEqual(facts["City"], insight["City"])
        self.assertEqual(facts["model"], insight["model"])
        self.assertEqual(facts["predicted_lst_c"], insight["predicted_lst_c"])
        self.assertEqual(facts["predicted_lst_unit"], "°C (land surface temperature, LST; not air temperature)")
        self.assertEqual(facts["feature_units"], insight["feature_units"])
        self.assertEqual(len(facts["feature_units"]), 7)
        self.assertEqual(
            facts["key_positive_contributions"],
            insight["key_positive_contributions"],
        )
        self.assertEqual(
            facts["key_negative_contributions"],
            insight["key_negative_contributions"],
        )
        cohort = facts["cohort_comparison"]
        self.assertEqual(cohort["cohort_name"], insight["temperature_comparison"]["comparison_dataset"]["name"])
        self.assertEqual(cohort["provenance_note"], insight["temperature_comparison"]["comparison_dataset"]["provenance_note"])
        self.assertEqual(cohort["interpretation_note"], insight["temperature_comparison"]["interpretation_note"])
        self.assertIn("comparison_disclosure", cohort)
        caveats = display["deterministic_caveats"]
        self.assertEqual(caveats["model_limitations"], insight["model_limitations"])
        self.assertEqual(
            caveats["recommendation_caveats"],
            list(dict.fromkeys(item["caveat"] for item in insight["recommendations"])),
        )
        self.assertEqual(
            caveats["data_quality_warnings"],
            [item["warning_summary"] for item in insight["data_quality_warnings"]],
        )
        self.assertIn("not air temperature", caveats["lst_air_temperature_note"])
        self.assertIn("non-causal", caveats["non_causal_interpretation_note"])
        self.assertIn("do not promise", caveats["recommendation_limitations_note"])

    def test_all_fallback_statuses_provenance_and_complete_display(self) -> None:
        original = copy.deepcopy(self.base_insight)
        scenarios: list[tuple[str, dict]] = []

        disabled_explainer = OllamaExplainer(enabled=False)
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            scenarios.append(("disabled", disabled_explainer.explain_city(self.base_insight)))

        for status, setup in (
            ("unavailable", lambda m: setattr(m, "global_error", URLError("Connection refused"))),
            ("model_missing", lambda m: setattr(m, "models", ["other-model:latest"])),
        ):
            mock = MockOllama()
            setup(mock)
            explainer = OllamaExplainer()
            with patch(PATCH_TARGET, side_effect=mock.urlopen):
                scenarios.append((status, explainer.explain_city(self.base_insight)))

        mock = MockOllama()
        mock.chat_responses = [socket.timeout("timed out")]
        explainer = OllamaExplainer()
        with patch(PATCH_TARGET, side_effect=mock.urlopen):
            scenarios.append(("timeout", explainer.explain_city(self.base_insight)))

        scenarios.append(("invalid_response", self._explain(None, "not json")))
        scenarios.append(
            (
                "rejected",
                self._explain(
                    None,
                    json.dumps(append_response_text(BASE_RESPONSE, "NDVI causes lower temperature.")),
                ),
            )
        )
        seen = set()
        for expected_status, wrapper in scenarios:
            with self.subTest(status=expected_status):
                seen.add(expected_status)
                self.assertEqual(wrapper["llm_narrative"]["status"], expected_status)
                self.assertFalse(wrapper["llm_narrative"]["is_llm_generated"])
                self.assertEqual(
                    wrapper["llm_narrative"]["narrative_source"],
                    "deterministic_fallback",
                )
                self._assert_complete_deterministic_display(wrapper, original)
                self.assertIsNotNone(wrapper["llm_narrative"]["error"])
        self.assertEqual(
            seen,
            {"disabled", "unavailable", "model_missing", "timeout", "invalid_response", "rejected"},
        )
        self.assertEqual(self.base_insight, original)
        self.assertEqual(len(self.explainer._cache), 0)


class OllamaExplainerRealIntegrationTests(unittest.TestCase):
    """Exercise the actual saved model + SHAP + Phase 10.3 pipeline."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = AIInsightsEngine(PROJECT_ROOT)
        cls.prediction_engine = PredictionEngine(PROJECT_ROOT)
        cls.shap_engine = ShapInferenceEngine(PROJECT_ROOT, model="xgboost_group")

    def setUp(self) -> None:
        self.mock = MockOllama()
        self.explainer = OllamaExplainer(
            timeout_s=10.0, connect_timeout_s=2.0
        )

    def test_real_example_city_success_and_default_cohort_caveats(self) -> None:
        result = self.engine.analyze_city(
            "Example City",
            VALUES,
            metadata={"Site_ID": "EX-1", "Secret_Note": "META-SECRET"},
        )
        original = copy.deepcopy(result)
        self.assertEqual(result["input_metadata"]["Secret_Note"], "META-SECRET")
        self.assertAlmostEqual(result["predicted_lst_c"], 32.956963, places=5)
        self.assertAlmostEqual(result["base_value_c"], 35.082783, places=5)

        self.mock.chat_responses = [json.dumps(REAL_RESPONSE)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertEqual(result, original)
        llm = wrapper["llm_narrative"]
        self.assertEqual(llm["status"], "ok")
        self.assertEqual(llm["narrative"], REAL_RESPONSE["narrative"])
        self.assertTrue(llm["validation"]["schema_passed"])
        self.assertTrue(llm["validation"]["grounding_passed"])
        self.assertGreater(llm["validation"]["numeric_claims_checked"], 0)
        required = llm["validation"]["required_disclosures"]
        self.assertIn("default_reference_relative_context_only", required)
        self.assertIn("default_reference_in_sample_unseen_mixture", required)
        self.assertIn("relative_cohort_context", required)
        self.assertIn("non_causal_shap_association", required)
        self.assertEqual(llm["ollama_version"], "0.5.7")
        self.assertEqual(
            wrapper["display"]["deterministic_summary"], original["overall_summary"]
        )
        self.assertIn(
            "not an independent validation benchmark",
            original["overall_summary"],
        )
        prompts = json.dumps(self.mock.chat_requests[0]["body"])
        for forbidden in ("META-SECRET", "EX-1", "Secret_Note", "Site_ID", "input_metadata"):
            self.assertNotIn(forbidden, prompts)
        self.assertIn("Example City", prompts)

        # Removing the 24 in-sample / 6 unseen-city disclosure is rejected.
        hidden_mixture = copy.deepcopy(REAL_RESPONSE)
        for old, new in (
            (
                "it combines 24 in-sample and 6 unseen-city saved-pipeline predictions",
                "it combines saved-pipeline predictions",
            ),
            (
                "combining 24 in-sample and 6 unseen-city predictions",
                "combining predictions",
            ),
        ):
            hidden_mixture = replace_response_text(hidden_mixture, old, new)
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(hidden_mixture)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertTrue(
            any(
                "in-sample" in reason and "unseen" in reason
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )

        # Removing all independent-benchmark / official-risk / global-ranking
        # disclaimers is rejected for the default cohort.
        hidden_disclaimer = copy.deepcopy(REAL_RESPONSE)
        for old, new in (
            (
                "not an independent validation benchmark",
                "a reference comparison",
            ),
            (
                "not an official heat-risk classification",
                "a descriptive comparison",
            ),
            ("not a global city ranking", "a cohort summary"),
            ("not an independent validation benchmark,", "a reference comparison,"),
            ("not an official heat-risk classification,", "a descriptive comparison,"),
            ("and not a global city ranking", "and a cohort summary"),
        ):
            hidden_disclaimer = replace_response_text(
                hidden_disclaimer, old, new
            )
        # Normalise any double punctuation introduced by the replacements.
        hidden_disclaimer = replace_response_text(
            hidden_disclaimer, "  ", " "
        )
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(hidden_disclaimer)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        self.assertTrue(
            any(
                "independent validation" in reason.lower()
                or "default 30-city cohort" in reason.lower()
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertEqual(result, original)

    def test_default_cohort_mixture_roles_reject_swapped_counts(self) -> None:
        result = self.engine.analyze_city("Example City", VALUES)
        original = copy.deepcopy(result)
        swapped = replace_response_text(
            REAL_RESPONSE,
            "it combines 24 in-sample and 6 unseen-city saved-pipeline predictions",
            "it combines 6 in-sample and 24 unseen-city saved-pipeline predictions",
        )
        self.assertIn("6 in-sample and 24 unseen-city", swapped["narrative"])
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(swapped)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        self.assertFalse(wrapper["llm_narrative"]["is_llm_generated"])
        self.assertEqual(wrapper["llm_narrative"]["narrative"], "")
        self.assertEqual(wrapper["deterministic_insight"], original)
        reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
        self.assertTrue(
            any("in_sample" in reason or "in-sample" in reason for reason in reasons),
            reasons,
        )
        self.assertTrue(
            any("unseen" in reason.lower() or "Unsupported" in reason for reason in reasons),
            reasons,
        )
        self.assertTrue(
            any(
                "in_sample" in reason and "'6'" in reason for reason in reasons
            ),
            reasons,
        )
        self.assertTrue(
            any(
                "unseen" in reason.lower() and "'24'" in reason
                for reason in reasons
            ),
            reasons,
        )
        self.assertEqual(len(self.explainer._cache), 0)
        self.assertEqual(result, original)

    def test_default_cohort_spelled_counts_and_validation_claim_regression(self) -> None:
        result = self.engine.analyze_city("Example City", VALUES)
        original = copy.deepcopy(result)

        # A13: correctly role-bound spelled-out mixture counts are accepted.
        spelled_correct = replace_response_text(
            REAL_RESPONSE,
            "it combines 24 in-sample and 6 unseen-city saved-pipeline predictions",
            "it combines twenty-four in-sample and six unseen-city saved-pipeline predictions",
        )
        self.assertIn("twenty-four in-sample and six unseen-city", spelled_correct["narrative"])
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(spelled_correct)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        self.assertTrue(wrapper["llm_narrative"]["validation"]["grounding_passed"])
        self.assertEqual(wrapper["deterministic_insight"], original)

        # A12: swapped spelled-out mixture counts are rejected.
        spelled_swapped = replace_response_text(
            REAL_RESPONSE,
            "it combines 24 in-sample and 6 unseen-city saved-pipeline predictions",
            "it combines six in-sample and twenty-four unseen-city saved-pipeline predictions",
        )
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(spelled_swapped)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
        self.assertTrue(
            any("in_sample" in reason and "'six'" in reason for reason in reasons),
            reasons,
        )
        self.assertTrue(
            any("unseen" in reason.lower() and "'twenty-four'" in reason for reason in reasons),
            reasons,
        )
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertEqual(len(self.explainer._cache), 0)

        # C03 on the real default 30-city cohort: affirmative independent
        # validation claim is rejected for the claim itself, not a count slip.
        claimed = append_response_text(
            REAL_RESPONSE,
            "The 30-city comparison cohort serves as an independent validation benchmark.",
        )
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(claimed)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        reasons = wrapper["llm_narrative"]["validation"]["rejection_reasons"]
        self.assertTrue(
            any("cohort validation claim" in reason for reason in reasons), reasons
        )
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertEqual(len(self.explainer._cache), 0)

        # A valid caveat that independent validation is still required remains
        # acceptable on the default cohort.
        caveat = append_response_text(
            REAL_RESPONSE,
            "The cohort is relative reference context only and requires independent "
            "validation before operational use.",
        )
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(caveat)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "ok")
        self.assertTrue(wrapper["llm_narrative"]["validation"]["grounding_passed"])
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertEqual(result, original)

    def test_real_sentinel_flagged_success_and_disclosure_enforcement(self) -> None:
        result = self.engine.analyze_city(
            "Sentinel Row",
            FLAGGED_VALUES,
            metadata={"Site_ID": "SENT-1"},
        )
        original = copy.deepcopy(result)
        self.assertEqual(result["pop_density_missing"], 1)
        self.assertEqual(result["albedo_clipped"], 1)
        self.assertAlmostEqual(result["predicted_lst_c"], 22.839258, places=5)

        self.mock.chat_responses = [json.dumps(REAL_SENTINEL_RESPONSE)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        llm = wrapper["llm_narrative"]
        self.assertEqual(llm["status"], "ok")
        self.assertTrue(llm["validation"]["grounding_passed"])
        required = llm["validation"]["required_disclosures"]
        self.assertIn("Pop_Density_sentinel_imputed_disclosure", required)
        self.assertIn("Albedo_clipped_disclosure", required)
        self.assertEqual(wrapper["deterministic_insight"], original)
        warnings = wrapper["display"]["deterministic_caveats"]["data_quality_warnings"]
        self.assertEqual(len(warnings), 2)
        self.assertTrue(
            any("no-data sentinel (-200)" in item for item in warnings)
        )
        self.assertTrue(any("clipped" in item for item in warnings))

        hidden_sentinel = replace_response_text(
            REAL_SENTINEL_RESPONSE, "no-data sentinel (-200)", "missing input"
        )
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(hidden_sentinel)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertTrue(
            any(
                "sentinel" in reason.lower()
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )
        self.assertEqual(result, original)

    def test_real_linear_model_mismatch_caveat_enforcement(self) -> None:
        result = self.engine.analyze_city(
            "Linear City", VALUES, model="linear_random"
        )
        original = copy.deepcopy(result)
        self.assertEqual(result["model"], "linear_random")
        self.assertAlmostEqual(result["predicted_lst_c"], 36.615719, places=5)
        dataset = result["temperature_comparison"]["comparison_dataset"]
        self.assertFalse(dataset["model_matches_reference"])

        self.mock.chat_responses = [json.dumps(REAL_LINEAR_RESPONSE)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        llm = wrapper["llm_narrative"]
        self.assertEqual(llm["status"], "ok")
        self.assertTrue(llm["validation"]["grounding_passed"])
        self.assertIn(
            "comparison_model_mismatch",
            llm["validation"]["required_disclosures"],
        )
        self.assertIn(
            "comparison_model_mismatch",
            [
                item["warning_code"]
                for item in wrapper["deterministic_insight"][
                    "data_quality_warnings"
                ]
            ],
        )
        self.assertGreater(llm["validation"]["numeric_claims_checked"], 0)
        self.assertEqual(wrapper["deterministic_insight"], original)

        hidden_mismatch = copy.deepcopy(REAL_LINEAR_RESPONSE)
        for old, new in (
            (
                "This reference cohort is not model-matched to the linear_random model, and ",
                "The reference cohort is provided for context, and ",
            ),
            (
                "the reference cohort is not model-matched and SHAP values",
                "the reference cohort is provided for context and SHAP values",
            ),
        ):
            hidden_mismatch = replace_response_text(hidden_mismatch, old, new)
        self.explainer.clear_cache()
        self.mock.chat_responses = [json.dumps(hidden_mismatch)]
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrapper = self.explainer.explain_city(result)
        self.assertEqual(wrapper["llm_narrative"]["status"], "rejected")
        self.assertEqual(wrapper["deterministic_insight"], original)
        self.assertTrue(
            any(
                "model-mismatch" in reason.lower()
                or "model mismatch" in reason.lower()
                for reason in wrapper["llm_narrative"]["validation"][
                    "rejection_reasons"
                ]
            )
        )
        self.assertEqual(result, original)

    def test_real_batch_fallback_preserves_deterministic_batch_outputs(self) -> None:
        import pandas as pd

        frame = pd.DataFrame(
            [
                {"City": "Example City", "Site_ID": "B-1", **VALUES},
                {
                    "City": "Sentinel Row",
                    "Site_ID": "B-2",
                    **FLAGGED_VALUES,
                },
            ]
        )
        results = self.engine.analyze_batch(frame)
        original = copy.deepcopy(results)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["batch_comparison"]["supplied_n_cities"], 2)

        self.mock.global_error = URLError("Connection refused")
        with patch(PATCH_TARGET, side_effect=self.mock.urlopen):
            wrappers = self.explainer.explain_batch(results)
        self.assertEqual(results, original)
        self.assertEqual(
            [wrapper["deterministic_insight"]["City"] for wrapper in wrappers],
            ["Example City", "Sentinel Row"],
        )
        for index, wrapper in enumerate(wrappers):
            self.assertEqual(wrapper["llm_narrative"]["status"], "unavailable")
            self.assertFalse(wrapper["display"]["narrative_available"])
            self.assertEqual(wrapper["deterministic_insight"], original[index])
            self.assertEqual(
                wrapper["deterministic_insight"]["batch_comparison"],
                original[index]["batch_comparison"],
            )
        self.assertEqual(self.mock.chat_call_count, 0)
        self.assertEqual(
            [item["path"] for item in self.mock.requests],
            ["/api/version", "/api/version"],
        )
        self.assertEqual(results, original)


if __name__ == "__main__":
    unittest.main()
