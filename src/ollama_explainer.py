"""Phase 10.4D - optional constrained Ollama readability layer for Phase 10.3 insights.

This module is a read-only, optional readability adapter.  It consumes the
structured result of ``AIInsightsEngine`` (Phase 10.3) and asks a locally
running Ollama service for a short, non-authoritative prose explanation.  It
never computes predictions, SHAP values, rankings, percentiles, temperature
categories, or recommendations and it never modifies the deterministic insight
dictionary.

Design rules
------------
* Standard-library HTTP only (``urllib``); no third-party client dependency.
* The deterministic Phase 10.3 insight, summary, caveats, feature units and
  provenance are always rendered in the wrapper display independently of the
  LLM.  The LLM narrative is optional, secondary and short.
* Ollama is optional.  Any operational failure returns a deterministic
  fallback wrapper with the original Phase 10.3 result and display intact.
* Only a compact allowlisted fact payload is sent to Ollama.  Arbitrary
  metadata, raw datasets, GIS data, and unrelated text are excluded.
* A generated explanation is accepted only after strict JSON/schema
  validation, role-bound numeric grounding with rounding tolerance,
  feature-context unit checks, conservative non-causal/risk claim checks, and
  cohort disclosure correctness.  Unsupported statements cause the whole
  explanation to be discarded.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import socket
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b-instruct"
DEFAULT_TIMEOUT_S = 45.0
DEFAULT_CONNECT_TIMEOUT_S = 3.0
DEFAULT_MAX_BATCH_CITIES = 5
DEFAULT_CACHE_SIZE = 128
MAX_NARRATIVE_CHARS = 2000
MAX_OUTPUT_TOKENS = 256

PROMPT_VERSION = "phase10_4d_prompt_v1"
FACT_PAYLOAD_VERSION = "phase10_4d_facts_v1"
RESPONSE_SCHEMA_VERSION = "phase10_4d_response_v1"

FEATURES = (
    "NDVI",
    "NDBI",
    "MNDWI",
    "Albedo",
    "DEM",
    "Pop_Density",
    "Built_Fraction",
)

FEATURE_CATEGORIES = {
    "NDVI": "vegetation",
    "NDBI": "built_up_environment",
    "Built_Fraction": "built_up_environment",
    "MNDWI": "water_related",
    "Albedo": "albedo",
    "DEM": "terrain",
    "Pop_Density": "population_density",
}

FEATURE_ALIASES = {
    "NDVI": ("ndvi",),
    "NDBI": ("ndbi",),
    "MNDWI": ("mndwi",),
    "Albedo": ("albedo",),
    "DEM": ("dem", "elevation"),
    "Pop_Density": ("pop_density", "pop density", "population density"),
    "Built_Fraction": (
        "built_fraction",
        "built fraction",
        "built-surface fraction",
        "built surface fraction",
    ),
}

KNOWN_MODEL_NAMES = (
    "dummy_random",
    "linear_random",
    "random_forest_random",
    "xgboost_random",
    "xgboost_group",
)

ALLOWED_FOCUS = (
    "general",
    "temperature",
    "environmental",
    "data_quality",
    "planning",
)

VALUE_STATUSES = ("observed", "clipped", "sentinel_imputed", "missing_imputed")
EXPLAINED_SPACES = ("imputed_feature", "imputed_standardized")
DIRECTIONS = ("increases", "decreases", "no effect")

PROVENANCE_LABEL = (
    "Optional LLM readability narrative grounded in deterministic Phase 10.3 "
    "insights; deterministic summary, facts, feature units, and caveats are "
    "authoritative and always shown."
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "narrative": {"type": "string"},
        "referenced_features": {
            "type": "array",
            "items": {"type": "string", "enum": list(FEATURES)},
        },
    },
    "required": [
        "narrative",
        "referenced_features",
    ],
    "additionalProperties": False,
}

RESPONSE_KEYS = frozenset(RESPONSE_SCHEMA["required"])

SYSTEM_PROMPT = """You write one short, optional readability explanation for Urban Heat AI deterministic insights.
The deterministic summary, facts, feature units and caveats are already shown to the reader separately and remain authoritative. Your explanation is secondary; do not replace, repeat or contradict them.

Grounding rules:
1. Use only the supplied JSON facts. Never invent measurements, dates, locations, percentages, ranks, feature values, units or recommendations.
2. Refer to the city and saved model by their exact supplied names when you name them; never use another model name. Refer only to the seven named features.
3. If you name a feature, include that feature's exact unit phrase from feature_units in the same sentence. Never convert units. Pop_Density is a GHSL population count per 100 m cell, NOT persons/km2; Built_Fraction is built surface area in m2 per 100 m cell; Albedo is unitless reflectance between 0 and 1; DEM is elevation in metres.
4. Predicted LST is land surface temperature in degrees Celsius, not air temperature. Never equate LST with air temperature.
5. SHAP contributions are non-causal, city-level model associations. Never claim that a feature causes temperature change, never use causal-effect wording affirmatively, and never promise that any intervention will change temperature.
6. Never create official heat-risk classifications, danger ratings, global city rankings, or health/safety warnings. Relative bands are relative to the named comparison cohort only.
7. If you mention the default cohort mixture, bind 24 to in-sample and 6 to unseen-city predictions; never swap them. Describe the cohort as relative context only.
8. Preserve missing, imputed, clipped and unusual-value statuses; never present an imputed or clipped value as observed.
9. Do not add recommendations or expected outcomes. At most, cautiously paraphrase supplied planning considerations without promising effects.
10. Copy source numbers exactly or round them consistently; do not calculate, convert or introduce new numbers. Do not use scientific notation or spelled-out numeric claims.

Return EXACTLY ONE JSON object with ONLY these keys:
- "narrative": one concise plain-language explanation, at most 180 words and 2000 characters, no markdown or lists.
- "referenced_features": array of exact feature names from the supplied facts that the narrative mentions (NDVI, NDBI, MNDWI, Albedo, DEM, Pop_Density, Built_Fraction).
No extra keys."""


class OllamaExplainerError(ValueError):
    """Base error for the optional Ollama narrative integration."""


class OllamaConfigurationError(OllamaExplainerError):
    """Raised for invalid explainer configuration."""


class OllamaValidationError(OllamaExplainerError):
    """Raised for malformed Phase 10.3 inputs or invalid call arguments."""


class OllamaUnavailableError(OllamaExplainerError):
    """Raised when the local Ollama service cannot be reached."""


class OllamaTimeoutError(OllamaExplainerError):
    """Raised when a local Ollama request times out."""


class OllamaModelMissingError(OllamaExplainerError):
    """Raised when the configured Ollama model is not available."""


class OllamaResponseError(OllamaExplainerError):
    """Raised when the Ollama HTTP response is malformed or invalid."""


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _require_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise OllamaValidationError(f"{label} must be a mapping.")
    return value


def _require_keys(mapping: Mapping, keys: Sequence[str], label: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise OllamaValidationError(
            f"{label} is missing required field(s): {', '.join(missing)}."
        )


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OllamaValidationError(f"{label} must be a non-empty string.")
    return value


def _require_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise OllamaValidationError(f"{label} must be a string.")
    return value


def _require_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise OllamaValidationError(f"{label} must be a boolean.")
    return value


def _require_flag(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise OllamaValidationError(f"{label} must be 0 or 1.")
    number = int(value)
    if number not in (0, 1):
        raise OllamaValidationError(f"{label} must be 0 or 1.")
    return number


def _require_int(value: object, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise OllamaValidationError(f"{label} must be an integer.")
    number = int(value)
    if number < minimum:
        raise OllamaValidationError(f"{label} must be >= {minimum}.")
    return number


def _require_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise OllamaValidationError(f"{label} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise OllamaValidationError(f"{label} must be finite.")
    return number


def _optional_number(value: object, label: str) -> float | None:
    if value is None:
        return None
    return _require_number(value, label)


def _require_str_list(value: object, label: str) -> list[str]:
    if not _is_sequence(value):
        raise OllamaValidationError(f"{label} must be a list of strings.")
    items: list[str] = []
    for index, item in enumerate(list(value)):
        items.append(_require_nonempty_str(item, f"{label}[{index}]"))
    return items


def _numbers_close(left: float, right: float, tolerance: float = 1e-6) -> bool:
    return abs(left - right) <= tolerance


def _validate_insight_and_build_facts(insight: object) -> dict:
    """Validate a Phase 10.3 result and return the allowlisted fact payload."""
    source = _require_mapping(insight, "insight")
    required_top = (
        "City",
        "model",
        "predicted_lst_c",
        "base_value_c",
        "status",
        "overall_summary",
        "temperature_category",
        "temperature_category_code",
        "temperature_comparison",
        "batch_comparison",
        "key_positive_contributions",
        "key_negative_contributions",
        "environmental_insights",
        "recommendations",
        "data_quality_warnings",
        "model_limitations",
        "temperature_insights",
        "input_metadata",
        "evidence_sources",
        "explainer_kind",
        "reconciliation",
        "pop_density_missing",
        "albedo_clipped",
        "feature_units",
        "prediction_matches_explanation",
    )
    _require_keys(source, required_top, "insight")

    city = _require_nonempty_str(source["City"], "insight.City")
    model = _require_nonempty_str(source["model"], "insight.model")
    predicted = _require_number(source["predicted_lst_c"], "insight.predicted_lst_c")
    base_value = _require_number(source["base_value_c"], "insight.base_value_c")
    status = _require_nonempty_str(source["status"], "insight.status")
    overall_summary = _require_nonempty_str(
        source["overall_summary"], "insight.overall_summary"
    )
    temperature_category = _require_nonempty_str(
        source["temperature_category"], "insight.temperature_category"
    )
    temperature_category_code = _require_nonempty_str(
        source["temperature_category_code"], "insight.temperature_category_code"
    )
    explainer_kind = _require_nonempty_str(
        source["explainer_kind"], "insight.explainer_kind"
    )
    pop_flag = _require_flag(
        source["pop_density_missing"], "insight.pop_density_missing"
    )
    albedo_flag = _require_flag(source["albedo_clipped"], "insight.albedo_clipped")
    prediction_matches = _require_bool(
        source["prediction_matches_explanation"],
        "insight.prediction_matches_explanation",
    )
    temperature_insights = source["temperature_insights"]
    if not _is_sequence(temperature_insights) or not list(temperature_insights):
        raise OllamaValidationError(
            "insight.temperature_insights must be a non-empty list."
        )
    _require_mapping(source["input_metadata"], "insight.input_metadata")
    if not isinstance(source["evidence_sources"], (Mapping, list, tuple)):
        raise OllamaValidationError(
            "insight.evidence_sources must be a mapping or list."
        )

    # Reconciliation block.
    reconciliation = _require_mapping(source["reconciliation"], "insight.reconciliation")
    _require_keys(
        reconciliation,
        (
            "base_value_c",
            "sum_contributions_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "lst_pred_c",
        ),
        "insight.reconciliation",
    )
    rec_base = _require_number(
        reconciliation["base_value_c"], "insight.reconciliation.base_value_c"
    )
    rec_sum = _require_number(
        reconciliation["sum_contributions_c"],
        "insight.reconciliation.sum_contributions_c",
    )
    rec_reconstructed = _require_number(
        reconciliation["reconstructed_pred_c"],
        "insight.reconciliation.reconstructed_pred_c",
    )
    rec_error = _require_number(
        reconciliation["reconciliation_error_c"],
        "insight.reconciliation.reconciliation_error_c",
    )
    rec_lst = _require_number(
        reconciliation["lst_pred_c"], "insight.reconciliation.lst_pred_c"
    )
    if rec_error < 0:
        raise OllamaValidationError(
            "insight.reconciliation.reconciliation_error_c must be non-negative."
        )
    if not _numbers_close(rec_base, base_value):
        raise OllamaValidationError(
            "insight.reconciliation.base_value_c does not match base_value_c."
        )
    if not _numbers_close(rec_lst, predicted):
        raise OllamaValidationError(
            "insight.reconciliation.lst_pred_c does not match predicted_lst_c."
        )

    # Temperature comparison block.
    comparison = _require_mapping(
        source["temperature_comparison"], "insight.temperature_comparison"
    )
    _require_keys(
        comparison,
        (
            "code",
            "label",
            "comparison_dataset",
            "cohort_n",
            "cohort_min_c",
            "cohort_q1_c",
            "cohort_median_c",
            "cohort_q3_c",
            "cohort_max_c",
            "cohort_iqr_c",
            "percentile_rank",
            "difference_from_cohort_median_c",
            "unusual_status",
            "is_unusually_high",
            "is_unusually_low",
            "reason",
            "interpretation_note",
        ),
        "insight.temperature_comparison",
    )
    comp_code = _require_nonempty_str(
        comparison["code"], "insight.temperature_comparison.code"
    )
    comp_label = _require_nonempty_str(
        comparison["label"], "insight.temperature_comparison.label"
    )
    if comp_code != temperature_category_code:
        raise OllamaValidationError(
            "temperature_category_code does not match temperature_comparison.code."
        )
    if comp_label != temperature_category:
        raise OllamaValidationError(
            "temperature_category does not match temperature_comparison.label."
        )
    cohort_n = _require_int(comparison["cohort_n"], "temperature_comparison.cohort_n")
    cohort_min = _optional_number(
        comparison["cohort_min_c"], "temperature_comparison.cohort_min_c"
    )
    cohort_q1 = _optional_number(
        comparison["cohort_q1_c"], "temperature_comparison.cohort_q1_c"
    )
    cohort_median = _optional_number(
        comparison["cohort_median_c"], "temperature_comparison.cohort_median_c"
    )
    cohort_q3 = _optional_number(
        comparison["cohort_q3_c"], "temperature_comparison.cohort_q3_c"
    )
    cohort_max = _optional_number(
        comparison["cohort_max_c"], "temperature_comparison.cohort_max_c"
    )
    cohort_iqr = _optional_number(
        comparison["cohort_iqr_c"], "temperature_comparison.cohort_iqr_c"
    )
    percentile_rank = _optional_number(
        comparison["percentile_rank"], "temperature_comparison.percentile_rank"
    )
    if percentile_rank is not None and not (0.0 <= percentile_rank <= 1.0):
        raise OllamaValidationError(
            "temperature_comparison.percentile_rank must be between 0 and 1."
        )
    difference_median = _optional_number(
        comparison["difference_from_cohort_median_c"],
        "temperature_comparison.difference_from_cohort_median_c",
    )
    unusual_status = _require_nonempty_str(
        comparison["unusual_status"], "temperature_comparison.unusual_status"
    )
    is_unusually_high = _require_bool(
        comparison["is_unusually_high"],
        "temperature_comparison.is_unusually_high",
    )
    is_unusually_low = _require_bool(
        comparison["is_unusually_low"],
        "temperature_comparison.is_unusually_low",
    )
    unusual_reason = _require_nonempty_str(
        comparison["reason"], "temperature_comparison.reason"
    )
    interpretation_note = _require_nonempty_str(
        comparison["interpretation_note"],
        "temperature_comparison.interpretation_note",
    )

    dataset = _require_mapping(
        comparison["comparison_dataset"],
        "insight.temperature_comparison.comparison_dataset",
    )
    _require_keys(
        dataset,
        (
            "name",
            "n",
            "reference_model",
            "model_matches_reference",
            "is_default_reference",
            "relative_context_only",
            "independent_validation_benchmark",
            "provenance_note",
        ),
        "comparison_dataset",
    )
    dataset_name = _require_nonempty_str(dataset["name"], "comparison_dataset.name")
    dataset_n = _require_int(dataset["n"], "comparison_dataset.n")
    if dataset_n != cohort_n:
        raise OllamaValidationError(
            "comparison_dataset.n does not match temperature_comparison.cohort_n."
        )
    reference_model = dataset["reference_model"]
    if reference_model is not None:
        reference_model = _require_nonempty_str(
            reference_model, "comparison_dataset.reference_model"
        )
    model_matches_reference = dataset["model_matches_reference"]
    if model_matches_reference is not None:
        model_matches_reference = _require_bool(
            model_matches_reference, "comparison_dataset.model_matches_reference"
        )
    is_default_reference = _require_bool(
        dataset["is_default_reference"], "comparison_dataset.is_default_reference"
    )
    relative_context_only = _require_bool(
        dataset["relative_context_only"], "comparison_dataset.relative_context_only"
    )
    if relative_context_only is not True:
        raise OllamaValidationError(
            "comparison_dataset.relative_context_only must be true for Phase 10.3 output."
        )
    independent_benchmark = _require_bool(
        dataset["independent_validation_benchmark"],
        "comparison_dataset.independent_validation_benchmark",
    )
    if independent_benchmark is not False:
        raise OllamaValidationError(
            "comparison_dataset.independent_validation_benchmark must be false for "
            "Phase 10.3 output."
        )
    provenance_note = _require_nonempty_str(
        dataset["provenance_note"], "comparison_dataset.provenance_note"
    )
    disclosure: dict[str, object] = {
        "name": dataset_name,
        "n": dataset_n,
        "reference_model": reference_model,
        "model_matches_reference": model_matches_reference,
        "is_default_reference": is_default_reference,
        "relative_context_only": relative_context_only,
        "independent_validation_benchmark": independent_benchmark,
        "provenance_note": provenance_note,
    }
    if "in_sample_cities" in dataset and dataset["in_sample_cities"] is not None:
        disclosure["in_sample_cities"] = _require_int(
            dataset["in_sample_cities"], "comparison_dataset.in_sample_cities"
        )
    if "unseen_cities" in dataset and dataset["unseen_cities"] is not None:
        disclosure["unseen_cities"] = _require_int(
            dataset["unseen_cities"], "comparison_dataset.unseen_cities"
        )

    # Batch comparison is optional.
    batch_source = source["batch_comparison"]
    batch_payload: dict | None = None
    if batch_source is not None:
        batch = _require_mapping(batch_source, "insight.batch_comparison")
        _require_keys(
            batch,
            (
                "supplied_n_cities",
                "supplied_rank_warmest",
                "supplied_warmest_city",
                "supplied_warmest_lst_c",
                "supplied_coolest_city",
                "supplied_coolest_lst_c",
                "supplied_batch_median_c",
                "difference_from_supplied_median_c",
                "difference_from_supplied_warmest_c",
                "difference_from_supplied_coolest_c",
                "rank_convention",
                "note",
            ),
            "insight.batch_comparison",
        )
        supplied_n = _require_int(
            batch["supplied_n_cities"],
            "batch_comparison.supplied_n_cities",
            minimum=1,
        )
        supplied_rank = _require_int(
            batch["supplied_rank_warmest"],
            "batch_comparison.supplied_rank_warmest",
            minimum=1,
        )
        if supplied_rank > supplied_n:
            raise OllamaValidationError(
                "batch_comparison.supplied_rank_warmest cannot exceed supplied_n_cities."
            )
        batch_payload = {
            "supplied_n_cities": supplied_n,
            "supplied_rank_warmest": supplied_rank,
            "supplied_warmest_city": _require_nonempty_str(
                batch["supplied_warmest_city"],
                "batch_comparison.supplied_warmest_city",
            ),
            "supplied_warmest_lst_c": _require_number(
                batch["supplied_warmest_lst_c"],
                "batch_comparison.supplied_warmest_lst_c",
            ),
            "supplied_coolest_city": _require_nonempty_str(
                batch["supplied_coolest_city"],
                "batch_comparison.supplied_coolest_city",
            ),
            "supplied_coolest_lst_c": _require_number(
                batch["supplied_coolest_lst_c"],
                "batch_comparison.supplied_coolest_lst_c",
            ),
            "supplied_batch_median_c": _require_number(
                batch["supplied_batch_median_c"],
                "batch_comparison.supplied_batch_median_c",
            ),
            "difference_from_supplied_median_c": _require_number(
                batch["difference_from_supplied_median_c"],
                "batch_comparison.difference_from_supplied_median_c",
            ),
            "difference_from_supplied_warmest_c": _require_number(
                batch["difference_from_supplied_warmest_c"],
                "batch_comparison.difference_from_supplied_warmest_c",
            ),
            "difference_from_supplied_coolest_c": _require_number(
                batch["difference_from_supplied_coolest_c"],
                "batch_comparison.difference_from_supplied_coolest_c",
            ),
            "rank_convention": _require_nonempty_str(
                batch["rank_convention"], "batch_comparison.rank_convention"
            ),
            "note": _require_nonempty_str(batch["note"], "batch_comparison.note"),
        }

    # Feature units.
    feature_units_source = _require_mapping(
        source["feature_units"], "insight.feature_units"
    )
    feature_units: dict[str, str] = {}
    for feature in FEATURES:
        if feature not in feature_units_source:
            raise OllamaValidationError(
                f"insight.feature_units is missing '{feature}'."
            )
        feature_units[feature] = _require_nonempty_str(
            feature_units_source[feature], f"insight.feature_units.{feature}"
        )

    # Environmental insights (all seven features, exactly once each).
    env_source = source["environmental_insights"]
    if not _is_sequence(env_source):
        raise OllamaValidationError(
            "insight.environmental_insights must be a list."
        )
    env_items: dict[str, dict] = {}
    env_payload: list[dict] = []
    for index, raw_item in enumerate(list(env_source)):
        label = f"insight.environmental_insights[{index}]"
        item = _require_mapping(raw_item, label)
        _require_keys(
            item,
            (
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
                "value_status",
                "unit",
                "limitation_note",
            ),
            label,
        )
        feature = _require_nonempty_str(
            item["supporting_feature"], f"{label}.supporting_feature"
        )
        if feature not in FEATURES:
            raise OllamaValidationError(f"{label}.supporting_feature is unknown: {feature!r}.")
        if feature in env_items:
            raise OllamaValidationError(
                f"insight.environmental_insights has duplicate feature '{feature}'."
            )
        category = _require_nonempty_str(
            item["insight_category"], f"{label}.insight_category"
        )
        if category != FEATURE_CATEGORIES[feature]:
            raise OllamaValidationError(
                f"{label}.insight_category does not match feature '{feature}'."
            )
        title = _require_nonempty_str(item["title"], f"{label}.title")
        _require_nonempty_str(item["description"], f"{label}.description")
        unit = _require_nonempty_str(item["unit"], f"{label}.unit")
        original = _optional_number(
            item["original_input_value"], f"{label}.original_input_value"
        )
        cleaned = _optional_number(item["cleaned_value"], f"{label}.cleaned_value")
        explained = _require_number(item["explained_value"], f"{label}.explained_value")
        explained_space = _require_nonempty_str(
            item["explained_value_space"], f"{label}.explained_value_space"
        )
        if explained_space not in EXPLAINED_SPACES:
            raise OllamaValidationError(
                f"{label}.explained_value_space must be one of {EXPLAINED_SPACES}."
            )
        shap_value = _require_number(
            item["shap_contribution_c"], f"{label}.shap_contribution_c"
        )
        direction = _require_nonempty_str(
            item["contribution_direction"], f"{label}.contribution_direction"
        )
        expected_direction = (
            "increases" if shap_value > 0 else "decreases" if shap_value < 0 else "no effect"
        )
        if direction != expected_direction:
            raise OllamaValidationError(
                f"{label}.contribution_direction does not match shap_contribution_c."
            )
        value_status = _require_nonempty_str(
            item["value_status"], f"{label}.value_status"
        )
        if value_status not in VALUE_STATUSES:
            raise OllamaValidationError(
                f"{label}.value_status must be one of {VALUE_STATUSES}."
            )
        limitation_note = _require_nonempty_str(
            item["limitation_note"], f"{label}.limitation_note"
        )
        record = {
            "insight_category": category,
            "title": title,
            "supporting_feature": feature,
            "unit": unit,
            "original_input_value": original,
            "cleaned_value": cleaned,
            "explained_value": explained,
            "explained_value_space": explained_space,
            "shap_contribution_c": shap_value,
            "contribution_direction": direction,
            "value_status": value_status,
            "limitation_note": limitation_note,
        }
        env_items[feature] = record
        env_payload.append(record)
    if set(env_items) != set(FEATURES):
        missing = sorted(set(FEATURES) - set(env_items))
        raise OllamaValidationError(
            "insight.environmental_insights is missing feature(s): "
            + ", ".join(missing)
            + "."
        )

    def _validated_contribution_list(
        raw_list: object, label: str, positive: bool
    ) -> list[dict]:
        if not _is_sequence(raw_list):
            raise OllamaValidationError(f"insight.{label} must be a list.")
        records: list[dict] = []
        seen: set[str] = set()
        for index, raw_item in enumerate(list(raw_list)):
            item_label = f"insight.{label}[{index}]"
            item = _require_mapping(raw_item, item_label)
            _require_keys(
                item,
                (
                    "feature",
                    "shap_contribution_c",
                    "contribution_direction",
                    "original_input_value",
                    "cleaned_value",
                    "explained_value",
                    "explained_value_space",
                    "value_status",
                ),
                item_label,
            )
            feature = _require_nonempty_str(item["feature"], f"{item_label}.feature")
            if feature not in env_items:
                raise OllamaValidationError(
                    f"{item_label}.feature is unknown: {feature!r}."
                )
            if feature in seen:
                raise OllamaValidationError(
                    f"insight.{label} has duplicate feature '{feature}'."
                )
            seen.add(feature)
            expected = env_items[feature]
            shap_value = _require_number(
                item["shap_contribution_c"], f"{item_label}.shap_contribution_c"
            )
            if positive and shap_value <= 0:
                raise OllamaValidationError(
                    f"{item_label}.shap_contribution_c must be positive."
                )
            if not positive and shap_value >= 0:
                raise OllamaValidationError(
                    f"{item_label}.shap_contribution_c must be negative."
                )
            if not _numbers_close(shap_value, expected["shap_contribution_c"]):
                raise OllamaValidationError(
                    f"{item_label}.shap_contribution_c does not match environmental_insights."
                )
            direction = _require_nonempty_str(
                item["contribution_direction"], f"{item_label}.contribution_direction"
            )
            expected_direction = "increases" if shap_value > 0 else "decreases"
            if direction != expected_direction:
                raise OllamaValidationError(
                    f"{item_label}.contribution_direction is inconsistent with its sign."
                )
            original = _optional_number(
                item["original_input_value"], f"{item_label}.original_input_value"
            )
            cleaned = _optional_number(item["cleaned_value"], f"{item_label}.cleaned_value")
            explained = _require_number(
                item["explained_value"], f"{item_label}.explained_value"
            )
            space = _require_nonempty_str(
                item["explained_value_space"], f"{item_label}.explained_value_space"
            )
            value_status = _require_nonempty_str(
                item["value_status"], f"{item_label}.value_status"
            )
            if value_status != expected["value_status"]:
                raise OllamaValidationError(
                    f"{item_label}.value_status does not match environmental_insights."
                )
            if space != expected["explained_value_space"]:
                raise OllamaValidationError(
                    f"{item_label}.explained_value_space does not match environmental_insights."
                )
            if not _numbers_close(explained, expected["explained_value"]):
                raise OllamaValidationError(
                    f"{item_label}.explained_value does not match environmental_insights."
                )
            for value, expected_value, field in (
                (original, expected["original_input_value"], "original_input_value"),
                (cleaned, expected["cleaned_value"], "cleaned_value"),
            ):
                if (value is None) != (expected_value is None) or (
                    value is not None
                    and expected_value is not None
                    and not _numbers_close(value, expected_value)
                ):
                    raise OllamaValidationError(
                        f"{item_label}.{field} does not match environmental_insights."
                    )
            records.append(
                {
                    "feature": feature,
                    "insight_category": FEATURE_CATEGORIES[feature],
                    "shap_contribution_c": shap_value,
                    "contribution_direction": direction,
                    "original_input_value": original,
                    "cleaned_value": cleaned,
                    "explained_value": explained,
                    "explained_value_space": space,
                    "value_status": value_status,
                }
            )
        return records

    positive = _validated_contribution_list(
        source["key_positive_contributions"], "key_positive_contributions", True
    )
    negative = _validated_contribution_list(
        source["key_negative_contributions"], "key_negative_contributions", False
    )

    # Data-quality warnings.
    warnings_source = source["data_quality_warnings"]
    if not _is_sequence(warnings_source):
        raise OllamaValidationError("insight.data_quality_warnings must be a list.")
    warnings_payload: list[dict] = []
    for index, raw_item in enumerate(list(warnings_source)):
        label = f"insight.data_quality_warnings[{index}]"
        item = _require_mapping(raw_item, label)
        _require_keys(
            item,
            (
                "warning_code",
                "warning_category",
                "feature",
                "warning_summary",
                "message",
            ),
            label,
        )
        feature_value = item["feature"]
        if feature_value is not None:
            feature_value = _require_nonempty_str(feature_value, f"{label}.feature")
            if feature_value not in FEATURES:
                raise OllamaValidationError(f"{label}.feature is unknown.")
        warnings_payload.append(
            {
                "warning_code": _require_nonempty_str(
                    item["warning_code"], f"{label}.warning_code"
                ),
                "warning_category": _require_nonempty_str(
                    item["warning_category"], f"{label}.warning_category"
                ),
                "feature": feature_value,
                "warning_summary": _require_nonempty_str(
                    item["warning_summary"], f"{label}.warning_summary"
                ),
                "message": _require_nonempty_str(item["message"], f"{label}.message"),
            }
        )

    # Recommendations and caveats.
    recommendations_source = source["recommendations"]
    if not _is_sequence(recommendations_source):
        raise OllamaValidationError("insight.recommendations must be a list.")
    recommendations_payload: list[dict] = []
    recommendation_ids: set[str] = set()
    caveats: list[str] = []
    for index, raw_item in enumerate(list(recommendations_source)):
        label = f"insight.recommendations[{index}]"
        item = _require_mapping(raw_item, label)
        _require_keys(
            item,
            (
                "recommendation_id",
                "insight_category",
                "title",
                "recommendation",
                "rationale",
                "supporting_features",
                "caveat",
            ),
            label,
        )
        rec_id = _require_nonempty_str(
            item["recommendation_id"], f"{label}.recommendation_id"
        )
        if rec_id in recommendation_ids:
            raise OllamaValidationError(
                f"insight.recommendations has duplicate recommendation_id '{rec_id}'."
            )
        recommendation_ids.add(rec_id)
        supporting = _require_str_list(
            item["supporting_features"], f"{label}.supporting_features"
        )
        for feature in supporting:
            if feature not in FEATURES:
                raise OllamaValidationError(
                    f"{label}.supporting_features contains unknown feature {feature!r}."
                )
        caveat = _require_nonempty_str(item["caveat"], f"{label}.caveat")
        if caveat not in caveats:
            caveats.append(caveat)
        recommendations_payload.append(
            {
                "recommendation_id": rec_id,
                "insight_category": _require_nonempty_str(
                    item["insight_category"], f"{label}.insight_category"
                ),
                "title": _require_nonempty_str(item["title"], f"{label}.title"),
                "recommendation": _require_nonempty_str(
                    item["recommendation"], f"{label}.recommendation"
                ),
                "rationale": _require_nonempty_str(
                    item["rationale"], f"{label}.rationale"
                ),
                "supporting_features": supporting,
                "caveat": caveat,
            }
        )

    # Model limitations.
    limitations = _require_str_list(
        source["model_limitations"], "insight.model_limitations"
    )
    if not limitations:
        raise OllamaValidationError("insight.model_limitations must not be empty.")

    # Allowlisted fact payload only; input_metadata, raw data, evidence_fields,
    # descriptions and other unrelated text are intentionally excluded.
    temperature_payload: dict[str, object] = {
        "temperature_category": temperature_category,
        "temperature_category_code": temperature_category_code,
        "cohort_name": dataset_name,
        "cohort_n": cohort_n,
        "cohort_min_c": cohort_min,
        "cohort_q1_c": cohort_q1,
        "cohort_median_c": cohort_median,
        "cohort_q3_c": cohort_q3,
        "cohort_max_c": cohort_max,
        "cohort_iqr_c": cohort_iqr,
        "percentile_rank_fraction": percentile_rank,
        "percentile_rank_percent": (
            None if percentile_rank is None else percentile_rank * 100.0
        ),
        "difference_from_cohort_median_c": difference_median,
        "unusual_status": unusual_status,
        "is_unusually_high": is_unusually_high,
        "is_unusually_low": is_unusually_low,
        "unusual_reason": unusual_reason,
        "interpretation_note": interpretation_note,
        "comparison_disclosure": disclosure,
    }
    facts: dict[str, object] = {
        "fact_payload_version": FACT_PAYLOAD_VERSION,
        "City": city,
        "model": model,
        "explainer_kind": explainer_kind,
        "predicted_lst_c": predicted,
        "base_value_c": base_value,
        "prediction_status": status,
        "prediction_matches_explanation": prediction_matches,
        "pop_density_missing": pop_flag,
        "albedo_clipped": albedo_flag,
        "reconciliation": {
            "base_value_c": rec_base,
            "sum_contributions_c": rec_sum,
            "reconstructed_pred_c": rec_reconstructed,
            "reconciliation_error_c": rec_error,
            "lst_pred_c": rec_lst,
        },
        "temperature": temperature_payload,
        "supplied_batch_comparison": batch_payload,
        "key_positive_contributions": positive,
        "key_negative_contributions": negative,
        "environmental_insights": env_payload,
        "feature_units": feature_units,
        "data_quality_warnings": warnings_payload,
        "recommendations": recommendations_payload,
        "recommendation_caveats": caveats,
        "model_limitations": list(limitations),
        # Internal only: used for the compact prompt and deterministic display;
        # stripped from any raw fact dump.
        "_deterministic_overall_summary": str(overall_summary),
    }
    return facts


def _fact_payload_for_model(facts: dict) -> dict:
    """Return the compact allowlisted fact payload sent to the LLM.

    Raw metadata and duplicated long lists are excluded.  The deterministic
    summary, exact identifiers, key contribution pairs, feature units,
    warnings, model limitations and cautious recommendation titles/caveats are
    sufficient for a short readability explanation.
    """
    temperature = facts["temperature"]
    disclosure = temperature["comparison_disclosure"]
    return {
        "deterministic_summary": str(
            facts.get("_deterministic_overall_summary", "")
        ),
        "City": facts["City"],
        "model": facts["model"],
        "explainer_kind": facts["explainer_kind"],
        "predicted_lst_c": facts["predicted_lst_c"],
        "base_value_c": facts["base_value_c"],
        "prediction_status": facts["prediction_status"],
        "prediction_matches_explanation": facts["prediction_matches_explanation"],
        "reconciliation": dict(facts["reconciliation"]),
        "temperature": {
            "temperature_category": temperature["temperature_category"],
            "temperature_category_code": temperature["temperature_category_code"],
            "cohort_name": temperature["cohort_name"],
            "cohort_n": temperature["cohort_n"],
            "cohort_median_c": temperature["cohort_median_c"],
            "percentile_rank_percent": temperature["percentile_rank_percent"],
            "difference_from_cohort_median_c": temperature[
                "difference_from_cohort_median_c"
            ],
            "unusual_status": temperature["unusual_status"],
            "is_unusually_high": temperature["is_unusually_high"],
            "is_unusually_low": temperature["is_unusually_low"],
            "is_default_reference": disclosure["is_default_reference"],
            "model_matches_reference": disclosure["model_matches_reference"],
            "in_sample_cities": disclosure.get("in_sample_cities"),
            "unseen_cities": disclosure.get("unseen_cities"),
        },
        "supplied_batch_comparison": copy.deepcopy(
            facts["supplied_batch_comparison"]
        ),
        "key_positive_contributions": [
            {
                "feature": item["feature"],
                "shap_contribution_c": item["shap_contribution_c"],
            }
            for item in facts["key_positive_contributions"]
        ],
        "key_negative_contributions": [
            {
                "feature": item["feature"],
                "shap_contribution_c": item["shap_contribution_c"],
            }
            for item in facts["key_negative_contributions"]
        ],
        "environmental_insights": [
            {
                "supporting_feature": item["supporting_feature"],
                "value_status": item["value_status"],
                "original_input_value": item["original_input_value"],
                "cleaned_value": item["cleaned_value"],
                "explained_value": item["explained_value"],
                "shap_contribution_c": item["shap_contribution_c"],
                "contribution_direction": item["contribution_direction"],
            }
            for item in facts["environmental_insights"]
        ],
        "feature_units": dict(facts["feature_units"]),
        "data_quality_warnings": [
            str(item["warning_summary"])
            for item in facts["data_quality_warnings"]
        ],
        "cautious_recommendations": [
            {
                "recommendation_id": item["recommendation_id"],
                "title": item["title"],
                "supporting_features": list(item["supporting_features"]),
            }
            for item in facts["recommendations"]
        ],
        "recommendation_caveats": list(facts["recommendation_caveats"]),
        "model_limitations": list(facts["model_limitations"]),
    }


# ---------------------------------------------------------------------------
# Strict JSON parsing and response-schema checks
# ---------------------------------------------------------------------------
def _strict_json_loads(text: str) -> object:
    def _reject_constant(value: str) -> None:
        raise ValueError(f"Non-standard JSON constant {value!r} is not allowed.")

    return json.loads(text, parse_constant=_reject_constant)


def _parse_response_content(content: object) -> tuple[dict | None, list[str]]:
    """Parse Ollama message content as strict JSON and validate its schema.

    Returns ``(payload, reasons)``.  A non-None payload means JSON parsing and
    the structural schema passed.  Semantic/grounding checks happen later.
    """
    if not isinstance(content, str):
        return None, ["Ollama message content must be a string."]
    stripped = content.strip()
    if not stripped:
        return None, ["Ollama message content is empty."]
    try:
        parsed = _strict_json_loads(stripped)
    except (ValueError, TypeError) as exc:
        return None, [f"Ollama message content is not valid strict JSON: {exc}"]
    if not isinstance(parsed, dict):
        return None, ["Ollama message content must be a JSON object."]
    reasons: list[str] = []
    keys = set(parsed.keys())
    missing = sorted(RESPONSE_KEYS - keys)
    unexpected = sorted(keys - RESPONSE_KEYS)
    if missing:
        reasons.append("Response JSON is missing key(s): " + ", ".join(missing) + ".")
    if unexpected:
        reasons.append("Response JSON has unexpected key(s): " + ", ".join(unexpected) + ".")

    narrative = parsed.get("narrative")
    if not isinstance(narrative, str) or not narrative.strip():
        reasons.append("Response 'narrative' must be a non-empty string.")
    elif len(narrative) > MAX_NARRATIVE_CHARS:
        reasons.append(
            "Response 'narrative' exceeds the maximum length of "
            f"{MAX_NARRATIVE_CHARS} characters."
        )

    referenced = parsed.get("referenced_features")
    if not isinstance(referenced, list):
        reasons.append("Response 'referenced_features' must be an array.")
    else:
        for index, value in enumerate(referenced):
            if not isinstance(value, str):
                reasons.append(
                    f"Response 'referenced_features[{index}]' must be a string."
                )
            elif value not in FEATURES:
                reasons.append(
                    f"Response 'referenced_features[{index}]' is not a known feature: {value!r}."
                )
        if len(referenced) != len(set(map(str, referenced))):
            reasons.append("Response 'referenced_features' contains duplicates.")

    if reasons:
        return None, reasons
    return parsed, []


# ---------------------------------------------------------------------------
# Feature/name detection and numeric grounding
# ---------------------------------------------------------------------------
def _feature_pattern(feature: str) -> re.Pattern:
    aliases = tuple(dict.fromkeys((feature.lower(), *FEATURE_ALIASES[feature])))
    parts = []
    for alias in aliases:
        escaped = re.escape(alias).replace(r"\ ", r"\s+").replace("_", r"[\s_]+")
        parts.append(escaped)
    return re.compile(
        r"(?<![a-z0-9_])(?:" + "|".join(parts) + r")(?![a-z0-9_])",
        flags=re.IGNORECASE,
    )


_FEATURE_PATTERNS = {feature: _feature_pattern(feature) for feature in FEATURES}


def _feature_mentions(text: str) -> dict[str, list[tuple[int, int]]]:
    mentions: dict[str, list[tuple[int, int]]] = {}
    for feature in FEATURES:
        found = [
            (match.start(), match.end())
            for match in _FEATURE_PATTERNS[feature].finditer(text)
        ]
        if found:
            mentions[feature] = found
    return mentions


def _mask_identifiers(
    text: str,
    facts: dict,
    *,
    extra_models: Sequence[str] = (),
) -> str:
    """Mask names/IDs that can contain digits so they are not read as claims."""
    names: list[str] = [str(facts["City"]), str(facts["model"])]
    names.extend(str(model) for model in extra_models if model)
    names.extend(
        str(item["recommendation_id"]) for item in facts.get("recommendations", [])
    )
    masked = text
    # Replace longer names first to avoid partial masking artefacts.
    for name in sorted(set(names), key=len, reverse=True):
        if not name:
            continue
        masked = re.sub(
            re.escape(name),
            lambda match: " " * len(match.group(0)),
            masked,
            flags=re.IGNORECASE,
        )
    return masked


_NUMBER_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"

_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![\w.])"
    r"(?P<number>[+-]?" + _NUMBER_CORE + r")"
    r"(?P<ordinal>st|nd|rd|th)?"
    r"(?!(?:\w|\.\d))",
    flags=re.IGNORECASE,
)
_LITERAL_NUMBER_RE = re.compile(
    r"(?<![\w.])[+-]?" + _NUMBER_CORE + r"(?![\w.])"
)
_CLAUSE_RE = re.compile(r"[^.!?;\n]+")

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORD_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r"|hundred|thousand)(?:[\s-]+(?:"
    + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r"|hundred|thousand))*\b",
    flags=re.IGNORECASE,
)


def _parse_token_number(token: str) -> tuple[float, int]:
    cleaned = token.replace(",", "")
    lowered = cleaned.lower()
    if "e" in lowered:
        mantissa, exponent_text = re.split(r"[eE]", cleaned, maxsplit=1)
        exponent = int(exponent_text)
        decimals = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
        decimals = max(0, decimals - exponent)
    else:
        decimals = len(cleaned.split(".", 1)[1]) if "." in cleaned else 0
    return float(cleaned), decimals


def _parse_number_words(phrase: str) -> tuple[float, int]:
    total = 0
    current = 0
    for word in phrase.lower().replace("-", " ").split():
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
    return float(total + current), 0


def _rounding_tolerance(decimals: int) -> float:
    """Documented tolerance: half a unit in the last displayed decimal place."""
    return 0.5 * (10.0 ** (-decimals)) + 1e-9


def _extract_text_numbers(text: str) -> set[float]:
    values: set[float] = set()
    for match in _LITERAL_NUMBER_RE.finditer(text):
        number, _ = _parse_token_number(match.group(0))
        if math.isfinite(number):
            values.add(number)
            values.add(abs(number))
    return values


def _collect_string_numbers(value: object, output: set[float]) -> None:
    if isinstance(value, str):
        output.update(_extract_text_numbers(value))
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_string_numbers(item, output)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_string_numbers(item, output)


def _collect_string_rows(value: object, output: set[float]) -> None:
    if isinstance(value, str):
        for match in re.finditer(
            r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)[- ]rows?\b",
            value,
            flags=re.IGNORECASE,
        ):
            number, _ = _parse_token_number(match.group(1))
            if math.isfinite(number):
                output.add(number)
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_string_rows(item, output)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_string_rows(item, output)


def _collect_string_iqr_multipliers(value: object, output: set[float]) -> None:
    if isinstance(value, str):
        for match in re.finditer(
            r"(?<![\w.])(\d+(?:\.\d+)?)\s*[x×]\s*iqr\b",
            value,
            flags=re.IGNORECASE,
        ):
            number, _ = _parse_token_number(match.group(1))
            if math.isfinite(number):
                output.add(number)
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_string_iqr_multipliers(item, output)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_string_iqr_multipliers(item, output)


def _allowed_numeric_facts(facts: dict) -> dict[str, object]:
    """Collect role-bound allowlisted numeric facts used for grounding."""
    temperature = facts["temperature"]
    disclosure = temperature["comparison_disclosure"]
    reconciliation = facts["reconciliation"]

    def value_set(*values: object) -> set[float]:
        output: set[float] = set()
        for value in values:
            if value is None or isinstance(value, bool):
                continue
            if isinstance(value, Real) and math.isfinite(float(value)):
                output.add(float(value))
        return output

    temperature_roles: dict[str, set[float]] = {
        "predicted_lst": value_set(facts["predicted_lst_c"]),
        "base_value": value_set(facts["base_value_c"], reconciliation["base_value_c"]),
        "reconstructed": value_set(reconciliation["reconstructed_pred_c"]),
        "reconciliation_error": value_set(reconciliation["reconciliation_error_c"]),
        "cohort_min": value_set(temperature["cohort_min_c"]),
        "cohort_q1": value_set(temperature["cohort_q1_c"]),
        "cohort_median": value_set(temperature["cohort_median_c"]),
        "cohort_q3": value_set(temperature["cohort_q3_c"]),
        "cohort_max": value_set(temperature["cohort_max_c"]),
        "cohort_iqr": value_set(temperature["cohort_iqr_c"]),
        "cohort_difference": value_set(
            temperature["difference_from_cohort_median_c"]
        ),
    }
    batch = facts["supplied_batch_comparison"]
    if batch is not None:
        temperature_roles.update(
            {
                "batch_warmest": value_set(batch["supplied_warmest_lst_c"]),
                "batch_coolest": value_set(batch["supplied_coolest_lst_c"]),
                "batch_median": value_set(batch["supplied_batch_median_c"]),
                "batch_difference_median": value_set(
                    batch["difference_from_supplied_median_c"]
                ),
                "batch_difference_warmest": value_set(
                    batch["difference_from_supplied_warmest_c"]
                ),
                "batch_difference_coolest": value_set(
                    batch["difference_from_supplied_coolest_c"]
                ),
            }
        )

    counts: dict[str, set[float]] = {
        "cohort_n": value_set(temperature["cohort_n"]),
        "in_sample": value_set(disclosure.get("in_sample_cities")),
        "unseen": value_set(disclosure.get("unseen_cities")),
        "batch_n": value_set(batch["supplied_n_cities"]) if batch else set(),
        "recommendations": value_set(len(facts["recommendations"])),
        "warnings": value_set(len(facts["data_quality_warnings"])),
        "limitations": value_set(len(facts["model_limitations"])),
        "positive_contributions": value_set(
            len(facts["key_positive_contributions"])
        ),
        "negative_contributions": value_set(
            len(facts["key_negative_contributions"])
        ),
        "features": value_set(len(facts["environmental_insights"])),
        "rows": set(),
    }
    _collect_string_rows(facts, counts["rows"])
    if batch is not None:
        counts["batch_rank"] = value_set(batch["supplied_rank_warmest"])

    feature_values: dict[str, set[float]] = {
        feature: set() for feature in FEATURES
    }
    shap_by_feature: dict[str, set[float]] = {
        feature: set() for feature in FEATURES
    }
    for item in facts["environmental_insights"]:
        feature = item["supporting_feature"]
        feature_values[feature].update(
            value_set(
                item["original_input_value"],
                item["cleaned_value"],
                item["explained_value"],
            )
        )
        shap_by_feature[feature].update(value_set(item["shap_contribution_c"]))
    for group in ("key_positive_contributions", "key_negative_contributions"):
        for item in facts[group]:
            feature = item["feature"]
            feature_values[feature].update(
                value_set(
                    item.get("original_input_value"),
                    item.get("cleaned_value"),
                    item.get("explained_value"),
                )
            )
            shap_by_feature[feature].update(
                value_set(item["shap_contribution_c"])
            )

    iqr_multipliers: set[float] = set()
    _collect_string_iqr_multipliers(facts, iqr_multipliers)

    return {
        "temperature_roles": temperature_roles,
        "percent_values": value_set(temperature["percentile_rank_percent"]),
        "counts": counts,
        "feature_values": feature_values,
        "shap_by_feature": shap_by_feature,
        "iqr_multipliers": iqr_multipliers,
        "batch": batch,
    }


def _matches_any(
    value: float, allowed: set[float], tolerance: float, *, signed: bool = True
) -> bool:
    magnitude = abs(value)
    for candidate in allowed:
        if abs(value - candidate) <= tolerance:
            return True
        if not signed and abs(magnitude - abs(candidate)) <= tolerance:
            return True
    return False


def _clause_bounds(text: str, position: int) -> tuple[int, int]:
    """Return clause bounds; decimal points are not clause boundaries."""
    length = len(text)
    start = 0
    for index in range(position - 1, -1, -1):
        char = text[index]
        if char in ";!?\n":
            start = index + 1
            break
        if char == "." and (index + 1 >= length or text[index + 1].isspace()):
            start = index + 1
            break
    end = length
    for index in range(position, length):
        char = text[index]
        if char in ";!?\n":
            end = index
            break
        if char == "." and (index + 1 >= length or text[index + 1].isspace()):
            end = index
            break
    return start, end


def _local_phrase_bounds(
    text: str, clause_start: int, clause_end: int, start: int, end: int
) -> tuple[int, int]:
    """Narrow a clause to the comma-delimited phrase around a numeric token."""
    prefix = text[clause_start:start]
    last_comma = prefix.rfind(",")
    local_start = clause_start + last_comma + 1 if last_comma != -1 else clause_start
    suffix = text[end:clause_end]
    first_comma = suffix.find(",")
    local_end = end + first_comma if first_comma != -1 else clause_end
    return local_start, local_end


def _rank_target_positions(text: str) -> dict[int, re.Match]:
    targets: dict[int, re.Match] = {}
    pattern = re.compile(
        r"\brank(?:ed|s|ing)?\s*(?:is|of|=|:|#)?\s*#?\s*"
        r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        targets[match.start(1)] = match
    return targets


def _nearest_feature(
    mentions: dict[str, list[tuple[int, int]]],
    *,
    start: int,
    end: int,
    clause_start: int,
    clause_end: int,
    preceding_limit: int = 120,
    following_limit: int = 70,
) -> tuple[str, int, int] | None:
    preceding: tuple[int, str, int, int] | None = None
    following: tuple[int, str, int, int] | None = None
    for feature, spans in mentions.items():
        for mention_start, mention_end in spans:
            if mention_end <= clause_start or mention_start >= clause_end:
                continue
            if mention_end <= start:
                distance = start - mention_end
                candidate = (distance, feature, mention_start, mention_end)
                if preceding is None or candidate[0] < preceding[0]:
                    preceding = candidate
            elif mention_start >= end:
                distance = mention_start - end
                candidate = (distance, feature, mention_start, mention_end)
                if following is None or candidate[0] < following[0]:
                    following = candidate
    if preceding is not None and preceding[0] <= preceding_limit:
        return preceding[1], preceding[2], preceding[3]
    if following is not None and following[0] <= following_limit:
        return following[1], following[2], following[3]
    return None


def _match_count_role(
    prefix_lower: str,
    suffix_lower: str,
    clause_lower: str,
    numeric_info: dict[str, object],
) -> tuple[str, set[float]] | None:
    counts: dict[str, set[float]] = numeric_info["counts"]
    joined_suffix = suffix_lower.strip()
    joined_prefix = prefix_lower.rstrip()

    def result(role: str) -> tuple[str, set[float]]:
        return role, counts.get(role, set())

    # Suffix roles are checked first so a role word attached to the current
    # number wins over a role word attached to an earlier number in the same
    # list ("24 in-sample and 6 unseen-city" must bind 6 to unseen, not
    # in-sample).
    if re.match(
        r"^[- ]?(?:cities\s+|city\s+|predictions?\s+)?in[- ]sample\b",
        joined_suffix,
    ):
        return result("in_sample")
    if re.match(
        r"^[- ]?(?:cities\s+|city\s+|predictions?\s+)?"
        r"(?:unseen(?:[- ](?:city|cities))?|held[- ]out(?:[- ]cities)?)\b",
        joined_suffix,
    ):
        return result("unseen")
    if re.match(r"^[- ]?recommendations?\b", joined_suffix):
        return result("recommendations")
    if re.match(r"^[- ]?(?:data[- ]quality\s+)?warnings?\b", joined_suffix):
        return result("warnings")
    if re.match(r"^[- ]?(?:model\s+)?limitations?\b", joined_suffix):
        return result("limitations")
    if re.match(
        r"^[- ]?positive\s+(?:shap\s+)?contributions?\b", joined_suffix
    ):
        return result("positive_contributions")
    if re.match(
        r"^[- ]?negative\s+(?:shap\s+)?contributions?\b", joined_suffix
    ):
        return result("negative_contributions")
    if re.match(
        r"^[- ]?(?:features?|predictors?|variables?|environmental\s+insights?)\b",
        joined_suffix,
    ):
        return result("features")
    if re.match(r"^[- ]?rows?\b", joined_suffix):
        return result("rows")
    if re.match(r"^[- ]?(?:cities|city)\b", joined_suffix):
        if re.search(r"\b(?:supplied\s+)?batch\b", clause_lower):
            return result("batch_n")
        return result("cohort_n")

    recent_prefix = joined_prefix[-50:]
    if re.search(r"\bin[- ]sample\b[^.;,]{0,25}$", recent_prefix):
        return result("in_sample")
    if re.search(
        r"\b(?:unseen(?:[- ](?:city|cities))?|held[- ]out)\b[^.;,]{0,25}$",
        recent_prefix,
    ):
        return result("unseen")
    if re.search(r"\bn\s*=\s*$", joined_prefix[-12:]):
        if re.search(r"\b(?:supplied\s+)?batch\b", clause_lower):
            return result("batch_n")
        return result("cohort_n")
    return None


def _bound_temperature_role(
    prefix_lower: str,
    suffix_lower: str,
    clause_lower: str,
) -> str | None:
    recent_prefix = prefix_lower[-100:]
    local_suffix = suffix_lower[:80]

    if re.search(
        r"\breconciliation\s+error\b[^.;,]{0,18}$", recent_prefix
    ):
        return "reconciliation_error"
    if re.search(r"\bbase(?:\s+value)?\s*(?:is|of|was|:|=)?\s*$", recent_prefix):
        return "base_value"
    if re.search(r"\breconstruct(?:ed|ion)?\b[^.;,]{0,30}$", recent_prefix):
        return "reconstructed"

    statistic_patterns = (
        (r"\bcohort\s+minimum\b[^.;,]{0,15}$", "cohort_min"),
        (r"\bcohort\s+min\b[^.;,]{0,15}$", "cohort_min"),
        (r"\bcohort\s+q1\b[^.;,]{0,15}$", "cohort_q1"),
        (r"\bcohort\s+q3\b[^.;,]{0,15}$", "cohort_q3"),
        (r"\bcohort\s+maximum\b[^.;,]{0,15}$", "cohort_max"),
        (r"\bcohort\s+max\b[^.;,]{0,15}$", "cohort_max"),
        (r"\bcohort\s+iqr\b[^.;,]{0,15}$", "cohort_iqr"),
        (r"\binterquartile\s+range\b[^.;,]{0,15}$", "cohort_iqr"),
        (r"\bcohort\s+median\b[^.;,]{0,15}$", "cohort_median"),
        (r"\b(?:comparison|reference)\s+median\b[^.;,]{0,15}$", "cohort_median"),
        (r"\bmedian\s+(?:of|is|was|:|=)?\s*$", "cohort_median"),
    )
    for pattern, role in statistic_patterns:
        if re.search(pattern, recent_prefix):
            return role

    if re.search(r"\bdifference\b[^.;]{0,40}$", recent_prefix):
        return "cohort_difference"
    if re.match(
        r"^\s*(?:°\s*c|℃|degrees?\s+celsius\s*)?\s*"
        r"(?:versus|vs\.?|from|relative\s+to|above|below)\b[^.;,]{0,35}\bmedian\b",
        local_suffix,
    ):
        return "cohort_difference"
    if re.search(
        r"\b(?:above|below)\b[^;!?\n]{0,60}\bmedian\b[^;!?\n]{0,40}\bby\s*$",
        recent_prefix,
    ):
        return "cohort_difference"

    if re.search(r"\bbatch\s+median\b[^.;,]{0,15}$", recent_prefix):
        return "batch_median"
    if re.search(r"\bsupplied[- ]batch\s+median\b[^.;,]{0,15}$", recent_prefix):
        return "batch_median"
    if re.search(r"\bwarmest\b[^.;,]{0,25}$", recent_prefix) and re.search(
        r"\b(?:lst|temperature)\b", clause_lower
    ):
        return "batch_warmest"
    if re.search(r"\bcoolest\b[^.;,]{0,25}$", recent_prefix) and re.search(
        r"\b(?:lst|temperature)\b", clause_lower
    ):
        return "batch_coolest"
    return None


def _is_predicted_temperature_context(
    prefix_lower: str, suffix_lower: str
) -> bool:
    recent_prefix = prefix_lower[-120:]
    if re.match(
        r"^\s*(?:°\s*c\b|℃|degrees?\s+celsius\b|deg(?:rees?)?\s*c\b|"
        r"degrees?\s+(?:warmer|cooler|higher|lower)\b)",
        suffix_lower,
    ):
        suffix_has_unit = True
    else:
        suffix_has_unit = False
    if re.search(r"\b(?:predicted|predicts?|prediction)\b", recent_prefix):
        if re.search(
            r"\b(?:lst|land\s+surface\s+temperature|temperature)\b",
            recent_prefix,
        ):
            return True
    if re.search(
        r"\b(?:lst|land\s+surface\s+temperature)\b"
        r"(?:\s*\([^)]*\))?\s*(?:of|is|was|:|=)?\s*$",
        recent_prefix,
    ):
        return True
    if suffix_has_unit and re.search(r"\bpredicted\b", recent_prefix):
        return True
    return False


def _negative_direction_context(prefix_lower: str) -> bool:
    return bool(
        re.search(
            r"\b(?:negative|decreases?|decreasing|declines?|lowers?|reduces?|"
            r"reduces\s+magnitude)\b",
            prefix_lower[-140:],
        )
    )


def _is_range_descriptor(
    clause: str,
    clause_lower: str,
    value: float,
    tolerance: float,
    mentions: dict[str, list[tuple[int, int]]],
    clause_feature_set: set[str],
) -> bool:
    if "Albedo" in clause_feature_set or "reflectance" in clause_lower:
        if re.search(
            r"(?:between\s+0\s+and\s+1|\[\s*0\s*,\s*1\s*\]|"
            r"0\s*(?:to|-|–|—)\s*1)",
            clause_lower,
        ) and any(abs(abs(value) - bound) <= tolerance for bound in (0.0, 1.0)):
            return True
    if "Built_Fraction" in clause_feature_set or "built surface" in clause_lower:
        if re.search(r"0\s*(?:-|to|–|—)\s*10,?000", clause_lower) and any(
            abs(abs(value) - bound) <= tolerance for bound in (0.0, 10000.0)
        ):
            return True
    return False


def _numeric_candidates(text: str) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for match in _NUMERIC_TOKEN_RE.finditer(text):
        token = match.group("number")
        value, decimals = _parse_token_number(token)
        candidates.append(
            {
                "start": match.start(),
                "end": match.end(),
                "value": value,
                "decimals": decimals,
                "token": token,
                "ordinal": match.group("ordinal"),
                "spelled": False,
            }
        )
    for match in _NUMBER_WORD_TOKEN_RE.finditer(text):
        token = match.group(0)
        value, decimals = _parse_number_words(token)
        candidates.append(
            {
                "start": match.start(),
                "end": match.end(),
                "value": value,
                "decimals": decimals,
                "token": token,
                "ordinal": None,
                "spelled": True,
            }
        )
    candidates.sort(key=lambda item: int(item["start"]))
    return candidates


def _numeric_grounding_reasons(
    text: str,
    facts: dict,
    numeric_info: dict[str, object],
    *,
    extra_models: Sequence[str] = (),
) -> tuple[list[str], int]:
    """Validate every numeric claim in one text chunk using fact-to-role binding."""
    reasons: list[str] = []
    masked = _mask_identifiers(
        text.replace("\u2212", "-"), facts, extra_models=extra_models
    )
    mentions = _feature_mentions(masked)
    rank_targets = _rank_target_positions(masked)
    rank_limit = numeric_info["batch"]["supplied_rank_warmest"] if numeric_info["batch"] else None
    counts: dict[str, set[float]] = numeric_info["counts"]
    temperature_roles: dict[str, set[float]] = numeric_info["temperature_roles"]
    count_checked = 0

    for candidate in _numeric_candidates(masked):
        start = int(candidate["start"])
        end = int(candidate["end"])
        token = str(candidate["token"])
        value = float(candidate["value"])
        decimals = int(candidate["decimals"])
        ordinal = candidate["ordinal"]
        spelled = bool(candidate["spelled"])
        if not math.isfinite(value):
            reasons.append(f"Non-finite numeric claim: {token!r}.")
            continue
        tolerance = _rounding_tolerance(decimals)
        explicit_sign = (not spelled) and token[:1] in ("+", "-")

        clause_start, clause_end = _clause_bounds(masked, start)
        clause = masked[clause_start:clause_end]
        clause_lower = clause.lower()
        prefix = masked[clause_start:start]
        suffix = masked[end:clause_end]
        prefix_lower = prefix.lower()
        suffix_lower = suffix.lower()
        local_start, local_end = _local_phrase_bounds(
            masked, clause_start, clause_end, start, end
        )
        local_prefix_lower = masked[local_start:start].lower()
        local_suffix_lower = masked[end:local_end].lower()

        rank_match = start in rank_targets
        ordinal_percentile = bool(
            ordinal and re.match(r"^\s*percentile\b", suffix_lower)
        )
        percent_context = bool(
            (ordinal and ordinal_percentile)
            or re.match(r"^\s*(?:%|percent\b|per\s+cent\b)", suffix_lower)
            or re.search(
                r"\b(?:percentile|percent|per\s+cent)\b\s*"
                r"(?:rank\s*)?(?:is|was|of|at|:|=)?\s*$",
                prefix_lower[-36:],
            )
            or re.search(r"^\s*percentile\b", suffix_lower[:20])
        )
        count_match = _match_count_role(
            prefix_lower, suffix_lower, clause_lower, numeric_info
        )
        feature_binding = _nearest_feature(
            mentions,
            start=start,
            end=end,
            clause_start=clause_start,
            clause_end=clause_end,
        )
        bound_role = _bound_temperature_role(
            prefix_lower, suffix_lower, clause_lower
        )
        shap_context = bool(
            re.search(
                r"\b(?:shap|contributions?|associations?)\b", prefix_lower[-180:]
            )
            or re.match(
                r"^\s*(?:°\s*c\b|℃|degrees?\s+celsius\b)?\s*"
                r"(?:shap\s+)?contributions?\b",
                suffix_lower,
            )
        )
        predicted_temperature = _is_predicted_temperature_context(
            prefix_lower, suffix_lower
        )
        temperature_context = bool(
            predicted_temperature
            or re.match(
                r"^\s*(?:°\s*c\b|℃|degrees?\s+celsius\b|deg(?:rees?)?\s*c\b|"
                r"degrees?\s+(?:warmer|cooler|higher|lower)\b)",
                suffix_lower,
            )
            or re.search(
                r"(?:°\s*c\b|℃|celsius\b|\blst\b|\btemperature\b)",
                prefix_lower[-55:],
            )
            or re.search(
                r"\b(?:shap|contribution|contributions)\b", prefix_lower[-55:]
            )
            or (spelled and re.match(r"^\s*degrees?\b", suffix_lower))
        )

        if spelled:
            token_lower = token.lower().strip()
            if token_lower == "one" and (
                re.match(
                    r"^\s+(?:of|model|single|another|such|among|term|feature|input)\b",
                    suffix_lower,
                )
                or re.search(r"\bno\s*$", prefix_lower)
            ):
                continue
            if token_lower == "one" and re.match(
                r"^\s*(?:of|another|such|among)\b", suffix_lower
            ):
                continue
            numeric_claim = bool(
                percent_context
                or count_match is not None
                or bound_role is not None
                or shap_context
                or temperature_context
                or feature_binding is not None
            )
            if not numeric_claim:
                continue
        count_checked += 1

        # Ranking/ordinal claims are handled first and strictly.
        if rank_match:
            if rank_limit is None:
                reasons.append(
                    f"Unsupported ranking claim {token!r}: no supplied-batch ranking exists."
                )
                continue
            if not float(value).is_integer() or int(value) != int(rank_limit):
                reasons.append(
                    f"Unsupported ranking claim {token!r}; supplied rank is {rank_limit}."
                )
            continue
        if ordinal and not ordinal_percentile:
            if rank_limit is None:
                reasons.append(
                    f"Unsupported ordinal/ranking claim {token}{ordinal}."
                )
            elif not float(value).is_integer() or int(value) != int(rank_limit):
                reasons.append(
                    f"Unsupported ordinal/ranking claim {token}{ordinal}; "
                    f"supplied rank is {rank_limit}."
                )
            continue

        # Numbers inside a clause that talks about rank must be the supplied
        # batch rank or the supplied batch/cohort size (for example "rank 2 of 5").
        if re.search(r"\brank(?:ed|s|ing)?\b", clause_lower):
            if re.search(r"\bof\s*$", prefix_lower):
                allowed_rank_context = set(counts.get("cohort_n", set())) | set(
                    counts.get("batch_n", set())
                )
                if not _matches_any(
                    value, allowed_rank_context, tolerance, signed=True
                ):
                    reasons.append(
                        f"Unsupported numeric claim {token!r} in ranking context."
                    )
                continue
            reasons.append(
                f"Unsupported numeric claim {token!r} in ranking context."
            )
            continue

        # Percentage / percentile claims.
        if percent_context:
            if not _matches_any(
                value,
                numeric_info["percent_values"],
                tolerance,
                signed=True,
            ):
                reasons.append(
                    f"Unsupported percentage/percentile claim {token!r}; only supplied "
                    "percentile values are allowed."
                )
            continue

        # Counts are bound to their specific deterministic list or cohort role.
        if count_match is not None:
            role, allowed_counts = count_match
            if not _matches_any(value, allowed_counts, tolerance, signed=True):
                reasons.append(
                    f"Unsupported count claim {token!r} for {role}; it does not match "
                    "the supplied count for that list/role."
                )
            continue

        # Explicit range descriptions and unit descriptors are not observations.
        clause_features = set(_feature_mentions(clause))
        if _is_range_descriptor(
            clause,
            clause_lower,
            value,
            tolerance,
            mentions,
            clause_features,
        ):
            continue
        if (
            abs(value - 100.0) <= tolerance
            and re.search(r"(?:^|\b)(?:per|/|each)\s*$", prefix_lower[-15:])
            and re.match(r"^\s*m(?:et(?:er|re)s?)?\b", suffix_lower)
            and re.search(r"\bcells?\b", clause_lower)
        ):
            continue

        # Specific bound temperature roles (base, reconstruction, cohort stats).
        if bound_role is not None:
            allowed_role = temperature_roles.get(bound_role, set())
            if not _matches_any(value, allowed_role, tolerance, signed=True):
                reasons.append(
                    f"Unsupported {bound_role} claim {token!r}; it does not match "
                    "the supplied value for that fact role."
                )
            continue

        # SHAP contributions are bound to feature identity and sign.
        if shap_context:
            if feature_binding is None:
                reasons.append(
                    f"Unsupported SHAP claim {token!r}: no feature could be bound."
                )
                continue
            feature, _, _ = feature_binding
            allowed_shap = numeric_info["shap_by_feature"].get(feature, set())
            signed_ok = _matches_any(
                value, allowed_shap, tolerance, signed=True
            )
            if signed_ok:
                continue
            magnitude_ok = (
                not explicit_sign
                and value >= 0
                and any(
                    expected < 0
                    and abs(value - abs(expected)) <= tolerance
                    for expected in allowed_shap
                )
                and _negative_direction_context(prefix_lower)
            )
            if not magnitude_ok:
                reasons.append(
                    f"Unsupported SHAP claim {token!r} for {feature}; sign and "
                    "feature-bound contribution must match the supplied value."
                )
            continue

        # Predicted LST role.
        if predicted_temperature:
            allowed_predicted = temperature_roles.get("predicted_lst", set())
            if not _matches_any(
                value, allowed_predicted, tolerance, signed=True
            ):
                reasons.append(
                    f"Unsupported predicted_lst claim {token!r}; it does not "
                    "match the supplied predicted LST."
                )
            else:
                # Unit check for temperature claims: require Celsius context.
                if not (
                    re.match(
                        r"^\s*(?:°\s*c\b|℃|degrees?\s+celsius\b|deg(?:rees?)?\s*c\b)",
                        suffix_lower,
                    )
                    or re.search(
                        r"(?:°\s*c\b|℃|celsius\b)", prefix_lower[-55:]
                    )
                    or re.search(
                        r"\b(?:lst|land\s+surface\s+temperature)\b",
                        prefix_lower[-120:],
                    )
                ):
                    reasons.append(
                        f"Unsupported temperature unit claim {token!r}: use degrees "
                        "Celsius for LST."
                    )
            continue

        # Any other number in a temperature context is unbound and rejected.
        if temperature_context:
            reasons.append(
                f"Unsupported unbound temperature claim {token!r}: no allowlisted "
                "fact role (predicted LST, base, cohort statistic, or SHAP feature) matched."
            )
            continue

        # Feature-measurement context (observed, cleaned, or imputed values only).
        if feature_binding is not None:
            feature, _, _ = feature_binding
            allowed_values = numeric_info["feature_values"].get(feature, set())
            if not _matches_any(value, allowed_values, tolerance, signed=True):
                reasons.append(
                    f"Unsupported measurement {token!r} for {feature}; range/unit "
                    "constants are not accepted as observed values."
                )
            continue

        # IQR multiplier descriptor from deterministic strings (e.g. 1.5 x IQR).
        if (
            any(
                abs(value - multiplier) <= tolerance
                for multiplier in numeric_info["iqr_multipliers"]
            )
            and re.search(r"\biqr\b", clause_lower)
            and re.search(r"[x×]", masked[local_start:local_end].lower())
        ):
            continue

        reasons.append(
            f"Unsupported numeric claim {token!r}; it is not bound to an allowlisted "
            "Phase 10.3 fact role."
        )
    return reasons, count_checked


# ---------------------------------------------------------------------------
# Conservative claim, unit, and required-disclosure checks
# ---------------------------------------------------------------------------
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _is_negated(text: str, start: int) -> bool:
    """Return True if a negation earlier in the same sentence covers ``start``.

    Negation is tracked within the current sentence only and is cancelled by an
    adversative conjunction (for example "not X, but Y") after the negation.
    This supports coordinated caveat lists such as "not a heat-risk
    classification, an official rating, or a global city ranking" without
    allowing later affirmative claims in the same sentence.
    """
    prefix = text[:start]
    # Restrict to the current sentence.
    boundaries = list(
        re.finditer(r"(?:[.!?](?=\s|$)|[;\n])", prefix)
    )
    sentence_prefix = prefix[boundaries[-1].end():] if boundaries else prefix
    lowered = sentence_prefix.lower().rstrip()
    if lowered.endswith("non-") or lowered.endswith("non"):
        return True
    negations: list[re.Match] = []
    for match in re.finditer(
        r"\b(?:not|no|never|neither|nor|without|cannot|can't|doesn't|don't|"
        r"isn't|aren't|wasn't|weren't|lacks?|lacking)\b",
        sentence_prefix,
        flags=re.IGNORECASE,
    ):
        following = sentence_prefix[match.end():]
        if re.match(r"\s+(?:doubt|question)\b", following, flags=re.IGNORECASE):
            continue
        # "not only ..." / "not just ..." is affirmative, not negation.
        if re.match(r"\s+(?:only|just)\b", following, flags=re.IGNORECASE):
            continue
        negations.append(match)
    if not negations:
        return False
    last_negation = negations[-1]
    between = sentence_prefix[last_negation.end():].lower()
    if re.search(
        r"\b(?:but|however|although|though|yet|whereas|while|instead|conversely|"
        r"so|therefore|thus|hence|then)\b|"
        r",\s*(?:it|this|that|they|these|those|he|she|we|"
        r"the\s+(?:cohort|reference\s+cohort|comparison\s+cohort|cities|"
        r"saved\s+model|model|dataset))\s+"
        r"(?:is|are|was|were|serves?|acts?|functions?|provides?|offers?|"
        r"represents?|constitutes?|forms?|can|may|will|would|should|has|have)\b",
        between,
    ):
        return False
    return True


_CAUSAL_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "causal_verb",
        re.compile(r"\b(?:causes?|caused|causing)\b", flags=re.IGNORECASE),
    ),
    (
        "causal_effect_claim",
        re.compile(
            r"\bcausal\s+(?:effect|driver|link|relationship|impact|factor|determinant)s?\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "guarantee_or_proof_claim",
        re.compile(
            r"\b(?:guarantee[sd]?|guaranteed|proven|proves?|promise[sd]?|inevitable)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "intervention_promise",
        re.compile(
            r"\b(?:will|would|can|could|may|might|shall|should)\s+"
            r"(?:[a-z-]+\s+){0,2}"
            r"(?:reduce|lower|cool|decrease|cut|drop|offset|mitigate|raise|increase|diminish)\b"
            r"[^.;\n]{0,70}\b(?:temperature|lst|heat|warming)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "temperature_change_target_claim",
        re.compile(
            r"\b(?:reduce|lower|cool|decrease|cut|drop|raise|increase|mitigate|offset)\w*"
            r"\s+(?:the\s+|local\s+|urban\s+|city(?:-level)?\s+)?"
            r"(?:temperature|lst)\s+(?:by|to)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "temperature_change_noun_claim",
        re.compile(
            r"\b(?:temperature|lst|heat)\s+"
            r"(?:reduction|decrease|drop|increase|benefit|saving|savings)\s+(?:of|by)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "direct_feature_effect_claim",
        re.compile(
            r"\b(?:reduces?|lowers?|cools?|decreases?|cuts?|drops?|raises?|increases?|"
            r"mitigates?|offsets?)\s+(?:the\s+|local\s+|urban\s+|city(?:-level)?\s+)?"
            r"(?:temperature|lst)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "best_intervention_claim",
        re.compile(
            r"\b(?:best|optimal|most\s+effective)\s+"
            r"(?:intervention|solution|strategy|way|option)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "prescriptive_action",
        re.compile(
            r"\b(?:should|must|need\s+to|ought\s+to)\s+"
            r"(?:install|plant|build|implement|invest|adopt|apply|paint|deploy|"
            r"construct|expand|increase|reduce|lower)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "unsupported_effect_claim",
        re.compile(
            r"\b(?:demonstrates?|confirms?|establishes?|shows?)\s+that\b"
            r"[^.;\n]{0,80}\b(?:causes?|reduces?|lowers?|cools?|decreases?|drives?|"
            r"leads?\s+to)\b",
            flags=re.IGNORECASE,
        ),
    ),
)

_TEMPERATURE_WORD_RE = re.compile(
    r"\b(?:temperature|lst|heat|warming|warmer|cooler)\b", flags=re.IGNORECASE
)

_CONDITIONAL_CAUSAL_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "temperature_driver_claim",
        re.compile(
            r"\b(?:drives?|driving|led\s+to|leads?\s+to|results?\s+in)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "temperature_due_to_claim",
        re.compile(
            r"\b(?:because\s+of|due\s+to|as\s+a\s+result\s+of|thanks\s+to)\b",
            flags=re.IGNORECASE,
        ),
    ),
)

_RISK_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "heat_risk_classification",
        re.compile(
            r"\b(?:heat[- ]?risk|risk)\s+"
            r"(?:class(?:ification)?s?|categor(?:y|ies)|levels?|ratings?|bands?|zones?|areas?)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "risk_assignment",
        re.compile(
            r"\b(?:classified|designated|categori[sz]ed|assigned)\s+as\s+"
            r"(?:a\s+|an\s+)?(?:high|moderate|low|extreme|severe|dangerous|critical)?\s*"
            r"(?:heat[- ]?risk|risk)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "risk_level",
        re.compile(
            r"\b(?:high|moderate|low|extreme|severe|dangerous|critical)\s+"
            r"(?:heat[- ]?risk|risk(?:\s+(?:level|category|class|zone|area))?|"
            r"danger\s+(?:level|rating)|safety\s+(?:risk|classification|warning))\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "official_or_global_claim",
        re.compile(
            r"\b(?:official\s+(?:heat[- ]?risk\s+)?classifications?|"
            r"global\s+(?:city\s+)?rankings?|city\s+rankings?)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "safety_or_health_warning",
        re.compile(
            r"\b(?:health|safety)\s+(?:warning|advisory|alert|classification|risk|emergency)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "heat_alert_or_rating",
        re.compile(
            r"\b(?:heat\s+(?:warning|alert|advisory|emergency)|danger\s+rating|"
            r"safety\s+rating)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "health_outcome",
        re.compile(
            r"\b(?:heat\s*stroke|heat\s*exhaustion|heat\s*stress\s+risk|mortality|"
            r"deaths?|hospitali[sz]ations?|illness|disease|"
            r"health\s+(?:emergency|outcome|impact|risk))\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "dangerous_or_unsafe_claim",
        re.compile(r"\b(?:dangerous|unsafe)\b", flags=re.IGNORECASE),
    ),
    (
        "safe_claim",
        re.compile(r"\b(?:is|are|remains?|seems?)\s+(?:safe|unsafe)\b", flags=re.IGNORECASE),
    ),
)

_UNIT_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "population_per_km2_unit",
        re.compile(
            r"(?:\b(?:persons?|people|inhabitants?|residents?)\s*)?(?:/|per)\s*"
            r"(?:km(?:²|2|\^2)?|square\s+kilomet(?:er|re)s?)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "person_per_km2_unit",
        re.compile(
            r"\b(?:persons?|people|inhabitants?|residents?)\s*(?:/|per)\s*"
            r"(?:km|square\s+kilomet)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "per_square_metre_unit",
        re.compile(
            r"\bper\s+(?:square\s+)?(?:met(?:er|re)s?|m)(?:²|2|\^2)?\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "fahrenheit_or_kelvin_unit",
        re.compile(
            r"(?:°\s*[fk]\b|\b(?:degrees?\s+)?(?:fahrenheit|kelvin)\b)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "kilometre_unit",
        re.compile(r"\b(?:kilomet(?:er|re)s?|km)\b", flags=re.IGNORECASE),
    ),
    (
        "feet_unit",
        re.compile(r"\b(?:feet|ft)\b", flags=re.IGNORECASE),
    ),
    (
        "measured_water_availability_claim",
        re.compile(
            r"\b(?:actual|measured|available)\s+water\s+"
            r"(?:availability|presence|access|quality)\b",
            flags=re.IGNORECASE,
        ),
    ),
)


_GEOGRAPHIC_SCOPE_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "pixel_level_scope_claim",
        re.compile(
            r"\b(?:pixel|sub[- ]?pixel|grid[- ]?cell)[- ]?"
            r"(?:level|scale|resolution|wise)\b"
            r"|\bper[- ](?:pixel|grid[- ]?cell)\b"
            r"|\b(?:predicts?|estimates?|provides?|produces?|resolves?|captures?|"
            r"reports?|computes?|calculates?|generates?|maps?|models?|simulates?|"
            r"outputs?|returns?|yields?)\b"
            r"[^.;\n]{0,70}\b(?:pixels?|grid[- ]cells?)\b"
            r"(?![- ](?:level|scale|resolution|wise)\b)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "neighborhood_level_scope_claim",
        re.compile(
            r"\bneighbou?rhood[- ]?(?:level|scale|resolution|wise)\b"
            r"|\b(?:street|block|building|rooftop|parcel|address|district|ward)"
            r"[- ]?(?:level|scale)\b"
            r"|\bper[- ](?:neighbou?rhood|city\s+block|street|building|rooftop|"
            r"parcel|address|district|ward)\b"
            r"|\bat\s+the\s+neighbou?rhood\s+level\b"
            r"|\b(?:predicts?|estimates?|provides?|produces?|resolves?|captures?|"
            r"reports?|computes?|calculates?|generates?|maps?|models?|simulates?|"
            r"outputs?|returns?|yields?)\b"
            r"[^.;\n]{0,70}\b(?:neighbou?rhoods?|city\s+blocks?|"
            r"individual\s+buildings?|rooftops?|streets?|parcels?|"
            r"districts?|wards?)\b"
            r"(?![- ](?:level|scale|resolution|wise)\b)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "unsupported_spatial_resolution_claim",
        re.compile(
            r"\b(?:spatial\s+resolution|resolution\s+of\s+\d+(?:\.\d+)?\s*"
            r"(?:m|met(?:er|re)s?|km|kilomet(?:er|re)s?))\b"
            r"|\b(?:high|fine|sub[- ]?city|street|building|neighbou?rhood|"
            r"parcel|rooftop|micro)[- ]resolution\s+"
            r"(?:predictions?|estimates?|temperatures?|maps?|lst|analysis|results?)\b"
            r"|\b(?:at|with)\s+(?:a\s+)?(?:spatial\s+)?resolution\s+of\s+\d"
            r"|\b\d+(?:\.\d+)?\s*(?:m|met(?:er|re)s?)\s+(?:spatial\s+)?resolution\b"
            r"|\b(?:within[- ]city|intra[- ]city|intra[- ]urban|microscale|"
            r"spatially[- ](?:resolved|explicit))\s+"
            r"(?:variation|variability|predictions?|temperatures?|heat|"
            r"differences?|detail)\b"
            r"|\bspatially[- ](?:resolved|explicit)\s+(?:predictions?|estimates?|"
            r"maps?|lst|temperatures?)\b",
            flags=re.IGNORECASE,
        ),
    ),
)

_COHORT_VALIDATION_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "independent_validation_claim",
        re.compile(
            r"\b(?:independent|external|out[- ]of[- ]sample|hold[- ]?out|held[- ]?out)\s+"
            r"(?:validation|validated|test(?:ing|ed)?|evaluation|evaluated|benchmark)"
            r"(?:\s+(?:benchmark|set|dataset|data|cohort|sample|split|results?))?\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "cohort_validation_role_claim",
        re.compile(
            r"\b(?:serves?|acts?|functions?|provides?|offers?|constitutes?|"
            r"represents?|forms?|is|are|becomes?|yields?|gives?|delivers?|"
            r"supplies?)\s+(?:as\s+)?(?:a\s+|an\s+|the\s+)?"
            r"(?:independent\s+|external\s+|out[- ]of[- ]sample\s+|hold[- ]?out\s+|"
            r"held[- ]?out\s+|unseen[- ]|model\s+)?"
            r"(?:validation|test(?:ing)?|hold[- ]?out|evaluation|benchmark)"
            r"(?:\s+(?:benchmark|set|dataset|data|cohort|sample|split))?\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "cohort_validation_use_claim",
        re.compile(
            r"\b(?:used|treated|regarded|considered|applied|intended|designed|"
            r"meant|reserved|kept|withheld)\s+(?:as|for)\s+(?:a\s+|an\s+|the\s+)?"
            r"(?:independent\s+|external\s+|out[- ]of[- ]sample\s+|hold[- ]?out\s+|"
            r"held[- ]?out\s+|unseen[- ]|model\s+)?"
            r"(?:model\s+)?(?:validation|test(?:ing)?|evaluation|benchmark)\b"
            r"|\bused\s+to\s+(?:independently\s+)?validate\b"
            r"|\b(?:held[- ]out|held\s+out)\s+(?:for|as)\s+(?:a\s+|an\s+|the\s+)?"
            r"(?:independent\s+|external\s+|out[- ]of[- ]sample\s+)?"
            r"(?:validation|testing|test(?:ing)?|evaluation|benchmark)\b"
            r"|\bvalidat(?:ed|ing)\s+(?:on|against|using|with)\s+"
            r"(?:the\s+|this\s+)?(?:30-city\s+|reference\s+|comparison\s+|mixed\s+)?"
            r"(?:cohort|cities|comparison)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "independently_validates_claim",
        re.compile(
            r"\b(?:independently\s+validat\w*|validat\w*\s+(?:the\s+)?"
            r"(?:model|pipeline|prediction|system)\s+independently)\b"
            r"|\bvalidat(?:e|es|ed|ing)\s+(?:the\s+)?(?:saved\s+)?"
            r"(?:model|pipeline|prediction|system)\b",
            flags=re.IGNORECASE,
        ),
    ),
)


_NON_ASSERTIVE_CAUSAL_FRAME_RE = re.compile(
    r"\b(?:caveats?|cautions?|warnings?|warn(?:s|ed|ing)?|"
    r"caution(?:s|ed|ing)?)\b[^.;\n]{0,100}\b(?:about|against|regarding)\b"
    r"(?:[^.;\n]{0,100}\bas\s*)?$",
    flags=re.IGNORECASE,
)

_NON_ASSERTIVE_INTERPRETATION_RE = re.compile(
    r"\b(?:cautions?|cautious(?:ly)?|warns?|warnings?|careful(?:ly)?|care)\b"
    r"[^.;\n]{0,120}\b(?:when\s+|in\s+|while\s+|before\s+)?interpret\w*\b"
    r"(?:[^.;\n]{0,80}\bas\s*)?$",
    flags=re.IGNORECASE,
)


def _is_validation_requirement_reference(
    sentence: str, start: int, end: int
) -> bool:
    """Allow caveats that independent validation is still needed/recommended."""
    prefix = sentence[:start]
    suffix = sentence[end:]
    if re.search(
        r"\b(?:requires?|needs?|recommends?|calls?\s+for|"
        r"should\s+(?:undergo|seek|obtain)|must\s+(?:undergo|seek|obtain)|"
        r"would\s+benefit\s+from)\b[^.;\n]{0,40}$",
        prefix,
        flags=re.IGNORECASE,
    ):
        return True
    return bool(
        re.match(
            r"^\s+(?:is|are|remains?)\s+(?:still\s+)?"
            r"(?:required|needed|recommended|warranted|necessary)\b",
            suffix,
            flags=re.IGNORECASE,
        )
    )


def _is_non_assertive_causal_reference(sentence: str, start: int) -> bool:
    """Recognise caveat/warning frames around a mention of causal effects.

    This is intentionally narrow and applied only to ``causal_effect_claim``
    wording (for example "caveats about their interpretation as causal
    effects" or "caution should be exercised when interpreting them as causal
    effects").  It does not excuse affirmative causal verbs or effect claims.
    """
    prefix = sentence[:start]
    return bool(
        _NON_ASSERTIVE_CAUSAL_FRAME_RE.search(prefix)
        or _NON_ASSERTIVE_INTERPRETATION_RE.search(prefix)
    )


def _claim_and_unit_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    for sentence in _sentences(text):
        has_temperature_word = bool(_TEMPERATURE_WORD_RE.search(sentence))
        for code, pattern in _CAUSAL_CLAIM_PATTERNS:
            for match in pattern.finditer(sentence):
                if re.search(
                    r"\b(?:not|never|no)\b", match.group(0), flags=re.IGNORECASE
                ):
                    continue
                if code == "causal_effect_claim" and _is_non_assertive_causal_reference(
                    sentence, match.start()
                ):
                    continue
                if not _is_negated(sentence, match.start()):
                    reasons.append(
                        f"Unsupported or causal claim ({code}): {match.group(0)!r}."
                    )
        if has_temperature_word:
            for code, pattern in _CONDITIONAL_CAUSAL_PATTERNS:
                for match in pattern.finditer(sentence):
                    if not _is_negated(sentence, match.start()):
                        reasons.append(
                            f"Unsupported causal wording ({code}): {match.group(0)!r}."
                        )
        for code, pattern in _RISK_CLAIM_PATTERNS:
            for match in pattern.finditer(sentence):
                if not _is_negated(sentence, match.start()):
                    reasons.append(
                        f"Unsupported risk/health/safety claim ({code}): {match.group(0)!r}."
                    )
        for code, pattern in _GEOGRAPHIC_SCOPE_CLAIM_PATTERNS:
            for match in pattern.finditer(sentence):
                if _is_negated(sentence, match.start()):
                    continue
                # A broad verb-object match can span an internal contrast such
                # as "provides city-level values, not neighborhood values".
                if re.search(
                    r"\b(?:not\b(?!\s+(?:only|just)\b)|no\b|never\b|without\b|"
                    r"rather\s+than\b|instead\s+of\b)",
                    match.group(0),
                    flags=re.IGNORECASE,
                ):
                    continue
                reasons.append(
                    f"Unsupported geographic-scope claim ({code}): {match.group(0)!r}."
                )
        for code, pattern in _COHORT_VALIDATION_CLAIM_PATTERNS:
            for match in pattern.finditer(sentence):
                if _is_negated(sentence, match.start()):
                    continue
                if code == "independent_validation_claim" and (
                    _is_validation_requirement_reference(
                        sentence, match.start(), match.end()
                    )
                ):
                    continue
                reasons.append(
                    f"Unsupported cohort validation claim ({code}): {match.group(0)!r}."
                )
        for code, pattern in _UNIT_CLAIM_PATTERNS:
            for match in pattern.finditer(sentence):
                if not _is_negated(sentence, match.start()):
                    reasons.append(
                        f"Unsupported unit or conversion ({code}): {match.group(0)!r}."
                    )
    # "Air temperature" is allowed only when negated or contrasted with LST.
    for match in re.finditer(r"\bair\s+temperature\b", text, flags=re.IGNORECASE):
        prefix = text[max(0, match.start() - 65):match.start()].lower()
        suffix = text[match.end():match.end() + 75].lower()
        negated = _is_negated(text, match.start()) or bool(
            re.search(
                r"\b(?:not|rather\s+than|instead\s+of|unlike|distinct\s+from|"
                r"different\s+from|does\s+not|cannot|never)\b",
                suffix,
            )
        )
        if not negated:
            reasons.append(
                "Unsupported air-temperature claim: air temperature must not be "
                "equated with LST."
            )
    return reasons


def _required_disclosure_names(facts: dict) -> list[str]:
    names = [
        "non_causal_shap_association",
        "land_surface_temperature_distinction",
    ]
    if facts["recommendations"]:
        names.append("cautious_planning_language")
    temperature = facts["temperature"]
    disclosure = temperature["comparison_disclosure"]
    if temperature["cohort_n"] >= 2:
        names.append("relative_cohort_context")
    if disclosure["is_default_reference"]:
        names.extend(
            [
                "default_reference_relative_context_only",
                "default_reference_in_sample_unseen_mixture",
            ]
        )
    if disclosure["model_matches_reference"] is False:
        names.append("comparison_model_mismatch")
    if facts["prediction_status"] != "ok":
        names.append("prediction_status_not_ok")
    for item in facts["environmental_insights"]:
        status = item["value_status"]
        feature = item["supporting_feature"]
        if status == "sentinel_imputed":
            names.append(f"{feature}_sentinel_imputed_disclosure")
        elif status == "missing_imputed":
            names.append(f"{feature}_missing_imputed_disclosure")
        elif status == "clipped":
            names.append(f"{feature}_clipped_disclosure")
    if temperature["is_unusually_high"]:
        names.append("unusually_high_disclosure")
    if temperature["is_unusually_low"]:
        names.append("unusually_low_disclosure")
    return names


def _feature_is_mentioned(feature: str, text: str) -> bool:
    return bool(_FEATURE_PATTERNS[feature].search(text))


def _disclosure_reasons(combined: str, facts: dict) -> list[str]:
    reasons: list[str] = []
    lower = combined.lower()
    temperature = facts["temperature"]
    disclosure = temperature["comparison_disclosure"]

    if not re.search(
        r"\b(?:non[- ]causal|not\s+causal|not\s+a\s+causal|"
        r"not\s+causal\s+effects?|model\s+associations?|model[- ]behaviou?r|"
        r"not\s+evidence\s+that|does\s+not\s+establish|do\s+not\s+establish|"
        r"not\s+evidence\s+of)\b",
        combined,
        flags=re.IGNORECASE,
    ):
        reasons.append(
            "Narrative must preserve the non-causal / model-association caveat for SHAP."
        )

    if not re.search(
        r"\b(?:land\s+surface\s+temperature|lst)\b", combined, flags=re.IGNORECASE
    ):
        reasons.append(
            "Narrative must identify LST as land surface temperature (or use 'LST')."
        )

    if facts["recommendations"] and not re.search(
        r"\b(?:cautious|planning\s+considerations?|not\s+a\s+causal\s+claim|"
        r"not\s+an?\s+estimate|does\s+not\s+promise|cannot\s+promise|"
        r"no\s+guarantee|not\s+guarantee|not\s+promised)\b",
        combined,
        flags=re.IGNORECASE,
    ):
        reasons.append(
            "Narrative must retain cautious planning-consideration language for recommendations."
        )

    if temperature["cohort_n"] >= 2:
        if not re.search(
            r"\b(?:relative|comparison\s+cohort|reference\s+cohort|compared)\b",
            combined,
            flags=re.IGNORECASE,
        ):
            reasons.append(
                "Narrative must describe the temperature comparison as relative cohort context."
            )

    if disclosure["is_default_reference"]:
        if not re.search(r"\brelative\b", combined, flags=re.IGNORECASE):
            reasons.append(
                "Default 30-city cohort must be described as relative context only."
            )
        if not re.search(
            r"\bnot\b[^.;\n]{0,130}\b(?:independent\s+validation|validation\s+benchmark|"
            r"official\s+heat[- ]?risk|global\s+(?:city\s+)?ranking)\b",
            combined,
            flags=re.IGNORECASE,
        ):
            reasons.append(
                "Default 30-city cohort caveat must state it is not an independent "
                "validation benchmark / official classification / global ranking."
            )
        if not (
            re.search(r"\b(?:in[- ]sample|24)\b", combined, flags=re.IGNORECASE)
            and re.search(
                r"\b(?:unseen(?:[- ]city)?|held[- ]out|6)\b",
                combined,
                flags=re.IGNORECASE,
            )
        ):
            reasons.append(
                "Default cohort must preserve the 24 in-sample / 6 unseen-city mixture disclosure."
            )

    if disclosure["model_matches_reference"] is False:
        if not re.search(
            r"\b(?:not\s+model[- ]matched|model[- ]mismatch|"
            r"differs\s+from\s+(?:the\s+)?(?:default\s+)?reference|"
            r"not\s+matched\s+to\s+the\s+reference)\b",
            combined,
            flags=re.IGNORECASE,
        ):
            reasons.append(
                "Narrative must preserve the model-mismatch caveat for this reference cohort."
            )

    if facts["prediction_status"] != "ok" and not re.search(
        r"\b(?:status|not\s+ok|review)\b", combined, flags=re.IGNORECASE
    ):
        reasons.append(
            "Narrative must mention that prediction status is not 'ok'."
        )

    # Missing / imputed / clipped statuses.  Disclosure wording must occur in
    # a sentence that also names the affected feature, so unrelated words
    # (for example a city name containing "Sentinel") cannot satisfy it.
    for item in facts["environmental_insights"]:
        feature = item["supporting_feature"]
        status = item["value_status"]
        feature_sentences = [
            sentence
            for sentence in _sentences(combined)
            if _feature_is_mentioned(feature, sentence)
        ]
        mentioned = bool(feature_sentences)
        if status == "sentinel_imputed":
            if not mentioned:
                reasons.append(
                    f"Narrative must mention {feature} when its sentinel was imputed."
                )
            if not any(
                re.search(
                    r"\b(?:sentinel|no[- ]data|-200)\b",
                    sentence,
                    flags=re.IGNORECASE,
                )
                and re.search(
                    r"\b(?:imput\w*|missing)\b",
                    sentence,
                    flags=re.IGNORECASE,
                )
                for sentence in feature_sentences
            ):
                reasons.append(
                    f"Narrative must disclose that {feature} was a missing/no-data "
                    "sentinel (-200) and was imputed."
                )
        elif status == "missing_imputed":
            if not mentioned:
                reasons.append(
                    f"Narrative must mention {feature} when its value was missing/imputed."
                )
            if not any(
                re.search(
                    r"\b(?:imput\w*|missing)\b",
                    sentence,
                    flags=re.IGNORECASE,
                )
                for sentence in feature_sentences
            ):
                reasons.append(
                    f"Narrative must disclose that {feature} was missing and imputed."
                )
        elif status == "clipped":
            if not mentioned:
                reasons.append(
                    f"Narrative must mention {feature} when its value was clipped."
                )
            if not any(
                re.search(
                    r"\b(?:clip\w*|outside\s+the\s+(?:valid\s+)?\[?0)\b",
                    sentence,
                    flags=re.IGNORECASE,
                )
                for sentence in feature_sentences
            ):
                reasons.append(
                    f"Narrative must disclose that {feature} was clipped to the valid range."
                )

    if temperature["is_unusually_high"]:
        if not (
            re.search(r"\bunusual(?:ly)?\b", combined, flags=re.IGNORECASE)
            and re.search(r"\bhigh\b", combined, flags=re.IGNORECASE)
        ):
            reasons.append(
                "Narrative must preserve the unusually-high relative-value disclosure."
            )
    if temperature["is_unusually_low"]:
        if not (
            re.search(r"\bunusual(?:ly)?\b", combined, flags=re.IGNORECASE)
            and re.search(r"\blow\b", combined, flags=re.IGNORECASE)
        ):
            reasons.append(
                "Narrative must preserve the unusually-low relative-value disclosure."
            )

    # Default-cohort mixture counts must be bound to the correct roles
    # (24 in-sample, 6 unseen-city) in the narrative itself.  Digit and
    # spelled-out forms are both supported; role binding prevents swapped
    # counts from satisfying the disclosure.
    if disclosure["is_default_reference"]:
        in_sample_count = r"(?:24|twenty[- ]four)"
        unseen_count = r"(?:6|six)"
        role_filler = r"(?:\s+(?:cities|city|predictions?))?"
        joiner = r"\s*(?:(?:are|were|is|was|of)\b|[:=]|-)?\s*"
        unseen_role = (
            r"(?:unseen(?:[- ](?:city|cities))?|held[- ]out(?:[- ]cities)?)"
        )
        in_sample_bound = re.search(
            rf"(?:\b{in_sample_count}\b{role_filler}{joiner}\bin[- ]sample\b|"
            rf"\bin[- ]sample\b{role_filler}{joiner}\b{in_sample_count}\b)",
            combined,
            flags=re.IGNORECASE,
        )
        unseen_bound = re.search(
            rf"(?:\b{unseen_count}\b{role_filler}{joiner}\b{unseen_role}\b|"
            rf"\b{unseen_role}\b{role_filler}{joiner}\b{unseen_count}\b)",
            combined,
            flags=re.IGNORECASE,
        )
        if not in_sample_bound or not unseen_bound:
            reasons.append(
                "Default cohort must explicitly bind 24 in-sample and 6 "
                "unseen-city predictions; counts cannot be swapped or omitted."
            )
    return reasons


_FEATURE_UNIT_PATTERNS: dict[str, tuple[tuple[re.Pattern, ...], str]] = {
    "NDVI": (
        (
            re.compile(r"\bunitless\b", flags=re.IGNORECASE),
            re.compile(
                r"\bvegetation(?:[- ]related)?\s+index(?:es)?\b", flags=re.IGNORECASE
            ),
        ),
        "NDVI must preserve its unitless vegetation-index unit context.",
    ),
    "NDBI": (
        (
            re.compile(r"\bunitless\b", flags=re.IGNORECASE),
            re.compile(r"\bbuilt[- ]up\s+index(?:es)?\b", flags=re.IGNORECASE),
        ),
        "NDBI must preserve its unitless built-up-index unit context.",
    ),
    "MNDWI": (
        (
            re.compile(r"\bunitless\b", flags=re.IGNORECASE),
            re.compile(
                r"\bwater[- ]related(?:\s+index(?:es)?)?\b|\bwater\s+index(?:es)?\b",
                flags=re.IGNORECASE,
            ),
        ),
        "MNDWI must preserve its unitless water-related-index unit context.",
    ),
    "Albedo": (
        (
            re.compile(r"\bunitless\b", flags=re.IGNORECASE),
            re.compile(
                r"\b(?:reflectance|reflectivity)\b", flags=re.IGNORECASE
            ),
        ),
        "Albedo must be described as unitless reflectance between 0 and 1.",
    ),
    "DEM": (
        (
            re.compile(
                r"(?:\bmet(?:er|re)s?\b|\bm\b|\babove\s+sea\s+level\b)",
                flags=re.IGNORECASE,
            ),
        ),
        "DEM must preserve its elevation-in-metres unit.",
    ),
    "Pop_Density": (
        (
            re.compile(r"\b(?:ghsl|population\s+count)\b", flags=re.IGNORECASE),
            re.compile(
                r"(?:\bper\s+100\s*m\b|\b100\s*m\s+cell|\b100\s*m\b[^.;\n]{0,15}\bcells?\b)",
                flags=re.IGNORECASE,
            ),
        ),
        "Pop_Density must preserve the GHSL population count per 100 m cell unit "
        "(not persons/km²).",
    ),
    "Built_Fraction": (
        (
            re.compile(
                r"(?:m²|m2|m\^2|square\s+met(?:er|re)s?)", flags=re.IGNORECASE
            ),
            re.compile(
                r"(?:\bper\s+100\s*m\b|\b100\s*m\s+cell|\b100\s*m\b[^.;\n]{0,15}\bcells?\b)",
                flags=re.IGNORECASE,
            ),
        ),
        "Built_Fraction must preserve the built surface area (m²) per 100 m cell unit.",
    ),
}

# Conflicting unit phrases inside a feature's own unit-description segment.
# These are only checked when the segment has an explicit unit-description cue
# (for example "is", "measured", "units"), so ordinary SHAP contribution phrases
# such as "NDBI at -2.297 °C" are not misread as measurement-unit statements.
_FEATURE_WRONG_UNIT_PATTERNS: dict[str, re.Pattern] = {
    "NDVI": re.compile(
        r"(?:°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bmet(?:er|re)s?\b|\bfeet\b|\bft\b|\bm(?:²|2|\^2)\b|"
        r"square\s+met(?:er|re)s?|\bpercent(?:age)?\b|%|"
        r"\bghsl\b|population\s+count|\bpersons?\b|per\s+km|"
        r"\bbuilt[- ]up\b|\bwater(?:[- ]related)?\b)",
        flags=re.IGNORECASE,
    ),
    "NDBI": re.compile(
        r"(?:°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bmet(?:er|re)s?\b|\bfeet\b|\bft\b|\bm(?:²|2|\^2)\b|"
        r"square\s+met(?:er|re)s?|\bpercent(?:age)?\b|%|"
        r"\bghsl\b|population\s+count|\bpersons?\b|per\s+km|"
        r"\bvegetation\b|\bwater(?:[- ]related)?\b|\belevation\b)",
        flags=re.IGNORECASE,
    ),
    "MNDWI": re.compile(
        r"(?:°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bmet(?:er|re)s?\b|\bfeet\b|\bft\b|\bm(?:²|2|\^2)\b|"
        r"square\s+met(?:er|re)s?|\bpercent(?:age)?\b|%|"
        r"\bghsl\b|population\s+count|\bpersons?\b|per\s+km|"
        r"\bvegetation\b|\bbuilt[- ]up\b)",
        flags=re.IGNORECASE,
    ),
    "Albedo": re.compile(
        r"(?:°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bmet(?:er|re)s?\b|\bfeet\b|\bft\b|\bm(?:²|2|\^2)\b|"
        r"square\s+met(?:er|re)s?|\bpercent(?:age)?\b|%|"
        r"\bghsl\b|population\s+count|\bpersons?\b|per\s+km|"
        r"\bper\s+100\s*m\b|\b100\s*m\s+cell\b|\b100\s*m\b[^.;\n]{0,15}\bcells?\b|"
        r"\bvegetation\s+index(?:es)?\b|\bbuilt[- ]up\s+index(?:es)?\b|"
        r"\bwater(?:[- ]related)?\s+index(?:es)?\b)",
        flags=re.IGNORECASE,
    ),
    "DEM": re.compile(
        r"(?:\bunitless\b|\breflectance\b|\breflectivity\b|"
        r"°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bm(?:²|2|\^2)\b|square\s+met(?:er|re)s?|\bpercent(?:age)?\b|%|"
        r"\bghsl\b|population\s+count|\bpersons?\b|per\s+km|"
        r"\bper\s+100\s*m\b|\b100\s*m\s+cell\b|"
        r"\bvegetation\s+index(?:es)?\b|\bbuilt[- ]up\s+index(?:es)?\b|"
        r"\bwater(?:[- ]related)?\s+index(?:es)?\b|\bindex(?:es)?\b)",
        flags=re.IGNORECASE,
    ),
    "Pop_Density": re.compile(
        r"(?:°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bmet(?:er|re)s?\b|\bfeet\b|\bft\b|\bm(?:²|2|\^2)\b|"
        r"square\s+met(?:er|re)s?|\bpercent(?:age)?\b|%|"
        r"\bunitless\b|\breflectance\b|\breflectivity\b|"
        r"\bvegetation\s+index(?:es)?\b|\bbuilt[- ]up\s+index(?:es)?\b|"
        r"\bwater(?:[- ]related)?\s+index(?:es)?\b)",
        flags=re.IGNORECASE,
    ),
    "Built_Fraction": re.compile(
        r"(?:°\s*c\b|℃|\bcelsius\b|\bfahrenheit\b|\bkelvin\b|"
        r"\bmet(?:er|re)s?\b|\bfeet\b|\bft\b|\bpercent(?:age)?\b|%|"
        r"\bunitless\b|\breflectance\b|\breflectivity\b|"
        r"\bghsl\b|population\s+count|\bpopulation\s+density\b|\bpersons?\b|per\s+km|"
        r"\bvegetation\b|\bbuilt[- ]up\b|\bwater(?:[- ]related)?\b|\bindex(?:es)?\b)",
        flags=re.IGNORECASE,
    ),
}

_UNIT_DESCRIPTION_CUE_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|uses?|measured|expressed|reported|"
    r"represented|given|units?)\b|[:=]",
    flags=re.IGNORECASE,
)


def _feature_local_segment(
    sentence: str,
    mentions: dict[str, list[tuple[int, int]]],
    feature: str,
    span: tuple[int, int],
) -> str:
    """Return the text owned by one feature mention.

    The segment begins immediately after the feature mention and ends at the
    next hard clause boundary (sentence punctuation, semicolon or newline) or
    the next feature mention, whichever comes first.  Earlier text in the
    sentence belongs to an earlier feature and can never satisfy this
    feature's unit requirement.
    """
    mention_start, mention_end = span
    next_start = len(sentence)
    boundary = re.search(r"[;!?\n]|\.(?=\s|$)", sentence[mention_end:])
    if boundary is not None:
        next_start = mention_end + boundary.start()
    for _other_feature, spans in mentions.items():
        for other_start, other_end in spans:
            if (other_start, other_end) == (mention_start, mention_end):
                continue
            if other_end <= mention_end:
                continue
            if other_start < next_start:
                next_start = other_start
    return sentence[mention_end:next_start]


def _is_shap_temperature_contribution(segment: str, match: re.Match) -> bool:
    """Return True for a °C token that belongs to a SHAP contribution value.

    Data-quality disclosure sentences can name a feature and then quote its
    SHAP contribution in °C (for example "Albedo was supplied as 1.5 ... so
    its SHAP contribution of +0.30 °C describes the clipped value").  Those
    temperature tokens are numeric contributions, not unit statements about
    the feature, so they must not be treated as unit conflicts.
    """
    if not re.fullmatch(
        r"(?:°\s*c|℃|degrees?\s+celsius)", match.group(0), flags=re.IGNORECASE
    ):
        return False
    prefix = segment[:match.start()]
    return bool(
        re.search(r"\b(?:shap|contributions?)\b[^;\n]{0,40}$", prefix, flags=re.IGNORECASE)
    )


def _wrong_unit_has_description_cue(segment: str, match: re.Match) -> bool:
    """Require the wrong unit token to follow a unit-description cue."""
    prefix = segment[:match.start()]
    return bool(
        _UNIT_DESCRIPTION_CUE_RE.search(prefix)
        or re.search(r"\b(?:in|as|using)\s+$", prefix, flags=re.IGNORECASE)
    )


def _feature_unit_reasons(text: str) -> list[str]:
    """Validate feature-context units without cross-feature satisfaction.

    A feature mentioned anywhere in the narrative must have at least one
    sentence in which that feature's own forward segment carries the correct
    unit phrase from ``feature_units``.  A unit phrase located near a
    different feature, or earlier in the same clause/list, does not satisfy it.
    Conflicting unit phrases in a feature's own unit-description segment also
    cause rejection.
    """
    reasons: list[str] = []
    sentences = _sentences(text)
    satisfied_features: set[str] = set()
    conflicting_features: set[str] = set()
    for sentence in sentences:
        mentions = _feature_mentions(sentence)
        if not mentions:
            continue
        for feature, spans in mentions.items():
            patterns, _ = _FEATURE_UNIT_PATTERNS[feature]
            wrong_pattern = _FEATURE_WRONG_UNIT_PATTERNS.get(feature)
            for span in spans:
                segment = _feature_local_segment(sentence, mentions, feature, span)
                if wrong_pattern is not None and _UNIT_DESCRIPTION_CUE_RE.search(
                    segment
                ):
                    wrong_match = next(
                        (
                            match
                            for match in wrong_pattern.finditer(segment)
                            if not _is_negated(segment, match.start())
                            and _wrong_unit_has_description_cue(segment, match)
                            and not _is_shap_temperature_contribution(segment, match)
                        ),
                        None,
                    )
                    if wrong_match is not None:
                        conflicting_features.add(feature)
                        continue
                if all(pattern.search(segment) for pattern in patterns):
                    satisfied_features.add(feature)

    mentioned_anywhere = set(_feature_mentions(text))
    for feature in sorted(mentioned_anywhere):
        if feature in conflicting_features:
            reasons.append(
                f"{feature} is described with a conflicting or swapped unit; only "
                "its documented unit context is allowed."
            )
        elif feature not in satisfied_features:
            reasons.append(_FEATURE_UNIT_PATTERNS[feature][1])
    return reasons


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def _grounding_validation(
    payload: dict,
    facts: dict,
    *,
    extra_models: Sequence[str] = (),
) -> tuple[list[str], int]:
    """Run semantic grounding checks on a schema-valid response payload."""
    reasons: list[str] = []
    narrative = payload["narrative"]
    prose_chunks = [narrative]
    combined = narrative

    city = str(facts["City"])
    if city.lower() not in combined.lower():
        reasons.append(
            f"Narrative must refer to the supplied city name '{city}'."
        )
    model = str(facts["model"])
    model_pattern = re.compile(
        r"(?<![A-Za-z0-9_])" + re.escape(model) + r"(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )
    if not model_pattern.search(combined):
        reasons.append(
            f"Narrative must name the supplied saved model '{model}'."
        )
    for known_model in KNOWN_MODEL_NAMES:
        if known_model == model:
            continue
        pattern = re.compile(
            r"(?<![A-Za-z0-9_])" + re.escape(known_model) + r"(?![A-Za-z0-9_])",
            flags=re.IGNORECASE,
        )
        if pattern.search(combined):
            reasons.append(
                f"Narrative references a different model name '{known_model}'."
            )

    referenced = list(payload["referenced_features"])
    detected = set(_feature_mentions(combined))
    missing_references = sorted(detected - set(referenced))
    if missing_references:
        reasons.append(
            "Narrative refers to feature(s) not listed in referenced_features: "
            + ", ".join(missing_references)
            + "."
        )

    allowed_recommendation_ids = {
        str(item["recommendation_id"]) for item in facts["recommendations"]
    }
    for match in re.finditer(
        r"\bREC-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", combined
    ):
        if match.group(0) not in allowed_recommendation_ids:
            reasons.append(
                f"Narrative references an unsupplied recommendation id "
                f"{match.group(0)!r}."
            )

    for chunk in prose_chunks:
        reasons.extend(_claim_and_unit_reasons(chunk))
    reasons.extend(_disclosure_reasons(combined, facts))
    reasons.extend(_feature_unit_reasons(combined))

    numeric_info = _allowed_numeric_facts(facts)
    numeric_checked = 0
    for chunk in prose_chunks:
        numeric_reasons, count = _numeric_grounding_reasons(
            chunk, facts, numeric_info, extra_models=extra_models
        )
        numeric_checked += count
        reasons.extend(numeric_reasons)
    return _dedupe(reasons), numeric_checked


# ---------------------------------------------------------------------------
# Local Ollama HTTP helpers
# ---------------------------------------------------------------------------
def _extract_version(response: object) -> str:
    if not isinstance(response, Mapping):
        raise OllamaResponseError("Ollama version response must be a JSON object.")
    version = response.get("version")
    if not isinstance(version, str) or not version.strip():
        raise OllamaResponseError(
            "Ollama version response is missing a non-empty 'version'."
        )
    return version.strip()


def _extract_models(response: object) -> list[str]:
    if not isinstance(response, Mapping):
        raise OllamaResponseError("Ollama tags response must be a JSON object.")
    raw_models = response.get("models")
    if not isinstance(raw_models, list):
        raise OllamaResponseError("Ollama tags response is missing a 'models' list.")
    names: list[str] = []
    for index, item in enumerate(raw_models):
        if not isinstance(item, Mapping):
            raise OllamaResponseError(
                f"Ollama tags response models[{index}] must be an object."
            )
        name = item.get("name", item.get("model"))
        if not isinstance(name, str) or not name.strip():
            raise OllamaResponseError(
                f"Ollama tags response models[{index}] has no valid model name."
            )
        names.append(name.strip())
    return sorted(set(names))


def _extract_chat_content(response: object) -> str:
    if not isinstance(response, Mapping):
        raise OllamaResponseError("Ollama chat response must be a JSON object.")
    error_value = response.get("error")
    if error_value:
        message = str(error_value)
        lower = message.lower()
        if "not found" in lower and "model" in lower:
            raise OllamaModelMissingError(f"Ollama model error: {message}")
        raise OllamaResponseError(f"Ollama chat error: {message}")
    message = response.get("message")
    if not isinstance(message, Mapping):
        raise OllamaResponseError(
            "Ollama chat response is missing a 'message' object."
        )
    content = message.get("content")
    if not isinstance(content, str):
        raise OllamaResponseError(
            "Ollama chat response 'message.content' must be a string."
        )
    if not content.strip():
        raise OllamaResponseError("Ollama chat response content is empty.")
    if "done" in response and response["done"] is not True:
        raise OllamaResponseError(
            "Ollama chat response has an unexpected 'done' value for a non-streaming request."
        )
    return content


def _model_available(configured_model: str, models: Sequence[str]) -> bool:
    if configured_model in models:
        return True
    if ":" not in configured_model and f"{configured_model}:latest" in models:
        return True
    return False


_FALLBACK_NOTES = {
    "disabled": (
        "Optional local Ollama narrative is disabled; showing deterministic "
        "Phase 10.3 insights."
    ),
    "unavailable": (
        "Optional local Ollama narrative is unavailable; showing deterministic "
        "Phase 10.3 insights."
    ),
    "model_missing": (
        "The configured local Ollama model is not available; showing deterministic "
        "Phase 10.3 insights."
    ),
    "timeout": (
        "Optional local Ollama narrative timed out; showing deterministic Phase 10.3 insights."
    ),
    "invalid_response": (
        "The local Ollama response was invalid and was discarded; showing "
        "deterministic Phase 10.3 insights."
    ),
    "rejected": (
        "The local Ollama narrative was rejected by grounding/safety checks; showing "
        "deterministic Phase 10.3 insights."
    ),
}

_FOCUS_INSTRUCTIONS = {
    "general": "Give a balanced overview of all supplied facts.",
    "temperature": "Emphasise the supplied predicted LST and relative cohort context only.",
    "environmental": "Emphasise the supplied feature associations and their units/caveats.",
    "data_quality": "Emphasise supplied value statuses, warnings, and limitations.",
    "planning": "Emphasise the supplied cautious planning considerations and caveats only.",
}


class OllamaExplainer:
    """Optional local-Ollama narrative adapter for Phase 10.3 insights.

    Parameters
    ----------
    base_url:
        Local Ollama service URL (default ``http://127.0.0.1:11434``).
    model:
        Ollama model name.  ``None`` uses ``DEFAULT_MODEL``.  The explainer
        never pulls or downloads a model.
    timeout_s:
        Read timeout for the chat generation request, in seconds.
    connect_timeout_s:
        Timeout for local status/version/tags lookups, in seconds.
    enabled:
        When false, ``explain_city`` and ``explain_batch`` skip HTTP entirely
        and return deterministic fallback wrappers.
    max_batch_cities:
        Strict maximum number of insights accepted by ``explain_batch``.
    cache_size:
        Maximum number of successful narrative results kept in the in-memory
        LRU cache (0 disables caching).
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        enabled: bool = True,
        max_batch_cities: int = DEFAULT_MAX_BATCH_CITIES,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise OllamaConfigurationError("base_url must be a non-empty string.")
        cleaned_url = base_url.strip().rstrip("/")
        if not re.match(r"^https?://", cleaned_url, flags=re.IGNORECASE):
            raise OllamaConfigurationError("base_url must start with http:// or https://.")
        if model is None:
            cleaned_model = DEFAULT_MODEL
        elif isinstance(model, str) and model.strip():
            cleaned_model = model.strip()
        else:
            raise OllamaConfigurationError("model must be a non-empty string or None.")
        if not isinstance(enabled, bool):
            raise OllamaConfigurationError("enabled must be a boolean.")
        for value, label in (
            (timeout_s, "timeout_s"),
            (connect_timeout_s, "connect_timeout_s"),
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise OllamaConfigurationError(f"{label} must be a finite positive number.")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise OllamaConfigurationError(f"{label} must be a finite positive number.")
        if isinstance(max_batch_cities, bool) or not isinstance(max_batch_cities, Integral):
            raise OllamaConfigurationError("max_batch_cities must be a positive integer.")
        if int(max_batch_cities) < 1:
            raise OllamaConfigurationError("max_batch_cities must be >= 1.")
        if isinstance(cache_size, bool) or not isinstance(cache_size, Integral):
            raise OllamaConfigurationError("cache_size must be a non-negative integer.")
        if int(cache_size) < 0:
            raise OllamaConfigurationError("cache_size must be >= 0.")

        self.base_url = cleaned_url
        self.model = cleaned_model
        self.timeout_s = float(timeout_s)
        self.connect_timeout_s = float(connect_timeout_s)
        self.enabled = enabled
        self.max_batch_cities = int(max_batch_cities)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[str, dict] = OrderedDict()

    # ------------------------------------------------------------------
    # Local service discovery
    # ------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping | None,
        timeout_s: float,
        *,
        model_missing_on_404: bool = False,
    ) -> dict:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            try:
                data = json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise OllamaConfigurationError(
                    f"Request payload is not JSON serializable: {exc}"
                ) from exc
            headers["Content-Type"] = "application/json"
        request = Request(
            self._url(path),
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=float(timeout_s)) as response:
                raw = response.read()
        except HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # pragma: no cover - defensive body read
                body = ""
            lower_body = body.lower()
            if model_missing_on_404 and (
                int(getattr(exc, "code", 0)) == 404
                or ("not found" in lower_body and "model" in lower_body)
            ):
                raise OllamaModelMissingError(
                    "Configured Ollama model was not found by the local service."
                ) from exc
            detail = body.strip().replace("\n", " ")[:300]
            suffix = f": {detail}" if detail else ""
            raise OllamaUnavailableError(
                f"Ollama HTTP error {getattr(exc, 'code', '?')}{suffix}"
            ) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise OllamaTimeoutError(
                f"Ollama request to {path} timed out after {float(timeout_s):g} s."
            ) from exc
        except URLError as exc:
            reason = exc.reason
            if isinstance(reason, (socket.timeout, TimeoutError)) or (
                "timed out" in str(reason).lower()
            ):
                raise OllamaTimeoutError(
                    f"Ollama request to {path} timed out after {float(timeout_s):g} s."
                ) from exc
            raise OllamaUnavailableError(
                f"Ollama service unavailable at {self.base_url}: {reason}"
            ) from exc
        except OSError as exc:
            raise OllamaUnavailableError(
                f"Ollama service unavailable at {self.base_url}: {exc}"
            ) from exc

        if not raw:
            raise OllamaResponseError("Ollama returned an empty HTTP response.")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OllamaResponseError(
                "Ollama HTTP response was not valid UTF-8."
            ) from exc
        if not text.strip():
            raise OllamaResponseError("Ollama returned an empty HTTP response.")
        try:
            parsed = _strict_json_loads(text)
        except (ValueError, TypeError) as exc:
            raise OllamaResponseError(
                f"Ollama HTTP response was not valid JSON: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise OllamaResponseError("Ollama HTTP response must be a JSON object.")
        return parsed

    def _fetch_version(self) -> str:
        response = self._request_json(
            "GET", "/api/version", None, self.connect_timeout_s
        )
        return _extract_version(response)

    def _fetch_models(self) -> list[str]:
        response = self._request_json(
            "GET", "/api/tags", None, self.connect_timeout_s
        )
        return _extract_models(response)

    def available_models(self) -> list[str]:
        """Return sorted local Ollama model names; never pulls a model."""
        if not self.enabled:
            raise OllamaUnavailableError("Ollama integration is disabled.")
        return self._fetch_models()

    def check_status(self) -> dict:
        """Return local Ollama availability without raising service errors."""
        base = {
            "enabled": self.enabled,
            "base_url": self.base_url,
            "status": "disabled",
            "available": False,
            "version": None,
            "models": [],
            "configured_model": self.model,
            "model_available": None,
            "error": None,
        }
        if not self.enabled:
            base["error"] = "Ollama integration is disabled."
            return base
        version: str | None = None
        try:
            version = self._fetch_version()
        except OllamaTimeoutError as exc:
            return {**base, "status": "timeout", "error": str(exc)}
        except OllamaResponseError as exc:
            return {**base, "status": "invalid_response", "error": str(exc)}
        except OllamaUnavailableError as exc:
            return {**base, "status": "unavailable", "error": str(exc)}
        try:
            models = self._fetch_models()
        except OllamaTimeoutError as exc:
            return {
                **base,
                "status": "timeout",
                "version": version,
                "error": str(exc),
            }
        except OllamaResponseError as exc:
            return {
                **base,
                "status": "invalid_response",
                "version": version,
                "error": str(exc),
            }
        except OllamaUnavailableError as exc:
            return {
                **base,
                "status": "unavailable",
                "version": version,
                "error": str(exc),
            }
        return {
            **base,
            "status": "ok",
            "available": True,
            "version": version,
            "models": models,
            "model_available": _model_available(self.model, models),
        }

    # ------------------------------------------------------------------
    # Prompt construction, cache, and wrapper construction
    # ------------------------------------------------------------------
    def _build_messages(self, payload: dict, focus: str) -> list[dict]:
        facts_json = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        user_prompt = (
            "Deterministic Phase 10.3 facts (authoritative; use only these):\n"
            f"{facts_json}\n\n"
            f"Requested emphasis (style only, never new facts): {focus}. "
            f"{_FOCUS_INSTRUCTIONS[focus]}\n"
            "Return only the required JSON object; no markdown or extra text."
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def _build_chat_payload(self, payload: dict, focus: str) -> dict:
        return {
            "model": self.model,
            "messages": self._build_messages(payload, focus),
            "stream": False,
            "format": copy.deepcopy(RESPONSE_SCHEMA),
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 4096,
                "num_predict": MAX_OUTPUT_TOKENS,
            },
        }

    def _cache_key(self, payload: dict, focus: str) -> str:
        canonical = json.dumps(
            {
                "prompt_version": PROMPT_VERSION,
                "fact_payload_version": FACT_PAYLOAD_VERSION,
                "response_schema_version": RESPONSE_SCHEMA_VERSION,
                "model": self.model,
                "focus": focus,
                "facts": payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        if self.cache_size == 0 or key not in self._cache:
            return None
        record = self._cache.pop(key)
        self._cache[key] = record
        return copy.deepcopy(record)

    def _cache_put(self, key: str, record: dict) -> None:
        if self.cache_size == 0:
            return
        if key in self._cache:
            self._cache.pop(key)
        self._cache[key] = copy.deepcopy(record)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        """Clear the in-memory narrative cache."""
        self._cache.clear()

    @staticmethod
    def _validation_metadata(
        facts: dict,
        *,
        schema_passed: bool,
        grounding_passed: bool,
        numeric_claims_checked: int,
        reasons: Sequence[str],
        required_disclosures: Sequence[str] | None = None,
    ) -> dict:
        return {
            "schema_passed": bool(schema_passed),
            "grounding_passed": bool(grounding_passed),
            "numeric_claims_checked": int(numeric_claims_checked),
            "rounding_tolerance_rule": (
                "Half a unit in the last displayed decimal place, plus 1e-9."
            ),
            "required_disclosures": list(
                required_disclosures
                if required_disclosures is not None
                else _required_disclosure_names(facts)
            ),
            "rejection_reasons": list(reasons),
        }

    def _build_wrapper(
        self,
        insight: Mapping,
        facts: dict,
        *,
        status: str,
        narrative: str = "",
        referenced_features: Sequence[str] = (),
        ollama_version: str | None = None,
        generation_time_ms: float = 0.0,
        cached: bool = False,
        error: str | None = None,
        validation: dict | None = None,
    ) -> dict:
        ok = status == "ok"
        narrative_source = "llm" if ok else "deterministic_fallback"
        summary = str(insight["overall_summary"])
        temperature = facts["temperature"]
        disclosure = temperature["comparison_disclosure"]
        warnings = [
            str(item["warning_summary"])
            for item in facts["data_quality_warnings"]
        ]
        limitations = list(facts["model_limitations"])
        recommendation_caveats = list(facts["recommendation_caveats"])
        non_causal_note = (
            "SHAP contributions are non-causal, city-level model associations, "
            "not causal effects."
        )
        lst_note = (
            "Predicted LST is land surface temperature in degrees Celsius (°C), "
            "not air temperature."
        )
        recommendation_note = (
            "Recommendations are cautious planning considerations only: they are "
            "not causal claims and do not promise any temperature outcome."
        )
        deterministic_caveats = {
            "model_limitations": limitations,
            "data_quality_warnings": warnings,
            "recommendation_caveats": recommendation_caveats,
            "comparison_provenance_note": str(disclosure["provenance_note"]),
            "comparison_interpretation_note": str(
                temperature["interpretation_note"]
            ),
            "non_causal_interpretation_note": non_causal_note,
            "lst_air_temperature_note": lst_note,
            "recommendation_limitations_note": recommendation_note,
        }
        environmental_display = []
        for item in insight["environmental_insights"]:
            feature = item["supporting_feature"]
            display_item = copy.deepcopy(dict(item))
            display_item["feature"] = feature
            display_item["feature_unit"] = insight["feature_units"].get(feature)
            environmental_display.append(display_item)
        deterministic_facts = {
            "City": facts["City"],
            "model": facts["model"],
            "explainer_kind": facts["explainer_kind"],
            "predicted_lst_c": facts["predicted_lst_c"],
            "predicted_lst_unit": "°C (land surface temperature, LST; not air temperature)",
            "base_value_c": facts["base_value_c"],
            "prediction_status": facts["prediction_status"],
            "reconciliation": copy.deepcopy(facts["reconciliation"]),
            "temperature_category": temperature["temperature_category"],
            "temperature_category_code": temperature["temperature_category_code"],
            "cohort_comparison": {
                "cohort_name": temperature["cohort_name"],
                "cohort_n": temperature["cohort_n"],
                "cohort_median_c": temperature["cohort_median_c"],
                "cohort_iqr_c": temperature["cohort_iqr_c"],
                "percentile_rank_percent": temperature[
                    "percentile_rank_percent"
                ],
                "difference_from_cohort_median_c": temperature[
                    "difference_from_cohort_median_c"
                ],
                "unusual_status": temperature["unusual_status"],
                "is_unusually_high": temperature["is_unusually_high"],
                "is_unusually_low": temperature["is_unusually_low"],
                "is_default_reference": disclosure["is_default_reference"],
                "model_matches_reference": disclosure[
                    "model_matches_reference"
                ],
                "in_sample_cities": disclosure.get("in_sample_cities"),
                "unseen_cities": disclosure.get("unseen_cities"),
                "provenance_note": str(disclosure["provenance_note"]),
                "interpretation_note": str(temperature["interpretation_note"]),
                "comparison_disclosure": copy.deepcopy(disclosure),
            },
            "supplied_batch_comparison": copy.deepcopy(
                facts["supplied_batch_comparison"]
            ),
            "key_positive_contributions": copy.deepcopy(
                insight["key_positive_contributions"]
            ),
            "key_negative_contributions": copy.deepcopy(
                insight["key_negative_contributions"]
            ),
            "environmental_insights": environmental_display,
            "feature_units": copy.deepcopy(insight["feature_units"]),
            "data_quality_warnings": warnings,
            "recommendations": copy.deepcopy(insight["recommendations"]),
            "recommendation_caveats": recommendation_caveats,
            "model_limitations": limitations,
        }
        return {
            "deterministic_insight": copy.deepcopy(insight),
            "llm_narrative": {
                "status": status,
                "narrative": narrative if ok else "",
                "referenced_features": list(referenced_features) if ok else [],
                "is_llm_generated": bool(ok),
                "narrative_source": narrative_source,
                "model": self.model,
                "ollama_version": ollama_version,
                "generation_time_ms": round(float(generation_time_ms), 3),
                "cached": bool(cached),
                "prompt_version": PROMPT_VERSION,
                "fact_payload_version": FACT_PAYLOAD_VERSION,
                "response_schema_version": RESPONSE_SCHEMA_VERSION,
                "validation": (
                    copy.deepcopy(validation)
                    if validation is not None
                    else self._validation_metadata(
                        facts,
                        schema_passed=False,
                        grounding_passed=False,
                        numeric_claims_checked=0,
                        reasons=[],
                    )
                ),
                "error": error,
            },
            "display": {
                "provenance_label": PROVENANCE_LABEL,
                "deterministic_summary": summary,
                "deterministic_facts": deterministic_facts,
                "deterministic_caveats": deterministic_caveats,
                "narrative_source": narrative_source,
                "narrative_available": ok,
                "narrative": narrative if ok else None,
                "fallback_note": None if ok else _FALLBACK_NOTES[status],
            },
        }

    def _fallback(
        self,
        insight: Mapping,
        facts: dict,
        status: str,
        *,
        error: str | None,
        reasons: Sequence[str] = (),
        schema_passed: bool = False,
        grounding_passed: bool = False,
        numeric_claims_checked: int = 0,
        ollama_version: str | None = None,
        generation_time_ms: float = 0.0,
    ) -> dict:
        validation = self._validation_metadata(
            facts,
            schema_passed=schema_passed,
            grounding_passed=grounding_passed,
            numeric_claims_checked=numeric_claims_checked,
            reasons=_dedupe(list(reasons)),
        )
        return self._build_wrapper(
            insight,
            facts,
            status=status,
            ollama_version=ollama_version,
            generation_time_ms=generation_time_ms,
            error=error,
            validation=validation,
        )

    # ------------------------------------------------------------------
    # Public narrative API
    # ------------------------------------------------------------------
    def explain_city(self, insight: object, focus: str | None = None) -> dict:
        """Return a narrative wrapper for one Phase 10.3 insight.

        Malformed Phase 10.3 input or invalid ``focus`` raises
        ``OllamaValidationError`` before any HTTP request.  Operational Ollama
        failures return a deterministic fallback wrapper.
        """
        resolved_focus = "general" if focus is None else focus
        if not isinstance(resolved_focus, str) or resolved_focus not in ALLOWED_FOCUS:
            raise OllamaValidationError(
                f"focus must be one of {ALLOWED_FOCUS} or None."
            )
        facts = _validate_insight_and_build_facts(insight)
        return self._explain_with_facts(insight, facts, resolved_focus)

    def _explain_with_facts(
        self, insight: object, facts: dict, focus: str
    ) -> dict:
        payload = _fact_payload_for_model(facts)
        cache_key = self._cache_key(payload, focus)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return self._build_wrapper(
                insight,
                facts,
                status="ok",
                narrative=cached["narrative"],
                referenced_features=cached["referenced_features"],
                ollama_version=cached["ollama_version"],
                generation_time_ms=0.0,
                cached=True,
                error=None,
                validation=cached["validation"],
            )

        if not self.enabled:
            return self._fallback(
                insight,
                facts,
                "disabled",
                error="Ollama explainer is disabled.",
            )

        try:
            version = self._fetch_version()
            models = self._fetch_models()
        except OllamaTimeoutError as exc:
            return self._fallback(insight, facts, "timeout", error=str(exc))
        except OllamaModelMissingError as exc:
            return self._fallback(insight, facts, "model_missing", error=str(exc))
        except OllamaUnavailableError as exc:
            return self._fallback(insight, facts, "unavailable", error=str(exc))
        except OllamaResponseError as exc:
            return self._fallback(
                insight, facts, "invalid_response", error=str(exc), reasons=[str(exc)]
            )

        if not _model_available(self.model, models):
            return self._fallback(
                insight,
                facts,
                "model_missing",
                error=(
                    f"Configured Ollama model '{self.model}' is not installed; "
                    "the explainer does not pull models automatically."
                ),
                ollama_version=version,
            )

        chat_payload = self._build_chat_payload(payload, focus)
        started = time.perf_counter()
        try:
            response = self._request_json(
                "POST",
                "/api/chat",
                chat_payload,
                self.timeout_s,
                model_missing_on_404=True,
            )
        except OllamaModelMissingError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return self._fallback(
                insight,
                facts,
                "model_missing",
                error=str(exc),
                ollama_version=version,
                generation_time_ms=elapsed,
            )
        except OllamaTimeoutError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return self._fallback(
                insight,
                facts,
                "timeout",
                error=str(exc),
                ollama_version=version,
                generation_time_ms=elapsed,
            )
        except OllamaUnavailableError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return self._fallback(
                insight,
                facts,
                "unavailable",
                error=str(exc),
                ollama_version=version,
                generation_time_ms=elapsed,
            )
        except OllamaResponseError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return self._fallback(
                insight,
                facts,
                "invalid_response",
                error=str(exc),
                reasons=[str(exc)],
                ollama_version=version,
                generation_time_ms=elapsed,
            )
        elapsed = (time.perf_counter() - started) * 1000.0

        try:
            content = _extract_chat_content(response)
        except OllamaModelMissingError as exc:
            return self._fallback(
                insight,
                facts,
                "model_missing",
                error=str(exc),
                ollama_version=version,
                generation_time_ms=elapsed,
            )
        except OllamaResponseError as exc:
            return self._fallback(
                insight,
                facts,
                "invalid_response",
                error=str(exc),
                reasons=[str(exc)],
                ollama_version=version,
                generation_time_ms=elapsed,
            )

        parsed, schema_reasons = _parse_response_content(content)
        if parsed is None:
            return self._fallback(
                insight,
                facts,
                "invalid_response",
                error="Ollama response failed JSON/schema validation.",
                reasons=schema_reasons,
                schema_passed=False,
                grounding_passed=False,
                ollama_version=version,
                generation_time_ms=elapsed,
            )

        grounding_reasons, numeric_checked = _grounding_validation(
            parsed, facts, extra_models=(self.model,)
        )
        if grounding_reasons:
            return self._fallback(
                insight,
                facts,
                "rejected",
                error=(
                    "LLM narrative was rejected by grounding/safety validation; "
                    "the deterministic insight is preserved."
                ),
                reasons=grounding_reasons,
                schema_passed=True,
                grounding_passed=False,
                numeric_claims_checked=numeric_checked,
                ollama_version=version,
                generation_time_ms=elapsed,
            )

        validation = self._validation_metadata(
            facts,
            schema_passed=True,
            grounding_passed=True,
            numeric_claims_checked=numeric_checked,
            reasons=[],
        )
        record = {
            "narrative": parsed["narrative"],
            "referenced_features": list(parsed["referenced_features"]),
            "ollama_version": version,
            "validation": validation,
        }
        self._cache_put(cache_key, record)
        return self._build_wrapper(
            insight,
            facts,
            status="ok",
            narrative=record["narrative"],
            referenced_features=record["referenced_features"],
            ollama_version=version,
            generation_time_ms=elapsed,
            cached=False,
            error=None,
            validation=validation,
        )

    def explain_batch(
        self,
        insights: object,
        max_cities: int | None = None,
    ) -> list[dict]:
        """Explain a bounded batch sequentially, preserving input order.

        All inputs are validated before any HTTP request.  A batch larger than
        the configured strict limit is rejected before any request is sent.
        Operational failures are isolated per city and returned as deterministic
        fallback wrappers.
        """
        if isinstance(insights, (str, bytes, bytearray, Mapping)) or not _is_sequence(
            insights
        ):
            raise OllamaValidationError(
                "insights must be a non-empty sequence of Phase 10.3 insight mappings."
            )
        insight_list = list(insights)
        if not insight_list:
            raise OllamaValidationError("insights must not be empty.")
        if max_cities is None:
            limit = self.max_batch_cities
        else:
            limit = _require_int(max_cities, "max_cities", minimum=1)
            if limit > self.max_batch_cities:
                raise OllamaValidationError(
                    f"max_cities ({limit}) cannot exceed the configured strict limit "
                    f"max_batch_cities ({self.max_batch_cities})."
                )
        if len(insight_list) > limit:
            raise OllamaValidationError(
                f"Batch contains {len(insight_list)} insights, exceeding the strict "
                f"limit of {limit}; no Ollama requests were sent."
            )
        validated_facts = [
            _validate_insight_and_build_facts(insight) for insight in insight_list
        ]
        results: list[dict] = []
        for insight, facts in zip(insight_list, validated_facts):
            results.append(self._explain_with_facts(insight, facts, "general"))
        return results


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_CONNECT_TIMEOUT_S",
    "DEFAULT_MAX_BATCH_CITIES",
    "DEFAULT_CACHE_SIZE",
    "MAX_NARRATIVE_CHARS",
    "MAX_OUTPUT_TOKENS",
    "PROMPT_VERSION",
    "FACT_PAYLOAD_VERSION",
    "RESPONSE_SCHEMA_VERSION",
    "PROVENANCE_LABEL",
    "OllamaExplainer",
    "OllamaExplainerError",
    "OllamaConfigurationError",
    "OllamaValidationError",
    "OllamaUnavailableError",
    "OllamaTimeoutError",
    "OllamaModelMissingError",
    "OllamaResponseError",
]
