"""Thin read-only adapters for dynamic SHAP and deterministic AI insights.

* ``ShapInferenceEngine`` remains the authority for input validation,
  prediction/SHAP reconciliation, contributions, signs and summaries.
* ``AIInsightsEngine`` remains the authority for deterministic summaries,
  relative cohort context and recommendations.
* No LLM is imported, called, or health-checked. Ollama remains disabled
  (Phase 10.4G Decision D); this module never touches ``src.ollama_explainer``.

Every result is returned in a structured envelope so the dashboard can show a
clear validation/reconciliation/model error instead of a traceback.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from . import prediction_service
from .config import (
    DashboardServiceError,
    EXPLAINABLE_MODEL_KEYS,
    MODEL_FILENAMES,
    MissingAssetError,
    PROJECT_PATHS,
    PathResolutionError,
    ProjectPaths,
    build_project_paths,
)
from .provenance import (
    OLLAMA_DISABLED_STATEMENT,
    Provenance,
    deterministic_ai_provenance,
    dynamic_prediction_provenance,
    dynamic_shap_provenance,
)


class ExplanationServiceError(DashboardServiceError):
    """Raised by the adapter when prediction and explanation disagree."""


class ExplanationReconciliationError(ExplanationServiceError):
    """Raised when prediction and explanation outputs are inconsistent."""


_LOCK = threading.RLock()
_SHAP_ENGINES: dict[tuple[str, str], Any] = {}
_AI_ENGINES: dict[tuple[str, str], Any] = {}

PREDICTION_EXPLANATION_TOLERANCE_C = 1e-6


def _paths(project_root: str | Path | None = None) -> ProjectPaths:
    if project_root is None:
        return PROJECT_PATHS
    return build_project_paths(project_root)


def _ensure_import_path(root: Path) -> None:
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def clear_explanation_cache() -> None:
    """Drop cached SHAP/AI engine instances (for synthetic fixture tests)."""
    with _LOCK:
        _SHAP_ENGINES.clear()
        _AI_ENGINES.clear()


def _get_shap_engine(paths: ProjectPaths, model: str | None = None) -> Any:
    _ensure_import_path(paths.root)
    key = (str(paths.root), model if model is None else str(model).strip())
    with _LOCK:
        engine = _SHAP_ENGINES.get(key)
        if engine is None:
            from src.shap_inference import ShapInferenceEngine

            engine = ShapInferenceEngine(paths.root, model=model)
            _SHAP_ENGINES[key] = engine
        return engine


def _get_ai_engine(paths: ProjectPaths) -> Any:
    _ensure_import_path(paths.root)
    key = (str(paths.root), str(paths.saved_pipeline_check_csv))
    with _LOCK:
        engine = _AI_ENGINES.get(key)
        if engine is None:
            from src.ai_insights import AIInsightsEngine

            engine = AIInsightsEngine(
                paths.root,
                reference_path=paths.saved_pipeline_check_csv,
                reference_column="direct_xgboost_group_citymean_c",
            )
            _AI_ENGINES[key] = engine
        return engine


# ---------------------------------------------------------------------------
# Structured error helpers
# ---------------------------------------------------------------------------
def _classify_error(exc: BaseException) -> str:
    name = type(exc).__name__
    if isinstance(exc, ExplanationReconciliationError):
        return "reconciliation_error"
    if name == "InputValidationError":
        return "validation_error"
    if name == "ModelLoadError":
        return "model_load_error"
    if name in {"ModelPredictionError", "PredictionError"}:
        return "prediction_error"
    if name == "ShapInferenceError":
        message = str(exc).lower()
        if "not supported" in message or "unsupported" in message:
            return "unsupported_model_error"
        if "reconcil" in message or "additiv" in message:
            return "reconciliation_error"
        return "explanation_error"
    if name == "AIInsightsError":
        message = str(exc).lower()
        if "not found" in message or "missing column" in message:
            return "missing_asset_error"
        return "insight_error"
    if isinstance(exc, MissingAssetError):
        return "missing_asset_error"
    if isinstance(exc, PathResolutionError):
        return "path_resolution_error"
    if isinstance(exc, DashboardServiceError):
        return "service_error"
    return "unexpected_error"


def _error_envelope(
    exc: BaseException,
    *,
    operation: str,
    stage: str,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "ok": False,
        "data": None,
        "error": {
            "type": _classify_error(exc),
            "exception": type(exc).__name__,
            "message": str(exc),
            "operation": operation,
            "stage": stage,
            "context": dict(context or {}),
        },
        "provenance": None,
        "warnings": [],
    }


def _propagate_prediction_error(
    envelope: Mapping[str, Any],
    *,
    operation: str,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    base = dict(envelope.get("error") or {})
    merged_context = dict(base.get("context") or {})
    merged_context.update(context or {})
    return {
        "ok": False,
        "data": None,
        "error": {
            "type": base.get("type", "prediction_error"),
            "exception": base.get("exception", "PredictionError"),
            "message": base.get("message", "Prediction step failed."),
            "operation": operation,
            "stage": "prediction",
            "context": merged_context,
        },
        "provenance": None,
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# Provenance / consistency helpers
# ---------------------------------------------------------------------------
def _cohort_from_insight(insight: Mapping[str, Any]) -> dict[str, Any] | None:
    comparison = insight.get("temperature_comparison")
    if not isinstance(comparison, Mapping):
        return None
    dataset = comparison.get("comparison_dataset")
    if not isinstance(dataset, Mapping):
        return None
    return {
        "name": dataset.get("name"),
        "column": dataset.get("column"),
        "source_path": dataset.get("source_path"),
        "n": dataset.get("n"),
    }


def _verify_prediction_vs_explanation(
    prediction: Mapping[str, Any],
    explanation: Mapping[str, Any],
) -> None:
    pred_model = str(prediction.get("model"))
    expl_model = str(explanation.get("model"))
    if pred_model != expl_model:
        raise ExplanationReconciliationError(
            "Prediction and SHAP explanation used different models: "
            f"{pred_model!r} vs {expl_model!r}."
        )
    pred_value = float(prediction["lst_pred_c"])
    expl_value = float(explanation["lst_pred_c"])
    error = abs(pred_value - expl_value)
    if error > PREDICTION_EXPLANATION_TOLERANCE_C:
        raise ExplanationReconciliationError(
            "Prediction and SHAP explanation disagree on predicted LST: "
            f"{pred_value:.6f} °C vs {expl_value:.6f} °C (|diff|={error:.6f} °C)."
        )
    if str(prediction.get("City")) != str(explanation.get("City")):
        raise ExplanationReconciliationError(
            "Prediction and SHAP explanation disagree on City: "
            f"{prediction.get('City')!r} vs {explanation.get('City')!r}."
        )


def _single_provenance(
    *,
    model: str,
    prediction: Mapping[str, Any],
    explanation: Mapping[str, Any],
    insight: Mapping[str, Any],
    city_label: str | None,
) -> dict[str, dict[str, Any]]:
    cohort = _cohort_from_insight(insight)
    pred_prov: Provenance = dynamic_prediction_provenance(
        model,
        city_label=city_label,
        prediction_method="PredictionEngine.predict_single via PredictionService (saved pipeline; no retraining)",
    )
    shap_prov: Provenance = dynamic_shap_provenance(
        model,
        str(explanation.get("explainer_kind", "tree")),
        city_label=city_label,
    )
    insight_prov: Provenance = deterministic_ai_provenance(model, cohort=cohort)
    return {
        "prediction": pred_prov.to_dict(),
        "shap": shap_prov.to_dict(),
        "insight": insight_prov.to_dict(),
    }


def _batch_provenance(
    *,
    models: Sequence[str],
    explanations: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    explainer_kinds: dict[str, str] = {}
    cohorts: dict[str, Mapping[str, Any] | None] = {}
    for model, explanation in zip(models, explanations):
        explainer_kinds.setdefault(str(model), str(explanation.get("explainer_kind", "tree")))
        cohorts.setdefault(str(model), _cohort_from_insight(explanation))
    return {
        "predictions": [
            dynamic_prediction_provenance(
                model,
                prediction_method="PredictionEngine.predict_batch via PredictionService (saved pipeline; no retraining)",
            ).to_dict()
            for model in models
        ],
        "shap": [
            dynamic_shap_provenance(
                model,
                explainer_kinds.get(model, "tree"),
            ).to_dict()
            for model in models
        ],
        "insights": [
            deterministic_ai_provenance(model, cohort=cohorts.get(model)).to_dict()
            for model in models
        ],
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def explain_single(
    city: str,
    values: Mapping[str, Any],
    *,
    model: str | None = None,
    top_n: int = 3,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run saved-pipeline prediction, dynamic SHAP and deterministic insight."""
    context = {
        "city": city if isinstance(city, str) else None,
        "model": model,
        "top_n": top_n,
    }
    pred_env = prediction_service.predict_single(
        city, values, model=model, project_root=project_root
    )
    if not pred_env.get("ok"):
        return _propagate_prediction_error(pred_env, operation="explain_single", context=context)
    prediction = pred_env["data"]
    try:
        paths = _paths(project_root)
        shap_engine = _get_shap_engine(paths, model=model)
        explanation = shap_engine.explain_single(city, values, model=model)
        _verify_prediction_vs_explanation(prediction, explanation)
        ai_engine = _get_ai_engine(paths)
        insight = ai_engine.generate_city_insight(
            explanation,
            prediction=prediction,
            top_n=top_n,
        )
        resolved_model = str(explanation["model"])
        city_label = str(explanation.get("City", city))
        provenance = _single_provenance(
            model=resolved_model,
            prediction=prediction,
            explanation=explanation,
            insight=insight,
            city_label=city_label,
        )
        data = {
            "city": city_label,
            "model": resolved_model,
            "prediction": prediction,
            "explanation": explanation,
            "insight": insight,
            "contributions": explanation.get("contributions"),
            "feature_contributions": explanation.get("feature_contributions"),
            "summary": insight.get("overall_summary"),
            "recommendations": insight.get("recommendations", []),
            "data_quality_warnings": insight.get("data_quality_warnings", []),
            "model_limitations": insight.get("model_limitations", []),
            "temperature_comparison": insight.get("temperature_comparison"),
            "temperature_category": insight.get("temperature_category"),
        }
        return {
            "ok": True,
            "data": data,
            "error": None,
            "provenance": provenance,
            "warnings": list(pred_env.get("warnings") or []),
        }
    except Exception as exc:  # noqa: BLE001 - structured error boundary
        return _error_envelope(
            exc,
            operation="explain_single",
            stage="explanation",
            context=context,
        )


def explain_batch(
    frame: pd.DataFrame,
    *,
    model: str | None = None,
    city_column: str = "City",
    top_n: int = 3,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run prediction, dynamic SHAP and deterministic insights for a batch."""
    context = {
        "model": model,
        "city_column": city_column,
        "top_n": top_n,
        "rows": int(len(frame)) if isinstance(frame, pd.DataFrame) else None,
    }
    pred_env = prediction_service.predict_batch(
        frame,
        model=model,
        city_column=city_column,
        project_root=project_root,
    )
    if not pred_env.get("ok"):
        return _propagate_prediction_error(pred_env, operation="explain_batch", context=context)
    predictions = pred_env["data"]["frame"]
    try:
        paths = _paths(project_root)
        shap_engine = _get_shap_engine(paths, model=model)
        call_frame = frame.copy(deep=True) if isinstance(frame, pd.DataFrame) else frame
        explanations = shap_engine.explain_batch(
            call_frame, model=model, city_column=city_column
        )
        ai_engine = _get_ai_engine(paths)
        insights = ai_engine.generate_batch_insights(
            explanations,
            predictions=predictions,
            top_n=top_n,
        )
        if len(explanations) != len(insights) or len(insights) != len(predictions):
            raise ExplanationReconciliationError(
                "Batch prediction, explanation and insight row counts differ: "
                f"{len(predictions)} / {len(explanations)} / {len(insights)}."
            )
        models: list[str] = []
        for explanation in explanations:
            model_name = str(explanation.get("model"))
            if model_name not in models:
                models.append(model_name)
        provenance = _batch_provenance(models=models, explanations=explanations)
        data = {
            "row_count": len(insights),
            "models": models,
            "predictions": predictions,
            "explanations": explanations,
            "insights": insights,
        }
        return {
            "ok": True,
            "data": data,
            "error": None,
            "provenance": provenance,
            "warnings": list(pred_env.get("warnings") or []),
        }
    except Exception as exc:  # noqa: BLE001 - structured error boundary
        return _error_envelope(
            exc,
            operation="explain_batch",
            stage="explanation",
            context=context,
        )


def capabilities(project_root: str | Path | None = None) -> dict[str, Any]:
    """Static capability summary for the explanation service (no LLM calls)."""
    paths = _paths(project_root)
    return {
        "explainable_models": list(EXPLAINABLE_MODEL_KEYS),
        "unsupported_models": ["dummy_random"],
        "saved_model_files": {
            key: {
                "path": paths.asset_label(paths.model_path(key)),
                "exists": paths.model_path(key).is_file(),
            }
            for key in MODEL_FILENAMES
        },
        "reconciliation_tolerance_c": PREDICTION_EXPLANATION_TOLERANCE_C,
        "reference_cohort_path": paths.asset_label(paths.saved_pipeline_check_csv),
        "reference_cohort_column": "direct_xgboost_group_citymean_c",
        "ollama_enabled": False,
        "llm_used": False,
        "deterministic_only": True,
        "narrative_source": "AIInsightsEngine deterministic rules",
        "governance_statement": OLLAMA_DISABLED_STATEMENT,
        "feature_units": {
            "NDVI": "Unitless",
            "NDBI": "Unitless",
            "MNDWI": "Unitless",
            "Albedo": "Unitless reflectance fraction (0-1)",
            "DEM": "Metres",
            "Pop_Density": "GHSL population count per 100 m cell",
            "Built_Fraction": "Built surface area in m² per 100 m cell",
        },
        "disclosure": (
            "SHAP values describe model associations for city-level inputs, not "
            "causal effects. Predictions are city-level, not pixel or neighbourhood "
            "forecasts. LST is land surface temperature, not air temperature."
        ),
    }


__all__ = [
    "ExplanationReconciliationError",
    "ExplanationServiceError",
    "PREDICTION_EXPLANATION_TOLERANCE_C",
    "capabilities",
    "clear_explanation_cache",
    "explain_batch",
    "explain_single",
]
