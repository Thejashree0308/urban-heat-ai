"""Thin read-only adapter around the saved ``PredictionEngine`` pipelines.

The adapter performs no training and no feature engineering of its own: every
validation, cleaning, model-alias and model-selection rule stays in
``src.prediction_engine.PredictionEngine``.  It adds:

* cached engine instances (saved joblib models loaded read-only),
* non-mutating batch calls,
* structured success/error envelopes with dynamic provenance, and
* data-quality warnings derived from the engine's own output flags.

Direct saved-pipeline predictions are never relabelled as GroupKFold OOF
evaluation outputs (see ``dashboard.services.provenance``).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from . import data_service
from .config import (
    DashboardServiceError,
    EXPLAINABLE_MODEL_KEYS,
    MODEL_FEATURES,
    MODEL_FILENAMES,
    MissingAssetError,
    PROJECT_PATHS,
    PathResolutionError,
    ProjectPaths,
    build_project_paths,
)
from .provenance import (
    MODEL_DISPLAY_NAMES,
    Provenance,
    dynamic_prediction_provenance,
)

_ENGINE_LOCK = threading.RLock()
_ENGINES: dict[tuple[str, str | None], Any] = {}


# ---------------------------------------------------------------------------
# Engine cache
# ---------------------------------------------------------------------------
def _paths(project_root: str | Path | None = None) -> ProjectPaths:
    if project_root is None:
        return PROJECT_PATHS
    return build_project_paths(project_root)


def _ensure_import_path(root: Path) -> None:
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def clear_prediction_engine_cache() -> None:
    """Drop cached PredictionEngine instances (for synthetic fixture tests)."""
    with _ENGINE_LOCK:
        _ENGINES.clear()


def _get_engine(project_root: str | Path | None = None, model: str | None = None) -> Any:
    paths = _paths(project_root)
    _ensure_import_path(paths.root)
    key = (str(paths.root), model if model is None else str(model).strip())
    with _ENGINE_LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            from src.prediction_engine import PredictionEngine

            engine = PredictionEngine(paths.root, model=model)
            _ENGINES[key] = engine
        return engine


# ---------------------------------------------------------------------------
# Envelopes / error classification
# ---------------------------------------------------------------------------
def _classify_error(exc: BaseException) -> str:
    name = type(exc).__name__
    if name == "InputValidationError":
        return "validation_error"
    if name == "ModelLoadError":
        return "model_load_error"
    if name in {"ModelPredictionError", "PredictionError"}:
        return "prediction_error"
    if isinstance(exc, MissingAssetError):
        return "missing_asset_error"
    if isinstance(exc, PathResolutionError):
        return "path_resolution_error"
    if isinstance(exc, data_service.DataServiceError):
        return "data_error"
    if isinstance(exc, DashboardServiceError):
        return "service_error"
    return "unexpected_error"


def _error_envelope(
    exc: BaseException,
    *,
    operation: str,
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
            "context": dict(context or {}),
        },
        "provenance": None,
        "warnings": [],
    }


def _quality_warnings(record: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    if int(record.get("pop_density_missing", 0) or 0):
        warnings.append(
            "GHSL Pop_Density no-data sentinel (-200) was replaced by missing and "
            "imputed inside the saved pipeline; it was not treated as a population value."
        )
    if int(record.get("albedo_clipped", 0) or 0):
        warnings.append(
            "Albedo outside the physical [0, 1] reflectance range was clipped by the "
            "saved prediction cleaning rules and flagged."
        )
    return warnings


def _batch_flag_summary(frame: pd.DataFrame) -> dict[str, int]:
    summary: dict[str, int] = {}
    for column in ("pop_density_missing", "albedo_clipped"):
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(int)
            summary[column] = int(values.sum())
    return summary


def _batch_warnings(flag_summary: Mapping[str, int]) -> list[str]:
    warnings: list[str] = []
    missing = int(flag_summary.get("pop_density_missing", 0))
    clipped = int(flag_summary.get("albedo_clipped", 0))
    if missing:
        warnings.append(
            f"{missing} row(s) contained the GHSL Pop_Density no-data sentinel (-200); "
            "it was replaced by missing and imputed by the saved pipeline."
        )
    if clipped:
        warnings.append(
            f"{clipped} row(s) had Albedo outside [0, 1]; values were clipped to the "
            "physical reflectance range by the saved pipeline."
        )
    return warnings


def _prediction_provenance(
    model: str,
    *,
    city_label: str | None = None,
    prediction_method: str,
) -> dict[str, Any]:
    provenance: Provenance = dynamic_prediction_provenance(
        str(model),
        city_label=city_label,
        prediction_method=prediction_method,
    )
    return provenance.to_dict()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def predict_single(
    city: str,
    values: Mapping[str, Any],
    *,
    model: str | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Call ``PredictionEngine.predict_single`` and return a structured envelope."""
    context = {"operation": "predict_single", "city": city if isinstance(city, str) else None, "model": model}
    try:
        engine = _get_engine(project_root, model=model)
        record = engine.predict_single(city, values, model=model)
        resolved_model = str(record.get("model", model or engine.recommended_model))
        warnings = _quality_warnings(record)
        return {
            "ok": True,
            "data": record,
            "error": None,
            "provenance": _prediction_provenance(
                resolved_model,
                city_label=str(record.get("City", city)),
                prediction_method="PredictionEngine.predict_single (saved pipeline; no retraining)",
            ),
            "warnings": warnings,
        }
    except Exception as exc:  # noqa: BLE001 - structured error boundary
        return _error_envelope(exc, operation="predict_single", context=context)


def predict_batch(
    frame: pd.DataFrame,
    *,
    model: str | None = None,
    city_column: str = "City",
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Call ``PredictionEngine.predict_batch`` without mutating ``frame``."""
    context = {
        "operation": "predict_batch",
        "model": model,
        "city_column": city_column,
        "rows": int(len(frame)) if isinstance(frame, pd.DataFrame) else None,
    }
    try:
        engine = _get_engine(project_root, model=model)
        call_frame = frame.copy(deep=True) if isinstance(frame, pd.DataFrame) else frame
        output = engine.predict_batch(call_frame, model=model, city_column=city_column)
        models = (
            [str(value) for value in pd.unique(output["model"])]
            if "model" in output.columns
            else ([engine.recommended_model] if model is None else [str(model)])
        )
        flags = _batch_flag_summary(output)
        data = {
            "frame": output,
            "row_count": int(len(output)),
            "models": models,
            "cities": output[city_column].astype(str).tolist()
            if city_column in output.columns
            else [],
            "flag_summary": flags,
        }
        provenance = [
            _prediction_provenance(
                resolved_model,
                prediction_method="PredictionEngine.predict_batch (saved pipeline; no retraining)",
            )
            for resolved_model in models
        ]
        return {
            "ok": True,
            "data": data,
            "error": None,
            "provenance": provenance[0] if len(provenance) == 1 else provenance,
            "warnings": _batch_warnings(flags),
        }
    except Exception as exc:  # noqa: BLE001 - structured error boundary
        return _error_envelope(exc, operation="predict_batch", context=context)


def compare_models(
    frame: pd.DataFrame,
    *,
    models: Iterable[str] | None = None,
    city_column: str = "City",
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Call ``PredictionEngine.compare_models`` and return stacked predictions."""
    context = {
        "operation": "compare_models",
        "models": list(models) if models is not None and not isinstance(models, (str, bytes)) else models,
        "city_column": city_column,
        "rows": int(len(frame)) if isinstance(frame, pd.DataFrame) else None,
    }
    try:
        engine = _get_engine(project_root)
        call_frame = frame.copy(deep=True) if isinstance(frame, pd.DataFrame) else frame
        output = engine.compare_models(call_frame, city_column=city_column, models=models)
        unique_models = (
            [str(value) for value in pd.unique(output["model"])]
            if "model" in output.columns
            else []
        )
        flags = _batch_flag_summary(output)
        data = {
            "frame": output,
            "row_count": int(len(output)),
            "models": unique_models,
            "flag_summary": flags,
        }
        provenance = [
            _prediction_provenance(
                resolved_model,
                prediction_method="PredictionEngine.compare_models (saved pipelines; no retraining)",
            )
            for resolved_model in unique_models
        ]
        return {
            "ok": True,
            "data": data,
            "error": None,
            "provenance": provenance,
            "warnings": _batch_warnings(flags),
        }
    except Exception as exc:  # noqa: BLE001 - structured error boundary
        return _error_envelope(exc, operation="compare_models", context=context)


def predict_city_mean(
    city: str,
    *,
    model: str | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Predict from the city's observed mean predictor row (no target input).

    Convenience wrapper for a future dynamic workflow: it takes only the seven
    predictor means from the integration table, never LST, and calls the saved
    ``PredictionEngine``.  It is still direct saved-pipeline inference, not OOF.
    """
    try:
        values = data_service.city_feature_values(city, project_root)
    except Exception as exc:  # noqa: BLE001 - structured error boundary
        return _error_envelope(
            exc,
            operation="predict_city_mean",
            context={"city": city, "model": model},
        )
    envelope = predict_single(city, values, model=model, project_root=project_root)
    if envelope.get("ok"):
        envelope["data"]["input_features"] = values
        envelope["data"]["input_source"] = (
            "Observed 30-city mean predictor row (City + seven predictors only; LST excluded)."
        )
    return envelope


def resolve_model(model: str | None, project_root: str | Path | None = None) -> str:
    """Resolve a model alias using the saved metadata selection rules."""
    return str(_get_engine(project_root).resolve_model(model))


def model_catalog(project_root: str | Path | None = None) -> dict[str, Any]:
    """Read-only catalog of saved models, metadata selection and provenance.

    Raises the underlying engine/service exception if metadata or models are
    unavailable; UI callers can catch ``PredictionError``/``DashboardServiceError``.
    """
    paths = _paths(project_root)
    engine = _get_engine(project_root)
    metadata = data_service.load_model_metadata(project_root)
    return {
        "project_root": str(paths.root),
        "recommended_model": str(engine.recommended_model),
        "available_models": list(engine.available_models),
        "best_validated_models": dict(engine.best_validated_models()),
        "explainable_models": list(EXPLAINABLE_MODEL_KEYS),
        "model_display_names": dict(MODEL_DISPLAY_NAMES),
        "model_files": {
            key: {
                "path": paths.asset_label(paths.model_path(key)),
                "exists": paths.model_path(key).is_file(),
            }
            for key in MODEL_FILENAMES
        },
        "metadata_path": paths.asset_label(paths.model_metadata_json),
        "selected_transfer_model": metadata.get("selected_transfer_model"),
        "random_best_model": metadata.get("random_best_model"),
        "features": list(MODEL_FEATURES),
        "seed": metadata.get("seed"),
        "cohort": {
            "in_sample_cities": len(metadata.get("group_split", {}).get("train_cities", [])),
            "unseen_cities": len(metadata.get("group_split", {}).get("test_cities", [])),
            "unseen_city_names": list(metadata.get("group_split", {}).get("test_cities", [])),
        },
        "ollama_enabled": False,
    }


__all__ = [
    "clear_prediction_engine_cache",
    "compare_models",
    "model_catalog",
    "predict_batch",
    "predict_city_mean",
    "predict_single",
    "resolve_model",
]
