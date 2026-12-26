"""Backward-compatible cached data facade over ``dashboard.services.data_service``.

Legacy pages import ``dashboard.components.data``.  Phase 10.5B keeps that
surface intact while delegating every read, path resolution and schema check to
the shared service layer.  The only local responsibility is translating service
exceptions to the historic ``DashboardDataError`` type.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from dashboard.services import data_service as _ds
from dashboard.services.config import DashboardServiceError


class DashboardDataError(RuntimeError):
    """Raised when a required export is missing or malformed."""


class _LegacyErrors:
    """Context helper translating service errors to ``DashboardDataError``."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None and isinstance(exc, DashboardServiceError):
            raise DashboardDataError(str(exc)) from exc
        return False


def clear_cache() -> None:
    """Clear the shared read-only data cache (used by tests)."""
    _ds.clear_data_cache()


def load_cities(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_cities(project_root)


def load_city_aggregates(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_city_aggregates(project_root)


def load_city_predictions(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_city_predictions(project_root)


def load_city_residuals(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_city_residuals(project_root)


def load_saved_pipeline_check(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_saved_pipeline_check(project_root)


def load_shap_long(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_shap_long(project_root)


def load_integration_metadata(project_root: str | Path | None = None) -> dict[str, Any]:
    with _LegacyErrors():
        return _ds.load_integration_metadata(project_root)


def load_model_metadata(project_root: str | Path | None = None) -> dict[str, Any]:
    with _LegacyErrors():
        return _ds.load_model_metadata(project_root)


def load_shap_metadata(project_root: str | Path | None = None) -> dict[str, Any]:
    with _LegacyErrors():
        return _ds.load_shap_metadata(project_root)


def load_prediction_summary(project_root: str | Path | None = None) -> dict[str, Any]:
    with _LegacyErrors():
        return _ds.load_prediction_summary(project_root)


def load_oof(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_oof(project_root)


def load_model_comparison(kind: str, project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_model_comparison(kind, project_root)


def load_folds(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_folds(project_root)


def load_group_summary(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_group_summary(project_root)


def load_shap_global(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_shap_global(project_root)


def load_shap_model_comparison(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_shap_model_comparison(project_root)


def load_local_cases(
    project_root: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    with _LegacyErrors():
        return _ds.load_local_cases(project_root)


def load_eda_correlations(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_eda_correlations(project_root)


def load_eda_feature_summary(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_eda_feature_summary(project_root)


def load_cleaned_data(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_cleaned_data(project_root)


def load_city_locations(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_city_locations(project_root)


def load_city_features(project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.load_city_features(project_root)


def load_geojson(project_root: str | Path | None = None) -> dict[str, Any]:
    with _LegacyErrors():
        return _ds.load_geojson(project_root)


def preflight(project_root: str | Path | None = None) -> list[str]:
    """Return human-readable problems; an empty list means ready to render."""
    with _LegacyErrors():
        return _ds.preflight(project_root)


def city_row(city: str, project_root: str | Path | None = None) -> pd.Series:
    with _LegacyErrors():
        return _ds.city_row(city, project_root)


def city_shap(city: str, model: str, project_root: str | Path | None = None) -> pd.DataFrame:
    with _LegacyErrors():
        return _ds.city_shap(city, model, project_root)
