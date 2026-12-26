"""Cached, read-only data access for the Urban Heat AI dashboard.

All loaders resolve paths from :mod:`dashboard.services.config`, read the
authoritative processed/exports artifacts, validate schema and cardinality,
and return defensive copies so callers cannot mutate the cached DataFrames.
The module never writes into the project, retrains a model, recomputes SHAP,
or reads target values as model predictors.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd
import streamlit as st

from .config import (
    DashboardServiceError,
    MODEL_FEATURES,
    MODEL_FILENAMES,
    PROJECT_PATHS,
    ProjectPaths,
    TARGET_COLUMN,
    build_project_paths,
    require_file,
)

# ---------------------------------------------------------------------------
# Constants / schema definitions
# ---------------------------------------------------------------------------
FEATURE_MEAN_COLUMNS: dict[str, str] = {
    "NDVI": "ndvi_mean",
    "NDBI": "ndbi_mean",
    "MNDWI": "mndwi_mean",
    "Albedo": "albedo_mean",
    "DEM": "dem_mean",
    "Pop_Density": "pop_density_mean",
    "Built_Fraction": "built_fraction_mean",
}

CITY_ML_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "n",
    "lst_mean",
    "lst_std",
    "pred_mean",
    "pred_std",
    "bias_c",
    "mae_c",
    "rmse_c",
    "r2_c",
    "resid_p05",
    "resid_p95",
    "ndvi_mean",
    "ndbi_mean",
    "mndwi_mean",
    "albedo_mean",
    "dem_mean",
    "pop_density_mean",
    "built_fraction_mean",
    "pop_missing_pct",
    "ne_name",
    "country",
    "iso3",
    "latitude",
    "longitude",
    "population",
    "match_candidates",
    "lst_anomaly",
    "model_seen_city",
    "driver_random",
    "driver_random_direction",
    "driver_random_share",
    "driver_random_mean_abs_shap",
    "driver_random_second",
    "driver_random_total_mean_abs_shap",
    "driver_transfer",
    "driver_transfer_direction",
    "driver_transfer_share",
    "driver_transfer_mean_abs_shap",
    "driver_transfer_second",
    "driver_transfer_total_mean_abs_shap",
    "driver_agreement",
    "dominant_feature",
    "dominant_direction",
    "dominant_share",
)

CITY_AGGREGATES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "n",
    "lst_mean",
    "lst_median",
    "lst_std",
    "lst_min",
    "lst_max",
    "ndvi_mean",
    "ndbi_mean",
    "mndwi_mean",
    "albedo_mean",
    "dem_mean",
    "pop_density_mean",
    "built_fraction_mean",
    "pop_missing_pct",
    "xgboost_oof_rmse",
    "xgboost_oof_bias",
    "random_forest_oof_rmse",
    "random_forest_oof_bias",
    "linear_oof_rmse",
    "linear_oof_bias",
    "lst_anomaly",
)

CITY_PREDICTIONS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "country",
    "iso3",
    "latitude",
    "longitude",
    "n",
    "model_seen_city",
    "lst_mean_c_observed",
    "pred_mean_oof_c",
    "pred_std_oof_c",
    "lst_std_c_observed",
    "bias_c",
    "abs_bias_c",
    "mae_c",
    "rmse_c",
    "r2_c",
    "resid_p05_c",
    "resid_p95_c",
    "driver_transfer",
    "driver_agreement",
    "driver_transfer_share",
    "bias_sign",
    "model_name",
    "evaluation",
    "bias_convention",
)

SAVED_PIPELINE_CHECK_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "direct_xgboost_group_citymean_c",
    "direct_xgboost_random_citymean_c",
    "oof_pred_mean_c",
    "observed_lst_mean_c",
    "direct_minus_oof_c",
    "use",
)

OOF_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "y_true",
    "pred_dummy",
    "pred_linear",
    "pred_random_forest",
    "pred_xgboost",
)

MODEL_COMPARISON_REQUIRED_COLUMNS: tuple[str, ...] = (
    "n",
    "rmse",
    "mae",
    "r2",
    "bias",
    "medae",
    "within_2c",
    "within_5c",
    "model",
    "fit_seconds",
)

FOLDS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "n",
    "rmse",
    "mae",
    "r2",
    "bias",
    "medae",
    "within_2c",
    "within_5c",
    "model",
    "fold",
    "test_cities",
)

GROUP_SUMMARY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "rmse_mean",
    "rmse_std",
    "mae_mean",
    "r2_mean",
    "bias_mean",
    "within_2c_mean",
    "within_5c_mean",
)

SHAP_LONG_REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "City",
    "feature",
    "mean_abs_shap",
    "mean_shap",
)

SHAP_GLOBAL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "feature",
    "mean_abs_shap",
    "mean_shap",
    "std_shap",
)

SHAP_MODEL_COMPARISON_REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "feature",
    "mean_abs_shap",
)

SHAP_LOCAL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "case",
    "city",
    "observed_lst_c",
    "predicted_lst_c",
    "error_c",
    "base_value_c",
    "top_positive_feature",
    "top_positive_shap",
    "top_negative_feature",
    "top_negative_shap",
)

EDA_CORRELATIONS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "feature",
    "pooled_pearson",
    "pooled_spearman",
    "within_city_pearson",
    "between_city_pearson",
    "n_pooled",
    "n_cities_between",
)

EDA_FEATURE_SUMMARY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "variable",
    "n",
    "missing",
    "mean",
    "std",
    "min",
    "p05",
    "median",
    "p95",
    "max",
)

CLEANED_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    TARGET_COLUMN,
    *MODEL_FEATURES,
    "Built_Fraction_ratio",
    "Pop_Density_missing",
    "LST_fill",
    "LST_below_zero",
    "Albedo_out_of_range",
    "is_exact_duplicate",
)

CITY_LOCATIONS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "ne_name",
    "country",
    "iso3",
    "latitude",
    "longitude",
    "population",
    "match_candidates",
)


class DataServiceError(DashboardServiceError):
    """Raised when a required export is missing or fails schema validation."""


# ---------------------------------------------------------------------------
# Internal cached readers (raw bytes/rows only; validation happens per call)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str: str) -> Any:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def clear_data_cache() -> None:
    """Clear cached CSV/JSON reads (used by synthetic-fixture tests)."""
    _read_csv_cached.clear()
    _read_json_cached.clear()


def _paths(project_root: str | Path | None = None) -> ProjectPaths:
    if project_root is None:
        return PROJECT_PATHS
    return build_project_paths(project_root)


def _check_columns(
    frame: pd.DataFrame,
    path: Path,
    description: str,
    required: Iterable[str],
) -> pd.DataFrame:
    if frame.columns.duplicated().any():
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()]))
        raise DataServiceError(
            f"{description} has duplicate column name(s) {duplicates}: {path}"
        )
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataServiceError(
            f"{description} is missing required column(s) {missing}: {path}"
        )
    return frame


def _load_csv(
    path: Path,
    description: str,
    required: Iterable[str],
    hint: str,
    *,
    validator: Callable[[pd.DataFrame, Path, str], None] | None = None,
) -> pd.DataFrame:
    require_file(path, hint=hint, description=description)
    try:
        frame = _read_csv_cached(str(path))
    except Exception as exc:  # pragma: no cover - corrupt file path
        raise DataServiceError(
            f"Could not read {description} at {path}: {exc}"
        ) from exc
    _check_columns(frame, path, description, required)
    if frame.empty:
        raise DataServiceError(f"{description} contains no rows: {path}")
    if validator is not None:
        validator(frame, path, description)
    return frame.copy(deep=True)


def _load_json(
    path: Path,
    description: str,
    hint: str,
    required_keys: Iterable[str] = (),
    *,
    validator: Callable[[dict[str, Any], Path, str], None] | None = None,
) -> dict[str, Any]:
    require_file(path, hint=hint, description=description)
    try:
        payload = _read_json_cached(str(path))
    except Exception as exc:  # pragma: no cover - corrupt file path
        raise DataServiceError(
            f"Could not parse {description} at {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise DataServiceError(
            f"{description} must contain a JSON object, got {type(payload).__name__}: {path}"
        )
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise DataServiceError(
            f"{description} is missing required key(s) {missing}: {path}"
        )
    if validator is not None:
        validator(payload, path, description)
    return copy.deepcopy(payload)


def _validate_30_cities(frame: pd.DataFrame, path: Path, description: str) -> None:
    cities = frame["City"].astype(str)
    if cities.isna().any() or (cities.str.strip() == "").any():
        raise DataServiceError(f"{description} contains empty City values: {path}")
    unique = int(cities.nunique())
    if len(frame) != 30 or unique != 30:
        raise DataServiceError(
            f"{description} must contain 30 rows with 30 unique cities; "
            f"found {len(frame)} rows / {unique} unique cities: {path}"
        )


def _validate_finite_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    path: Path,
    description: str,
) -> None:
    for column in columns:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not pd.Series(values).map(lambda v: abs(float(v)) < float("inf")).all():
            raise DataServiceError(
                f"{description} column {column!r} contains non-numeric/missing/infinite values: {path}"
            )


def _validate_cities(frame: pd.DataFrame, path: Path, description: str) -> None:
    _validate_30_cities(frame, path, description)
    _validate_finite_columns(
        frame,
        ("lst_mean", "pred_mean", "bias_c", "mae_c", "rmse_c", "latitude", "longitude"),
        path,
        description,
    )
    lat = pd.to_numeric(frame["latitude"])
    lon = pd.to_numeric(frame["longitude"])
    if not (lat.between(-90, 90).all() and lon.between(-180, 180).all()):
        raise DataServiceError(f"{description} has coordinates outside valid bounds: {path}")


def _validate_oof(frame: pd.DataFrame, path: Path, description: str) -> None:
    _validate_finite_columns(
        frame,
        ("y_true", "pred_dummy", "pred_linear", "pred_random_forest", "pred_xgboost"),
        path,
        description,
    )


def _validate_model_comparison(frame: pd.DataFrame, path: Path, description: str) -> None:
    required_models = {"dummy", "linear", "random_forest", "xgboost"}
    models = set(frame["model"].astype(str))
    if not required_models.issubset(models):
        raise DataServiceError(
            f"{description} is missing expected model rows {sorted(required_models - models)}: {path}"
        )
    _validate_finite_columns(
        frame, ("rmse", "mae", "r2", "bias", "within_2c", "within_5c"), path, description
    )


def _validate_folds(frame: pd.DataFrame, path: Path, description: str) -> None:
    _validate_finite_columns(
        frame, ("rmse", "mae", "r2", "bias", "within_2c", "within_5c"), path, description
    )
    if "fold" in frame.columns and frame["fold"].nunique() < 2:
        raise DataServiceError(f"{description} must contain multiple folds: {path}")


def _validate_group_summary(frame: pd.DataFrame, path: Path, description: str) -> None:
    _validate_finite_columns(
        frame,
        ("rmse_mean", "rmse_std", "mae_mean", "r2_mean", "bias_mean"),
        path,
        description,
    )


def _validate_shap_long(frame: pd.DataFrame, path: Path, description: str) -> None:
    if set(frame["model"].astype(str).unique()) != {"random", "transfer"}:
        raise DataServiceError(
            f"{description} must contain exactly the SHAP models 'random' and 'transfer': {path}"
        )
    features = set(frame["feature"].astype(str))
    unknown = sorted(features - set(MODEL_FEATURES))
    if unknown:
        raise DataServiceError(f"{description} contains unknown feature(s) {unknown}: {path}")
    expected_rows = 2 * 30 * len(MODEL_FEATURES)
    if len(frame) != expected_rows:
        raise DataServiceError(
            f"{description} has {len(frame)} rows; expected {expected_rows} "
            f"(2 models x 30 cities x {len(MODEL_FEATURES)} features): {path}"
        )
    duplicated = frame.duplicated(subset=["model", "City", "feature"]).any()
    if duplicated:
        raise DataServiceError(
            f"{description} has duplicate (model, City, feature) rows: {path}"
        )
    numeric = pd.to_numeric(frame["mean_abs_shap"], errors="coerce")
    if numeric.isna().any() or (numeric < 0).any():
        raise DataServiceError(
            f"{description} mean_abs_shap must be numeric and non-negative: {path}"
        )


def _validate_shap_global(frame: pd.DataFrame, path: Path, description: str) -> None:
    if set(frame["feature"].astype(str)) != set(MODEL_FEATURES):
        raise DataServiceError(
            f"{description} must contain the seven model features: {path}"
        )
    if len(frame) != len(MODEL_FEATURES):
        raise DataServiceError(
            f"{description} has {len(frame)} rows; expected {len(MODEL_FEATURES)}: {path}"
        )


def _validate_shap_model_comparison(frame: pd.DataFrame, path: Path, description: str) -> None:
    unknown = sorted(set(frame["feature"].astype(str)) - set(MODEL_FEATURES))
    if unknown:
        raise DataServiceError(f"{description} contains unknown feature(s) {unknown}: {path}")
    if set(frame["model"].astype(str)) != {"xgboost", "random_forest", "linear"}:
        raise DataServiceError(
            f"{description} must contain xgboost, random_forest and linear rows: {path}"
        )


def _validate_local_cases(frame: pd.DataFrame, path: Path, description: str) -> None:
    _validate_finite_columns(
        frame,
        ("observed_lst_c", "predicted_lst_c", "error_c", "base_value_c"),
        path,
        description,
    )


def _validate_cleaned(frame: pd.DataFrame, path: Path, description: str) -> None:
    # Missing values are expected in the cleaned research table: Pop_Density and
    # LST fill values are converted to NaN and preserved with audit flags.
    for column in (TARGET_COLUMN, *MODEL_FEATURES, "Built_Fraction_ratio"):
        if not pd.api.types.is_numeric_dtype(frame[column]):
            try:
                pd.to_numeric(frame[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise DataServiceError(
                    f"{description} column {column!r} must be numeric: {path}"
                ) from exc
    invalid_flags = [
        flag
        for flag in (
            "Pop_Density_missing",
            "LST_fill",
            "LST_below_zero",
            "Albedo_out_of_range",
            "is_exact_duplicate",
        )
        if not set(frame[flag].unique()).issubset({0, 1, False, True})
    ]
    if invalid_flags:
        raise DataServiceError(
            f"{description} flag column(s) must be 0/1 or boolean: {invalid_flags} ({path})"
        )


def _validate_feature_frame(frame: pd.DataFrame, description: str = "Feature frame") -> None:
    """Reject target leakage: the prediction feature frame never carries LST."""
    if TARGET_COLUMN in frame.columns:
        raise DataServiceError(
            f"{description} must not contain target column {TARGET_COLUMN!r}."
        )
    forbidden = [column for column in frame.columns if str(column).lower().startswith("lst")]
    if forbidden:
        raise DataServiceError(
            f"{description} must not contain target-like column(s) {forbidden}."
        )


# ---------------------------------------------------------------------------
# Asset loaders
# ---------------------------------------------------------------------------
def load_cities(project_root: str | Path | None = None) -> pd.DataFrame:
    """Authoritative 30-city integration table (``city_ml_integration.csv``)."""
    paths = _paths(project_root)
    frame = _load_csv(
        paths.city_ml_csv,
        "city integration table",
        CITY_ML_REQUIRED_COLUMNS,
        "python -m src.integration",
        validator=_validate_cities,
    )
    return frame.sort_values("City").reset_index(drop=True)


def load_city_aggregates(project_root: str | Path | None = None) -> pd.DataFrame:
    """Observed city-level aggregates with OOF error fields."""
    paths = _paths(project_root)
    return _load_csv(
        paths.city_aggregates_csv,
        "city aggregates table",
        CITY_AGGREGATES_REQUIRED_COLUMNS,
        "python -m src.modeling",
        validator=_validate_30_cities,
    )


def load_city_predictions(project_root: str | Path | None = None) -> pd.DataFrame:
    """Saved city-level OOF evaluation predictions (provenance: OOF evaluation)."""
    paths = _paths(project_root)
    return _load_csv(
        paths.city_predictions_csv,
        "city predictions evaluation table",
        CITY_PREDICTIONS_REQUIRED_COLUMNS,
        "python -m src.prediction_export",
        validator=_validate_30_cities,
    )


def load_city_residuals(project_root: str | Path | None = None) -> pd.DataFrame:
    """Saved city-level OOF residuals (alias view of evaluation errors)."""
    paths = _paths(project_root)
    return _load_csv(
        paths.city_residuals_csv,
        "city residuals evaluation table",
        (
            "City",
            "model_seen_city",
            "lst_mean_c_observed",
            "pred_mean_oof_c",
            "bias_c",
            "abs_bias_c",
            "mae_c",
            "rmse_c",
            "r2_c",
            "bias_sign",
        ),
        "python -m src.prediction_export",
        validator=_validate_30_cities,
    )


def load_saved_pipeline_check(project_root: str | Path | None = None) -> pd.DataFrame:
    """Saved reference-check artifact: direct saved-pipeline predictions vs OOF.

    The direct columns and OOF column are deliberately separate columns; the
    service never relabels one as the other.
    """
    paths = _paths(project_root)
    frame = _load_csv(
        paths.saved_pipeline_check_csv,
        "saved-pipeline city-mean reference check",
        SAVED_PIPELINE_CHECK_REQUIRED_COLUMNS,
        "python -m src.prediction_export",
        validator=_validate_30_cities,
    )
    _validate_finite_columns(
        frame,
        (
            "direct_xgboost_group_citymean_c",
            "direct_xgboost_random_citymean_c",
            "oof_pred_mean_c",
            "observed_lst_mean_c",
            "direct_minus_oof_c",
        ),
        paths.saved_pipeline_check_csv,
        "saved-pipeline city-mean reference check",
    )
    return frame


def load_oof(project_root: str | Path | None = None) -> pd.DataFrame:
    """Pixel-level GroupKFold out-of-fold predictions (85,573 rows)."""
    paths = _paths(project_root)
    return _load_csv(
        paths.oof_predictions_csv,
        "GroupKFold OOF predictions",
        OOF_REQUIRED_COLUMNS,
        "python -m src.modeling",
        validator=_validate_oof,
    )


def load_model_comparison(kind: str, project_root: str | Path | None = None) -> pd.DataFrame:
    """Saved model comparison metrics for ``random`` or ``group`` design."""
    if kind not in {"random", "group"}:
        raise DataServiceError(
            f"Unknown model comparison kind {kind!r}; expected 'random' or 'group'."
        )
    paths = _paths(project_root)
    path = paths.model_comparison_random_csv if kind == "random" else paths.model_comparison_group_csv
    return _load_csv(
        path,
        f"{kind} model comparison metrics",
        MODEL_COMPARISON_REQUIRED_COLUMNS,
        "python -m src.modeling",
        validator=_validate_model_comparison,
    )


def load_folds(project_root: str | Path | None = None) -> pd.DataFrame:
    """GroupKFold fold-by-model metric rows."""
    paths = _paths(project_root)
    return _load_csv(
        paths.group_folds_csv,
        "GroupKFold fold metrics",
        FOLDS_REQUIRED_COLUMNS,
        "python -m src.modeling",
        validator=_validate_folds,
    )


def load_group_summary(project_root: str | Path | None = None) -> pd.DataFrame:
    """GroupKFold summary metrics across the five folds."""
    paths = _paths(project_root)
    return _load_csv(
        paths.group_summary_csv,
        "GroupKFold summary metrics",
        GROUP_SUMMARY_REQUIRED_COLUMNS,
        "python -m src.modeling",
        validator=_validate_group_summary,
    )


def load_shap_long(project_root: str | Path | None = None) -> pd.DataFrame:
    """Static Phase 6/8 per-city SHAP archive (420 rows; not dynamic SHAP)."""
    paths = _paths(project_root)
    return _load_csv(
        paths.shap_long_csv,
        "static per-city SHAP archive",
        SHAP_LONG_REQUIRED_COLUMNS,
        "python -m src.integration",
        validator=_validate_shap_long,
    )


def load_shap_global(project_root: str | Path | None = None) -> pd.DataFrame:
    """Static Phase 6 global SHAP importance."""
    paths = _paths(project_root)
    return _load_csv(
        paths.shap_global_csv,
        "static global SHAP importance",
        SHAP_GLOBAL_REQUIRED_COLUMNS,
        "python -m src.explainability",
        validator=_validate_shap_global,
    )


def load_shap_model_comparison(project_root: str | Path | None = None) -> pd.DataFrame:
    """Static Phase 6 SHAP comparison across xgboost, random forest and linear."""
    paths = _paths(project_root)
    return _load_csv(
        paths.shap_model_comparison_csv,
        "static SHAP model comparison",
        SHAP_MODEL_COMPARISON_REQUIRED_COLUMNS,
        "python -m src.explainability",
        validator=_validate_shap_model_comparison,
    )


def load_local_cases(project_root: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Static local SHAP cases and the fixed unseen-city case table."""
    paths = _paths(project_root)
    local_cases = _load_csv(
        paths.shap_local_cases_csv,
        "static local SHAP cases",
        SHAP_LOCAL_REQUIRED_COLUMNS,
        "python -m src.explainability",
        validator=_validate_local_cases,
    )
    unseen_case = _load_csv(
        paths.shap_local_unseen_csv,
        "static unseen-city SHAP case",
        SHAP_LOCAL_REQUIRED_COLUMNS,
        "python -m src.explainability",
        validator=_validate_local_cases,
    )
    return local_cases, unseen_case


def load_eda_correlations(project_root: str | Path | None = None) -> pd.DataFrame:
    """Static Phase 4 pooled/within/between correlation table."""
    paths = _paths(project_root)
    return _load_csv(
        paths.eda_correlations_csv,
        "EDA correlation table",
        EDA_CORRELATIONS_REQUIRED_COLUMNS,
        "python -m src.eda",
    )


def load_eda_feature_summary(project_root: str | Path | None = None) -> pd.DataFrame:
    """Static Phase 4 feature summary table."""
    paths = _paths(project_root)
    return _load_csv(
        paths.eda_feature_summary_csv,
        "EDA feature summary table",
        EDA_FEATURE_SUMMARY_REQUIRED_COLUMNS,
        "python -m src.eda",
    )


def load_cleaned_data(project_root: str | Path | None = None) -> pd.DataFrame:
    """Authoritative cleaned research table (``Data/processed``; not root CSVs)."""
    paths = _paths(project_root)
    return _load_csv(
        paths.cleaned_csv,
        "cleaned dataset",
        CLEANED_REQUIRED_COLUMNS,
        "python -m src.data_quality",
        validator=_validate_cleaned,
    )


def load_city_locations(project_root: str | Path | None = None) -> pd.DataFrame:
    """30-city matched Natural Earth location table from ``Data/spatial``."""
    paths = _paths(project_root)
    frame = _load_csv(
        paths.city_locations_csv,
        "city locations table",
        CITY_LOCATIONS_REQUIRED_COLUMNS,
        "python -m src.geospatial",
        validator=_validate_30_cities,
    )
    _validate_finite_columns(
        frame, ("latitude", "longitude"), paths.city_locations_csv, "city locations table"
    )
    return frame


def load_geojson(project_root: str | Path | None = None) -> dict[str, Any]:
    """Read-only city GeoJSON (30 city points, EPSG:4326/CRS84)."""
    paths = _paths(project_root)
    payload = _load_json(
        paths.geojson,
        "city GeoJSON",
        "python -m src.integration",
        required_keys=("type", "features"),
    )
    features = payload.get("features")
    if payload.get("type") != "FeatureCollection" or not isinstance(features, list):
        raise DataServiceError(f"City GeoJSON must be a FeatureCollection: {paths.geojson}")
    if len(features) != 30:
        raise DataServiceError(
            f"City GeoJSON must contain 30 city features; found {len(features)}: {paths.geojson}"
        )
    seen: set[str] = set()
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            raise DataServiceError(f"GeoJSON feature {index} is not an object: {paths.geojson}")
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            raise DataServiceError(
                f"GeoJSON feature {index} must be a city Point; found {geometry.get('type')!r}: {paths.geojson}"
            )
        coordinates = geometry.get("coordinates")
        if (
            not isinstance(coordinates, list)
            or len(coordinates) != 2
            or not all(isinstance(value, (int, float)) for value in coordinates)
        ):
            raise DataServiceError(
                f"GeoJSON feature {index} has invalid Point coordinates: {paths.geojson}"
            )
        properties = feature.get("properties") or {}
        city = properties.get("City")
        if not isinstance(city, str) or not city.strip():
            raise DataServiceError(
                f"GeoJSON feature {index} is missing City property: {paths.geojson}"
            )
        if city in seen:
            raise DataServiceError(f"GeoJSON has duplicate City {city!r}: {paths.geojson}")
        seen.add(city)
    return payload


# ---------------------------------------------------------------------------
# Metadata JSON loaders
# ---------------------------------------------------------------------------
def load_integration_metadata(project_root: str | Path | None = None) -> dict[str, Any]:
    paths = _paths(project_root)
    return _load_json(
        paths.integration_metadata_json,
        "integration metadata",
        "python -m src.integration",
        required_keys=(
            "rows",
            "cities",
            "calibration",
            "moran",
            "shap_base_value_c",
            "additivity_max_error_c",
            "driver_agreement_count",
            "qgis_project",
        ),
    )


def load_model_metadata(project_root: str | Path | None = None) -> dict[str, Any]:
    paths = _paths(project_root)
    return _load_json(
        paths.model_metadata_json,
        "model metadata",
        "python -m src.modeling",
        required_keys=(
            "seed",
            "rows",
            "cities",
            "features",
            "target",
            "random_split",
            "group_split",
            "selected_transfer_model",
            "transfer_group_cv_rmse_mean",
            "transfer_group_cv_rmse_std",
            "models_saved",
        ),
    )


def load_shap_metadata(project_root: str | Path | None = None) -> dict[str, Any]:
    paths = _paths(project_root)
    return _load_json(
        paths.shap_metadata_json,
        "SHAP metadata",
        "python -m src.explainability",
        required_keys=(
            "global_sample_rows",
            "comparison_sample_rows",
            "seed",
            "base_value_c",
            "additivity_max_error_c",
            "xgb_rf_rank_correlation",
        ),
    )


def load_prediction_summary(project_root: str | Path | None = None) -> dict[str, Any]:
    paths = _paths(project_root)
    return _load_json(
        paths.prediction_summary_json,
        "prediction summary metadata",
        "python -m src.prediction_export",
        required_keys=(
            "n_cities",
            "target",
            "model_seen_cities",
            "model_unseen_cities",
            "primary_prediction_source",
            "sign_convention",
            "pipeline_verification",
        ),
    )


def load_gis_validation_report(project_root: str | Path | None = None) -> dict[str, Any]:
    paths = _paths(project_root)
    return _load_json(
        paths.gis_validation_report_json,
        "GIS validation report",
        "python -m src.gis_validation",
        required_keys=("ok", "total_checks", "passed", "failed"),
    )


# ---------------------------------------------------------------------------
# City helpers / target-leakage-safe feature inputs
# ---------------------------------------------------------------------------
def city_row(city: str, project_root: str | Path | None = None) -> pd.Series:
    """Return the authoritative integration row for ``city``."""
    cities = load_cities(project_root)
    match = cities.loc[cities["City"] == city]
    if match.empty:
        raise DataServiceError(f"Unknown city: {city!r}")
    return match.iloc[0].copy()


def city_shap(
    city: str, model: str, project_root: str | Path | None = None
) -> pd.DataFrame:
    """Static per-city SHAP rows for ``model`` ('transfer' or 'random')."""
    long = load_shap_long(project_root)
    subset = long.loc[(long["City"] == city) & (long["model"] == model)]
    if subset.empty:
        raise DataServiceError(f"No static SHAP rows for {city!r} / {model!r}")
    return subset.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def load_city_features(project_root: str | Path | None = None) -> pd.DataFrame:
    """City-level predictor frame only: ``City`` + the seven model predictors.

    Values are the observed city means from the authoritative integration
    table, renamed to raw predictor names. The LST target is excluded so this
    frame can safely seed direct saved-pipeline inference without leakage.
    """
    cities = load_cities(project_root)
    frame = cities[["City", *FEATURE_MEAN_COLUMNS.values()]].copy()
    frame = frame.rename(columns={v: k for k, v in FEATURE_MEAN_COLUMNS.items()})
    frame = frame[["City", *MODEL_FEATURES]]
    _validate_feature_frame(frame, "City feature input")
    return frame.reset_index(drop=True)


def city_feature_values(
    city: str, project_root: str | Path | None = None
) -> dict[str, float]:
    """Return the seven predictor means for ``city`` as a plain mapping."""
    features = load_city_features(project_root)
    match = features.loc[features["City"] == city]
    if match.empty:
        raise DataServiceError(f"Unknown city for feature input: {city!r}")
    row = match.iloc[0]
    values: dict[str, float] = {}
    for feature in MODEL_FEATURES:
        value = pd.to_numeric(row[feature], errors="coerce")
        if pd.isna(value):
            raise DataServiceError(
                f"City {city!r} has a missing predictor value for {feature!r}."
            )
        values[feature] = float(value)
    _validate_feature_frame(pd.DataFrame([{"City": city, **values}]))
    return values


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
def _required_assets(paths: ProjectPaths) -> list[tuple[str, Path, str]]:
    assets: list[tuple[str, Path, str]] = [
        ("city integration table", paths.city_ml_csv, "python -m src.integration"),
        ("city aggregates table", paths.city_aggregates_csv, "python -m src.modeling"),
        ("city predictions table", paths.city_predictions_csv, "python -m src.prediction_export"),
        ("saved-pipeline reference check", paths.saved_pipeline_check_csv, "python -m src.prediction_export"),
        ("static SHAP archive", paths.shap_long_csv, "python -m src.integration"),
        ("integration metadata", paths.integration_metadata_json, "python -m src.integration"),
        ("model metadata", paths.model_metadata_json, "python -m src.modeling"),
        ("SHAP metadata", paths.shap_metadata_json, "python -m src.explainability"),
        ("GroupKFold OOF predictions", paths.oof_predictions_csv, "python -m src.modeling"),
        ("GroupKFold folds", paths.group_folds_csv, "python -m src.modeling"),
        ("GroupKFold summary", paths.group_summary_csv, "python -m src.modeling"),
        ("city GeoJSON", paths.geojson, "python -m src.integration"),
        ("cleaned dataset", paths.cleaned_csv, "python -m src.data_quality"),
    ]
    for model_key, filename in MODEL_FILENAMES.items():
        assets.append(
            (
                f"saved model '{model_key}'",
                paths.models_dir / filename,
                "python -m src.modeling",
            )
        )
    # GIS assets are needed for GIS Explorer downloads/loaders; keep them in
    # the preflight so the page fails clearly if they are absent.
    assets.extend(
        [
            ("city GeoPackage", paths.cities_gpkg, "rebuild the Phase 9 GIS packaging step"),
            ("prediction GeoPackage", paths.predictions_gpkg, "python -m src.prediction_export"),
            ("spatial analysis GeoPackage", paths.spatial_analysis_gpkg, "python -m src.spatial_analysis"),
        ]
    )
    return assets


def preflight(project_root: str | Path | None = None) -> list[str]:
    """Return human-readable problems; an empty list means ready to render."""
    paths = _paths(project_root)
    problems: list[str] = []
    missing = False
    for description, path, hint in _required_assets(paths):
        if not path.is_file():
            missing = True
            problems.append(
                f"Missing `{paths.asset_label(path)}` ({description}) - run `{hint}`."
            )
    if missing:
        return problems

    try:
        cities = load_cities(project_root)
        long = load_shap_long(project_root)
        if set(cities["City"]) != set(long["City"]):
            problems.append("City names differ between the integration and static SHAP tables.")
        saved = load_saved_pipeline_check(project_root)
        if set(cities["City"]) != set(saved["City"]):
            problems.append("City names differ between the integration and saved-pipeline reference tables.")
        geojson = load_geojson(project_root)
        geojson_cities = {feature["properties"]["City"] for feature in geojson["features"]}
        if set(cities["City"]) != geojson_cities:
            problems.append("City names differ between the integration table and city GeoJSON.")
        model_meta = load_model_metadata(project_root)
        if set(model_meta.get("features", [])) != set(MODEL_FEATURES):
            problems.append("Model metadata feature list differs from the seven registered predictors.")
        if model_meta.get("target") != TARGET_COLUMN:
            problems.append(f"Model metadata target is not {TARGET_COLUMN!r}.")
        # Validate remaining metadata/tables so schema drift fails loudly.
        load_city_aggregates(project_root)
        load_city_predictions(project_root)
        load_integration_metadata(project_root)
        load_shap_metadata(project_root)
        load_model_comparison("random", project_root)
        load_model_comparison("group", project_root)
        load_folds(project_root)
        load_group_summary(project_root)
    except DashboardServiceError as exc:
        problems.append(str(exc))
    return problems


__all__ = [
    "CITY_AGGREGATES_REQUIRED_COLUMNS",
    "CITY_LOCATIONS_REQUIRED_COLUMNS",
    "CITY_ML_REQUIRED_COLUMNS",
    "CITY_PREDICTIONS_REQUIRED_COLUMNS",
    "CLEANED_REQUIRED_COLUMNS",
    "DataServiceError",
    "EDA_CORRELATIONS_REQUIRED_COLUMNS",
    "EDA_FEATURE_SUMMARY_REQUIRED_COLUMNS",
    "FEATURE_MEAN_COLUMNS",
    "FOLDS_REQUIRED_COLUMNS",
    "GROUP_SUMMARY_REQUIRED_COLUMNS",
    "MODEL_COMPARISON_REQUIRED_COLUMNS",
    "OOF_REQUIRED_COLUMNS",
    "SAVED_PIPELINE_CHECK_REQUIRED_COLUMNS",
    "SHAP_GLOBAL_REQUIRED_COLUMNS",
    "SHAP_LOCAL_REQUIRED_COLUMNS",
    "SHAP_LONG_REQUIRED_COLUMNS",
    "SHAP_MODEL_COMPARISON_REQUIRED_COLUMNS",
    "city_feature_values",
    "city_row",
    "city_shap",
    "clear_data_cache",
    "load_cities",
    "load_city_aggregates",
    "load_city_features",
    "load_city_locations",
    "load_city_predictions",
    "load_city_residuals",
    "load_cleaned_data",
    "load_eda_correlations",
    "load_eda_feature_summary",
    "load_folds",
    "load_geojson",
    "load_gis_validation_report",
    "load_group_summary",
    "load_integration_metadata",
    "load_local_cases",
    "load_model_comparison",
    "load_model_metadata",
    "load_oof",
    "load_prediction_summary",
    "load_saved_pipeline_check",
    "load_shap_global",
    "load_shap_long",
    "load_shap_metadata",
    "load_shap_model_comparison",
    "preflight",
]
