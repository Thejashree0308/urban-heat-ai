"""Backward-compatible configuration facade over ``dashboard.services``.

Existing pages/components import ``dashboard.components.config``.  Phase 10.5B
keeps that import path stable while delegating every path, feature unit,
model label and page-registry entry to the shared service layer:

* paths resolve robustly on Windows (``Data`` vs ``data`` case matching) and
  include the final QGIS project ``qgis/projects/urban_heat_final.qgz``;
* predictor units come from the authoritative unit registry instead of stale
  "source units" placeholders;
* footer/navigation wording describes the Phase 10.5B foundation accurately.
"""

from __future__ import annotations

from dashboard.services import config as _service_config
from dashboard.services import provenance as _provenance
from dashboard.services import units as _units

# ---------------------------------------------------------------------------
# Project paths (read-only; resolved once by the service layer)
# ---------------------------------------------------------------------------
PROJECT_ROOT = _service_config.PROJECT_ROOT
PROJECT_PATHS = _service_config.PROJECT_PATHS

DATA_DIR = _service_config.DATA_DIR
PROCESSED_DIR = _service_config.PROCESSED_DIR
RAW_DIR = _service_config.RAW_DIR
MODELS_DIR = _service_config.MODELS_DIR
OUTPUTS_DIR = _service_config.OUTPUTS_DIR
ML_DIR = _service_config.ML_DIR
PREDICTIONS_DIR = _service_config.PREDICTIONS_DIR
GIS_DIR = _service_config.GIS_DIR
SPATIAL_ANALYSIS_DIR = _service_config.SPATIAL_ANALYSIS_DIR
MAPS_DIR = _service_config.MAPS_DIR
FIGURES_DIR = _service_config.FIGURES_DIR
REPORTS_DIR = _service_config.REPORTS_DIR
QGIS_DIR = _service_config.QGIS_DIR

CITIES_CSV = _service_config.CITIES_CSV
CITY_AGGREGATES_CSV = _service_config.CITY_AGGREGATES_CSV
CITY_PREDICTIONS_CSV = _service_config.CITY_PREDICTIONS_CSV
SAVED_PIPELINE_CHECK_CSV = _service_config.SAVED_PIPELINE_CHECK_CSV
CLEANED_CSV = _service_config.CLEANED_CSV
PROCESSED_30_CITIES_CSV = _service_config.PROCESSED_30_CITIES_CSV
CITY_LOCATIONS_CSV = _service_config.CITY_LOCATIONS_CSV
SHAP_LONG_CSV = _service_config.SHAP_LONG_CSV
SHAP_GLOBAL_CSV = _service_config.SHAP_GLOBAL_CSV
SHAP_MODEL_CSV = _service_config.SHAP_MODEL_CSV
SHAP_LOCAL_CSV = _service_config.SHAP_LOCAL_CSV
SHAP_UNSEEN_CSV = _service_config.SHAP_UNSEEN_CSV
INTEGRATION_METADATA = _service_config.INTEGRATION_METADATA
MODEL_METADATA = _service_config.MODEL_METADATA
SHAP_METADATA = _service_config.SHAP_METADATA
PREDICTION_SUMMARY = _service_config.PREDICTION_SUMMARY
OOF_CSV = _service_config.OOF_CSV
MODEL_RANDOM_CSV = _service_config.MODEL_RANDOM_CSV
MODEL_GROUP_CSV = _service_config.MODEL_GROUP_CSV
FOLDS_CSV = _service_config.FOLDS_CSV
GROUP_SUMMARY_CSV = _service_config.GROUP_SUMMARY_CSV
EDA_CORRELATIONS_CSV = _service_config.EDA_CORRELATIONS_CSV
EDA_FEATURE_SUMMARY_CSV = _service_config.EDA_FEATURE_SUMMARY_CSV

GEOJSON = _service_config.GEOJSON
GPKG = _service_config.GPKG
QGIS_PROJECT = _service_config.QGIS_PROJECT
CITIES_GPKG = _service_config.CITIES_GPKG
PREDICTIONS_GPKG = _service_config.PREDICTIONS_GPKG
SPATIAL_ANALYSIS_GPKG = _service_config.SPATIAL_ANALYSIS_GPKG
GIS_VALIDATION_REPORT = _service_config.GIS_VALIDATION_REPORT

INTEGRATION_REPORT = _service_config.INTEGRATION_REPORT
ML_REPORT = _service_config.ML_REPORT
XAI_REPORT = _service_config.XAI_REPORT
GIS_REPORT = _service_config.GIS_REPORT
GIS_FINAL_REPORT = _service_config.GIS_FINAL_REPORT
FIGURES = dict(_service_config.FIGURES)

# ---------------------------------------------------------------------------
# Feature units / labels
# ---------------------------------------------------------------------------
FEATURES = list(_service_config.MODEL_FEATURES)
FEATURE_INFO = {
    feature: dict(info) for feature, info in _units.FEATURE_INFO.items()
}
FEATURE_UNITS = dict(_units.FEATURE_UNITS)
MODEL_LABELS = {
    "dummy": "Dummy (mean)",
    "linear": "Linear regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}
MODEL_DISPLAY_NAMES = dict(_provenance.MODEL_DISPLAY_NAMES)

DRIVER_COLORS = {
    "NDBI": "#d95f02",
    "MNDWI": "#1b9e77",
    "DEM": "#7570b3",
    "Albedo": "#e7298a",
    "NDVI": "#66a61e",
    "Built_Fraction": "#e6ab02",
    "Pop_Density": "#666666",
}

# Unseen-city notes used for contextual callouts. Only well-supported facts.
CITY_NOTES = {
    "London": (
        "Largest error in the project. Mean LST is about 5 °C, far below every "
        "other city, which points to cloud contamination in the Landsat "
        "composite. The model predicts about 34 °C, so the +28.8 °C bias is a "
        "data problem, not a model insight."
    ),
    "Seoul": (
        "Smallest sample in the dataset (410 pixels versus about 3,000 for most "
        "cities), so its city-level metrics are the least stable."
    ),
    "Moscow": (
        "Held out from the transfer model. The model over-predicts its cold "
        "winter surface by about 10 °C, making it the hardest unseen-city case."
    ),
    "Riyadh": (
        "Hottest city in the dataset (about 52.6 °C mean LST) and unseen by the "
        "transfer model. The model under-predicts it by about 6.7 °C."
    ),
    "Tokyo": (
        "Hot, humid city with high within-city spread. The transfer model "
        "under-predicts its mean by about 12.9 °C."
    ),
    "Berlin": (
        "Cold-season surface observations pull the mean down to about 19.5 °C; "
        "the model over-predicts by about 6.6 °C."
    ),
    "Dubai": (
        "Hot arid city, unseen by the transfer model. The model under-predicts "
        "the mean by about 8.8 °C."
    ),
    "Delhi": (
        "DEM is the dominant transfer-model feature here, unlike the NDBI-led "
        "pattern in most cities."
    ),
    "Jakarta": (
        "Unseen tropical city. It contains the hottest individual pixel in the "
        "cleaned data (about 71.8 °C)."
    ),
}

BEST_TRANSFER = "XGBoost"
BEST_TRANSFER_RMSE = 9.16
BEST_TRANSFER_STD = 2.83
RANDOM_BEST = "Random forest"
RANDOM_BEST_RMSE = 6.68
CITY_MEAN_MAE = 5.48
CITY_MEAN_R = 0.60
DRIVER_AGREEMENT = 26

APP_TITLE = "Urban Heat AI"
APP_SUBTITLE = (
    "An explainable ML and GIS framework for land surface temperature across "
    "30 global cities"
)
FOOTER = (
    "Urban Heat AI - read-only dashboard foundation (Phase 10.5B) - "
    "Phase 3-8 static exports + thin read-only service adapters - seed 42 - "
    "LST is land surface temperature, not air temperature - Ollama disabled "
    "(deterministic explanations only)."
)

# ---------------------------------------------------------------------------
# Navigation registry facade
# ---------------------------------------------------------------------------
PAGES = list(_service_config.PAGES)
PAGE_TITLES = tuple(_service_config.PAGE_TITLES)
page_spec = _service_config.page_spec
build_project_paths = _service_config.build_project_paths
require_file = _service_config.require_file
