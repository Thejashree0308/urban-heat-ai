"""Canonical configuration, path resolution, and page registry.

Phase 10.5B foundation.  This module has no Streamlit or engine imports so it
can be used from pages, services, tests, and offline scripts alike.

Paths are resolved from the repository root and are tolerant of Windows
case-insensitivity and case mismatches between ``Data`` and ``data``.  All
paths remain read-only: nothing in this package writes into the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class DashboardServiceError(RuntimeError):
    """Base error for all dashboard service-layer failures."""


class PathResolutionError(DashboardServiceError):
    """Raised when a path cannot be resolved safely within the project root."""


class MissingAssetError(DashboardServiceError):
    """Raised when a required read-only project file is missing."""

    def __init__(
        self,
        message: str,
        *,
        path: Path | str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.path = Path(path) if path is not None else None
        self.hint = hint


# ---------------------------------------------------------------------------
# Model schema / saved pipelines (read-only references)
# ---------------------------------------------------------------------------
TARGET_COLUMN = "LST"
MODEL_FEATURES: tuple[str, ...] = (
    "NDVI",
    "NDBI",
    "MNDWI",
    "Albedo",
    "DEM",
    "Pop_Density",
    "Built_Fraction",
)

# Saved pipeline keys and their joblib filenames.  Prediction/SHAP validation
# and model selection remain the authority of src.prediction_engine; this map
# is only used for path checks, user-facing labels, and tests.
MODEL_FILENAMES: dict[str, str] = {
    "dummy_random": "dummy_random.joblib",
    "linear_random": "linear_random.joblib",
    "random_forest_random": "random_forest_random.joblib",
    "xgboost_random": "xgboost_random.joblib",
    "xgboost_group": "xgboost_group.joblib",
}

# Models that ShapInferenceEngine can explain (dummy baseline is excluded).
EXPLAINABLE_MODEL_KEYS: tuple[str, ...] = (
    "linear_random",
    "random_forest_random",
    "xgboost_group",
    "xgboost_random",
)

# Saved reference cohort used by AIInsightsEngine (relative context only).
DEFAULT_REFERENCE_FILENAME = "saved_pipeline_citymean_check.csv"
DEFAULT_REFERENCE_COLUMN = "direct_xgboost_group_citymean_c"
DEFAULT_REFERENCE_MODEL = "xgboost_group"
DEFAULT_REFERENCE_LABEL = "30-city saved-pipeline reference cohort"
DEFAULT_REFERENCE_IN_SAMPLE_CITIES = 24
DEFAULT_REFERENCE_UNSEEN_CITIES = 6


# ---------------------------------------------------------------------------
# Case-tolerant path helpers
# ---------------------------------------------------------------------------
def resolve_case_insensitive(root: str | Path, *parts: str | Path) -> Path:
    """Resolve ``parts`` below ``root`` with case-insensitive segment matching.

    Exact spelling is preferred.  When an exact entry does not exist, a
    case-insensitive match in the parent directory is used (for example
    ``Data`` resolves to an existing ``data`` directory on case-sensitive
    filesystems, and vice versa).  Missing trailing segments are returned as
    the canonical requested path so callers can emit a useful error.
    """
    current = Path(root).expanduser()
    for raw_part in parts:
        part_path = Path(raw_part)
        if part_path.is_absolute():
            raise PathResolutionError(
                f"Path segment must be relative to the project root: {raw_part!r}"
            )
        for part in part_path.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise PathResolutionError(
                    f"Path must stay inside the project root: {'/'.join(map(str, parts))!r}"
                )
            direct = current / part
            if current.is_dir():
                try:
                    entries = list(current.iterdir())
                except OSError:
                    entries = []
                exact = next((entry for entry in entries if entry.name == part), None)
                if exact is not None:
                    current = exact
                    continue
                matches = sorted(
                    (entry for entry in entries if entry.name.casefold() == part.casefold()),
                    key=lambda entry: entry.name,
                )
                if len(matches) == 1:
                    current = matches[0]
                    continue
                if len(matches) > 1:
                    names = ", ".join(entry.name for entry in matches)
                    raise PathResolutionError(
                        f"Ambiguous case-insensitive path segment {part!r} under "
                        f"{current}: {names}"
                    )
            current = direct
    return current


def resolve_project_path(project_root: str | Path, relative: str | Path) -> Path:
    """Resolve a relative path inside an existing project root."""
    root = Path(project_root).expanduser()
    if not root.exists():
        raise PathResolutionError(f"Project root does not exist: {root}")
    return resolve_case_insensitive(root, relative)


def require_file(
    path: str | Path,
    *,
    hint: str | None = None,
    description: str | None = None,
) -> Path:
    """Return ``path`` if it is an existing file, else raise MissingAssetError."""
    target = Path(path)
    if not target.is_file():
        label = description or "Required file"
        message = f"{label} not found: {target}"
        if hint:
            message += f"\nRemediation: {hint}"
        raise MissingAssetError(message, path=target, hint=hint)
    return target


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProjectPaths:
    """All read-only asset locations for one project root."""

    root: Path

    # source data (canonical Data directory; root duplicate CSVs are ignored)
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    spatial_data_dir: Path
    cleaned_csv: Path
    processed_30_cities_csv: Path
    city_locations_csv: Path

    # models
    models_dir: Path

    # outputs
    outputs_dir: Path
    ml_dir: Path
    predictions_dir: Path
    gis_dir: Path
    spatial_analysis_dir: Path
    maps_dir: Path
    figures_dir: Path
    reports_dir: Path

    # static tables / metrics / metadata
    city_ml_csv: Path
    city_aggregates_csv: Path
    city_predictions_csv: Path
    city_residuals_csv: Path
    saved_pipeline_check_csv: Path
    oof_predictions_csv: Path
    model_comparison_random_csv: Path
    model_comparison_group_csv: Path
    group_folds_csv: Path
    group_summary_csv: Path
    shap_long_csv: Path
    shap_global_csv: Path
    shap_model_comparison_csv: Path
    shap_local_cases_csv: Path
    shap_local_unseen_csv: Path
    eda_correlations_csv: Path
    eda_feature_summary_csv: Path
    model_metadata_json: Path
    shap_metadata_json: Path
    integration_metadata_json: Path
    prediction_summary_json: Path
    gis_validation_report_json: Path

    # GIS / QGIS
    geojson: Path
    cities_gpkg: Path
    predictions_gpkg: Path
    spatial_analysis_gpkg: Path
    legacy_qgis_city_gpkg: Path
    qgis_dir: Path
    qgis_layers_dir: Path
    qgis_projects_dir: Path
    qgis_project: Path

    # reports and figures
    ml_report: Path
    xai_report: Path
    integration_report: Path
    geospatial_report: Path
    gis_final_report: Path
    data_quality_report: Path
    eda_report: Path
    figures: dict[str, Path] = field(default_factory=dict)

    def model_path(self, model_key: str) -> Path:
        filename = MODEL_FILENAMES.get(model_key, f"{model_key}.joblib")
        return self.models_dir / filename

    @property
    def raw_city_glob(self) -> str:
        return "City_*.csv"

    def asset_label(self, path: str | Path) -> str:
        """Return a project-relative POSIX path when possible."""
        target = Path(path)
        try:
            return target.resolve().relative_to(self.root.resolve()).as_posix()
        except (OSError, ValueError):
            return str(target)


def build_project_paths(project_root: str | Path | None = None) -> ProjectPaths:
    """Build :class:`ProjectPaths` for ``project_root`` (default repository)."""
    if project_root is None:
        root = Path(__file__).resolve().parents[2]
    else:
        root = Path(project_root).expanduser()
        if not root.exists():
            raise PathResolutionError(f"Project root does not exist: {root}")
    root = root.resolve()

    def p(*parts: str) -> Path:
        return resolve_case_insensitive(root, *parts)

    data_dir = p("Data")
    outputs_dir = p("outputs")
    ml_dir = p("outputs", "ml_results")
    predictions_dir = p("outputs", "predictions")
    reports_dir = p("outputs", "reports")
    figures_dir = p("outputs", "figures")
    maps_dir = p("outputs", "maps")
    qgis_dir = p("qgis")
    qgis_projects_dir = p("qgis", "projects")

    figures = {
        "calibration": p("outputs", "maps", "phase8_calibration.png"),
        "bias_map": p("outputs", "maps", "phase8_map_bias.png"),
        "driver_map": p("outputs", "maps", "phase8_map_driver.png"),
        "shap_heatmap": p("outputs", "maps", "phase8_shap_city_heatmap.png"),
        "ndbi_lst": p("outputs", "maps", "phase8_ndbi_vs_lst.png"),
        "beeswarm": p("outputs", "figures", "shap_02_beeswarm.png"),
        "importance": p("outputs", "figures", "shap_01_global_bar.png"),
        "dependence": p("outputs", "figures", "shap_03_dependence_grid.png"),
        "unseen_waterfall": p("outputs", "figures", "shap_09_waterfall_unseen_city.png"),
        "largest_error_waterfall": p("outputs", "figures", "shap_07_waterfall_largest_error.png"),
        "ml_random": p("outputs", "figures", "ml_01_model_comparison_random.png"),
        "ml_group": p("outputs", "figures", "ml_02_model_comparison_group.png"),
        "groupkfold": p("outputs", "figures", "ml_03_groupkfold_cv.png"),
        "pred_random": p("outputs", "figures", "ml_04_pred_vs_actual_random.png"),
        "pred_group": p("outputs", "figures", "ml_05_pred_vs_actual_group.png"),
        "residuals_random": p("outputs", "figures", "ml_06_residuals_random.png"),
        "sensitivity": p("outputs", "figures", "ml_08_sensitivity.png"),
        "city_errors_group": p("outputs", "figures", "ml_09_city_errors_group.png"),
        "lst_by_city": p("outputs", "figures", "eda_02_lst_by_city.png"),
        "correlation_heatmap": p("outputs", "figures", "eda_10_correlation_heatmap.png"),
        "correlation_comparison": p("outputs", "figures", "eda_19_correlation_comparison.png"),
    }

    return ProjectPaths(
        root=root,
        data_dir=data_dir,
        raw_dir=p("Data", "raw"),
        processed_dir=p("Data", "processed"),
        spatial_data_dir=p("Data", "spatial"),
        cleaned_csv=p("Data", "processed", "urban_heat_cleaned.csv"),
        processed_30_cities_csv=p("Data", "processed", "urban_heat_30_cities.csv"),
        city_locations_csv=p("Data", "spatial", "city_locations.csv"),
        models_dir=p("models", "saved_models"),
        outputs_dir=outputs_dir,
        ml_dir=ml_dir,
        predictions_dir=predictions_dir,
        gis_dir=p("outputs", "gis"),
        spatial_analysis_dir=p("outputs", "spatial_analysis"),
        maps_dir=maps_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
        city_ml_csv=ml_dir / "city_ml_integration.csv",
        city_aggregates_csv=ml_dir / "city_aggregates.csv",
        city_predictions_csv=predictions_dir / "city_predictions.csv",
        city_residuals_csv=predictions_dir / "city_residuals.csv",
        saved_pipeline_check_csv=predictions_dir / DEFAULT_REFERENCE_FILENAME,
        oof_predictions_csv=ml_dir / "groupkfold_oof_predictions.csv",
        model_comparison_random_csv=ml_dir / "model_comparison_random.csv",
        model_comparison_group_csv=ml_dir / "model_comparison_group.csv",
        group_folds_csv=ml_dir / "groupkfold_folds.csv",
        group_summary_csv=ml_dir / "groupkfold_summary.csv",
        shap_long_csv=ml_dir / "city_shap_by_city.csv",
        shap_global_csv=ml_dir / "shap_global_importance.csv",
        shap_model_comparison_csv=ml_dir / "shap_model_comparison.csv",
        shap_local_cases_csv=ml_dir / "shap_local_cases.csv",
        shap_local_unseen_csv=ml_dir / "shap_local_unseen_city.csv",
        eda_correlations_csv=reports_dir / "eda_correlations.csv",
        eda_feature_summary_csv=reports_dir / "eda_feature_summary.csv",
        model_metadata_json=ml_dir / "model_metadata.json",
        shap_metadata_json=ml_dir / "shap_metadata.json",
        integration_metadata_json=ml_dir / "integration_metadata.json",
        prediction_summary_json=predictions_dir / "prediction_summary.json",
        gis_validation_report_json=reports_dir / "gis_validation_report.json",
        geojson=maps_dir / "city_ml_integration.geojson",
        cities_gpkg=p("outputs", "gis", "urban_heat_cities.gpkg"),
        predictions_gpkg=p("outputs", "gis", "urban_heat_predictions.gpkg"),
        spatial_analysis_gpkg=p("outputs", "spatial_analysis", "spatial_analysis.gpkg"),
        legacy_qgis_city_gpkg=p("qgis", "layers", "city_ml_integration.gpkg"),
        qgis_dir=qgis_dir,
        qgis_layers_dir=p("qgis", "layers"),
        qgis_projects_dir=qgis_projects_dir,
        qgis_project=qgis_projects_dir / "urban_heat_final.qgz",
        ml_report=reports_dir / "ml_report.md",
        xai_report=reports_dir / "xai_report.md",
        integration_report=reports_dir / "integration_report.md",
        geospatial_report=reports_dir / "geospatial_report.md",
        gis_final_report=reports_dir / "gis_final_implementation_report.md",
        data_quality_report=reports_dir / "data_quality_report.txt",
        eda_report=reports_dir / "eda_report.md",
        figures=figures,
    )


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
PROJECT_PATHS: ProjectPaths = build_project_paths(PROJECT_ROOT)

# Convenience aliases used by existing dashboard components and service callers.
DATA_DIR = PROJECT_PATHS.data_dir
PROCESSED_DIR = PROJECT_PATHS.processed_dir
RAW_DIR = PROJECT_PATHS.raw_dir
MODELS_DIR = PROJECT_PATHS.models_dir
OUTPUTS_DIR = PROJECT_PATHS.outputs_dir
ML_DIR = PROJECT_PATHS.ml_dir
PREDICTIONS_DIR = PROJECT_PATHS.predictions_dir
GIS_DIR = PROJECT_PATHS.gis_dir
SPATIAL_ANALYSIS_DIR = PROJECT_PATHS.spatial_analysis_dir
MAPS_DIR = PROJECT_PATHS.maps_dir
FIGURES_DIR = PROJECT_PATHS.figures_dir
REPORTS_DIR = PROJECT_PATHS.reports_dir
QGIS_DIR = PROJECT_PATHS.qgis_dir

CITIES_CSV = PROJECT_PATHS.city_ml_csv
CITY_AGGREGATES_CSV = PROJECT_PATHS.city_aggregates_csv
CITY_PREDICTIONS_CSV = PROJECT_PATHS.city_predictions_csv
SAVED_PIPELINE_CHECK_CSV = PROJECT_PATHS.saved_pipeline_check_csv
CLEANED_CSV = PROJECT_PATHS.cleaned_csv
PROCESSED_30_CITIES_CSV = PROJECT_PATHS.processed_30_cities_csv
CITY_LOCATIONS_CSV = PROJECT_PATHS.city_locations_csv
OOF_CSV = PROJECT_PATHS.oof_predictions_csv
MODEL_RANDOM_CSV = PROJECT_PATHS.model_comparison_random_csv
MODEL_GROUP_CSV = PROJECT_PATHS.model_comparison_group_csv
FOLDS_CSV = PROJECT_PATHS.group_folds_csv
GROUP_SUMMARY_CSV = PROJECT_PATHS.group_summary_csv
SHAP_LONG_CSV = PROJECT_PATHS.shap_long_csv
SHAP_GLOBAL_CSV = PROJECT_PATHS.shap_global_csv
SHAP_MODEL_CSV = PROJECT_PATHS.shap_model_comparison_csv
SHAP_LOCAL_CSV = PROJECT_PATHS.shap_local_cases_csv
SHAP_UNSEEN_CSV = PROJECT_PATHS.shap_local_unseen_csv
EDA_CORRELATIONS_CSV = PROJECT_PATHS.eda_correlations_csv
EDA_FEATURE_SUMMARY_CSV = PROJECT_PATHS.eda_feature_summary_csv
MODEL_METADATA = PROJECT_PATHS.model_metadata_json
SHAP_METADATA = PROJECT_PATHS.shap_metadata_json
INTEGRATION_METADATA = PROJECT_PATHS.integration_metadata_json
PREDICTION_SUMMARY = PROJECT_PATHS.prediction_summary_json
GIS_VALIDATION_REPORT = PROJECT_PATHS.gis_validation_report_json
GEOJSON = PROJECT_PATHS.geojson
CITIES_GPKG = PROJECT_PATHS.cities_gpkg
PREDICTIONS_GPKG = PROJECT_PATHS.predictions_gpkg
SPATIAL_ANALYSIS_GPKG = PROJECT_PATHS.spatial_analysis_gpkg
GPKG = PROJECT_PATHS.legacy_qgis_city_gpkg
QGIS_PROJECT = PROJECT_PATHS.qgis_project
INTEGRATION_REPORT = PROJECT_PATHS.integration_report
ML_REPORT = PROJECT_PATHS.ml_report
XAI_REPORT = PROJECT_PATHS.xai_report
GIS_REPORT = PROJECT_PATHS.geospatial_report
GIS_FINAL_REPORT = PROJECT_PATHS.gis_final_report
FIGURES = dict(PROJECT_PATHS.figures)


# ---------------------------------------------------------------------------
# Page registry (single source of truth for navigation, titles, descriptions)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PageSpec:
    key: str
    file: str  # relative to dashboard/
    title: str
    description: str
    default: bool = False
    foundation_placeholder: bool = False


PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        key="overview",
        file="views/0_Overview.py",
        title="Overview",
        description=(
            "Project scope, verified dataset and model metrics, and the two model products: "
            "static Phase 8 OOF evaluation and direct saved-pipeline inference."
        ),
        default=True,
    ),
    PageSpec(
        key="city_explorer",
        file="views/1_City_Explorer.py",
        title="City Explorer",
        description=(
            "One city at a time: observed LST, GroupKFold OOF evaluation errors, "
            "per-city SHAP archive, and the direct saved-pipeline prediction workflow."
        ),
    ),
    PageSpec(
        key="ai_explainability",
        file="views/2_AI_Explainability.py",
        title="AI Explainability",
        description=(
            "Dynamic city-level SHAP explanations and deterministic AI insights "
            "plus the preserved static Phase 6/8 SHAP archive."
        ),
    ),
    PageSpec(
        key="city_comparison",
        file="views/3_City_Comparison.py",
        title="City Comparison",
        description=(
            "Dynamic comparison of 2-6 cities with one saved model: direct predictions, "
            "observed vs predicted LST, environmental predictors, dynamic SHAP "
            "contributions, deterministic AI insights, provenance and in-memory exports."
        ),
    ),
    PageSpec(
        key="gis_explorer",
        file="views/4_GIS_Explorer.py",
        title="GIS Explorer",
        description=(
            "Read-only 30-city point maps, exploratory spatial diagnostics, and static "
            "QGIS map exports. Maps are city-level, never pixel or neighbourhood layers."
        ),
    ),
    PageSpec(
        key="model_evaluation",
        file="views/5_Model_Evaluation.py",
        title="Model Evaluation",
        description=(
            "Static saved evaluation evidence: random 80/20 holdout, unseen-city "
            "GroupKFold transfer, and Phase 8 city-level OOF errors."
        ),
    ),
)

PAGE_BY_KEY: dict[str, PageSpec] = {page.key: page for page in PAGES}
PAGE_TITLES: tuple[str, ...] = tuple(page.title for page in PAGES)


def page_spec(key: str) -> PageSpec:
    try:
        return PAGE_BY_KEY[key]
    except KeyError as exc:
        raise KeyError(f"Unknown dashboard page key: {key!r}") from exc


def navigation_pages() -> list[PageSpec]:
    """Ordered page registry used by ``dashboard/app.py``."""
    return list(PAGES)
