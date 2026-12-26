"""Read-only GIS loaders for the Urban Heat AI dashboard.

All layers are city-level points (30 matched Natural Earth city centroids) or
the Natural Earth country basemap. No pixel, raster, neighbourhood or city
polygon layer exists in the repository and none is fabricated here.

The loaders:

* preserve and validate CRS (expecting EPSG:4326; no implicit reprojection),
* validate layer names, required fields and unique City identifiers,
* return defensive copies of cached GeoDataFrames, and
* raise a clear ``GisDependencyError`` when optional GIS packages are absent
  instead of breaking the whole dashboard.
"""

from __future__ import annotations

import functools
import importlib
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from . import data_service
from .config import (
    DashboardServiceError,
    PROJECT_PATHS,
    ProjectPaths,
    build_project_paths,
    require_file,
)

EXPECTED_EPSG = 4326

CITY_MASTER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "ne_name",
    "country",
    "iso3",
    "latitude",
    "longitude",
    "n",
    "lst_mean",
    "lst_median",
    "lst_std",
    "lst_min",
    "lst_max",
    "lst_anomaly",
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
    "geometry",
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
    "geometry",
)

COUNTRY_BASEMAP_REQUIRED_COLUMNS: tuple[str, ...] = (
    "NAME",
    "ISO_A3",
    "CONTINENT",
    "geometry",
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
    "geometry",
)

SPATIAL_ANALYSIS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "country",
    "iso3",
    "latitude",
    "longitude",
    "lst_mean",
    "lst_median",
    "lst_min",
    "lst_max",
    "lst_std",
    "lst_anomaly",
    "pred_mean",
    "bias_c",
    "mae_c",
    "rmse_c",
    "r2_c",
    "model_seen_city",
    "lst_rank_hot",
    "lst_group",
    "lst_mean_local_i",
    "lst_mean_local_p",
    "lst_mean_local_q",
    "lst_mean_quadrant",
    "lst_mean_cluster",
    "bias_c_local_i",
    "bias_c_local_p",
    "bias_c_local_q",
    "bias_c_quadrant",
    "bias_c_cluster",
    "geometry",
)

CITY_INTEGRATION_GIS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "City",
    "ne_name",
    "country",
    "iso3",
    "latitude",
    "longitude",
    "n",
    "lst_mean",
    "lst_std",
    "pred_mean",
    "pred_std",
    "bias_c",
    "mae_c",
    "rmse_c",
    "r2_c",
    "lst_anomaly",
    "model_seen_city",
    "driver_transfer",
    "driver_transfer_share",
    "driver_agreement",
    "geometry",
)


class GisServiceError(DashboardServiceError):
    """Base error for GIS service failures."""


class GisDependencyError(GisServiceError):
    """Raised when optional GIS packages (geopandas/pyogrio/pyproj) are absent."""


class GisDataError(GisServiceError):
    """Raised when a GIS layer is missing, malformed or violates city IDs."""


class GisCrsError(GisDataError):
    """Raised when a layer has no CRS or a CRS other than EPSG:4326."""


# ---------------------------------------------------------------------------
# Lazy dependency imports
# ---------------------------------------------------------------------------
def _import_geopandas() -> Any:
    try:
        return importlib.import_module("geopandas")
    except Exception as exc:  # ImportError or native GDAL load failure
        raise GisDependencyError(
            "GIS layer loading requires the optional GIS packages "
            "(geopandas + pyogrio/fiona + pyproj). "
            f"Import failed: {type(exc).__name__}: {exc}. "
            "The city point map and non-GIS pages remain available without them."
        ) from exc


def _import_pyproj() -> Any:
    try:
        return importlib.import_module("pyproj")
    except Exception as exc:
        raise GisDependencyError(
            "GIS CRS validation requires pyproj. "
            f"Import failed: {type(exc).__name__}: {exc}."
        ) from exc


def capability_report() -> dict[str, Any]:
    """Return GIS dependency availability without raising on missing packages."""
    packages: dict[str, str | None] = {}
    errors: dict[str, str] = {}
    for name in ("geopandas", "pyogrio", "fiona", "pyproj", "shapely"):
        try:
            module = importlib.import_module(name)
            packages[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:  # noqa: BLE001
            packages[name] = None
            errors[name] = f"{type(exc).__name__}: {exc}"
    available = bool(packages.get("geopandas") and packages.get("pyproj"))
    return {
        "available": available,
        "packages": packages,
        "errors": errors,
        "read_engine": "pyogrio" if packages.get("pyogrio") else ("fiona" if packages.get("fiona") else None),
        "expected_epsg": EXPECTED_EPSG,
        "city_geometry_level": "city points only (30 matched Natural Earth populated places)",
        "note": (
            "No pixel, raster, neighbourhood or city-polygon layer is loaded or "
            "fabricated. Layer reads are read-only and never write into the project."
        ),
    }


# ---------------------------------------------------------------------------
# Low-level cached read helpers
# ---------------------------------------------------------------------------
def _raw_list_layers(path: Path) -> list[str]:
    try:
        pyogrio = importlib.import_module("pyogrio")
    except Exception:
        pyogrio = None
    if pyogrio is not None:
        try:
            return [str(row[0]) for row in pyogrio.list_layers(str(path))]
        except Exception as exc:  # noqa: BLE001
            raise GisDataError(
                f"Could not list layers in {path}: {type(exc).__name__}: {exc}"
            ) from exc
    try:
        fiona = importlib.import_module("fiona")
    except Exception as exc:  # noqa: BLE001
        raise GisDependencyError(
            "Listing GIS layers requires pyogrio or fiona. "
            f"Import failed: {type(exc).__name__}: {exc}."
        ) from exc
    try:
        return [str(name) for name in fiona.listlayers(str(path))]
    except Exception as exc:  # noqa: BLE001
        raise GisDataError(
            f"Could not list layers in {path}: {type(exc).__name__}: {exc}"
        ) from exc


@functools.lru_cache(maxsize=32)
def _read_layer_raw(path_str: str, layer: str | None) -> Any:
    gpd = _import_geopandas()
    try:
        if layer is None:
            return gpd.read_file(path_str)
        return gpd.read_file(path_str, layer=layer)
    except Exception as exc:  # noqa: BLE001
        raise GisDataError(
            f"Could not read GIS layer {layer!r} from {path_str}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def clear_gis_cache() -> None:
    """Clear cached GeoDataFrame layer reads (for synthetic-fixture tests)."""
    _read_layer_raw.cache_clear()


def _paths(project_root: str | Path | None = None) -> ProjectPaths:
    if project_root is None:
        return PROJECT_PATHS
    return build_project_paths(project_root)


def _authoritative_cities(project_root: str | Path | None = None) -> set[str]:
    return set(data_service.load_cities(project_root)["City"].astype(str))


def list_layers(path: str | Path, *, project_root: str | Path | None = None) -> list[str]:
    """List layer names in a GeoPackage (read-only)."""
    target = Path(path)
    if not target.is_absolute() and project_root is not None:
        target = build_project_paths(project_root) / target
    require_file(target, hint="rebuild the GIS deliverable", description="GIS layer file")
    _import_geopandas()
    return _raw_list_layers(target)


def read_layer(
    path: str | Path,
    layer: str | None,
    *,
    description: str,
    required_columns: Iterable[str] = (),
    city_column: str | None = "City",
    expected_cities: Iterable[str] | None = None,
    expected_epsg: int = EXPECTED_EPSG,
    geometry_types: Iterable[str] | None = None,
    require_geometry: bool = True,
    exact_city_rows: bool = True,
) -> Any:
    """Read, validate and return a defensive copy of one GIS layer."""
    target = Path(path)
    require_file(target, hint="rebuild the GIS deliverable", description=description)
    _import_geopandas()
    if target.suffix.lower() == ".gpkg" and layer is not None:
        layers = _raw_list_layers(target)
        if layer not in layers:
            raise GisDataError(
                f"{description}: layer {layer!r} not found in {target}. Available: {layers}"
            )
    frame = _read_layer_raw(str(target), layer)

    columns = [str(column) for column in frame.columns]
    if len(columns) != len(set(columns)):
        raise GisDataError(f"{description} has duplicate column names: {target}")
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise GisDataError(
            f"{description} layer {layer!r} is missing required field(s) {missing}: {target}"
        )
    if frame.empty:
        raise GisDataError(f"{description} layer {layer!r} contains no rows: {target}")

    # CRS validation: preserve the stored CRS and never reproject implicitly.
    if frame.crs is None:
        if expected_epsg is not None:
            raise GisCrsError(
                f"{description} layer {layer!r} has no CRS; expected EPSG:{expected_epsg}: {target}"
            )
    else:
        pyproj = _import_pyproj()
        try:
            crs = pyproj.CRS.from_user_input(frame.crs)
            actual_epsg = crs.to_epsg()
        except Exception as exc:  # noqa: BLE001
            raise GisCrsError(
                f"{description} layer {layer!r} has an unreadable CRS {frame.crs!r}: {target}"
            ) from exc
        if expected_epsg is not None and actual_epsg != int(expected_epsg):
            raise GisCrsError(
                f"{description} layer {layer!r} has CRS {crs.to_string()} (EPSG:{actual_epsg}); "
                f"expected EPSG:{expected_epsg}. Refusing implicit reprojection: {target}"
            )

    if require_geometry:
        if "geometry" not in frame.columns:
            raise GisDataError(f"{description} layer {layer!r} has no geometry column: {target}")
        if frame.geometry.isna().any() or frame.geometry.is_empty.any():
            raise GisDataError(
                f"{description} layer {layer!r} contains missing/empty geometry: {target}"
            )
        actual_types = sorted(set(frame.geometry.geom_type.astype(str)))
        allowed = set(geometry_types) if geometry_types is not None else None
        if allowed is not None and not set(actual_types).issubset(allowed):
            raise GisDataError(
                f"{description} layer {layer!r} has geometry type(s) {actual_types}; "
                f"expected only {sorted(allowed)}: {target}"
            )

    if city_column is not None and city_column in frame.columns:
        values = frame[city_column]
        if values.isna().any():
            raise GisDataError(
                f"{description} layer {layer!r} contains missing {city_column} values: {target}"
            )
        city_values = values.astype(str)
        if (city_values.str.strip() == "").any():
            raise GisDataError(
                f"{description} layer {layer!r} contains empty {city_column} values: {target}"
            )
        duplicates = sorted(city_values[city_values.duplicated()].unique().tolist())
        if duplicates:
            raise GisDataError(
                f"{description} layer {layer!r} has duplicate {city_column} IDs {duplicates}: {target}"
            )
        if expected_cities is not None:
            expected = {str(city) for city in expected_cities}
            actual = set(city_values)
            if actual != expected:
                missing_cities = sorted(expected - actual)
                unexpected_cities = sorted(actual - expected)
                raise GisDataError(
                    f"{description} layer {layer!r} City IDs differ from the authoritative "
                    f"30-city list; missing={missing_cities}, unexpected={unexpected_cities}: {target}"
                )
            if exact_city_rows and len(frame) != len(expected):
                raise GisDataError(
                    f"{description} layer {layer!r} has {len(frame)} rows; expected one per "
                    f"city ({len(expected)}): {target}"
                )

    return frame.copy(deep=True)


def layer_summary(frame: Any) -> dict[str, Any]:
    """JSON-friendly metadata for a loaded GeoDataFrame (no geometry payload)."""
    crs = frame.crs
    epsg = None
    if crs is not None:
        try:
            epsg = _import_pyproj().CRS.from_user_input(crs).to_epsg()
        except Exception:  # noqa: BLE001
            epsg = None
    geometry_types = sorted(set(frame.geometry.geom_type.astype(str))) if "geometry" in frame.columns else []
    summary: dict[str, Any] = {
        "row_count": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "crs": crs.to_string() if crs is not None else None,
        "epsg": epsg,
        "geometry_types": geometry_types,
        "geometry_level": "city_point" if geometry_types == ["Point"] else "country_basemap",
    }
    if "City" in frame.columns:
        summary["city_count"] = int(frame["City"].astype(str).nunique())
    return summary


# ---------------------------------------------------------------------------
# Specific read-only loaders
# ---------------------------------------------------------------------------
def load_city_master(
    project_root: str | Path | None = None,
    *,
    expected_cities: Iterable[str] | None = None,
) -> Any:
    """Validated 30-city master point layer from ``urban_heat_cities.gpkg``."""
    paths = _paths(project_root)
    expected = set(expected_cities) if expected_cities is not None else _authoritative_cities(project_root)
    return read_layer(
        paths.cities_gpkg,
        "city_master",
        description="city master GIS layer",
        required_columns=CITY_MASTER_REQUIRED_COLUMNS,
        expected_cities=expected,
        geometry_types=("Point",),
    )


def load_city_locations(
    project_root: str | Path | None = None,
    *,
    expected_cities: Iterable[str] | None = None,
) -> Any:
    """Validated 30 matched Natural Earth city points."""
    paths = _paths(project_root)
    expected = set(expected_cities) if expected_cities is not None else _authoritative_cities(project_root)
    return read_layer(
        paths.cities_gpkg,
        "city_locations",
        description="city locations GIS layer",
        required_columns=CITY_LOCATIONS_REQUIRED_COLUMNS,
        expected_cities=expected,
        geometry_types=("Point",),
    )


def load_countries_basemap(project_root: str | Path | None = None) -> Any:
    """Natural Earth 110m country outlines (context basemap, not temperature)."""
    paths = _paths(project_root)
    return read_layer(
        paths.cities_gpkg,
        "countries_basemap",
        description="country basemap GIS layer",
        required_columns=COUNTRY_BASEMAP_REQUIRED_COLUMNS,
        city_column=None,
        expected_cities=None,
        geometry_types=("Polygon", "MultiPolygon"),
    )


def load_city_predictions_layer(
    project_root: str | Path | None = None,
    *,
    expected_cities: Iterable[str] | None = None,
) -> Any:
    """City prediction/evaluation point layer (OOF evaluation fields)."""
    paths = _paths(project_root)
    expected = set(expected_cities) if expected_cities is not None else _authoritative_cities(project_root)
    return read_layer(
        paths.predictions_gpkg,
        "city_predictions",
        description="city predictions evaluation GIS layer",
        required_columns=CITY_PREDICTIONS_REQUIRED_COLUMNS,
        expected_cities=expected,
        geometry_types=("Point",),
    )


def load_spatial_analysis_layer(
    project_root: str | Path | None = None,
    *,
    expected_cities: Iterable[str] | None = None,
) -> Any:
    """City-level exploratory spatial analysis layer (local Moran fields)."""
    paths = _paths(project_root)
    expected = set(expected_cities) if expected_cities is not None else _authoritative_cities(project_root)
    return read_layer(
        paths.spatial_analysis_gpkg,
        "city_spatial_analysis",
        description="city spatial analysis GIS layer",
        required_columns=SPATIAL_ANALYSIS_REQUIRED_COLUMNS,
        expected_cities=expected,
        geometry_types=("Point",),
    )


def load_legacy_city_layer(
    project_root: str | Path | None = None,
    *,
    expected_cities: Iterable[str] | None = None,
) -> Any:
    """Legacy QGIS-layer GeoPackage (``qgis/layers/city_ml_integration.gpkg``)."""
    paths = _paths(project_root)
    expected = set(expected_cities) if expected_cities is not None else _authoritative_cities(project_root)
    return read_layer(
        paths.legacy_qgis_city_gpkg,
        "city_ml_integration",
        description="QGIS city integration GIS layer",
        required_columns=CITY_INTEGRATION_GIS_REQUIRED_COLUMNS,
        expected_cities=expected,
        geometry_types=("Point",),
    )


def load_city_geojson(
    project_root: str | Path | None = None,
    *,
    expected_cities: Iterable[str] | None = None,
) -> Any:
    """Read-only 30-city GeoJSON layer (EPSG:4326/CRS84 city points)."""
    paths = _paths(project_root)
    expected = set(expected_cities) if expected_cities is not None else _authoritative_cities(project_root)
    return read_layer(
        paths.geojson,
        None,
        description="city GeoJSON layer",
        required_columns=CITY_INTEGRATION_GIS_REQUIRED_COLUMNS,
        expected_cities=expected,
        geometry_types=("Point",),
    )


__all__ = [
    "CITY_INTEGRATION_GIS_REQUIRED_COLUMNS",
    "CITY_LOCATIONS_REQUIRED_COLUMNS",
    "CITY_MASTER_REQUIRED_COLUMNS",
    "CITY_PREDICTIONS_REQUIRED_COLUMNS",
    "COUNTRY_BASEMAP_REQUIRED_COLUMNS",
    "EXPECTED_EPSG",
    "GisCrsError",
    "GisDataError",
    "GisDependencyError",
    "GisServiceError",
    "SPATIAL_ANALYSIS_REQUIRED_COLUMNS",
    "capability_report",
    "clear_gis_cache",
    "layer_summary",
    "list_layers",
    "load_city_geojson",
    "load_city_locations",
    "load_city_master",
    "load_city_predictions_layer",
    "load_countries_basemap",
    "load_legacy_city_layer",
    "load_spatial_analysis_layer",
    "read_layer",
]
