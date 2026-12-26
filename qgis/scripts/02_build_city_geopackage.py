"""02 - Build outputs/gis/urban_heat_cities.gpkg from validated city aggregates.

Layers written (EPSG:4326):
  city_master      30 city points with observed thermal/environmental means and OOF metrics
  city_locations   30 city points with location attributes for labels/overview
  countries_basemap 177 Natural Earth country outlines (copied from existing layer)

Run with QGIS Python. Existing qgis/layers/*.gpkg files are read-only inputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgis_env import CITIES_GPKG, GIS_DIR, ML_DIR, ROOT, configure_stdout  # noqa: E402

configure_stdout()


def main() -> None:
    GIS_DIR.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(ML_DIR / "city_aggregates.csv")
    integ = pd.read_csv(ML_DIR / "city_ml_integration.csv")

    master = agg.merge(
        integ[["City", "ne_name", "country", "iso3", "latitude", "longitude", "population", "match_candidates", "lst_anomaly", "ndbi_mean", "ndvi_mean", "mndwi_mean", "albedo_mean", "dem_mean", "pop_density_mean", "built_fraction_mean"]],
        on="City",
        how="left",
        suffixes=("", "_integ"),
        validate="one_to_one",
    )
    assert len(master) == 30 and master["latitude"].notna().all(), "City merge failed"
    # Use the integration table's canonical location fields (identical values checked).
    for col in ["latitude", "longitude", "population", "match_candidates", "ne_name", "country", "iso3"]:
        other = f"{col}_integ" if f"{col}_integ" in master.columns else None
        if other:
            master[col] = master[other]
            master = master.drop(columns=[other])
    master["built_fraction_ratio_mean"] = master["built_fraction_mean"] / 10000.0

    master_cols = [
        "City", "ne_name", "country", "iso3", "latitude", "longitude", "population", "match_candidates",
        "n", "lst_mean", "lst_median", "lst_std", "lst_min", "lst_max", "lst_anomaly",
        "ndvi_mean", "ndbi_mean", "mndwi_mean", "albedo_mean", "dem_mean",
        "pop_density_mean", "built_fraction_mean", "built_fraction_ratio_mean", "pop_missing_pct",
        "xgboost_oof_rmse", "xgboost_oof_bias", "random_forest_oof_rmse", "random_forest_oof_bias",
        "linear_oof_rmse", "linear_oof_bias",
    ]
    missing = [c for c in master_cols if c not in master.columns]
    assert not missing, f"Missing master columns: {missing}"
    master = master[master_cols].sort_values("City").reset_index(drop=True)
    assert int(master.isna().sum().sum()) == 0, "Unexpected nulls in city_master"
    assert master["City"].is_unique and len(master) == 30

    geom = [Point(lon, lat) for lon, lat in zip(master["longitude"], master["latitude"])]
    city_master = gpd.GeoDataFrame(master, geometry=geom, crs="EPSG:4326")

    loc_cols = ["City", "ne_name", "country", "iso3", "latitude", "longitude", "population", "match_candidates"]
    city_locations = gpd.GeoDataFrame(master[loc_cols].copy(), geometry=geom, crs="EPSG:4326")

    countries = gpd.read_file(ROOT / "qgis" / "layers" / "countries_basemap.gpkg", layer="countries_basemap")
    countries = countries[["NAME", "ISO_A3", "CONTINENT", "geometry"]].copy()
    assert str(countries.crs) == "EPSG:4326" and len(countries) == 177, "Unexpected countries layer"
    assert countries.geometry.is_valid.all()

    if CITIES_GPKG.exists():
        CITIES_GPKG.unlink()
    city_master.to_file(CITIES_GPKG, layer="city_master", driver="GPKG", engine="pyogrio")
    city_locations.to_file(CITIES_GPKG, layer="city_locations", driver="GPKG", engine="pyogrio")
    countries.to_file(CITIES_GPKG, layer="countries_basemap", driver="GPKG", engine="pyogrio")
    print(f"wrote {CITIES_GPKG.relative_to(ROOT)}: city_master (30), city_locations (30), countries_basemap (177)")

    # Read-back validation
    for layer, expected in [("city_master", 30), ("city_locations", 30), ("countries_basemap", 177)]:
        gdf = gpd.read_file(CITIES_GPKG, layer=layer)
        assert len(gdf) == expected and str(gdf.crs) == "EPSG:4326" and gdf.geometry.is_valid.all(), f"Read-back failed for {layer}"
        print(f"  verified layer {layer}: {len(gdf)} features, {gdf.crs}")


if __name__ == "__main__":
    main()
