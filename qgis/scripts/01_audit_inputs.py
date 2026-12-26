"""01 - Read-only validation of data inputs, city matching and existing layers.

Run with QGIS Python:
    python-qgis-ltr.bat qgis/scripts/01_audit_inputs.py
Writes outputs/reports/gis_input_audit.json. No source files are modified.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgis_env import ML_DIR, REPORTS_DIR, ROOT, configure_stdout, write_json  # noqa: E402

configure_stdout()


def main() -> dict:
    raw_dir = ROOT / "Data" / "raw"
    processed = ROOT / "Data" / "processed" / "urban_heat_cleaned.csv"
    raw_files = sorted(raw_dir.glob("City_*.csv"))
    assert len(raw_files) == 30, f"Expected 30 raw City CSVs, found {len(raw_files)}"

    raw_sample = pd.read_csv(raw_files[0], nrows=3)
    coordinate_like = [c for c in raw_sample.columns if c.lower() in {"x", "y", "lat", "latitude", "lon", "lng", "longitude", "geometry"}]
    assert not coordinate_like, f"Unexpected coordinate columns in raw CSV: {coordinate_like}"

    cleaned = pd.read_csv(processed)
    assert cleaned["City"].nunique() == 30, "Cleaned data must contain 30 cities"
    agg = pd.read_csv(ML_DIR / "city_aggregates.csv")
    integ = pd.read_csv(ML_DIR / "city_ml_integration.csv")
    assert len(agg) == 30 and agg["City"].is_unique, "city_aggregates shape/uniqueness failed"
    assert len(integ) == 30 and integ["City"].is_unique, "city_ml_integration shape/uniqueness failed"
    assert set(agg["City"]) == set(integ["City"]), "City sets differ between aggregates and integration"
    assert int(integ[["latitude", "longitude"]].isna().sum().sum()) == 0, "Missing city coordinates"
    assert int(integ["City"].duplicated().sum()) == 0, "Duplicate city rows"
    assert integ["latitude"].between(-90, 90).all() and integ["longitude"].between(-180, 180).all(), "Coordinates out of range"

    # Natural Earth matching status, as recorded in the Phase 7/8 matching table.
    matched = integ[integ["ne_name"].notna() & integ["iso3"].notna() & integ["match_candidates"].notna()]
    ambiguous = integ[integ["match_candidates"] > 1]
    unmatched = integ[integ["ne_name"].isna()]
    status = {
        "cities_total": int(len(integ)),
        "matched": int(len(matched)),
        "unmatched": int(len(unmatched)),
        "ambiguous": int(len(ambiguous)),
        "candidate_counts": {str(k): int(v) for k, v in integ["match_candidates"].value_counts().sort_index().items()},
        "match_rule": "Natural Earth 10m populated places matched by city name + ISO-3 country code (Phase 7 geospatial module)",
        "unmatched_cities": sorted(unmatched["City"].tolist()),
        "ambiguous_cities": sorted(ambiguous["City"].tolist()),
    }
    assert len(matched) == 30 and len(ambiguous) == 0 and len(unmatched) == 0, "City matching not complete"

    existing_layers = {}
    for rel, layer in [
        ("qgis/layers/city_aggregates.gpkg", "city_aggregates"),
        ("qgis/layers/city_locations.gpkg", "city_locations"),
        ("qgis/layers/city_ml_integration.gpkg", "city_ml_integration"),
        ("qgis/layers/countries_basemap.gpkg", "countries_basemap"),
    ]:
        gdf = gpd.read_file(ROOT / rel, layer=layer)
        existing_layers[rel] = {
            "layer": layer,
            "features": int(len(gdf)),
            "crs": str(gdf.crs),
            "geometry_types": sorted(gdf.geometry.geom_type.unique().tolist()),
            "invalid_geometries": int((~gdf.geometry.is_valid).sum()),
            "empty_geometries": int(gdf.geometry.is_empty.sum()),
            "fields": list(gdf.columns),
        }

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_csv_count": len(raw_files),
        "raw_columns": list(raw_sample.columns),
        "raw_has_coordinates": False,
        "cleaned_rows": int(len(cleaned)),
        "cleaned_cities": int(cleaned["City"].nunique()),
        "cleaned_missing": {
            "LST": int(cleaned["LST"].isna().sum()),
            "Pop_Density": int(cleaned["Pop_Density"].isna().sum()),
        },
        "city_matching": status,
        "coordinate_bounds": {
            "latitude_min": float(integ["latitude"].min()),
            "latitude_max": float(integ["latitude"].max()),
            "longitude_min": float(integ["longitude"].min()),
            "longitude_max": float(integ["longitude"].max()),
        },
        "city_aggregates": {"rows": int(len(agg)), "columns": int(agg.shape[1]), "nulls": int(agg.isna().sum().sum())},
        "city_ml_integration": {"rows": int(len(integ)), "columns": int(integ.shape[1]), "nulls": int(integ.isna().sum().sum())},
        "existing_layers": existing_layers,
        "unmatched_cities": status["unmatched_cities"],
        "ambiguous_cities": status["ambiguous_cities"],
        "note": "Raw CSVs have no coordinates or city footprints; all maps are city-level aggregates using Natural Earth city centres/country outlines.",
    }
    write_json(REPORTS_DIR / "gis_input_audit.json", audit)
    print(f"audit OK: {len(matched)}/30 matched, 0 unmatched, 0 ambiguous; {len(cleaned):,} cleaned rows; coordinates absent in raw CSV")
    return audit


if __name__ == "__main__":
    main()
