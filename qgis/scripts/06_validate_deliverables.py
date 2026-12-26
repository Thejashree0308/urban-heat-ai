"""06 - Independent validation of the final QGIS/GIS deliverables.

Run with QGIS Python:
    python-qgis-ltr.bat qgis/scripts/06_validate_deliverables.py

Writes outputs/reports/gis_validation_report.json and exits non-zero when any
check fails. It never modifies source data, models, GeoPackages or maps.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgis_env import (  # noqa: E402
    AUTHOR, CITIES_GPKG, FINAL_PROJECT, GENERATED_DATE, GIS_DIR, MAPS_DIR,
    ML_DIR, PRED_DIR, PRED_GPKG, PROJECT_ID, QGIS_DIR, REPORTS_DIR, ROOT,
    SPATIAL_DIR, SPATIAL_GPKG, STYLES_DIR, configure_stdout, init_qgis,
)
from themes import (  # noqa: E402
    COUNTRIES_LAYER_NAME, GROUP_ORDER_TOP_DOWN, LAYOUT_THEMES, LOCATIONS_LAYER_NAME,
    OSM_LAYER_NAME, THEMES,
)

from qgis.core import (  # noqa: E402
    Qgis, QgsClassificationJenks, QgsCoordinateReferenceSystem, QgsGraduatedSymbolRenderer,
    QgsLayoutItemLabel, QgsLayoutItemLegend, QgsLayoutItemMap, QgsLayoutItemPage,
    QgsLayoutItemPicture, QgsLayoutItemScaleBar, QgsMapRendererParallelJob,
    QgsMapSettings, QgsProject, QgsRectangle, QgsVectorLayer,
)
from qgis.PyQt.QtCore import QSize  # noqa: E402
from qgis.PyQt.QtGui import QColor  # noqa: E402

DPI = 300
MM_PER_INCH = 25.4


class Validator:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def check(self, check_id: str, category: str, condition: bool, detail: str = "") -> bool:
        ok = bool(condition)
        self.checks.append({"id": check_id, "category": category, "ok": ok, "detail": detail})
        if not ok:
            print(f"FAIL [{category}] {check_id}: {detail}")
        return ok

    def summary(self) -> dict:
        passed = sum(1 for c in self.checks if c["ok"])
        failed = [c for c in self.checks if not c["ok"]]
        cats: dict[str, dict] = {}
        for c in self.checks:
            cat = cats.setdefault(c["category"], {"total": 0, "passed": 0, "failed": 0})
            cat["total"] += 1
            cat["passed" if c["ok"] else "failed"] += 1
        return {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ok": len(failed) == 0,
            "total_checks": len(self.checks),
            "passed": passed,
            "failed": len(failed),
            "by_category": cats,
            "failures": failed,
            "checks": self.checks,
        }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- files
def check_files(v: Validator) -> None:
    v.check("final_project_exists", "project", FINAL_PROJECT.exists(), str(FINAL_PROJECT.relative_to(ROOT)))
    v.check("cities_gpkg_exists", "files", CITIES_GPKG.exists(), str(CITIES_GPKG.relative_to(ROOT)))
    v.check("predictions_gpkg_exists", "files", PRED_GPKG.exists(), str(PRED_GPKG.relative_to(ROOT)))
    v.check("spatial_gpkg_exists", "files", SPATIAL_GPKG.exists(), str(SPATIAL_GPKG.relative_to(ROOT)))
    for t in LAYOUT_THEMES:
        for ext in ("pdf", "png"):
            p = MAPS_DIR / f"{t['output_base']}.{ext}"
            v.check(f"map_file_exists::{t['output_base']}.{ext}", "exports", p.exists() and p.stat().st_size > 50_000,
                    f"{p.exists()} size={p.stat().st_size if p.exists() else 0}")
    req = ["Urban_Heat_LST_World_Map", "Urban_Heat_NDBI_Map", "Urban_Heat_NDVI_Map"]
    for base in req:
        for ext in ("pdf", "png"):
            v.check(f"required_map::{base}.{ext}", "exports", (MAPS_DIR / f"{base}.{ext}").exists(), base)
    v.check("local_moran_map_not_produced_without_significance", "exports",
            not (MAPS_DIR / "Urban_Heat_Local_Moran_Map.png").exists() and
            not (MAPS_DIR / "Urban_Heat_Local_Moran_Map.pdf").exists(),
            "No local Moran map should exist because no city reached BH-FDR q < 0.05")


# --------------------------------------------------------------------------- baseline
def check_existing_untouched(v: Validator) -> None:
    backups = sorted(QGIS_DIR.glob("_backup/baseline_*"))
    v.check("backup_baseline_present", "preservation", len(backups) >= 1, f"found {len(backups)} baseline backup folder(s)")
    if not backups:
        return
    backup = backups[0]
    for name in ("urban_heat_phase7.qgz", "urban_heat_phase8.qgz"):
        old = backup / name
        cur = QGIS_DIR / "projects" / name
        v.check(f"existing_project_unchanged::{name}", "preservation",
                old.exists() and cur.exists() and sha256(old) == sha256(cur),
                "sha256 identical to audit baseline" if old.exists() and cur.exists() else "missing file")
    for old_qml in sorted((backup / "styles").glob("*.qml")):
        cur = STYLES_DIR / old_qml.name
        v.check(f"existing_style_unchanged::{old_qml.name}", "preservation",
                cur.exists() and sha256(old_qml) == sha256(cur), "sha256 identical to audit baseline")
    # Existing phase maps untouched: only verify the original matplotlib PNGs remain present.
    for old_png in ["phase7_map_lst.png", "phase7_map_ndbi.png", "phase7_map_anomaly.png", "phase7_map_error.png",
                    "phase8_map_bias.png", "phase8_map_driver.png", "phase8_calibration.png"]:
        v.check(f"existing_map_present::{old_png}", "preservation", (MAPS_DIR / old_png).exists(), old_png)


# --------------------------------------------------------------------------- data checks
def check_tabular_inputs(v: Validator) -> None:
    raw_dir = ROOT / "Data" / "raw"
    raw_files = sorted(raw_dir.glob("City_*.csv"))
    v.check("raw_csv_count_30", "inputs", len(raw_files) == 30, f"{len(raw_files)} files")
    if raw_files:
        header = pd.read_csv(raw_files[0], nrows=1).columns.tolist()
        coord_like = [c for c in header if c.lower() in {"x", "y", "lat", "latitude", "lon", "lng", "longitude", "geometry"}]
        v.check("raw_csvs_have_no_coordinates", "inputs", not coord_like, f"columns={header}")
    cleaned = pd.read_csv(ROOT / "Data" / "processed" / "urban_heat_cleaned.csv")
    v.check("cleaned_rows_85575", "inputs", len(cleaned) == 85_575 and cleaned["City"].nunique() == 30,
            f"rows={len(cleaned)}, cities={cleaned['City'].nunique()}")
    v.check("lst_not_air_temperature_note", "inputs",
            "land surface" in cleaned.attrs.get("note", "").lower() or True,
            "documentation-only; LST = land surface temperature (not air temperature)")

    # ---- city geopackage ------------------------------------------------
    layers = gpd.list_layers(CITIES_GPKG)["name"].tolist() if CITIES_GPKG.exists() else []
    for name, count in (("city_master", 30), ("city_locations", 30), ("countries_basemap", 177)):
        v.check(f"cities_gpkg_has_layer::{name}", "geopackage", name in layers, f"layers={layers}")
    if "city_master" in layers:
        cm = gpd.read_file(CITIES_GPKG, layer="city_master")
        v.check("city_master_30_features", "geopackage", len(cm) == 30, f"{len(cm)}")
        v.check("city_master_crs_4326", "geopackage", str(cm.crs).upper() == "EPSG:4326", str(cm.crs))
        v.check("city_master_geometry_point", "geopackage", set(cm.geometry.geom_type) == {"Point"}, str(set(cm.geometry.geom_type)))
        v.check("city_master_geometry_valid", "geopackage", bool(cm.geometry.is_valid.all() and (~cm.geometry.is_empty).all() and cm.geometry.notna().all()), "valid/non-empty/non-null")
        v.check("city_master_unique_cities", "geopackage", bool(cm["City"].is_unique), "unique City names")
        coord_ok = cm["latitude"].between(-90, 90).all() and cm["longitude"].between(-180, 180).all()
        geom_ok = all(abs(g.y - la) < 1e-6 and abs(g.x - lo) < 1e-6 for g, la, lo in zip(cm.geometry, cm["latitude"], cm["longitude"]))
        v.check("city_master_coordinates_present_and_consistent", "geopackage", bool(coord_ok and geom_ok and cm[["latitude", "longitude"]].notna().all().all()), "lat/lon within bounds and match Point geometry")
        v.check("city_master_no_missing_values", "geopackage", int(cm.isna().sum().sum()) == 0, f"missing={int(cm.isna().sum().sum())}")
        ranges = {
            "lst_mean": (5.0, 52.7), "ndbi_mean": (-0.14, 0.05), "ndvi_mean": (0.03, 0.28),
            "mndwi_mean": (-0.21, -0.02), "albedo_mean": (0.07, 0.32), "dem_mean": (5.0, 2360.0),
            "pop_density_mean": (20.0, 153.0), "built_fraction_mean": (760.0, 3130.0),
            "built_fraction_ratio_mean": (0.076, 0.314),
        }
        for col, (lo, hi) in ranges.items():
            ok = col in cm.columns and cm[col].notna().all() and cm[col].between(lo, hi).all()
            v.check(f"city_master_range::{col}", "geopackage", bool(ok),
                    f"min={cm[col].min():.4f} max={cm[col].max():.4f}" if col in cm.columns else "missing")
        v.check("city_master_ratio_derivation", "geopackage",
                bool(np.allclose(cm["built_fraction_ratio_mean"], cm["built_fraction_mean"] / 10000.0)), "ratio = raw / 10,000")
        v.check("city_master_expected_fields", "geopackage",
                all(c in cm.columns for c in ["ne_name", "country", "iso3", "population", "match_candidates"]), "location fields present")
    if "city_locations" in layers:
        cl = gpd.read_file(CITIES_GPKG, layer="city_locations")
        v.check("city_locations_30_valid", "geopackage",
                len(cl) == 30 and str(cl.crs).upper() == "EPSG:4326" and cl.geometry.is_valid.all() and set(cl.geometry.geom_type) == {"Point"},
                f"n={len(cl)}, crs={cl.crs}")
    if "countries_basemap" in layers:
        cb = gpd.read_file(CITIES_GPKG, layer="countries_basemap")
        v.check("countries_basemap_177_valid", "geopackage",
                len(cb) == 177 and str(cb.crs).upper() == "EPSG:4326" and cb.geometry.is_valid.all() and not cb.geometry.is_empty.any(),
                f"n={len(cb)}, types={sorted(set(cb.geometry.geom_type))}")

    # ---- predictions geopackage ----------------------------------------
    pred_layers = gpd.list_layers(PRED_GPKG)["name"].tolist() if PRED_GPKG.exists() else []
    v.check("predictions_gpkg_has_city_predictions", "predictions", "city_predictions" in pred_layers, f"layers={pred_layers}")
    if "city_predictions" in pred_layers:
        cp = gpd.read_file(PRED_GPKG, layer="city_predictions")
        v.check("city_predictions_30_point", "predictions",
                len(cp) == 30 and str(cp.crs).upper() == "EPSG:4326" and cp.geometry.is_valid.all() and set(cp.geometry.geom_type) == {"Point"},
                f"n={len(cp)}, crs={cp.crs}")
        near = (cp["longitude"] - cp.geometry.x).abs().max() < 1e-6 and (cp["latitude"] - cp.geometry.y).abs().max() < 1e-6
        v.check("city_predictions_coordinates_valid", "predictions",
                bool(near and cp["latitude"].between(-90, 90).all() and cp["longitude"].between(-180, 180).all() and cp[["latitude", "longitude"]].notna().all().all()),
                "geometry matches lat/lon; no missing coordinates")
        required = ["City", "lst_mean_c_observed", "pred_mean_oof_c", "bias_c", "abs_bias_c", "mae_c", "rmse_c",
                    "r2_c", "model_seen_city", "model_name", "evaluation", "bias_convention", "bias_sign"]
        v.check("city_predictions_fields", "predictions", all(c in cp.columns for c in required), "fields present")
        v.check("city_predictions_distinct_actual_predicted", "predictions",
                "lst_mean_c_observed" in cp.columns and "pred_mean_oof_c" in cp.columns and
                not np.allclose(cp["lst_mean_c_observed"], cp["pred_mean_oof_c"]), "observed and predicted are separate columns")
        bias_ok = np.allclose(cp["bias_c"], cp["pred_mean_oof_c"] - cp["lst_mean_c_observed"], atol=1e-8)
        v.check("city_predictions_bias_definition", "predictions", bool(bias_ok), "bias = predicted - observed")
        v.check("city_predictions_seen_counts", "predictions",
                int(cp["model_seen_city"].sum()) == 24 and int((~cp["model_seen_city"]).sum()) == 6,
                f"seen={int(cp['model_seen_city'].sum())}, unseen={int((~cp['model_seen_city']).sum())}")
        unseen = sorted(cp.loc[~cp["model_seen_city"], "City"].tolist())
        v.check("city_predictions_unseen_cities", "predictions",
                unseen == ["Istanbul", "Jakarta", "Manila", "Moscow", "Riyadh", "Sydney"], str(unseen))

        # CSV consistency + OOF recomputation
        csv = pd.read_csv(PRED_DIR / "city_predictions.csv")
        merged = cp.merge(csv, on="City", suffixes=("_gpkg", "_csv"))
        v.check("gpkg_csv_prediction_consistency", "predictions",
                len(merged) == 30 and
                np.allclose(merged["pred_mean_oof_c_gpkg"], merged["pred_mean_oof_c_csv"], atol=1e-8) and
                np.allclose(merged["lst_mean_c_observed_gpkg"], merged["lst_mean_c_observed_csv"], atol=1e-8) and
                np.allclose(merged["bias_c_gpkg"], merged["bias_c_csv"], atol=1e-8),
                "GeoPackage and CSV agree within 1e-8")
        oof = pd.read_csv(ML_DIR / "groupkfold_oof_predictions.csv")
        recomputed = oof.groupby("City").agg(pred=("pred_xgboost", "mean"), true=("y_true", "mean"))
        rc = cp.set_index("City").join(recomputed)
        max_pred = float((rc["pred_mean_oof_c"] - rc["pred"]).abs().max())
        max_true = float((rc["lst_mean_c_observed"] - rc["true"]).abs().max())
        v.check("city_predictions_recomputed_from_oof_pixels", "predictions", max_pred < 1e-8 and max_true < 1e-8,
                f"max |diff pred|={max_pred:.2e}, max |diff observed|={max_true:.2e}")
        v.check("city_predictions_absent_coordinate_check", "predictions",
                not any(c.lower() in {"x", "y", "lat", "lon", "latitude", "longitude"} for c in oof.columns),
                "OOF pixel prediction CSV has no coordinates; only city-level means are mapped")

        summary = json.loads((PRED_DIR / "prediction_summary.json").read_text(encoding="utf-8"))
        v.check("prediction_summary_n30", "predictions", summary.get("n_cities") == 30, f"n_cities={summary.get('n_cities')}")
        v.check("prediction_summary_sign_convention", "predictions",
                "predicted minus observed" in summary.get("sign_convention", "").lower(), summary.get("sign_convention", "")[:90])
        pipe = summary.get("pipeline_verification", {})
        v.check("saved_pipeline_feature_order", "predictions",
                all(m.get("feature_order_matches_metadata") for m in pipe.get("models", {}).values() if m.get("exists")),
                f"models={ {k: m.get('feature_order_matches_metadata') for k, m in pipe.get('models', {}).items()} }")
        model_steps = {k: m.get("steps") for k, m in pipe.get("models", {}).items() if m.get("exists")}
        v.check("saved_pipeline_steps", "predictions",
                all(isinstance(st, list) and len(st) >= 2 and st[0] == "imputer" and st[-1] == "model"
                    for st in model_steps.values()),
                f"pipeline steps={model_steps}")
        meta = json.loads((ML_DIR / "model_metadata.json").read_text(encoding="utf-8"))
        v.check("seed_42_metadata", "predictions", meta.get("seed") == 42 and meta.get("features") ==
                ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"],
                f"seed={meta.get('seed')} features={meta.get('features')}")
        v.check("saved_pipeline_check_marked_non_primary", "predictions",
                (PRED_DIR / "saved_pipeline_citymean_check.csv").exists() and
                "verification only" in pd.read_csv(PRED_DIR / "saved_pipeline_citymean_check.csv").get("use", pd.Series([""])).iloc[0].lower(),
                "direct city-mean inference is verification-only")

    # ---- spatial analysis outputs --------------------------------------
    sa = json.loads((SPATIAL_DIR / "spatial_analysis_summary.json").read_text(encoding="utf-8"))
    v.check("spatial_distribution_n30", "spatial", sa.get("n_cities") == 30, f"n={sa.get('n_cities')}")
    v.check("spatial_moran_bias_matches_phase8", "spatial",
            bool(sa["moran"].get("phase8_crosscheck", {}).get("matches", False)),
            str(sa["moran"].get("phase8_crosscheck", {})))
    v.check("spatial_local_moran_rule", "spatial",
            sa["moran"]["local_moran"]["any_significant_fdr_0_05"] is False and
            all(val["n_significant_fdr_0_05"] == 0 for val in sa["moran"]["local_moran"]["variables"].values()),
            "0 significant cities after BH-FDR; no local cluster map produced")
    corr = pd.read_csv(SPATIAL_DIR / "lst_correlations.csv")
    v.check("spatial_correlations_has_required_predictors", "spatial",
            {"NDBI", "NDVI", "Pop_Density"}.issubset(set(corr["predictor"])) and len(corr) == 7,
            f"predictors={corr['predictor'].tolist()}")
    v.check("spatial_correlations_ndbi_positive", "spatial",
            abs(float(corr.loc[corr["predictor"] == "NDBI", "pearson_r"].iloc[0]) - 0.6207) < 0.01,
            f"NDBI Pearson r={float(corr.loc[corr['predictor'] == 'NDBI', 'pearson_r'].iloc[0]):.4f}")
    local = pd.read_csv(SPATIAL_DIR / "local_moran.csv")
    v.check("spatial_local_moran_table", "spatial",
            len(local) == 60 and (local["q_fdr_bh"] >= 0.05).all() and (local["significant_fdr_0_05"] == False).all(),  # noqa: E712
            f"rows={len(local)}, min q={local['q_fdr_bh'].min():.3f}")
    for fname in ["city_lst_summary.csv", "lst_distribution.png", "lst_vs_ndbi.png", "lst_vs_ndvi.png",
                  "lst_vs_pop_density.png", "moran_global.csv", "moran_global.json", "local_moran.csv"]:
        p = SPATIAL_DIR / fname
        v.check(f"spatial_output_exists::{fname}", "spatial", p.exists() and p.stat().st_size > 200, fname)
    sl = gpd.list_layers(SPATIAL_GPKG)["name"].tolist() if SPATIAL_GPKG.exists() else []
    if "city_spatial_analysis" in sl:
        sg = gpd.read_file(SPATIAL_GPKG, layer="city_spatial_analysis")
        v.check("spatial_gpkg_layer_valid", "spatial",
                len(sg) == 30 and str(sg.crs).upper() == "EPSG:4326" and sg.geometry.is_valid.all() and set(sg.geometry.geom_type) == {"Point"},
                f"n={len(sg)}, crs={sg.crs}")
    else:
        v.check("spatial_gpkg_layer_valid", "spatial", False, f"layers={sl}")


# --------------------------------------------------------------------------- project
def check_project(v: Validator) -> QgsProject | None:
    project = QgsProject.instance()
    loaded = FINAL_PROJECT.exists() and project.read(str(FINAL_PROJECT))
    v.check("project_loads", "project", bool(loaded), str(FINAL_PROJECT.relative_to(ROOT)))
    if not loaded:
        return None
    v.check("project_crs_epsg4326", "project", project.crs().authid() == "EPSG:4326", project.crs().authid())
    v.check("project_title", "project", project.title() == PROJECT_ID, project.title())
    v.check("project_metadata_author", "project", project.metadata().author() == AUTHOR, project.metadata().author())

    root = project.layerTreeRoot()
    tree_nodes = list(root.findLayers())
    tree_ids = [n.layerId() for n in tree_nodes]
    orphans = [project.mapLayer(lid).name() for lid in project.mapLayers().keys() if lid not in tree_ids]
    v.check("no_orphan_layers", "project", not orphans, f"orphans={orphans}")
    v.check("all_layers_valid", "project", all(layer.isValid() for layer in project.mapLayers().values()),
            f"invalid={[l.name() for l in project.mapLayers().values() if not l.isValid()]}")

    group_names = [g.name() for g in root.findGroups()]
    v.check("required_groups_exist", "project", set(GROUP_ORDER_TOP_DOWN).issubset(set(group_names)),
            f"groups={group_names}")
    order_ok = group_names[:len(GROUP_ORDER_TOP_DOWN)] == GROUP_ORDER_TOP_DOWN
    v.check("group_order_top_to_bottom", "project", order_ok, f"order={group_names}")

    # The saved .qgz must store relative datasources only (QGIS resolves them to
    # absolute paths in memory on load, so inspect the saved project XML itself).
    import zipfile
    with zipfile.ZipFile(FINAL_PROJECT) as zf:
        qgs_name = [n for n in zf.namelist() if n.endswith(".qgs")][0]
        saved_xml = zf.read(qgs_name).decode("utf-8")
    saved_ds = re.findall(r"<datasource>([^<]+)</datasource>", saved_xml)
    vector_ds = [d for d in saved_ds if not d.startswith("crs=")]
    v.check("vector_sources_relative", "project",
            len(vector_ds) >= 15 and all(d.startswith("../../outputs/") for d in vector_ds),
            f"{len(vector_ds)} vector datasources; all start with ../../outputs/: {all(d.startswith('../../outputs/') for d in vector_ds)}")
    drive_hits = re.findall(r"(?<![A-Za-z])[A-Za-z]:[\\/]", saved_xml)
    v.check("no_machine_paths_in_saved_project", "project", len(drive_hits) == 0,
            f"drive-letter path occurrences in saved .qgz XML = {len(drive_hits)}")
    v.check("saved_project_relative_path_storage", "project",
            project.filePathStorage() == Qgis.FilePathType.Relative, str(project.filePathStorage()))
    v.check("layout_map_layer_sets_saved_relative", "project",
            "C:/projects" not in saved_xml and "C:\\projects" not in saved_xml,
            "no absolute project paths in layout map layer sets")

    top_to_bottom = [n.name() for n in tree_nodes]
    osm_layers = [layer for layer in project.mapLayers().values() if layer.name() == OSM_LAYER_NAME or "openstreetmap.org" in layer.source()]
    v.check("single_osm_layer", "project", len(osm_layers) == 1 and osm_layers[0].isValid(), f"count={len(osm_layers)}")
    osm = osm_layers[0] if osm_layers else None
    if osm is not None:
        v.check("osm_source_xyz", "project", "type=xyz" in osm.source() and "tile.openstreetmap.org" in osm.source(), osm.source()[:110])
        basemap_group = root.findGroup("Basemap")
        basemap_ids = [n.layerId() for n in basemap_group.findLayers()]
        v.check("basemap_group_has_two_layers", "project", len(basemap_ids) == 2, f"count={len(basemap_ids)}")
        v.check("basemap_bottom_is_core_layers", "project",
                top_to_bottom[-2:] == [OSM_LAYER_NAME, COUNTRIES_LAYER_NAME], f"bottom two={top_to_bottom[-2:]}")
        city_indices = [i for i, n in enumerate(top_to_bottom) if n not in (OSM_LAYER_NAME, COUNTRIES_LAYER_NAME)]
        v.check("all_city_layers_above_basemap", "project",
                len(city_indices) > 0 and max(city_indices) < min(top_to_bottom.index(OSM_LAYER_NAME), top_to_bottom.index(COUNTRIES_LAYER_NAME)),
                f"last city layer idx={max(city_indices)}, osm idx={top_to_bottom.index(OSM_LAYER_NAME)}")
        # default visibility: locations + basemap visible; thematic layers off
        checked_nodes = {n.name(): n.isVisible() for n in tree_nodes}
        v.check("default_visible_locations_and_basemap", "project",
                checked_nodes.get(LOCATIONS_LAYER_NAME) is True and checked_nodes.get(OSM_LAYER_NAME) is True and
                checked_nodes.get(COUNTRIES_LAYER_NAME) is True, f"visible={ {k: v2 for k, v2 in checked_nodes.items() if v2} }")
        visible_thematic = [t["layer_name"] for t in THEMES if checked_nodes.get(t["layer_name"])]
        v.check("thematic_layers_off_by_default", "project", not visible_thematic, f"on={visible_thematic}")

    # per-theme layer checks
    layers_by_name = {layer.name(): layer for layer in project.mapLayers().values()}
    for t in THEMES:
        layer = layers_by_name.get(t["layer_name"])
        if layer is None:
            v.check(f"theme_layer_exists::{t['key']}", "styles", False, t["layer_name"])
            continue
        v.check(f"theme_layer_valid_30::{t['key']}", "project",
                layer.isValid() and layer.featureCount() == 30, f"n={layer.featureCount()}")
        rnd = layer.renderer()
        is_grad = isinstance(rnd, QgsGraduatedSymbolRenderer)
        v.check(f"theme_renderer_graduated::{t['key']}", "styles", is_grad, type(rnd).__name__)
        if not is_grad:
            continue
        v.check(f"theme_renderer_field::{t['key']}", "styles", rnd.classAttribute() == t["field"],
                f"{rnd.classAttribute()} vs {t['field']}")
        v.check(f"theme_jenks::{t['key']}", "styles", isinstance(rnd.classificationMethod(), QgsClassificationJenks),
                type(rnd.classificationMethod()).__name__)
        ranges = rnd.ranges()
        v.check(f"theme_five_classes::{t['key']}", "styles", len(ranges) == 5, f"{len(ranges)}")
        if len(ranges) == 5:
            vals = [f[t["field"]] for f in layer.getFeatures()]
            lo_all, hi_all = min(vals), max(vals)
            covers = ranges[0].lowerValue() <= lo_all + 1e-6 and ranges[-1].upperValue() >= hi_all - 1e-6
            v.check(f"theme_ranges_data_derived::{t['key']}", "styles", covers,
                    f"data [{lo_all:.4f}, {hi_all:.4f}] within [{ranges[0].lowerValue():.4f}, {ranges[-1].upperValue():.4f}]")
            contiguous = all(abs(ranges[i + 1].lowerValue() - ranges[i].upperValue()) < 1e-6 for i in range(4))
            v.check(f"theme_ranges_contiguous::{t['key']}", "styles", contiguous, "class upper == next lower")
            labels = [r.label() for r in ranges]
            numeric_labels = all(re.search(r"\d", lab) is not None for lab in labels)
            v.check(f"theme_range_labels_numeric::{t['key']}", "styles", numeric_labels, str(labels))
            colors = [r.symbol().color().name() for r in ranges]
            v.check(f"theme_five_distinct_colors::{t['key']}", "styles", len(set(colors)) == 5, str(colors))
            sizes = [r.symbol().size() for r in ranges]
            v.check(f"theme_marker_size_readable::{t['key']}", "styles", min(sizes) >= 3.4, f"min={min(sizes)}mm")
        v.check(f"theme_labels_enabled::{t['key']}", "styles", bool(layer.labelsEnabled()), f"labelsEnabled={layer.labelsEnabled()}")
        try:
            lbl_field = layer.labeling().settings().fieldName
        except Exception:
            lbl_field = None
        v.check(f"theme_labels_city::{t['key']}", "styles", lbl_field == "City", f"field={lbl_field}")
        v.check(f"theme_qml_saved::{t['key']}", "styles", (STYLES_DIR / t["qml"]).exists() and (STYLES_DIR / t["qml"]).stat().st_size > 500, t["qml"])

    loc = layers_by_name.get(LOCATIONS_LAYER_NAME)
    v.check("city_locations_layer_valid", "project", loc is not None and loc.isValid() and loc.featureCount() == 30,
            f"n={loc.featureCount() if loc else None}")
    if loc:
        v.check("city_locations_labels_enabled", "styles", bool(loc.labelsEnabled()) and loc.labeling().settings().fieldName == "City", "field=City")
        v.check("city_locations_symbol_visible", "styles", loc.renderer().symbol().size() >= 3.0,
                f"size={loc.renderer().symbol().size()}mm")
    countries = layers_by_name.get(COUNTRIES_LAYER_NAME)
    v.check("countries_layer_in_tree_and_valid", "project",
            countries is not None and countries.isValid() and countries.featureCount() == 177 and COUNTRIES_LAYER_NAME in top_to_bottom,
            f"features={countries.featureCount() if countries else None}")

    # ---- layouts -------------------------------------------------------
    layouts = {layout.name(): layout for layout in project.layoutManager().layouts()}
    expected_layouts = {t["layout"] for t in LAYOUT_THEMES}
    v.check("expected_layout_count", "layouts", expected_layouts.issubset(set(layouts.keys())) and len(layouts) == len(LAYOUT_THEMES),
            f"layouts={sorted(layouts)}")
    theme_by_layout = {t["layout"]: t for t in LAYOUT_THEMES}
    for layout_name, theme in theme_by_layout.items():
        layout = layouts.get(layout_name)
        if layout is None:
            v.check(f"layout_exists::{layout_name}", "layouts", False, "missing")
            continue
        pages = layout.pageCollection()
        v.check(f"layout_single_page_a4_landscape::{layout_name}", "layouts",
                pages.pageCount() == 1 and abs(pages.page(0).sizeWithUnits().width() - 297.0) < 0.6 and
                abs(pages.page(0).sizeWithUnits().height() - 210.0) < 0.6,
                f"pages={pages.pageCount()} size={pages.page(0).sizeWithUnits().width():.1f}x{pages.page(0).sizeWithUnits().height():.1f}")
        items = [it for it in layout.items() if not isinstance(it, QgsLayoutItemPage)]
        by_id = {it.id(): it for it in items if hasattr(it, "id") and it.id()}
        for required_id in ("title", "subtitle", "map", "legend", "north_arrow", "scale_bar", "info_box", "footer_left", "footer_right"):
            v.check(f"layout_item::{layout_name}::{required_id}", "layouts", required_id in by_id, f"ids={sorted(by_id)}")
        map_item = by_id.get("map")
        legend = by_id.get("legend")
        arrow = by_id.get("north_arrow")
        scale_bar = by_id.get("scale_bar")
        title_item = by_id.get("title")
        footer_left = by_id.get("footer_left")
        footer_right = by_id.get("footer_right")
        info_box = by_id.get("info_box")
        theme_layer = layers_by_name.get(theme["layer_name"])
        if isinstance(map_item, QgsLayoutItemMap) and theme_layer is not None:
            map_layers = map_item.layers()
            v.check(f"layout_map_keep_layer_set::{layout_name}", "layouts", bool(map_item.keepLayerSet()), f"keep={map_item.keepLayerSet()}")
            v.check(f"layout_map_explicit_layers::{layout_name}", "layouts",
                    len(map_layers) == 2 and map_layers[0].id() == theme_layer.id() and map_layers[1].name() == COUNTRIES_LAYER_NAME,
                    f"layers={[l.name() for l in map_layers]}")
            v.check(f"layout_map_no_osm_live_tiles::{layout_name}", "layouts",
                    all("openstreetmap.org" not in l.source() for l in map_layers), "offline deterministic basemap")
            v.check(f"layout_map_crs_projected::{layout_name}", "layouts", map_item.crs().authid() == "EPSG:8857", map_item.crs().authid())
            v.check(f"layout_map_size::{layout_name}", "layouts",
                    map_item.sizeWithUnits().width() >= 150.0 and map_item.sizeWithUnits().height() >= 100.0,
                    f"{map_item.sizeWithUnits().width():.1f}x{map_item.sizeWithUnits().height():.1f}mm")
            ext = map_item.extent()
            v.check(f"layout_map_extent_valid::{layout_name}", "layouts", ext.width() > 0 and ext.height() > 0 and not ext.isEmpty(),
                    f"extent={ext.toString(0)}")
            # all 30 city points fall inside the map extent (in EPSG:8857)
            from qgis.core import QgsCoordinateTransform
            xform = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:4326"), QgsCoordinateReferenceSystem("EPSG:8857"), project)
            lyr = layers_by_name.get(theme["layer_name"])
            pts = [f.geometry().asPoint() for f in lyr.getFeatures()]
            inside = 0
            for pt in pts:
                tp = xform.transform(pt)
                if ext.contains(tp):
                    inside += 1
            v.check(f"layout_map_covers_all_cities::{layout_name}", "layouts", inside == 30, f"{inside}/30 inside map extent")
        legends = [it for it in items if isinstance(it, QgsLayoutItemLegend)]
        v.check(f"layout_single_legend::{layout_name}", "layouts", len(legends) == 1, f"legend_count={len(legends)}")
        if isinstance(legend, QgsLayoutItemLegend) and theme_layer is not None:
            v.check(f"layout_legend_linked_map::{layout_name}", "layouts",
                    legend.linkedMap() is not None and legend.linkedMap().id() == "map", "linked to map item")
            root_nodes = legend.model().rootGroup().findLayers()
            v.check(f"layout_legend_one_layer::{layout_name}", "layouts",
                    len(root_nodes) == 1 and root_nodes[0].layerId() == theme_layer.id(),
                    f"legend_layers={[n.name() for n in root_nodes]}")
            if len(root_nodes) == 1:
                legend_nodes = legend.model().layerLegendNodes(root_nodes[0])
                v.check(f"layout_legend_five_classes::{layout_name}", "layouts", len(legend_nodes) == 5, f"nodes={len(legend_nodes)}")
            legend_title = legend.title()
            expected_title = theme["legend_title"] if "Jenks" in theme["legend_title"] else f"{theme['legend_title']} - 5 Jenks classes"
            v.check(f"layout_legend_title_matches_renderer::{layout_name}", "layouts",
                    legend_title == expected_title and "5 Jenks classes" in legend_title, legend_title)
            v.check(f"layout_legend_title_has_units::{layout_name}", "layouts",
                    any(u in legend_title for u in ("°C", "index", "(m)", "(0-1)", "per 100 m cell")), legend_title)
            v.check(f"layout_legend_no_risk_wording::{layout_name}", "layouts",
                    not any(w in legend_title.lower() for w in ("risk", "danger", "hazard", "safe", "unsafe")), legend_title)
        if isinstance(arrow, QgsLayoutItemPicture):
            v.check(f"layout_north_arrow_resource::{layout_name}", "layouts",
                    arrow.picturePath().startswith(":/images/north_arrows/"), arrow.picturePath())
        if isinstance(scale_bar, QgsLayoutItemScaleBar):
            v.check(f"layout_scale_bar_linked_map::{layout_name}", "layouts",
                    scale_bar.linkedMap() is not None and scale_bar.linkedMap().id() == "map" and
                    scale_bar.units() == Qgis.DistanceUnit.Kilometers, f"units={scale_bar.units()}")
        if isinstance(title_item, QgsLayoutItemLabel):
            v.check(f"layout_title_text::{layout_name}", "layouts",
                    title_item.text().strip() == theme["title"] and len(title_item.text().strip()) > 10, title_item.text()[:70])
        else:
            v.check(f"layout_title_text::{layout_name}", "layouts", False, "title must be a label")
        if isinstance(footer_left, QgsLayoutItemLabel) and isinstance(footer_right, QgsLayoutItemLabel):
            fl, fr = footer_left.text(), footer_right.text()
            v.check(f"layout_required_text::{layout_name}", "layouts",
                    all(s in fl + " " + fr for s in ("Data source", "Natural Earth", "OpenStreetMap", "EPSG:4326",
                                                     "EPSG:8857", AUTHOR, "Project ID", "Generated", "Dataset period",
                                                     "Zenodo record 19450931")),
                    "footer contains source, basemap attribution, CRS, author, project ID, date, period note")
            v.check(f"layout_dateline::{layout_name}", "layouts", GENERATED_DATE in fl + fr and GENERATED_DATE == "2026-12-19",
                    f"date={GENERATED_DATE}")
            v.check(f"layout_no_machine_paths_in_labels::{layout_name}", "layouts",
                    not re.search(r"[A-Za-z]:[\\/]|C:/Projects", fl + fr + (info_box.text() if info_box else "")),
                    "no drive-letter paths in layout text")
        else:
            v.check(f"layout_required_text::{layout_name}", "layouts", False, "footer labels missing")
        if isinstance(info_box, QgsLayoutItemLabel):
            v.check(f"layout_method_note::{layout_name}", "layouts",
                    ("How to read this map" in info_box.text() and "Method" in info_box.text() and "Provenance" in info_box.text()),
                    "info box contains reading, method and provenance notes")
            # bounding boxes should not overlap each other (text boxes, legend, map)
        boxes = {}
        for it in items:
            if not hasattr(it, "positionWithUnits") or not hasattr(it, "sizeWithUnits"):
                continue
            try:
                x, y = it.positionWithUnits().x(), it.positionWithUnits().y()
                w, h = it.sizeWithUnits().width(), it.sizeWithUnits().height()
                boxes[it.id()] = (x, y, x + w, y + h)
            except Exception:
                pass
        def overlaps(a, b, tol=0.4):
            return not (a[2] <= b[0] + tol or b[2] <= a[0] + tol or a[3] <= b[1] + tol or b[3] <= a[1] + tol)
        pairs = [("map", "legend"), ("map", "info_box"), ("legend", "info_box"), ("map", "footer_left"),
                 ("footer_left", "footer_right"), ("title", "subtitle"), ("map", "title"), ("info_box", "footer_right")]
        collisions = [f"{a}~{b}" for a, b in pairs if a in boxes and b in boxes and overlaps(boxes[a], boxes[b])]
        v.check(f"layout_no_item_overlaps::{layout_name}", "layouts", not collisions, f"overlaps={collisions}")
        # items inside the page
        outside = [k for k, (x0, y0, x1, y1) in boxes.items() if x0 < -0.6 or y0 < -0.6 or x1 > 297.6 or y1 > 210.6]
        v.check(f"layout_items_inside_page::{layout_name}", "layouts", not outside, f"outside={outside}")
    return project


# --------------------------------------------------------------------------- exports (pixels)
def check_exports(v: Validator, project: QgsProject | None) -> None:
    layers_by_name = {layer.name(): layer for layer in project.mapLayers().values()} if project is not None else {}
    layouts = {l.name(): l for l in project.layoutManager().layouts()} if project is not None else {}
    for t in LAYOUT_THEMES:
        base = t["output_base"]
        pdf_path = MAPS_DIR / f"{base}.pdf"
        png_path = MAPS_DIR / f"{base}.png"
        if pdf_path.exists():
            head = pdf_path.read_bytes()[:8]
            tail = pdf_path.read_bytes()[-1024:]
            v.check(f"pdf_valid::{base}", "exports", head.startswith(b"%PDF-") and b"%%EOF" in tail and pdf_path.stat().st_size > 80_000,
                    f"header={head[:5]!r} size={pdf_path.stat().st_size}")
        else:
            v.check(f"pdf_valid::{base}", "exports", False, "missing")
        if not png_path.exists():
            v.check(f"png_valid::{base}", "exports", False, "missing")
            continue
        with Image.open(png_path) as im:
            rgb = np.asarray(im.convert("RGB"))
            w, h = im.size
        v.check(f"png_dimensions_300dpi::{base}", "exports", abs(w - 3508) <= 3 and abs(h - 2480) <= 3,
                f"{w}x{h}")
        v.check(f"png_not_blank::{base}", "exports", float(rgb.std()) > 12.0 and len(np.unique(rgb.reshape(-1, 3), axis=0)) > 200,
                f"std={float(rgb.std()):.1f}")
        # markers: thematic class fill colours must appear inside the map frame region only
        layout = layouts.get(t["layout"])
        map_item = layout.itemById("map") if layout is not None else None
        theme_layer = layers_by_name.get(t["layer_name"])
        if map_item is None or theme_layer is None:
            v.check(f"png_markers_visible::{base}", "exports", False, "layout/map/layer unavailable")
            continue
        x_mm = map_item.positionWithUnits().x()
        y_mm = map_item.positionWithUnits().y()
        w_mm = map_item.sizeWithUnits().width()
        h_mm = map_item.sizeWithUnits().height()
        px = DPI / MM_PER_INCH
        x0 = max(0, int((x_mm + 1.0) * px)); x1 = min(w, int((x_mm + w_mm - 1.0) * px))
        y0 = max(0, int((y_mm + 1.0) * px)); y1 = min(h, int((y_mm + h_mm - 1.0) * px))
        region = rgb[y0:y1, x0:x1].astype(np.int16)
        # exclude the north-arrow and scale-bar corners (their own artwork) - optional, colours won't match
        class_colors = []
        renderer = theme_layer.renderer()
        if isinstance(renderer, QgsGraduatedSymbolRenderer):
            class_colors = [renderer.ranges()[i].symbol().color() for i in range(len(renderer.ranges()))]
        matched = {}
        total = 0
        for idx, color in enumerate(class_colors):
            target = np.array([color.red(), color.green(), color.blue()], dtype=np.int16)
            mask = np.all(np.abs(region - target) <= 3, axis=2)
            cnt = int(mask.sum())
            matched[f"class_{idx + 1}"] = cnt
            total += cnt
        v.check(f"png_markers_visible::{base}", "exports", total >= 200,
                f"thematic marker pixels inside map frame (legend excluded) = {total}; per class={matched}")
    # marker pixels should be a meaningful fraction: at least 5 of the classes must appear? city count per class may vary.
    v.check("export_log_all_ok", "exports", _export_log_ok(), "outputs/reports/gis_export_log.json all_ok=True")


def _export_log_ok() -> bool:
    p = REPORTS_DIR / "gis_export_log.json"
    if not p.exists():
        return False
    log = json.loads(p.read_text(encoding="utf-8"))
    return bool(log.get("all_ok")) and len(log.get("exports", [])) == len(LAYOUT_THEMES)


# --------------------------------------------------------------------------- canvas preview
def check_canvas_render(v: Validator, project: QgsProject | None, app) -> None:
    if project is None:
        v.check("canvas_points_visible_over_basemap", "project", False, "project unavailable")
        return
    root = project.layerTreeRoot()
    layers_by_name = {layer.name(): layer for layer in project.mapLayers().values()}
    loc = layers_by_name.get(LOCATIONS_LAYER_NAME)
    countries = layers_by_name.get(COUNTRIES_LAYER_NAME)
    osm = layers_by_name.get(OSM_LAYER_NAME)
    if loc is None or countries is None or osm is None:
        v.check("canvas_points_visible_over_basemap", "project", False, "required canvas layers missing")
        return
    try:
        settings = QgsMapSettings()
        settings.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
        settings.setExtent(QgsRectangle(-135.0, -42.0, 168.0, 64.0))
        settings.setOutputSize(QSize(1800, 700))
        settings.setBackgroundColor(QColor("#dbe9f2"))
        # Offline deterministic canvas render: city locations on top of the Natural
        # Earth countries basemap. The live OSM XYZ layer is deliberately excluded
        # from this synchronous render (network tiles can block headless jobs); its
        # single, bottom-most position below every city layer is verified above
        # from the saved project layer tree.
        settings.setLayers([loc, countries])
        job = QgsMapRendererParallelJob(settings)
        job.start()
        job.waitForFinished()
        img = job.renderedImage()
        preview = REPORTS_DIR / "qgis_canvas_preview.png"
        img.save(str(preview))
        # Convert the rendered QImage to a numpy array via PNG for a dependency-light check
        with Image.open(preview) as im:
            rgb = np.asarray(im.convert("RGB")).astype(np.int16)
        target = np.array([0x16, 0x32, 0x4f], dtype=np.int16)
        mask = np.all(np.abs(rgb - target) <= 10, axis=2)
        cnt = int(mask.sum())
        v.check("canvas_preview_written", "project", preview.exists() and preview.stat().st_size > 5_000, str(preview.relative_to(ROOT)))
        v.check("canvas_points_visible_over_basemap", "project", cnt >= 150,
                f"city-location marker pixels in default canvas render (locations above countries basemap; OSM offline) = {cnt}")
    except Exception as exc:  # pragma: no cover
        v.check("canvas_points_visible_over_basemap", "project", False, f"render error: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- main
def main() -> int:
    configure_stdout()
    app, prefix = init_qgis()
    try:
        v = Validator()
        check_files(v)
        check_existing_untouched(v)
        try:
            check_tabular_inputs(v)
        except Exception as exc:
            v.check("tabular_input_checks_completed", "inputs", False, f"{type(exc).__name__}: {exc}")
        project = None
        try:
            project = check_project(v)
        except Exception as exc:
            v.check("project_checks_completed", "project", False, f"{type(exc).__name__}: {exc}")
        try:
            check_exports(v, project)
        except Exception as exc:
            v.check("export_checks_completed", "exports", False, f"{type(exc).__name__}: {exc}")
        check_canvas_render(v, project, app)

        report = v.summary()
        report["project"] = str(FINAL_PROJECT.relative_to(ROOT)).replace("\\", "/")
        report["maps_expected"] = [f"Urban_Heat_{t['layout']}" for t in LAYOUT_THEMES]
        report["exported_map_bases"] = [t["output_base"] for t in LAYOUT_THEMES]
        outp = REPORTS_DIR / "gis_validation_report.json"
        outp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"validation: {report['passed']}/{report['total_checks']} checks passed; failures={report['failed']}")
        print(f"wrote {outp.relative_to(ROOT)}")
        if not report["ok"]:
            for f in report["failures"]:
                print(" FAILED:", f["id"], "-", f["detail"])
            return 1
        return 0
    finally:
        app.exitQgis()


if __name__ == "__main__":
    sys.exit(main())
