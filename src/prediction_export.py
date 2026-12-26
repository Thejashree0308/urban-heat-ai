"""Phase G - city-level ML prediction export for the final GIS deliverables.

Run with the project venv (Python 3.10):

    .\\.venv\\Scripts\\python.exe -m src.prediction_export

No model is retrained. Primary city predictions are the existing GroupKFold
out-of-fold (OOF) XGBoost predictions aggregated to city means, exactly as in
Phase 8. The saved joblib pipelines are only loaded to verify feature order
and preprocessing; a clearly labelled direct city-mean inference table is
written as a verification-only artefact.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Point

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "outputs" / "ml_results"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
GIS_DIR = PROJECT_ROOT / "outputs" / "gis"
MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"

FEATURES = ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"]
MEAN_COLUMNS = {
    "ndvi_mean": "NDVI",
    "ndbi_mean": "NDBI",
    "mndwi_mean": "MNDWI",
    "albedo_mean": "Albedo",
    "dem_mean": "DEM",
    "pop_density_mean": "Pop_Density",
    "built_fraction_mean": "Built_Fraction",
}
PROVENANCE = (
    "xgboost_group.joblib trained on 24 cities; pixel predictions from "
    "GroupKFold out-of-fold folds; per-city mean of OOF predictions"
)
SIGN_CONVENTION = (
    "bias_c = pred_mean - lst_mean (predicted minus observed). Positive means "
    "the model overestimates LST; negative means underestimation."
)


def _save_figure(fig, path: Path, dpi: int = 220) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")


def verify_pipelines(aggregates: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    """Check saved pipelines without retraining and record the direct check."""
    feature_block = (
        aggregates.set_index("City")[list(MEAN_COLUMNS)]
        .rename(columns=MEAN_COLUMNS)[FEATURES]
    )
    results: dict = {"feature_order_expected": FEATURES, "models": {}}
    check_columns = {"City": aggregates["City"].to_numpy()}
    for model_key, filename in (
        ("xgboost_group", "xgboost_group.joblib"),
        ("xgboost_random", "xgboost_random.joblib"),
        ("random_forest_random", "random_forest_random.joblib"),
        ("linear_random", "linear_random.joblib"),
    ):
        path = MODELS_DIR / filename
        if not path.exists():
            results["models"][model_key] = {"file": filename, "exists": False}
            continue
        pipeline = joblib.load(path)
        observed_features = list(getattr(pipeline, "feature_names_in_", []))
        steps = list(getattr(pipeline, "named_steps", {}).keys())
        info = {
            "file": filename,
            "exists": True,
            "pipeline_type": type(pipeline).__name__,
            "steps": steps,
            "feature_names_in": observed_features,
            "feature_order_matches_metadata": observed_features == FEATURES,
        }
        if observed_features == FEATURES:
            direct = pipeline.predict(feature_block)
            if model_key in ("xgboost_group", "xgboost_random"):
                check_columns[f"direct_{model_key}_citymean_c"] = direct
            if model_key == "xgboost_group":
                oof = predictions.set_index("City").loc[aggregates["City"], "pred_mean"].to_numpy()
                diff = direct - oof
                info["direct_citymean_vs_oof"] = {
                    "mean_direct_c": float(np.mean(direct)),
                    "min_direct_c": float(np.min(direct)),
                    "max_direct_c": float(np.max(direct)),
                    "mae_vs_oof_c": float(np.mean(np.abs(diff))),
                    "max_abs_diff_vs_oof_c": float(np.max(np.abs(diff))),
                    "pearson_r_vs_oof": float(np.corrcoef(direct, oof)[0, 1]),
                    "pearson_r_direct_vs_observed": float(
                        np.corrcoef(direct, predictions.set_index("City").loc[aggregates["City"], "lst_mean"])[0, 1]
                    ),
                }
        results["models"][model_key] = info
    if "direct_xgboost_group_citymean_c" in check_columns:
        check = pd.DataFrame(check_columns)
        check["oof_pred_mean_c"] = predictions.set_index("City").loc[check["City"], "pred_mean"].to_numpy()
        check["observed_lst_mean_c"] = predictions.set_index("City").loc[check["City"], "lst_mean"].to_numpy()
        check["direct_minus_oof_c"] = check["direct_xgboost_group_citymean_c"] - check["oof_pred_mean_c"]
        check["use"] = "verification only - in-sample for 24 seen cities - NOT used for maps or error metrics"
        check.to_csv(PRED_DIR / "saved_pipeline_citymean_check.csv", index=False)
        print("wrote outputs/predictions/saved_pipeline_citymean_check.csv")
    return results


def build_prediction_outputs() -> dict:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    GIS_DIR.mkdir(parents=True, exist_ok=True)

    integ = pd.read_csv(ML_DIR / "city_ml_integration.csv")
    agg = pd.read_csv(ML_DIR / "city_aggregates.csv")
    oof = pd.read_csv(ML_DIR / "groupkfold_oof_predictions.csv")
    metadata = json.loads((ML_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    integration_meta = json.loads((ML_DIR / "integration_metadata.json").read_text(encoding="utf-8"))

    # ---- provenance and consistency checks ---------------------------------
    assert metadata["features"] == FEATURES, "Feature order in metadata changed"
    assert metadata["seed"] == 42
    city_mean = oof.groupby("City").agg(
        oof_pred_mean=("pred_xgboost", "mean"),
        oof_true_mean=("y_true", "mean"),
    )
    merged = integ.set_index("City").join(city_mean)
    max_pred_diff = float((merged["oof_pred_mean"] - merged["pred_mean"]).abs().max())
    max_true_diff = float((merged["oof_true_mean"] - merged["lst_mean"]).abs().max())
    assert max_pred_diff < 1e-9, f"OOF pred_mean mismatch {max_pred_diff}"
    assert max_true_diff < 1e-9, f"OOF y_true mismatch {max_true_diff}"
    bias_recomputed = integ["pred_mean"] - integ["lst_mean"]
    max_bias_diff = float((bias_recomputed - integ["bias_c"]).abs().max())
    assert max_bias_diff < 1e-9, f"bias sign/definition mismatch {max_bias_diff}"

    pipeline_check = verify_pipelines(agg, integ)

    # ---- canonical city predictions table ----------------------------------
    preds = pd.DataFrame(
        {
            "City": integ["City"],
            "country": integ["country"],
            "iso3": integ["iso3"],
            "latitude": integ["latitude"],
            "longitude": integ["longitude"],
            "n": integ["n"].astype(int),
            "model_seen_city": integ["model_seen_city"].astype(bool),
            "lst_mean_c_observed": integ["lst_mean"],
            "pred_mean_oof_c": integ["pred_mean"],
            "pred_std_oof_c": integ["pred_std"],
            "lst_std_c_observed": integ["lst_std"],
            "bias_c": integ["bias_c"],
            "abs_bias_c": integ["bias_c"].abs(),
            "mae_c": integ["mae_c"],
            "rmse_c": integ["rmse_c"],
            "r2_c": integ["r2_c"],
            "resid_p05_c": integ["resid_p05"],
            "resid_p95_c": integ["resid_p95"],
            "driver_transfer": integ["driver_transfer"],
            "driver_agreement": integ["driver_agreement"],
            "driver_transfer_share": integ["driver_transfer_share"],
        }
    ).sort_values("City").reset_index(drop=True)
    preds["bias_sign"] = np.where(preds["bias_c"] >= 0, "overprediction", "underprediction")
    preds["model_name"] = "XGBoost (xgboost_group.joblib)"
    preds["evaluation"] = "GroupKFold out-of-fold (unseen-city), 5 folds"
    preds["bias_convention"] = "bias_c = predicted - observed; positive = overprediction"

    preds.to_csv(PRED_DIR / "city_predictions.csv", index=False)
    print("wrote outputs/predictions/city_predictions.csv")

    residuals = preds.sort_values("bias_c")[
        ["City", "model_seen_city", "lst_mean_c_observed", "pred_mean_oof_c", "bias_c", "abs_bias_c", "mae_c", "rmse_c", "r2_c", "bias_sign"]
    ].reset_index(drop=True)
    residuals.to_csv(PRED_DIR / "city_residuals.csv", index=False)
    print("wrote outputs/predictions/city_residuals.csv")

    # ---- summary json ------------------------------------------------------
    calibration = integration_meta.get("calibration", {})
    seen = sorted(preds.loc[preds["model_seen_city"], "City"].tolist())
    unseen = sorted(preds.loc[~preds["model_seen_city"], "City"].tolist())
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": 42,
        "target": "LST (land surface temperature, not air temperature)",
        "n_cities": int(len(preds)),
        "model_seen_cities": seen,
        "model_unseen_cities": unseen,
        "primary_prediction_source": PROVENANCE,
        "oof_recomputation_check": {
            "max_abs_pred_mean_diff_c": max_pred_diff,
            "max_abs_lst_mean_diff_c": max_true_diff,
            "max_abs_bias_diff_c": max_bias_diff,
        },
        "sign_convention": SIGN_CONVENTION,
        "predicted_range_c": [float(preds["pred_mean_oof_c"].min()), float(preds["pred_mean_oof_c"].max())],
        "observed_range_c": [float(preds["lst_mean_c_observed"].min()), float(preds["lst_mean_c_observed"].max())],
        "bias_range_c": [float(preds["bias_c"].min()), float(preds["bias_c"].max())],
        "rmse_range_c": [float(preds["rmse_c"].min()), float(preds["rmse_c"].max())],
        "largest_positive_bias": preds.loc[preds["bias_c"].idxmax(), ["City", "bias_c"]].to_dict(),
        "largest_negative_bias": preds.loc[preds["bias_c"].idxmin(), ["City", "bias_c"]].to_dict(),
        "calibration_from_phase8": calibration,
        "pipeline_verification": pipeline_check,
    }
    (PRED_DIR / "prediction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote outputs/predictions/prediction_summary.json")

    # ---- charts ------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    colors = np.where(preds["model_seen_city"], "#2c7fb8", "#d7301f")
    ax.scatter(preds["lst_mean_c_observed"], preds["pred_mean_oof_c"], c=colors, s=55, edgecolor="white", linewidth=0.7, zorder=3)
    lims = [0, 58]
    ax.plot(lims, lims, color="#444444", linestyle="--", linewidth=1.1, label="1:1 (perfect prediction)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    for _, row in preds.iterrows():
        ax.annotate(row["City"], (row["lst_mean_c_observed"], row["pred_mean_oof_c"]), xytext=(4, 3), textcoords="offset points", fontsize=6.6, color="#222222")
    ax.set_xlabel("Observed mean LST (°C) — city mean of pixels")
    ax.set_ylabel("Predicted mean LST (°C) — GroupKFold out-of-fold")
    ax.set_title("Observed vs predicted city-mean LST\nXGBoost GroupKFold OOF; bias = predicted − observed", fontsize=11.5, fontweight="bold", loc="left")
    r = calibration.get("pearson_r")
    mae = calibration.get("city_mean_mae")
    mean_bias = calibration.get("mean_bias")
    ax.text(0.02, 0.97, f"Pearson r = {r:.3f}\nCity-mean MAE = {mae:.2f} °C\nMean bias = {mean_bias:+.2f} °C\nWithout London: r = {calibration.get('without_london', {}).get('pearson_r', float('nan')):.3f}", transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb"))
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2c7fb8", markersize=8, label="Model-seen city (OOF fold)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#d7301f", markersize=8, label="Unseen city (never in training)"),
        Line2D([0], [0], color="#444444", linestyle="--", label="1:1 line"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)
    _save_figure(fig, PRED_DIR / "actual_vs_predicted.png")

    plot_res = residuals.sort_values("bias_c")
    fig, ax = plt.subplots(figsize=(8.6, 8.4))
    bar_colors = np.where(plot_res["bias_c"] >= 0, "#c0392b", "#2166ac")
    ax.barh(plot_res["City"], plot_res["bias_c"], color=bar_colors, alpha=0.88, edgecolor="none")
    ax.axvline(0, color="#222222", linewidth=1.0)
    for y, (_, row) in enumerate(plot_res.iterrows()):
        v = row["bias_c"]
        ax.text(v + (1.4 if v >= 0 else -1.4), y, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.0, color="#333333")
    ax.set_xlabel("Prediction bias (predicted − observed LST, °C)")
    ax.set_ylabel("City")
    ax.set_title("City-level prediction bias, XGBoost GroupKFold OOF\nPositive = overprediction; negative = underestimation", fontsize=11.5, fontweight="bold", loc="left")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(plot_res["bias_c"].min() - 10, plot_res["bias_c"].max() + 10)
    _save_figure(fig, PRED_DIR / "prediction_residuals.png")

    # ---- GeoPackage --------------------------------------------------------
    geometry = [Point(lon, lat) for lon, lat in zip(preds["longitude"], preds["latitude"])]
    gdf = gpd.GeoDataFrame(preds.copy(), geometry=geometry, crs="EPSG:4326")
    gpkg = GIS_DIR / "urban_heat_predictions.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    gdf.to_file(gpkg, layer="city_predictions", driver="GPKG", engine="pyogrio")
    print(f"wrote {gpkg.relative_to(PROJECT_ROOT)} (layer city_predictions, {len(gdf)} features)")
    return summary


if __name__ == "__main__":
    build_prediction_outputs()
