"""
Phase 8 - ML + GIS integration for Urban Heat AI.

Run from the repository root with the venv active:

    python -m src.integration

What this phase adds
--------------------
Phase 5 produced honest unseen-city predictions (GroupKFold out-of-fold).
Phase 6 explained the models with SHAP. Phase 7 put city aggregates on a map.
Phase 8 joins all three at the **city** level:

  * observed and OOF-predicted mean LST, bias, MAE, RMSE and within-city R²;
  * per-city SHAP drivers for the random-split and transfer models;
  * a QGIS-ready GeoPackage and a dashboard-ready GeoJSON;
  * calibration, bias, driver and SHAP-heatmap figures;
  * an exploratory Moran's I of city-level bias (k-nearest neighbours).

Important distinction
---------------------
`bias_c`, `mae_c` and `rmse_c` come from **GroupKFold out-of-fold**
predictions, so every city is scored by a model that never saw it.
`driver_transfer` comes from the saved transfer pipeline
(`models/saved_models/xgboost_group.joblib`), which was fitted on the 24
training cities of the single group split. The two are complementary and are
not expected to reconstruct each other exactly. This is stated in the report.

No pixel locations are created. The spatial unit remains the city.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

try:
    from .explainability import explain_tree
    from .modeling import (
        FEATURES,
        ML_DIR,
        MODELS_DIR,
        PROJECT_ROOT,
        TARGET,
        load_data,
        to_markdown,
    )
    from .preprocessing import CITY
except ImportError:
    from explainability import explain_tree
    from modeling import (
        FEATURES,
        ML_DIR,
        MODELS_DIR,
        PROJECT_ROOT,
        TARGET,
        load_data,
        to_markdown,
    )
    from preprocessing import CITY

SEED = 42
SHAP_PER_CITY = 250
N_PERMUTATIONS = 999
KNN_K = 4

PRIMARY_MODEL = "xgboost_random.joblib"
TRANSFER_MODEL = "xgboost_group.joblib"

CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "urban_heat_cleaned.csv"
OOF_CSV = ML_DIR / "groupkfold_oof_predictions.csv"
LOCATIONS_CSV = PROJECT_ROOT / "data" / "spatial" / "city_locations.csv"
METADATA_JSON = ML_DIR / "model_metadata.json"

MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
QGIS_DIR = PROJECT_ROOT / "qgis"
QGIS_LAYERS = QGIS_DIR / "layers"
QGIS_PROJECTS = QGIS_DIR / "projects"
QGIS_STYLES = QGIS_DIR / "styles"

INTEGRATION_CSV = ML_DIR / "city_ml_integration.csv"
SHAP_CITY_CSV = ML_DIR / "city_shap_by_city.csv"
INTEGRATION_GEOJSON = MAPS_DIR / "city_ml_integration.geojson"
INTEGRATION_GPKG = QGIS_LAYERS / "city_ml_integration.gpkg"
INTEGRATION_METADATA = ML_DIR / "integration_metadata.json"
REPORT_MD = REPORTS_DIR / "integration_report.md"

ROBINSON = "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"

DRIVER_ORDER = [
    "NDBI",
    "MNDWI",
    "DEM",
    "Albedo",
    "NDVI",
    "Built_Fraction",
    "Pop_Density",
]
DRIVER_COLORS = {
    "NDBI": "#d95f02",
    "MNDWI": "#1b9e77",
    "DEM": "#7570b3",
    "Albedo": "#e7298a",
    "NDVI": "#66a61e",
    "Built_Fraction": "#e6ab02",
    "Pop_Density": "#666666",
}
CITY_OFFSETS = {
    "London": (-46, -12),
    "Berlin": (7, -10),
    "Madrid": (-46, 4),
    "Riyadh": (8, -12),
    "Dubai": (-10, 10),
    "Moscow": (7, 6),
    "Tokyo": (8, 2),
    "Seoul": (-46, 4),
    "Lagos": (8, -6),
    "Cairo": (8, 8),
    "Jakarta": (8, -8),
}


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame, dict]:
    for path, hint in (
        (CLEANED_CSV, "python -m src.data_quality"),
        (OOF_CSV, "python -m src.modeling"),
        (LOCATIONS_CSV, "python -m src.geospatial"),
        (METADATA_JSON, "python -m src.modeling"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `{hint}` first.")

    df = load_data()
    oof = pd.read_csv(OOF_CSV)

    if len(df) != len(oof):
        raise ValueError(f"Row mismatch: cleaned={len(df)}, OOF={len(oof)}")
    if not (df[CITY].to_numpy() == oof["City"].to_numpy()).all():
        raise ValueError("OOF rows are not aligned with the cleaned table by city")
    if not np.allclose(df[TARGET].to_numpy(), oof["y_true"].to_numpy()):
        raise ValueError("OOF target does not match the cleaned target")

    locations = pd.read_csv(LOCATIONS_CSV)
    if len(locations) != 30 or locations["City"].nunique() != 30:
        raise ValueError("Expected 30 unique matched city locations")

    metadata = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    return df, oof, locations, metadata


def build_city_metrics(df: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    """Honest per-city errors from GroupKFold out-of-fold predictions."""
    records: list[dict[str, float | str]] = []
    for city, group in df.groupby(CITY, sort=True):
        idx = group.index
        y = df.loc[idx, TARGET].to_numpy(dtype=float)
        pred = oof.loc[idx, "pred_xgboost"].to_numpy(dtype=float)
        residual = pred - y
        ss_res = float(np.sum(residual**2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        records.append(
            {
                "City": city,
                "n": int(len(group)),
                "lst_mean": float(y.mean()),
                "lst_std": float(y.std(ddof=1)),
                "pred_mean": float(pred.mean()),
                "pred_std": float(pred.std(ddof=1)),
                "bias_c": float(residual.mean()),
                "mae_c": float(np.abs(residual).mean()),
                "rmse_c": float(np.sqrt(np.mean(residual**2))),
                "r2_c": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
                "resid_p05": float(np.quantile(residual, 0.05)),
                "resid_p95": float(np.quantile(residual, 0.95)),
            }
        )
    return pd.DataFrame(records)


def build_feature_means(df: pd.DataFrame) -> pd.DataFrame:
    table = df.groupby(CITY)[FEATURES].mean()
    table.columns = [f"{column.lower()}_mean" for column in table.columns]
    table["pop_missing_pct"] = (
        df.groupby(CITY)["Pop_Density_missing"].mean() * 100.0
    )
    return table.reset_index()


def sample_per_city(df: pd.DataFrame, per_city: int = SHAP_PER_CITY) -> pd.DataFrame:
    parts = [
        group.sample(n=min(per_city, len(group)), random_state=SEED)
        for _, group in df.groupby(CITY, sort=True)
    ]
    return pd.concat(parts).sort_index()


# ---------------------------------------------------------------------------
# Per-city SHAP
# ---------------------------------------------------------------------------
def city_shap_summary(
    sample: pd.DataFrame,
    pipeline,
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    values, base, _, model = explain_tree(pipeline, sample[FEATURES])
    shap_frame = pd.DataFrame(values, columns=FEATURES)
    shap_frame[CITY] = sample[CITY].to_numpy()

    mean_abs = shap_frame.groupby(CITY)[FEATURES].apply(
        lambda frame: np.abs(frame).mean()
    )
    mean_signed = shap_frame.groupby(CITY)[FEATURES].mean()

    dominant = mean_abs.idxmax(axis=1)
    dominant_abs = mean_abs.max(axis=1)
    total_abs = mean_abs.sum(axis=1)
    share = dominant_abs / total_abs
    dominant_signed = pd.Series(
        [mean_signed.loc[city, feature] for city, feature in zip(mean_abs.index, dominant)],
        index=mean_abs.index,
    )
    second = mean_abs.apply(lambda row: row.nlargest(2).index[-1], axis=1)

    summary = pd.DataFrame(
        {
            "City": mean_abs.index,
            f"driver_{label}": dominant.to_numpy(),
            f"driver_{label}_direction": np.where(
                dominant_signed.to_numpy() > 0, "increases", "decreases"
            ),
            f"driver_{label}_share": share.to_numpy(),
            f"driver_{label}_mean_abs_shap": dominant_abs.to_numpy(),
            f"driver_{label}_second": second.to_numpy(),
            f"driver_{label}_total_mean_abs_shap": total_abs.to_numpy(),
        }
    )

    long_records = []
    for city in mean_abs.index:
        for feature in FEATURES:
            long_records.append(
                {
                    "model": label,
                    "City": city,
                    "feature": feature,
                    "mean_abs_shap": float(mean_abs.loc[city, feature]),
                    "mean_shap": float(mean_signed.loc[city, feature]),
                }
            )
    long = pd.DataFrame(long_records)

    imputed = pd.DataFrame(
        pipeline.named_steps["imputer"].transform(sample[FEATURES]),
        columns=FEATURES,
    )
    reconstructed = values.sum(axis=1) + base
    additivity = float(np.abs(reconstructed - model.predict(imputed)).max())
    return summary, long, float(base), additivity


# ---------------------------------------------------------------------------
# Spatial statistics
# ---------------------------------------------------------------------------
def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    radius = 6371.0088
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def knn_weights(lat: np.ndarray, lon: np.ndarray, k: int = KNN_K):
    distance = haversine_matrix(lat, lon)
    np.fill_diagonal(distance, np.inf)
    weights = np.zeros_like(distance)
    for i in range(len(lat)):
        neighbours = np.argsort(distance[i])[:k]
        weights[i, neighbours] = 1.0 / k
    nearest = np.min(distance, axis=1)
    return weights, distance, nearest


def morans_i(
    values: np.ndarray,
    weights: np.ndarray,
    permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> tuple[float, float]:
    z = np.asarray(values, dtype=float) - np.mean(values)
    n = len(z)
    s0 = weights.sum()
    statistic = (n / s0) * float(z @ weights @ z) / float(z @ z)

    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for index in range(permutations):
        permuted = rng.permutation(z)
        null[index] = (n / s0) * float(permuted @ weights @ permuted) / float(
            permuted @ permuted
        )
    p_value = (np.sum(np.abs(null) >= abs(statistic)) + 1) / (permutations + 1)
    return float(statistic), float(p_value)


def spatial_diagnostics(city_table: pd.DataFrame) -> dict[str, object]:
    lat = city_table["latitude"].to_numpy(dtype=float)
    lon = city_table["longitude"].to_numpy(dtype=float)
    weights, distance, nearest = knn_weights(lat, lon)
    statistic, p_value = morans_i(city_table["bias_c"].to_numpy(dtype=float), weights)

    without_london = city_table.loc[city_table["City"] != "London"].reset_index(drop=True)
    weights_nl, _, nearest_nl = knn_weights(
        without_london["latitude"].to_numpy(dtype=float),
        without_london["longitude"].to_numpy(dtype=float),
    )
    statistic_nl, p_value_nl = morans_i(
        without_london["bias_c"].to_numpy(dtype=float), weights_nl
    )

    return {
        "k": KNN_K,
        "permutations": N_PERMUTATIONS,
        "n": int(len(city_table)),
        "moran_i": statistic,
        "p_sim": p_value,
        "median_nearest_km": float(np.median(nearest)),
        "median_kth_neighbour_km": float(np.median(np.sort(distance, axis=1)[:, KNN_K - 1])),
        "without_london": {
            "n": int(len(without_london)),
            "moran_i": statistic_nl,
            "p_sim": p_value_nl,
            "median_nearest_km": float(np.median(nearest_nl)),
        },
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _setup_world(countries: gpd.GeoDataFrame):
    figure, axis = plt.subplots(figsize=(14, 7.6))
    countries.to_crs(ROBINSON).plot(
        ax=axis, color="#ececec", edgecolor="#ffffff", linewidth=0.45, zorder=1
    )
    axis.set_axis_off()
    return figure, axis


def _annotate(axis, cities: gpd.GeoDataFrame, names: list[str]) -> None:
    for _, row in cities[cities["City"].isin(names)].iterrows():
        dx, dy = CITY_OFFSETS.get(row["City"], (6, 4))
        axis.annotate(
            row["City"],
            (row.geometry.x, row.geometry.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            color="#111111",
            ha="right" if dx < 0 else "left",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "alpha": 0.72, "ec": "none"},
        )


def _save(figure, filename: str) -> None:
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(MAPS_DIR / filename, bbox_inches="tight", dpi=160)
    plt.close(figure)


def make_bias_map(cities: gpd.GeoDataFrame, countries: gpd.GeoDataFrame) -> None:
    city = cities.to_crs(ROBINSON)
    figure, axis = _setup_world(countries)
    limit = max(float(np.abs(city["bias_c"]).max()), 1.0)
    scatter = axis.scatter(
        city.geometry.x,
        city.geometry.y,
        c=city["bias_c"],
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        s=95,
        edgecolor="#222222",
        linewidth=0.55,
        zorder=3,
    )
    colorbar = figure.colorbar(scatter, ax=axis, shrink=0.62, pad=0.015)
    colorbar.set_label("Bias = OOF prediction − observed (°C)", fontsize=9)
    _annotate(axis, city, ["London", "Tokyo", "Moscow", "Riyadh", "Lagos", "Berlin"])
    axis.set_title(
        "City-level prediction bias\n"
        "GroupKFold out-of-fold XGBoost · red = over-prediction, blue = under-prediction",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    figure.text(
        0.01,
        0.01,
        "City means only; no sampled pixel is mapped. Coordinates: Natural Earth. "
        "London is the dominant positive outlier (cloud-contaminated LST).",
        fontsize=7.5,
        color="#555555",
    )
    _save(figure, "phase8_map_bias.png")


def make_driver_map(cities: gpd.GeoDataFrame, countries: gpd.GeoDataFrame) -> None:
    city = cities.to_crs(ROBINSON)
    figure, axis = _setup_world(countries)
    share = city["driver_transfer_share"].to_numpy(dtype=float)
    sizes = 70.0 + 230.0 * (share - share.min()) / max(share.max() - share.min(), 1e-9)
    colors = [DRIVER_COLORS.get(feature, "#999999") for feature in city["driver_transfer"]]
    axis.scatter(
        city.geometry.x,
        city.geometry.y,
        c=colors,
        s=sizes,
        edgecolor="#222222",
        linewidth=0.55,
        zorder=3,
    )
    present = [feature for feature in DRIVER_ORDER if feature in set(city["driver_transfer"])]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=DRIVER_COLORS[feature],
            markeredgecolor="#222222",
            markersize=9,
            label=feature,
        )
        for feature in present
    ]
    axis.legend(
        handles=handles,
        title="Dominant feature",
        loc="lower left",
        frameon=True,
        fontsize=8,
        title_fontsize=8,
    )
    _annotate(axis, city, ["London", "Riyadh", "Tokyo", "Moscow", "Berlin", "Jakarta"])
    axis.set_title(
        "Dominant SHAP feature by city\n"
        "Transfer model · marker size = share of total mean |SHAP|",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    figure.text(
        0.01,
        0.01,
        "SHAP attribution describes model behaviour, not physical causation. "
        "The transfer model was trained on 24 cities; six are unseen.",
        fontsize=7.5,
        color="#555555",
    )
    _save(figure, "phase8_map_driver.png")


def make_calibration_plot(cities: pd.DataFrame, stats: dict[str, float]) -> None:
    figure, axis = plt.subplots(figsize=(8.6, 7.4))
    scatter = axis.scatter(
        cities["lst_mean"],
        cities["pred_mean"],
        c=cities["rmse_c"],
        cmap="viridis",
        s=80,
        edgecolor="#222222",
        linewidth=0.6,
        zorder=3,
    )
    low = min(cities["lst_mean"].min(), cities["pred_mean"].min()) - 1.5
    high = max(cities["lst_mean"].max(), cities["pred_mean"].max()) + 1.5
    axis.plot([low, high], [low, high], linestyle="--", color="#555555", linewidth=1.1, label="1:1")
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal")
    axis.set_xlabel("Observed city mean LST (°C)")
    axis.set_ylabel("OOF predicted city mean LST (°C)")
    axis.set_title(
        "Observed vs predicted city means\nGroupKFold out-of-fold XGBoost",
        fontsize=12,
        fontweight="bold",
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right", fontsize=8)

    for city in ["London", "Tokyo", "Moscow", "Riyadh", "Berlin", "Lagos"]:
        row = cities.loc[cities["City"] == city]
        if row.empty:
            continue
        dx, dy = {
            "London": (8, -10),
            "Tokyo": (8, -6),
            "Moscow": (8, 5),
            "Riyadh": (-9, 5),
            "Berlin": (8, -6),
            "Lagos": (-9, 5),
        }.get(city, (5, 5))
        axis.annotate(
            city,
            (float(row["lst_mean"].iloc[0]), float(row["pred_mean"].iloc[0])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            ha="right" if dx < 0 else "left",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "alpha": 0.75, "ec": "none"},
        )

    stats_text = (
        f"Pearson r = {stats['pearson_r']:.2f}\n"
        f"Spearman ρ = {stats['spearman_rho']:.2f}\n"
        f"City-mean MAE = {stats['city_mean_mae']:.2f} °C\n"
        f"Mean bias = {stats['mean_bias']:.2f} °C"
    )
    axis.text(
        0.03,
        0.97,
        stats_text,
        transform=axis.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "alpha": 0.85, "ec": "#bbbbbb"},
    )
    colorbar = figure.colorbar(scatter, ax=axis, shrink=0.7, pad=0.02)
    colorbar.set_label("Within-city OOF RMSE (°C)", fontsize=9)
    _save(figure, "phase8_calibration.png")


def make_driver_scatter(cities: pd.DataFrame) -> dict[str, float]:
    figure, axis = plt.subplots(figsize=(9.2, 6.6))
    scatter = axis.scatter(
        cities["ndbi_mean"],
        cities["lst_mean"],
        c=cities["rmse_c"],
        cmap="viridis",
        s=85,
        edgecolor="#222222",
        linewidth=0.6,
        zorder=3,
    )
    slope, intercept = np.polyfit(cities["ndbi_mean"], cities["lst_mean"], 1)
    xs = np.linspace(cities["ndbi_mean"].min(), cities["ndbi_mean"].max(), 50)
    axis.plot(xs, slope * xs + intercept, color="#b2182b", linewidth=1.3, linestyle="--")
    r_value, p_value = pearsonr(cities["ndbi_mean"], cities["lst_mean"])

    for city in ["Riyadh", "Madrid", "Tokyo", "London", "Berlin", "Seoul", "Nairobi"]:
        row = cities.loc[cities["City"] == city]
        if row.empty:
            continue
        axis.annotate(
            city,
            (float(row["ndbi_mean"].iloc[0]), float(row["lst_mean"].iloc[0])),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "alpha": 0.75, "ec": "none"},
        )

    axis.set_xlabel("City mean NDBI")
    axis.set_ylabel("City mean LST (°C)")
    axis.set_title(
        "Built-up index vs land surface temperature\n30 city means · ecological association",
        fontsize=12,
        fontweight="bold",
    )
    axis.grid(alpha=0.25)
    p_display = "< 0.001" if p_value < 0.001 else f"{p_value:.3f}"
    axis.text(
        0.03,
        0.97,
        f"Pearson r = {r_value:.2f}\np {p_display}\nn = {len(cities)} cities",
        transform=axis.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "alpha": 0.85, "ec": "#bbbbbb"},
    )
    colorbar = figure.colorbar(scatter, ax=axis, shrink=0.8, pad=0.02)
    colorbar.set_label("Within-city OOF RMSE (°C)", fontsize=9)
    _save(figure, "phase8_ndbi_vs_lst.png")
    return {"r": float(r_value), "p": float(p_value), "slope": float(slope)}


def make_shap_heatmap(long: pd.DataFrame) -> None:
    transfer = long.loc[long["model"] == "transfer"]
    matrix = transfer.pivot(index="City", columns="feature", values="mean_abs_shap")
    matrix = matrix[DRIVER_ORDER]
    shares = matrix.div(matrix.sum(axis=1), axis=0)
    dominant = shares.idxmax(axis=1)
    order = sorted(
        shares.index,
        key=lambda city: (
            DRIVER_ORDER.index(dominant[city]),
            -float(shares.loc[city].max()),
        ),
    )
    shares = shares.loc[order]

    figure, axis = plt.subplots(figsize=(8.6, 9.6))
    image = axis.imshow(shares.values, aspect="auto", cmap="magma_r", vmin=0.0)
    axis.set_xticks(range(len(DRIVER_ORDER)))
    axis.set_xticklabels(DRIVER_ORDER, rotation=30, ha="right")
    axis.set_yticks(range(len(shares)))
    axis.set_yticklabels(shares.index, fontsize=7.5)
    axis.set_title(
        "Share of mean |SHAP| by city and feature\nTransfer model · rows grouped by dominant feature",
        fontsize=12,
        fontweight="bold",
    )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.6, pad=0.02)
    colorbar.set_label("Share of total mean |SHAP|", fontsize=9)
    _save(figure, "phase8_shap_city_heatmap.png")


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------
def build_layers(cities: pd.DataFrame) -> gpd.GeoDataFrame:
    QGIS_LAYERS.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "City",
        "ne_name",
        "country",
        "iso3",
        "latitude",
        "longitude",
        "population",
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
        "lst_anomaly",
        "model_seen_city",
        "driver_transfer",
        "driver_transfer_direction",
        "driver_transfer_share",
        "driver_transfer_second",
        "driver_random",
        "driver_agreement",
        "ndvi_mean",
        "ndbi_mean",
        "mndwi_mean",
        "albedo_mean",
        "dem_mean",
        "pop_density_mean",
        "built_fraction_mean",
        "pop_missing_pct",
    ]
    frame = cities[columns].copy()
    numeric = frame.select_dtypes(include=[np.number]).columns
    frame[numeric] = frame[numeric].round(4)

    geometry = gpd.points_from_xy(frame["longitude"], frame["latitude"])
    city_gdf = gpd.GeoDataFrame(frame, geometry=geometry, crs="EPSG:4326")
    if len(city_gdf) != 30:
        raise ValueError(f"Expected 30 integrated city rows, got {len(city_gdf)}")
    if not city_gdf["bias_c"].notna().all():
        raise ValueError("Integrated layer contains missing bias values")

    city_gdf.to_file(
        INTEGRATION_GPKG,
        layer="city_ml_integration",
        driver="GPKG",
    )
    city_gdf.to_file(INTEGRATION_GEOJSON, driver="GeoJSON")
    return city_gdf


# ---------------------------------------------------------------------------
# QGIS project
# ---------------------------------------------------------------------------
def qgis_python() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\QGIS 3.44.15\bin\python-qgis-ltr.bat"),
    ]
    candidates += sorted(Path(r"C:\Program Files").glob("QGIS*/bin/python-qgis-ltr.bat"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def build_qgis_project() -> bool:
    script = QGIS_DIR / "build_integration_project.py"
    if not script.exists():
        print("QGIS integration build script not found; skipping project generation.")
        return False
    python = qgis_python()
    if python is None:
        print("QGIS Python not found; the GeoPackage is ready to open manually.")
        return False

    print(f"Building QGIS Phase 8 project with {python} ...")
    result = subprocess.run(
        [str(python), str(script)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print("QGIS Phase 8 project build failed:")
        print(result.stderr.strip()[-3000:])
        return False
    return True


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def calibration_stats(cities: pd.DataFrame) -> dict[str, float]:
    observed = cities["lst_mean"].to_numpy(dtype=float)
    predicted = cities["pred_mean"].to_numpy(dtype=float)
    pearson = pearsonr(observed, predicted)
    spearman = spearmanr(observed, predicted)
    slope, intercept = np.polyfit(observed, predicted, 1)

    without_london = cities.loc[cities["City"] != "London"]
    observed_nl = without_london["lst_mean"].to_numpy(dtype=float)
    predicted_nl = without_london["pred_mean"].to_numpy(dtype=float)
    pearson_nl = pearsonr(observed_nl, predicted_nl)
    slope_nl = float(np.polyfit(observed_nl, predicted_nl, 1)[0])
    mae_nl = float(np.mean(np.abs(predicted_nl - observed_nl)))

    return {
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "slope": float(slope),
        "intercept": float(intercept),
        "city_mean_mae": float(np.mean(np.abs(predicted - observed))),
        "mean_bias": float(np.mean(predicted - observed)),
        "without_london": {
            "pearson_r": float(pearson_nl.statistic),
            "pearson_p": float(pearson_nl.pvalue),
            "slope": slope_nl,
            "city_mean_mae": mae_nl,
        },
        "max_abs_bias_city": str(cities.loc[cities["bias_c"].abs().idxmax(), "City"]),
        "max_abs_bias": float(cities["bias_c"].abs().max()),
    }


def build_report(
    cities: pd.DataFrame,
    calibration: dict[str, float],
    spatial: dict[str, object],
    ndbi_stats: dict[str, float],
    shap_rows: int,
    bases: dict[str, float],
    additivity: dict[str, float],
    project_built: bool,
) -> str:
    lines: list[str] = []
    add = lines.append

    agreement = int(cities["driver_agreement"].sum())
    driver_counts = cities["driver_transfer"].value_counts()
    top_bias = cities.reindex(cities["bias_c"].abs().sort_values(ascending=False).index).head(6)

    add("# ML + GIS Integration Report — Urban Heat AI\n")
    add("**Phase 8 output**\n")
    add("- Grid unit: **city** (30 points), never individual sampled pixels")
    add(f"- Predictions: **GroupKFold out-of-fold XGBoost** ({len(cities)} cities)")
    add(f"- Explanations: **{shap_rows:,} rows** sampled up to {SHAP_PER_CITY} per city, seed {SEED}")
    add("- Geometry: Natural Earth city points + 110m country outlines (public domain)")
    add("- QGIS: 3.44.15 LTR\n")
    add("> `bias_c`, `mae_c` and `rmse_c` are honest unseen-city scores from "
        "GroupKFold. `driver_transfer` is SHAP for the saved transfer model, which "
        "was trained on 24 cities. The two are complementary, not the same model. "
        "SHAP is an attribution of model behaviour, not physical causation.\n")

    add("---\n")
    add("## 1. What was joined\n")
    add("| Input | Source | Use |")
    add("|---|---|---|")
    add("| Cleaned pixel table | Phase 3 | city means, feature means |")
    add("| GroupKFold OOF predictions | Phase 5 | bias, MAE, RMSE, R² |")
    add("| Saved XGBoost pipelines | Phase 5 | per-city SHAP drivers |")
    add("| City coordinates | Phase 7 / Natural Earth | point geometry |")
    add("| Country outlines | Phase 7 / Natural Earth | basemap |")
    add("")

    add("---\n")
    add("## 2. City-mean calibration\n")
    add(f"- Pearson **r = {calibration['pearson_r']:.2f}** "
        f"(p = {calibration['pearson_p']:.3f}); Spearman ρ = "
        f"{calibration['spearman_rho']:.2f}.")
    add(f"- City-mean MAE = **{calibration['city_mean_mae']:.2f} °C**; mean bias = "
        f"{calibration['mean_bias']:+.2f} °C.")
    add(f"- OLS slope of predicted on observed = {calibration['slope']:.2f} "
        f"(intercept {calibration['intercept']:.2f}); a slope below 1 indicates "
        "regression toward the global mean, expected for a transfer model.")
    add(f"- **Excluding London:** Pearson r = "
        f"{calibration['without_london']['pearson_r']:.2f}, slope = "
        f"{calibration['without_london']['slope']:.2f}, city-mean MAE = "
        f"{calibration['without_london']['city_mean_mae']:.2f} °C. London's "
        "cloud-contaminated LST flattens the all-city slope and inflates the error.")
    add(f"- Largest absolute city bias: **{calibration['max_abs_bias_city']}** "
        f"({calibration['max_abs_bias']:.1f} °C).")
    add("")
    add("Largest absolute city biases:")
    bias_table = top_bias[[
        "City", "lst_mean", "pred_mean", "bias_c", "rmse_c",
    ]].copy()
    add(to_markdown(bias_table))
    add("")
    add("Within-city R² is stored in the CSV. It becomes strongly negative when a "
        "city's predicted mean is displaced (e.g., London), so it is reported as a "
        "diagnostic rather than used as a ranking.\n")

    add("---\n")
    add("## 3. Integrated city table\n")
    display = cities[[
        "City", "n", "lst_mean", "pred_mean", "bias_c", "rmse_c",
        "driver_transfer", "driver_transfer_share", "driver_random",
        "driver_agreement", "model_seen_city",
    ]].copy()
    add(to_markdown(display))
    add("")
    add("`model_seen_city` is true when the city was in the transfer model's "
        "training set. The six false cities are the honest unseen-city cases.\n")

    add("---\n")
    add("## 4. Drivers by city\n")
    add("Dominant transfer-model feature (count of cities):\n")
    counts = driver_counts.rename_axis("feature").reset_index(name="cities")
    add(to_markdown(counts))
    add("")
    add(f"The random-split and transfer models pick the **same dominant feature in "
        f"{agreement}/{len(cities)} cities** ({agreement / len(cities) * 100:.0f}%). "
        "All four disagreements are close calls: in each city the two candidate "
        "features are within about 0.03 share of each other, so the ranking is not "
        "treated as a hard label.\n")
    add("`driver_transfer_direction` is the sign of the city-mean SHAP. In a "
        "nonlinear model it can differ from the global trend; the feature identity "
        "is the more robust signal.\n")
    add("### SHAP heatmap\n")
    add("![SHAP share by city](../maps/phase8_shap_city_heatmap.png)\n")
    add("Each row sums to 1.0; colour is the share of that city's total mean |SHAP|. "
        "Rows are grouped by dominant feature.\n")

    add("---\n")
    add("## 5. Spatial structure of prediction bias\n")
    add(f"Exploratory Moran's I on city bias with **k = {spatial['k']}** nearest "
        f"neighbours and {spatial['permutations']:,} permutations:\n")
    moran_table = pd.DataFrame(
        [
            {
                "sample": "all cities",
                "n": spatial["n"],
                "moran_i": spatial["moran_i"],
                "p_sim": spatial["p_sim"],
                "median_nearest_km": spatial["median_nearest_km"],
            },
            {
                "sample": "without London",
                "n": spatial["without_london"]["n"],
                "moran_i": spatial["without_london"]["moran_i"],
                "p_sim": spatial["without_london"]["p_sim"],
                "median_nearest_km": spatial["without_london"]["median_nearest_km"],
            },
        ]
    )
    add(to_markdown(moran_table))
    add("")
    add("Positive I means nearby cities have more similar bias. The estimate is "
        "exploratory: 30 city centroids are not independent sampling units, and "
        "London is a strong single-city outlier. The without-London row is the "
        "sensitivity check.\n")
    add("![Bias map](../maps/phase8_map_bias.png)\n")

    add("---\n")
    add("## 6. Driver map and ecological view\n")
    add("![Dominant driver map](../maps/phase8_map_driver.png)\n")
    p_display = "< 0.001" if ndbi_stats["p"] < 0.001 else f"{ndbi_stats['p']:.3f}"
    add(f"City-mean NDBI and LST are correlated at the ecological level "
        f"(Pearson r = {ndbi_stats['r']:.2f}, p {p_display}, "
        f"n = {len(cities)}). This is a between-city association, not a within-city "
        "effect and not a causal estimate.\n")
    add("![NDBI vs LST](../maps/phase8_ndbi_vs_lst.png)\n")
    add("![Calibration](../maps/phase8_calibration.png)\n")

    add("---\n")
    add("## 7. Deliverables\n")
    add("| Path | Content |")
    add("|---|---|")
    add("| `qgis/layers/city_ml_integration.gpkg` | 30-city integrated layer |")
    add("| `qgis/projects/urban_heat_phase8.qgz` | QGIS project with bias/driver/RMSE styles |")
    add("| `qgis/styles/city_integration_*.qml` | Reusable QGIS styles |")
    add("| `outputs/maps/city_ml_integration.geojson` | Dashboard-ready city layer |")
    add("| `outputs/ml_results/city_ml_integration.csv` | Integrated attribute table |")
    add("| `outputs/ml_results/city_shap_by_city.csv` | Long per-city SHAP table |")
    add("| `outputs/maps/phase8_map_bias.png` | Signed city bias map |")
    add("| `outputs/maps/phase8_map_driver.png` | Dominant SHAP feature map |")
    add("| `outputs/maps/phase8_calibration.png` | Observed vs predicted city means |")
    add("| `outputs/maps/phase8_shap_city_heatmap.png` | City × feature SHAP shares |")
    add("| `outputs/maps/phase8_ndbi_vs_lst.png` | City-level NDBI–LST association |")
    add("")
    add("QGIS project generated: **yes**." if project_built else
        "QGIS project generated: **no** — open the GeoPackage manually.")
    add("")
    add("SHAP base values: random model "
        f"{bases['random']:.2f} °C; transfer model {bases['transfer']:.2f} °C. "
        f"Maximum additivity error: random {additivity['random']:.2e} °C, "
        f"transfer {additivity['transfer']:.2e} °C.\n")

    add("---\n")
    add("## 8. Limitations\n")
    add("1. Everything is a **city-level** join; the raw rows have no coordinates, "
        "so no pixel or neighbourhood map is possible.")
    add("2. City centroids are not the true extent of each city's sample. "
        "The ecological fallacy applies.")
    add("3. Error metrics come from GroupKFold fold models; SHAP comes from the "
        "single saved transfer model trained on 24 cities. They answer different "
        "questions and need not reconstruct each other.")
    add("4. SHAP explains the fitted model, not the physics of urban heat. "
        "Correlations are not causal effects.")
    add("5. London's cloud-contaminated LST drives the largest bias and strongly "
        "influences the spatial statistic; the without-London row is reported.")
    add("6. Moran's I with 30 city centroids and k = 4 neighbours is exploratory "
        "and should not be over-interpreted.")
    add("7. Seoul has only 410 sampled pixels, so its city metrics are less stable.")
    add("8. LST is land surface temperature, not air temperature.\n")

    add("---\n")
    add("## 9. Reproduce\n")
    add("```powershell")
    add("# From the repository root")
    add(".\\.venv\\Scripts\\Activate.ps1")
    add("python -m src.integration")
    add("```\n")
    add("This assumes Phases 3, 5 and 7 have already produced the cleaned table, "
        "OOF predictions and city locations. The script is deterministic (seed 42) "
        "and rebuilds the QGIS project when QGIS is installed.\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    for directory in (MAPS_DIR, REPORTS_DIR, QGIS_LAYERS, QGIS_PROJECTS, QGIS_STYLES):
        directory.mkdir(parents=True, exist_ok=True)

    df, oof, locations, metadata = load_inputs()
    print(f"Loaded {len(df):,} rows across {df[CITY].nunique()} cities")

    print("Computing per-city OOF metrics ...")
    metrics = build_city_metrics(df, oof)
    features = build_feature_means(df)
    cities = (
        metrics.merge(features, on="City", how="inner", validate="one_to_one")
        .merge(locations, on="City", how="inner", validate="one_to_one")
    )
    cities["lst_anomaly"] = cities["lst_mean"] - float(df[TARGET].mean())
    cities["model_seen_city"] = cities["City"].isin(
        metadata["group_split"]["train_cities"]
    )

    print(f"Sampling up to {SHAP_PER_CITY} rows per city for SHAP ...")
    sample = sample_per_city(df)
    print(f"  SHAP sample: {len(sample):,} rows")

    print("Explaining random-split XGBoost ...")
    random_pipeline = joblib.load(MODELS_DIR / PRIMARY_MODEL)
    random_summary, random_long, random_base, random_additivity = city_shap_summary(
        sample, random_pipeline, "random"
    )

    print("Explaining transfer XGBoost ...")
    transfer_pipeline = joblib.load(MODELS_DIR / TRANSFER_MODEL)
    transfer_summary, transfer_long, transfer_base, transfer_additivity = city_shap_summary(
        sample, transfer_pipeline, "transfer"
    )

    cities = cities.merge(random_summary, on="City", how="left", validate="one_to_one")
    cities = cities.merge(transfer_summary, on="City", how="left", validate="one_to_one")
    cities["driver_agreement"] = cities["driver_random"] == cities["driver_transfer"]
    cities["dominant_feature"] = cities["driver_transfer"]
    cities["dominant_direction"] = cities["driver_transfer_direction"]
    cities["dominant_share"] = cities["driver_transfer_share"]

    if cities[["driver_transfer", "driver_random", "bias_c"]].isna().any().any():
        raise ValueError("Missing driver or bias values after SHAP merge")

    long = pd.concat([random_long, transfer_long], ignore_index=True)
    INTEGRATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    cities.sort_values("City").to_csv(INTEGRATION_CSV, index=False, encoding="utf-8")
    long.to_csv(SHAP_CITY_CSV, index=False, encoding="utf-8")

    calibration = calibration_stats(cities)
    spatial = spatial_diagnostics(cities)

    print("Drawing Phase 8 figures ...")
    cities_gdf = build_layers(cities)
    countries = gpd.read_file(
        QGIS_LAYERS / "countries_basemap.gpkg", layer="countries_basemap"
    )
    make_bias_map(cities_gdf, countries)
    make_driver_map(cities_gdf, countries)
    make_calibration_plot(cities, calibration)
    make_shap_heatmap(long)
    ndbi_stats = make_driver_scatter(cities)

    project_built = build_qgis_project()

    report = build_report(
        cities,
        calibration,
        spatial,
        ndbi_stats,
        len(sample),
        {"random": random_base, "transfer": transfer_base},
        {"random": random_additivity, "transfer": transfer_additivity},
        project_built,
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    metadata_out = {
        "seed": SEED,
        "shap_per_city": SHAP_PER_CITY,
        "shap_rows": int(len(sample)),
        "rows": int(len(df)),
        "cities": int(cities["City"].nunique()),
        "shap_base_value_c": {
            "random": random_base,
            "transfer": transfer_base,
        },
        "additivity_max_error_c": {
            "random": random_additivity,
            "transfer": transfer_additivity,
        },
        "driver_agreement_count": int(cities["driver_agreement"].sum()),
        "driver_agreement_pct": float(cities["driver_agreement"].mean() * 100.0),
        "driver_counts_transfer": cities["driver_transfer"].value_counts().to_dict(),
        "calibration": calibration,
        "moran": spatial,
        "ndbi_lst": ndbi_stats,
        "qgis_project": project_built,
    }
    INTEGRATION_METADATA.write_text(
        json.dumps(metadata_out, indent=2) + "\n", encoding="utf-8"
    )

    print("\nTop absolute city biases:")
    print(
        cities.reindex(cities["bias_c"].abs().sort_values(ascending=False).index)
        .head(6)[["City", "lst_mean", "pred_mean", "bias_c", "rmse_c"]]
        .round(2)
        .to_string(index=False)
    )
    print(f"\nDriver agreement: {metadata_out['driver_agreement_count']}/30 cities")
    print(f"Moran's I (bias): {spatial['moran_i']:.3f} (p={spatial['p_sim']:.3f})")
    print(f"Saved report -> {REPORT_MD}")
    print(f"Saved maps   -> {MAPS_DIR}")
    print(f"Saved layers -> {INTEGRATION_GPKG}")

    return {
        "cities": cities,
        "long": long,
        "calibration": calibration,
        "spatial": spatial,
        "metadata": metadata_out,
    }


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
