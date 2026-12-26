"""Phase F - city-level spatial analysis for the final GIS deliverables.

Run with the project venv (Python 3.10):

    .\\.venv\\Scripts\\python.exe -m src.spatial_analysis

All analyses use the 30 matched city points in EPSG:4326. No pixel or
neighbourhood maps are produced because the raw data carry no coordinates.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import Point

from src.integration import haversine_matrix, knn_weights

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "outputs" / "ml_results"
OUT_DIR = PROJECT_ROOT / "outputs" / "spatial_analysis"
SEED = 42
N_PERMUTATIONS = 999
KNN_K = 4

PREDICTOR_META = [
    ("ndbi_mean", "NDBI", "NDBI (index)", "ndbi_mean"),
    ("ndvi_mean", "NDVI", "NDVI (index)", "ndvi_mean"),
    ("pop_density_mean", "Pop_Density", "Mean population count per 100 m cell (source scale)", "pop_density_mean"),
    ("mndwi_mean", "MNDWI", "MNDWI (index)", "mndwi_mean"),
    ("albedo_mean", "Albedo", "Albedo (dimensionless)", "albedo_mean"),
    ("dem_mean", "DEM", "Mean elevation (m)", "dem_mean"),
    ("built_fraction_mean", "Built_Fraction", "Mean built surface (m² per 100 m cell)", "built_fraction_mean"),
]


def _save(fig, name: str, dpi: int = 220) -> None:
    path = OUT_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")


def moran_global(values: np.ndarray, weights: np.ndarray, permutations: int, seed: int) -> tuple[float, float]:
    """Two-sided permutation test for Global Moran's I (row-standardised W)."""
    z = np.asarray(values, dtype=float) - np.mean(values)
    n = len(z)
    s0 = weights.sum()
    statistic = (n / s0) * float(z @ weights @ z) / float(z @ z)
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for index in range(permutations):
        permuted = rng.permutation(z)
        null[index] = (n / s0) * float(permuted @ weights @ permuted) / float(permuted @ permuted)
    p_value = (np.sum(np.abs(null) >= abs(statistic)) + 1) / (permutations + 1)
    return float(statistic), float(p_value)


def local_moran(values: np.ndarray, weights: np.ndarray, permutations: int = N_PERMUTATIONS, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Anselin local Moran's Ii with conditional permutation inference.

    Ii = (n / sum(z^2)) * z_i * sum_j w_ij z_j, so mean(Ii) equals Global I.
    Under the null, z_i is fixed and the remaining n-1 values are permuted.
    Returns Ii, two-sided pseudo p, BH-FDR q, quadrant index (0 HH, 1 LL, 2 HL, 3 LH).
    """
    x = np.asarray(values, dtype=float)
    z = x - x.mean()
    n = len(z)
    denom = float(z @ z)
    lag = weights @ z
    local_i = (n / denom) * z * lag

    rng = np.random.default_rng(seed)
    p_values = np.empty(n)
    for i in range(n):
        others = np.array([j for j in range(n) if j != i])
        w_row = weights[i, others]
        null = np.empty(permutations)
        for p in range(permutations):
            null[p] = (n / denom) * z[i] * float(w_row @ rng.permutation(z[others]))
        p_values[i] = (np.sum(np.abs(null) >= abs(local_i[i])) + 1) / (permutations + 1)

    # Benjamini-Hochberg FDR
    order = np.argsort(p_values)
    ranked = p_values[order]
    q_sorted = np.empty(n)
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        rank = rank_idx + 1
        val = min(prev, ranked[rank_idx] * n / rank)
        q_sorted[rank_idx] = val
        prev = val
    q_values = np.empty(n)
    q_values[order] = np.clip(q_sorted, 0.0, 1.0)

    quadrant = np.empty(n, dtype=int)
    for i in range(n):
        if z[i] >= 0 and lag[i] >= 0:
            quadrant[i] = 0  # High-High
        elif z[i] < 0 and lag[i] < 0:
            quadrant[i] = 1  # Low-Low
        elif z[i] >= 0 and lag[i] < 0:
            quadrant[i] = 2  # High-Low
        else:
            quadrant[i] = 3  # Low-High
    return local_i, p_values, q_values, quadrant


QUADRANT_NAMES = {0: "High-High", 1: "Low-Low", 2: "High-Low", 3: "Low-High"}


def _scatter_lst(ax, df: pd.DataFrame, xcol: str, xlabel: str, title: str, color: str) -> None:
    x = df[xcol].to_numpy(dtype=float)
    y = df["lst_mean"].to_numpy(dtype=float)
    ax.scatter(x, y, s=46, color=color, edgecolor="white", linewidth=0.7, zorder=3)
    slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, intercept + slope * xs, color="#333333", linewidth=1.3, linestyle="--")
    rho, rho_p = stats.spearmanr(x, y)
    for _, row in df.iterrows():
        ax.annotate(row["City"], (row[xcol], row["lst_mean"]), xytext=(3, 3), textcoords="offset points", fontsize=6.1, color="#222222")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("City mean LST (°C)")
    ax.set_title(title, fontsize=10.0, loc="left", fontweight="bold")
    ax.text(0.02, 0.97, f"Pearson r = {r_val:.2f} (p = {p_val:.3g})\nSpearman ρ = {rho:.2f} (p = {rho_p:.3g})\nOLS slope = {slope:.2f}, R² = {r_val**2:.2f}\nn = 30; exploratory, not causal", transform=ax.transAxes, va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9))
    ax.grid(alpha=0.25)


def run_spatial_analysis() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})

    integ = pd.read_csv(ML_DIR / "city_ml_integration.csv").sort_values("City").reset_index(drop=True)
    agg = pd.read_csv(ML_DIR / "city_aggregates.csv")
    extra_cols = ["City", "lst_median", "lst_min", "lst_max"]
    if "lst_anomaly" not in integ.columns:
        extra_cols.append("lst_anomaly")
    df = integ.merge(
        agg[extra_cols],
        on="City",
        how="left",
        validate="one_to_one",
    ).sort_values("City").reset_index(drop=True)
    df["built_fraction_ratio_mean"] = df["built_fraction_mean"] / 10000.0
    lat = df["latitude"].to_numpy(dtype=float)
    lon = df["longitude"].to_numpy(dtype=float)

    # ------------------------------------------------------------------ 1. LST distribution
    lst = df["lst_mean"]
    summary_stats = {
        "n_cities": int(len(lst)),
        "mean_c": float(lst.mean()),
        "median_c": float(lst.median()),
        "std_c": float(lst.std(ddof=1)),
        "min_c": float(lst.min()),
        "p05_c": float(lst.quantile(0.05)),
        "q1_c": float(lst.quantile(0.25)),
        "q3_c": float(lst.quantile(0.75)),
        "p95_c": float(lst.quantile(0.95)),
        "max_c": float(lst.max()),
        "iqr_c": float(lst.quantile(0.75) - lst.quantile(0.25)),
        "skewness": float(stats.skew(lst, bias=False)),
        "cv": float(lst.std(ddof=1) / lst.mean()),
        "min_city": df.loc[lst.idxmin(), "City"],
        "max_city": df.loc[lst.idxmax(), "City"],
    }
    ranked = df.sort_values("lst_mean", ascending=False).reset_index(drop=True)
    ranked["lst_rank_hot"] = np.arange(1, len(ranked) + 1)
    ranked["lst_group"] = np.select(
        [ranked["lst_rank_hot"] <= 5, ranked["lst_rank_hot"] > len(ranked) - 5],
        ["top5_hot", "bottom5_cool"],
        default="middle",
    )
    dist_table = ranked[
        ["lst_rank_hot", "City", "lst_group", "lst_mean", "lst_median", "lst_std", "lst_min", "lst_max", "lst_anomaly", "ndbi_mean", "ndvi_mean", "pop_density_mean"]
    ].copy()
    dist_table.columns = [
        "rank_hottest", "City", "group", "lst_mean_c", "lst_median_c", "lst_std_c", "lst_min_c", "lst_max_c", "lst_anomaly_c", "ndbi_mean", "ndvi_mean", "pop_density_mean"
    ]
    dist_table.to_csv(OUT_DIR / "city_lst_summary.csv", index=False)
    top5 = ranked.head(5)[["City", "lst_mean", "lst_anomaly"]].to_dict("records")
    bottom5 = ranked.tail(5).sort_values("lst_mean")[["City", "lst_mean", "lst_anomaly"]].to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    ax = axes[0]
    ax.hist(df["lst_mean"], bins=12, color="#f4a582", edgecolor="#333333", alpha=0.85)
    ax.axvline(df["lst_mean"].mean(), color="#b2182b", linewidth=1.6, label=f"Mean = {df['lst_mean'].mean():.1f} °C")
    ax.axvline(df["lst_mean"].median(), color="#2166ac", linewidth=1.6, linestyle="--", label=f"Median = {df['lst_mean'].median():.1f} °C")
    ax.set_xlabel("City mean LST (°C)")
    ax.set_ylabel("Number of cities")
    ax.set_title("A. Distribution of the 30 city-mean LST values", loc="left", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax = axes[1]
    plot_df = df.sort_values("lst_mean")
    colors = plt.cm.YlOrRd(np.linspace(0.15, 0.95, len(plot_df)))
    ax.barh(plot_df["City"], plot_df["lst_mean"], color=colors, edgecolor="#333333", linewidth=0.3)
    for y, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(row["lst_mean"] + 0.6, y, f"{row['lst_mean']:.1f}", va="center", fontsize=6.8)
    ax.set_xlabel("City mean LST (°C)")
    ax.set_title("B. City mean LST, sorted (observed)", loc="left", fontweight="bold")
    ax.set_xlim(0, 58)
    ax.grid(alpha=0.25, axis="x")
    fig.suptitle("City-level land surface temperature distribution (30 cities)", fontsize=12.5, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "lst_distribution.png")

    # labels for map layer
    df["lst_rank_hot"] = df["City"].map(ranked.set_index("City")["lst_rank_hot"])
    df["lst_group"] = df["City"].map(ranked.set_index("City")["lst_group"])

    # ------------------------------------------------------------------ 2. Bivariate relationships
    corr_rows = []
    for xcol, label, xlabel, _ in PREDICTOR_META:
        x = df[xcol].to_numpy(dtype=float)
        y = df["lst_mean"].to_numpy(dtype=float)
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        mask = df["City"].to_numpy() != "London"
        pr_nl, pp_nl = stats.pearsonr(x[mask], y[mask])
        sr_nl, sp_nl = stats.spearmanr(x[mask], y[mask])
        slope_nl, intercept_nl, r_nl, p_nl, _ = stats.linregress(x[mask], y[mask])
        corr_rows.append(
            {
                "predictor": label,
                "column": xcol,
                "n": 30,
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
                "ols_slope_lst_per_unit": float(slope),
                "ols_intercept_c": float(intercept),
                "ols_r2": float(r_val**2),
                "ols_p": float(p_val),
                "pearson_r_without_london": float(pr_nl),
                "pearson_p_without_london": float(pp_nl),
                "spearman_rho_without_london": float(sr_nl),
                "spearman_p_without_london": float(sp_nl),
                "ols_r2_without_london": float(r_nl**2),
                "note": "Exploratory city-level association across 30 cities; not causal.",
            }
        )
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(OUT_DIR / "lst_correlations.csv", index=False)
    print("wrote outputs/spatial_analysis/lst_correlations.csv")

    for xcol, label, xlabel, fname, color in [
        ("ndbi_mean", "NDBI", "Mean NDBI (index)", "lst_vs_ndbi.png", "#d95f02"),
        ("ndvi_mean", "NDVI", "Mean NDVI (index)", "lst_vs_ndvi.png", "#1b9e77"),
        ("pop_density_mean", "Pop_Density", "Mean population count per 100 m cell (source scale)", "lst_vs_pop_density.png", "#7570b3"),
    ]:
        fig, ax = plt.subplots(figsize=(7.4, 5.4))
        _scatter_lst(ax, df, xcol, xlabel, f"City mean LST vs {label} (n = 30)", color)
        _save(fig, fname)

    fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.4))
    palette = ["#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#a6761d", "#666666"]
    for ax, (xcol, label, xlabel, _), color in zip(axes.flat[:7], PREDICTOR_META, palette):
        _scatter_lst(ax, df, xcol, xlabel, f"LST vs {label}", color)
    axes.flat[7].axis("off")
    note = (
        "Notes\n"
        "• Each point is one of 30 city means.\n"
        "• Dashed line: OLS fit (exploratory).\n"
        "• Pop_Density: GHSL per-cell count on 100 m grid, not persons/km².\n"
        "• Built_Fraction shown as raw m² per 100 m cell; ratio = raw / 10,000.\n"
        "• Associations are city-level, cross-sectional and not causal.\n"
        "• LST is land surface temperature, not air temperature."
    )
    axes.flat[7].text(0.0, 0.95, note, va="top", fontsize=8.2, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f7f7", edgecolor="#cccccc"))
    fig.suptitle("City mean LST vs environmental predictors — exploratory bivariate panels", fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "lst_vs_environment_panel.png")

    # ------------------------------------------------------------------ 3. Global Moran's I
    distance_full = haversine_matrix(lat, lon)
    np.fill_diagonal(distance_full, np.inf)
    median_nearest = float(np.median(distance_full.min(axis=1)))
    median_kth = float(np.median(np.sort(distance_full, axis=1)[:, KNN_K - 1]))
    moran_rows = []
    moran_json: dict = {
        "method": "Global Moran's I, row-standardised k-nearest-neighbour weights from great-circle distance between city points",
        "assumptions": [
            "30 city centroids are treated as point locations, not areal units; contiguity weights are unavailable because no city polygons exist.",
            "Weights use great-circle distances between Natural Earth city coordinates (km); ties are resolved by input order (cities sorted alphabetically).",
            "Inference uses 999 random permutations of the values (seed 42) with a two-sided pseudo p-value; no normality assumption is required.",
            "n = 30 is small and cities are not independent sampling units; results are exploratory.",
            "London is a strong outlier in prediction bias; a without-London sensitivity check is reported.",
            "LST is land surface temperature, not air temperature; associations are not causal.",
        ],
        "k_main": KNN_K,
        "permutations": N_PERMUTATIONS,
        "seed": SEED,
        "median_nearest_distance_km": median_nearest,
        "median_kth_neighbour_distance_km": median_kth,
        "variables": {},
    }
    for variable, column, label in [
        ("lst_mean", "lst_mean", "City mean LST (°C)"),
        ("bias_c", "bias_c", "City OOF prediction bias (°C, predicted − observed)"),
    ]:
        w, _, nearest = knn_weights(lat, lon, KNN_K)
        i_val, p_val = moran_global(df[column].to_numpy(dtype=float), w, N_PERMUTATIONS, SEED)
        moran_rows.append({"variable": variable, "label": label, "subset": "all_30", "k": KNN_K, "n": 30, "permutations": N_PERMUTATIONS, "seed": SEED, "moran_i": i_val, "p_sim": p_val, "note": "main analysis"})
        no_london = df[df["City"] != "London"].reset_index(drop=True)
        w_nl, _, _ = knn_weights(no_london["latitude"].to_numpy(dtype=float), no_london["longitude"].to_numpy(dtype=float), KNN_K)
        i_nl, p_nl = moran_global(no_london[column].to_numpy(dtype=float), w_nl, N_PERMUTATIONS, SEED)
        moran_rows.append({"variable": variable, "label": label, "subset": "without_London", "k": KNN_K, "n": 29, "permutations": N_PERMUTATIONS, "seed": SEED, "moran_i": i_nl, "p_sim": p_nl, "note": "sensitivity excluding London"})
        var_sens = {}
        for k in (3, 5, 6):
            wk, _, _ = knn_weights(lat, lon, k)
            ik, pk = moran_global(df[column].to_numpy(dtype=float), wk, N_PERMUTATIONS, SEED)
            moran_rows.append({"variable": variable, "label": label, "subset": "all_30", "k": k, "n": 30, "permutations": N_PERMUTATIONS, "seed": SEED, "moran_i": ik, "p_sim": pk, "note": f"sensitivity k={k}"})
            var_sens[f"k_{k}"] = {"moran_i": ik, "p_sim": pk}
        moran_json["variables"][variable] = {
            "label": label,
            "moran_i": i_val,
            "p_sim": p_val,
            "n": 30,
            "k": KNN_K,
            "without_london": {"moran_i": i_nl, "p_sim": p_nl, "n": 29},
            "k_sensitivity": var_sens,
        }
    moran_df = pd.DataFrame(moran_rows)
    moran_df.to_csv(OUT_DIR / "moran_global.csv", index=False)
    print("wrote outputs/spatial_analysis/moran_global.csv")

    # Cross-check with Phase 8 saved Moran values for bias
    integration_meta = json.loads((ML_DIR / "integration_metadata.json").read_text(encoding="utf-8"))
    phase8_moran = integration_meta.get("moran", {})
    bias_main = moran_json["variables"]["bias_c"]
    if phase8_moran:
        moran_json["phase8_crosscheck"] = {
            "phase8_moran_i_bias": phase8_moran.get("moran_i"),
            "recomputed_moran_i_bias": bias_main["moran_i"],
            "abs_diff": abs(phase8_moran.get("moran_i", float("nan")) - bias_main["moran_i"]),
            "phase8_p_sim": phase8_moran.get("p_sim"),
            "recomputed_p_sim": bias_main["p_sim"],
            "matches": bool(abs(phase8_moran.get("moran_i", 0) - bias_main["moran_i"]) < 1e-9 and phase8_moran.get("p_sim") == bias_main["p_sim"]),
        }

    # ------------------------------------------------------------------ 4. Local Moran's I (exploratory)
    local_rows = []
    local_wide = {}
    for variable, column in [("lst_mean", "lst_mean"), ("bias_c", "bias_c")]:
        w, _, _ = knn_weights(lat, lon, KNN_K)
        values = df[column].to_numpy(dtype=float)
        li, lp, lq, quad = local_moran(values, w, N_PERMUTATIONS, SEED)
        z = values - values.mean()
        lag = w @ z
        wide = pd.DataFrame(
            {
                "City": df["City"],
                f"{variable}_local_i": li,
                f"{variable}_local_p": lp,
                f"{variable}_local_q": lq,
                f"{variable}_quadrant": [QUADRANT_NAMES[q] for q in quad],
                f"{variable}_cluster": [QUADRANT_NAMES[q] if qv < 0.05 else "Not significant (FDR q >= 0.05)" for q, qv in zip(quad, lq)],
            }
        )
        local_wide[variable] = wide
        for idx, city in enumerate(df["City"]):
            local_rows.append(
                {
                    "variable": variable,
                    "City": city,
                    "value": float(values[idx]),
                    "z_score": float(z[idx]),
                    "spatial_lag_z": float(lag[idx]),
                    "local_i": float(li[idx]),
                    "p_perm": float(lp[idx]),
                    "q_fdr_bh": float(lq[idx]),
                    "quadrant": QUADRANT_NAMES[int(quad[idx])],
                    "significant_fdr_0_05": bool(lq[idx] < 0.05),
                    "cluster_label": QUADRANT_NAMES[int(quad[idx])] if lq[idx] < 0.05 else "Not significant",
                }
            )
    local_df = pd.DataFrame(local_rows)
    local_df.to_csv(OUT_DIR / "local_moran.csv", index=False)
    print("wrote outputs/spatial_analysis/local_moran.csv")
    local_summary = {}
    for variable in ("lst_mean", "bias_c"):
        sub = local_df[local_df["variable"] == variable]
        local_summary[variable] = {
            "n": int(len(sub)),
            "n_significant_fdr_0_05": int(sub["significant_fdr_0_05"].sum()),
            "significant_cities": sub.loc[sub["significant_fdr_0_05"], ["City", "quadrant", "local_i", "p_perm", "q_fdr_bh"]].to_dict("records"),
            "min_q_fdr": float(sub["q_fdr_bh"].min()),
        }
    local_map_any = any(v["n_significant_fdr_0_05"] > 0 for v in local_summary.values())

    moran_json["local_moran"] = {
        "method": "Anselin local Moran's Ii, row-standardised kNN k=4, conditional permutation 999, BH-FDR across 30 cities",
        "seed": SEED,
        "variables": local_summary,
        "any_significant_fdr_0_05": bool(local_map_any),
        "mapping_rule": "Local cluster map produced only if at least one city has BH-FDR q < 0.05.",
        "note": "Exploratory; low statistical power with 30 cities.",
    }
    (OUT_DIR / "moran_global.json").write_text(json.dumps(moran_json, indent=2), encoding="utf-8")
    print("wrote outputs/spatial_analysis/moran_global.json")

    # ------------------------------------------------------------------ 5. GPKG layer for QGIS
    out_df = df.merge(local_wide["lst_mean"], on="City").merge(local_wide["bias_c"], on="City")
    gdf = gpd.GeoDataFrame(
        out_df[
            [
                "City", "country", "iso3", "latitude", "longitude",
                "lst_mean", "lst_median", "lst_min", "lst_max", "lst_std", "lst_anomaly",
                "ndvi_mean", "ndbi_mean", "mndwi_mean", "albedo_mean", "dem_mean",
                "pop_density_mean", "built_fraction_mean", "built_fraction_ratio_mean",
                "lst_rank_hot", "lst_group",
                "pred_mean", "bias_c", "mae_c", "rmse_c", "r2_c", "model_seen_city",
                "lst_mean_local_i", "lst_mean_local_p", "lst_mean_local_q", "lst_mean_quadrant", "lst_mean_cluster",
                "bias_c_local_i", "bias_c_local_p", "bias_c_local_q", "bias_c_quadrant", "bias_c_cluster",
            ]
        ].copy(),
        geometry=[Point(lo, la) for lo, la in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326",
    )
    gpkg_path = OUT_DIR / "spatial_analysis.gpkg"
    if gpkg_path.exists():
        gpkg_path.unlink()
    gdf.to_file(gpkg_path, layer="city_spatial_analysis", driver="GPKG", engine="pyogrio")
    print(f"wrote {gpkg_path.relative_to(PROJECT_ROOT)} (layer city_spatial_analysis, {len(gdf)} features)")

    # ------------------------------------------------------------------ 6. Summary JSON
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_cities": 30,
        "lst_distribution": summary_stats,
        "hot5_cities": top5,
        "cool5_cities": bottom5,
        "lst_correlations": corr.to_dict("records"),
        "moran": moran_json,
        "local_moran": moran_json["local_moran"],
        "notes": [
            "City-level spatial analysis only: raw data have no pixel coordinates, so no pixel maps, neighbourhood statistics or areal polygons are produced.",
            "LST is land surface temperature, not air temperature; all associations are exploratory and non-causal.",
            "Pop_Density is a per-cell count on a 100 m grid (GHSL GHS_POP), not persons/km².",
            "Built_Fraction raw units are m² per 100 m cell; ratio = raw / 10,000.",
        ],
    }
    (OUT_DIR / "spatial_analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote outputs/spatial_analysis/spatial_analysis_summary.json")
    return summary


if __name__ == "__main__":
    run_spatial_analysis()
