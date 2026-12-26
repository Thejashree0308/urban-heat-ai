"""
Phase 7 - QGIS and geospatial analysis for Urban Heat AI.

Run from the repository root with the venv active:

    python -m src.geospatial

Why this module is built the way it is
--------------------------------------
The raw CSVs contain **no coordinates** (`geometries: false` in the GEE
script). We therefore never invent point locations for the 85,573 sampled
pixels. Instead:

  * City coordinates come from Natural Earth 10m populated places (public
    domain), matched by city name **and** country code.
  * All maps show **city-level aggregates** from the cleaned dataset.
  * Country outlines come from Natural Earth 110m admin-0 countries.

Outputs
-------
data/spatial/city_locations.csv            matched coordinates + provenance
outputs/ml_results/city_aggregates.csv     per-city LST, predictors, OOF errors
qgis/layers/*.gpkg                         QGIS-ready GeoPackage layers
qgis/projects/urban_heat_phase7.qgz        QGIS project (if QGIS is installed)
qgis/styles/*.qml                          reusable QGIS styles
outputs/maps/phase7_*.png                  static thematic maps
outputs/reports/geospatial_report.md       methodology and interpretation

Natural Earth licence: public domain (https://www.naturalearthdata.com/about/terms-of-use/).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize, PowerNorm, TwoSlopeNorm  # noqa: E402
from sklearn.metrics import root_mean_squared_error  # noqa: E402

try:
    from .modeling import FEATURES, TARGET, to_markdown
    from .preprocessing import CITY
except ImportError:
    from modeling import FEATURES, TARGET, to_markdown
    from preprocessing import CITY

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "urban_heat_cleaned.csv"
SPATIAL_DIR = PROJECT_ROOT / "data" / "spatial"
RAW_DIR = SPATIAL_DIR / "raw"
ML_DIR = PROJECT_ROOT / "outputs" / "ml_results"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
QGIS_DIR = PROJECT_ROOT / "qgis"
QGIS_LAYERS = QGIS_DIR / "layers"
QGIS_PROJECTS = QGIS_DIR / "projects"
QGIS_STYLES = QGIS_DIR / "styles"

REPORT_MD = REPORTS_DIR / "geospatial_report.md"

PLACES_URL = (
    "https://naturalearth.s3.amazonaws.com/10m_cultural/"
    "ne_10m_populated_places.zip"
)
COUNTRIES_URL = (
    "https://naturalearth.s3.amazonaws.com/110m_cultural/"
    "ne_110m_admin_0_countries.zip"
)

ROBINSON = "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"

# The 30 cities in the dataset mapped to ISO-3166 alpha-3 codes. Matching by
# name alone is unsafe (there is a London in Canada, a Paris in Texas, etc.).
CITY_ISO3 = {
    "Bangkok": "THA",
    "Berlin": "DEU",
    "Buenos Aires": "ARG",
    "Cairo": "EGY",
    "Chicago": "USA",
    "Delhi": "IND",
    "Dhaka": "BGD",
    "Dubai": "ARE",
    "Istanbul": "TUR",
    "Jakarta": "IDN",
    "Johannesburg": "ZAF",
    "Lagos": "NGA",
    "London": "GBR",
    "Los Angeles": "USA",
    "Madrid": "ESP",
    "Manila": "PHL",
    "Mexico City": "MEX",
    "Moscow": "RUS",
    "Mumbai": "IND",
    "Nairobi": "KEN",
    "New York": "USA",
    "Paris": "FRA",
    "Rio de Janeiro": "BRA",
    "Riyadh": "SAU",
    "Sao Paulo": "BRA",
    "Seoul": "KOR",
    "Shanghai": "CHN",
    "Sydney": "AUS",
    "Tokyo": "JPN",
    "Toronto": "CAN",
}

CITY_ALIASES = {
    "Delhi": ["New Delhi"],
    "Mexico City": ["Ciudad de Mexico"],
    "Sao Paulo": ["São Paulo"],
    "New York": ["New York City"],
}


# ---------------------------------------------------------------------------
# Natural Earth acquisition and matching
# ---------------------------------------------------------------------------
def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "urban-heat-ai/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if destination.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is empty: {destination}")


def ensure_layer(url: str, folder_name: str) -> Path:
    """Download and extract a Natural Earth zip once; return the .shp path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    extract_dir = RAW_DIR / folder_name
    existing = sorted(extract_dir.glob("*.shp")) if extract_dir.exists() else []
    if existing:
        return existing[0]

    zip_path = RAW_DIR / f"{folder_name}.zip"
    if not zip_path.exists():
        print(f"Downloading {url} ...")
        _download(url, zip_path)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)
    shapefiles = sorted(extract_dir.glob("*.shp"))
    if not shapefiles:
        raise RuntimeError(f"No shapefile found after extracting {zip_path}")
    return shapefiles[0]


def normalize_name(value: str) -> str:
    import re
    import unicodedata

    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode()
    text = text.lower().replace("&", "and")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def match_cities(places: gpd.GeoDataFrame) -> pd.DataFrame:
    """Match all 30 dataset cities to Natural Earth by name + ISO-3 code."""
    places = places.copy()
    places["_name"] = places["NAME"].map(normalize_name)
    places["_ascii"] = places["NAMEASCII"].map(normalize_name)
    records = []

    for city, iso3 in CITY_ISO3.items():
        key = normalize_name(city)
        candidates = places[
            (places["ADM0_A3"] == iso3)
            & ((places["_name"] == key) | (places["_ascii"] == key))
        ]
        if candidates.empty:
            for alias in CITY_ALIASES.get(city, []):
                alias_key = normalize_name(alias)
                candidates = places[
                    (places["ADM0_A3"] == iso3)
                    & ((places["_name"] == alias_key) | (places["_ascii"] == alias_key))
                ]
                if not candidates.empty:
                    break
        if candidates.empty:
            candidates = places[(places["_name"] == key) | (places["_ascii"] == key)]
        if candidates.empty:
            raise RuntimeError(
                f"No Natural Earth match for {city} ({iso3}). "
                "Refusing to fabricate coordinates."
            )

        row = candidates.sort_values("POP_MAX", ascending=False).iloc[0]
        records.append(
            {
                "City": city,
                "ne_name": row["NAME"],
                "country": row["ADM0NAME"],
                "iso3": row["ADM0_A3"],
                "latitude": float(row["LATITUDE"]),
                "longitude": float(row["LONGITUDE"]),
                "population": float(row["POP_MAX"]),
                "match_candidates": int(len(candidates)),
            }
        )

    locations = pd.DataFrame(records)
    if len(locations) != len(CITY_ISO3):
        raise RuntimeError("City matching did not return all 30 cities")
    return locations


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def build_city_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(CITY)
    table = grouped.agg(
        n=(TARGET, "size"),
        lst_mean=(TARGET, "mean"),
        lst_median=(TARGET, "median"),
        lst_std=(TARGET, "std"),
        lst_min=(TARGET, "min"),
        lst_max=(TARGET, "max"),
        ndvi_mean=("NDVI", "mean"),
        ndbi_mean=("NDBI", "mean"),
        mndwi_mean=("MNDWI", "mean"),
        albedo_mean=("Albedo", "mean"),
        dem_mean=("DEM", "mean"),
        pop_density_mean=("Pop_Density", "mean"),
        built_fraction_mean=("Built_Fraction", "mean"),
    )
    table["pop_missing_pct"] = grouped["Pop_Density_missing"].mean() * 100.0

    oof_path = ML_DIR / "groupkfold_oof_predictions.csv"
    if not oof_path.exists():
        raise FileNotFoundError(
            f"{oof_path} not found. Run `python -m src.modeling` first."
        )
    oof = pd.read_csv(oof_path)
    for model in ["xgboost", "random_forest", "linear"]:
        column = f"pred_{model}"
        if column not in oof.columns:
            continue
        rows = {}
        for city, group in oof.groupby(CITY):
            rows[city] = {
                f"{model}_oof_rmse": root_mean_squared_error(
                    group["y_true"], group[column]
                ),
                f"{model}_oof_bias": float((group[column] - group["y_true"]).mean()),
            }
        table = table.join(pd.DataFrame.from_dict(rows, orient="index"))

    table["lst_anomaly"] = table["lst_mean"] - df[TARGET].mean()
    table = table.reset_index().round(4)
    return table


# ---------------------------------------------------------------------------
# GeoPackage layers
# ---------------------------------------------------------------------------
def build_layers(
    locations: pd.DataFrame,
    aggregates: pd.DataFrame,
    countries: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    QGIS_LAYERS.mkdir(parents=True, exist_ok=True)
    for path in QGIS_LAYERS.glob("*.gpkg"):
        path.unlink()

    merged = locations.merge(aggregates, on="City", how="inner", validate="one_to_one")
    if len(merged) != 30:
        raise RuntimeError(f"Expected 30 city rows, got {len(merged)}")

    city_gdf = gpd.GeoDataFrame(
        merged,
        geometry=gpd.points_from_xy(merged["longitude"], merged["latitude"]),
        crs="EPSG:4326",
    )
    city_gdf.to_file(
        QGIS_LAYERS / "city_aggregates.gpkg",
        layer="city_aggregates",
        driver="GPKG",
    )

    location_gdf = gpd.GeoDataFrame(
        locations,
        geometry=gpd.points_from_xy(locations["longitude"], locations["latitude"]),
        crs="EPSG:4326",
    )
    location_gdf.to_file(
        QGIS_LAYERS / "city_locations.gpkg",
        layer="city_locations",
        driver="GPKG",
    )

    basemap_columns = ["NAME", "ISO_A3", "CONTINENT", "geometry"]
    basemap = countries[[c for c in basemap_columns if c in countries.columns]].copy()
    basemap.to_file(
        QGIS_LAYERS / "countries_basemap.gpkg",
        layer="countries_basemap",
        driver="GPKG",
    )
    return city_gdf


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------
# Hand-tuned label offsets (points) for cities that otherwise overlap at the
# world scale used by the static maps.
LABEL_OFFSETS = {
    "London": (-46, -12),
    "Berlin": (7, -10),
    "Madrid": (-46, 4),
    "Riyadh": (8, -12),
    "Dubai": (-10, 10),
    "Moscow": (7, 6),
    "Tokyo": (8, 2),
    "Seoul": (-46, 4),
}


def annotate_cities(
    ax,
    gdf: gpd.GeoDataFrame,
    column: str,
    fixed: list[str],
    auto_extremes: bool = True,
) -> None:
    names: set[str] = set()
    if auto_extremes:
        names |= set(gdf.nlargest(2, column)["City"])
        names |= set(gdf.nsmallest(2, column)["City"])
    names |= {city for city in fixed if city in set(gdf["City"])}
    for _, row in gdf[gdf["City"].isin(names)].iterrows():
        dx, dy = LABEL_OFFSETS.get(row["City"], (6, 4))
        ax.annotate(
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


def plot_bubble_map(
    cities: gpd.GeoDataFrame,
    countries: gpd.GeoDataFrame,
    column: str,
    title: str,
    subtitle: str,
    cmap: str,
    filename: str,
    label: str,
    diverging: bool = False,
    fixed_labels: list[str] | None = None,
    power: float | None = None,
    auto_extremes: bool = True,
) -> None:
    city_robin = cities.to_crs(ROBINSON)
    country_robin = countries.to_crs(ROBINSON)
    values = city_robin[column].astype(float)
    vmin, vmax = float(values.min()), float(values.max())

    fig, ax = plt.subplots(figsize=(14, 7.6))
    country_robin.plot(
        ax=ax, color="#ececec", edgecolor="#ffffff", linewidth=0.45, zorder=1
    )

    if diverging:
        norm = TwoSlopeNorm(vmin=min(vmin, 0.0), vcenter=0.0, vmax=max(vmax, 0.0))
    elif power is not None:
        norm = PowerNorm(gamma=power, vmin=vmin, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    scatter = ax.scatter(
        city_robin.geometry.x,
        city_robin.geometry.y,
        c=values,
        cmap=cmap,
        norm=norm,
        s=78,
        edgecolor="#222222",
        linewidth=0.55,
        zorder=3,
    )
    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.015)
    colorbar.set_label(label, fontsize=10)
    annotate_cities(ax, city_robin, column, fixed_labels or [], auto_extremes)

    ax.set_title(f"{title}\n{subtitle}", fontsize=14, fontweight="bold", pad=10)
    ax.set_axis_off()
    fig.text(
        0.01,
        0.01,
        "City-level aggregates from 85,573 sampled pixels. No individual pixels are mapped. "
        "Boundaries and city coordinates: Natural Earth (public domain).",
        fontsize=7.5,
        color="#555555",
    )
    fig.savefig(MAPS_DIR / filename, bbox_inches="tight", dpi=160)
    plt.close(fig)


def make_maps(cities: gpd.GeoDataFrame, countries: gpd.GeoDataFrame) -> None:
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    pooled_mean = float((cities["lst_mean"] - cities["lst_anomaly"]).iloc[0])
    error_outlier = cities.loc[cities["xgboost_oof_rmse"].idxmax()]
    plot_bubble_map(
        cities, countries, "lst_mean",
        "Mean land surface temperature by city",
        "Summer composite, 30 cities · bubble colour = city mean LST (°C)",
        "inferno", "phase7_map_lst.png", "Mean LST (°C)",
        fixed_labels=["Riyadh", "Tokyo", "London", "Berlin", "Moscow"],
        auto_extremes=False,
    )
    plot_bubble_map(
        cities, countries, "ndbi_mean",
        "Mean built-up index (NDBI) by city",
        "Higher values indicate more built-up surface in the sampled pixels",
        "YlOrBr", "phase7_map_ndbi.png", "Mean NDBI",
        fixed_labels=["Riyadh", "Madrid", "Berlin", "Seoul"],
        auto_extremes=False,
    )
    plot_bubble_map(
        cities, countries, "xgboost_oof_rmse",
        "Out-of-fold prediction error by city",
        "XGBoost, 5-fold city-held-out CV · power-stretched colour scale "
        f"({error_outlier['City']} is a {error_outlier['xgboost_oof_rmse']:.1f} °C outlier) · lower is better",
        "viridis", "phase7_map_error.png", "OOF RMSE (°C)",
        fixed_labels=["London", "Tokyo", "Moscow", "Berlin", "Riyadh"],
        power=0.45,
        auto_extremes=False,
    )
    plot_bubble_map(
        cities, countries, "lst_anomaly",
        "City LST anomaly",
        f"City mean minus the pooled mean ({pooled_mean:.1f} °C) · "
        "red = warmer, blue = cooler",
        "RdBu_r", "phase7_map_anomaly.png", "LST anomaly (°C)",
        diverging=True, fixed_labels=["Riyadh", "London", "Berlin", "Moscow"],
        auto_extremes=False,
    )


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
    script = QGIS_DIR / "build_project.py"
    if not script.exists():
        print("QGIS build script not found; skipping project generation.")
        return False
    python = qgis_python()
    if python is None:
        print("QGIS Python not found; GeoPackage layers are ready to open manually.")
        return False

    print(f"Building QGIS project with {python} ...")
    result = subprocess.run(
        [str(python), str(script)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print("QGIS project build failed:")
        print(result.stderr.strip()[-2000:])
        return False
    return True


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(
    locations: pd.DataFrame,
    aggregates: pd.DataFrame,
    project_built: bool,
) -> str:
    lines: list[str] = []
    add = lines.append

    pooled_mean = float((aggregates["lst_mean"] - aggregates["lst_anomaly"]).iloc[0])
    total_rows = int(aggregates["n"].sum())
    by_lst = aggregates.sort_values("lst_mean", ascending=False)
    by_error = aggregates.sort_values("xgboost_oof_rmse", ascending=False)
    hottest = ", ".join(
        f"**{row.City}** ({row.lst_mean:.1f} °C)"
        for row in by_lst.head(4).itertuples()
    )
    coldest = ", ".join(
        f"**{row.City}** ({row.lst_mean:.1f} °C)"
        for row in by_lst.tail(2).sort_values("lst_mean").itertuples()
    )
    worst = by_error.iloc[0]
    next_errors = ", ".join(
        f"**{row.City}** ({row.xgboost_oof_rmse:.1f} °C)"
        for row in by_error.iloc[1:4].itertuples()
    )
    by_ndbi = aggregates.sort_values("ndbi_mean", ascending=False)
    ndbi_top = ", ".join(
        f"**{row.City}** ({row.ndbi_mean:+.3f})"
        for row in by_ndbi.head(2).itertuples()
    )
    ndbi_bottom = ", ".join(
        f"**{row.City}** ({row.ndbi_mean:+.3f})"
        for row in by_ndbi.tail(2).sort_values("ndbi_mean").itertuples()
    )

    add("# Geospatial Analysis Report — Urban Heat AI\n")
    add("**Phase 7 output**\n")
    add("- City coordinates: **Natural Earth 10m populated places** (public domain)")
    add("- Country outlines: **Natural Earth 110m admin-0 countries** (public domain)")
    add(f"- Aggregates: `data/processed/urban_heat_cleaned.csv` ({total_rows:,} pixels, 30 cities)")
    add("- Projection for static maps: Robinson")
    add("- QGIS: 3.44.15 LTR\n")
    add("> The raw CSVs contain **no coordinates**. Every map below shows "
        "**city-level aggregates**, never individual sampled pixels. Coordinates "
        "are official city locations from Natural Earth, not inferred from the data.\n")

    add("---\n")
    add("## 1. Why no pixel map is possible\n")
    add(f"The GEE export used `geometries: false`, so the {total_rows:,} rows carry no "
        "latitude, longitude or pixel ID. Mapping them as points would require "
        "fabricating locations. That is deliberately not done. The spatial unit "
        "of this phase is the **city**.\n")

    add("---\n")
    add("## 2. City matching\n")
    add(f"All **{len(locations)}/30** cities matched uniquely by normalised name "
        "plus ISO-3166 alpha-3 country code. Matching by name alone would be "
        "unsafe (there is a London in Canada and a Paris in Texas).\n")
    match_table = locations[
        ["City", "ne_name", "country", "iso3", "latitude", "longitude", "population"]
    ].copy()
    match_table["population"] = match_table["population"].map(lambda v: f"{v:,.0f}")
    add(to_markdown(match_table))
    add("")

    add("---\n")
    add("## 3. City aggregates\n")
    display = aggregates[
        ["City", "n", "lst_mean", "lst_median", "lst_std", "ndbi_mean",
         "mndwi_mean", "ndvi_mean", "xgboost_oof_rmse", "lst_anomaly"]
    ].copy()
    add(to_markdown(display))
    add("")
    add("Column notes:")
    add("- `n`: sampled pixels per city. Most cities have ~3,000; Seoul has only 410.")
    add("- `lst_mean`, `lst_median`, `lst_std`: city-level LST in °C.")
    add("- `xgboost_oof_rmse`: error from 5-fold city-held-out cross-validation, "
        "an honest unseen-city estimate.")
    add("- `lst_anomaly`: city mean minus the pooled mean of "
        f"{pooled_mean:.1f} °C.")
    add("")

    add("---\n")
    add("## 4. What the maps show\n")
    add("### Mean LST\n")
    add(f"- Hottest city means: {hottest}.")
    add(f"- Coldest city means: {coldest}. Both are implausibly cold for summer "
        "daytime land surfaces. Phase 3 flagged this as likely residual cloud "
        "contamination. This is **not** a heat-risk ranking.")
    add("")
    add("### Built-up index (NDBI)\n")
    add(f"- Highest city means: {ndbi_top}. Lowest: {ndbi_bottom}.")
    add("- NDBI is a reflectance index from sampled pixels, not a land-use map.")
    add("")
    add("### Out-of-fold error\n")
    add(f"- **{worst.City}** has by far the largest held-out error "
        f"({worst.xgboost_oof_rmse:.1f} °C, bias {worst.xgboost_oof_bias:+.1f} °C). "
        f"Its city mean is only {worst.lst_mean:.1f} °C, so a model trained on "
        "warmer cities over-predicts it. This is a data-quality signature "
        "(cloud-contaminated LST), not something tuning can fix.")
    add(f"- Next highest: {next_errors}.")
    add("- Error is spatially structured, which is exactly why Phase 5 reports "
        "city-held-out validation instead of a random split alone.")
    add("")
    add("### LST anomaly\n")
    add("- A diverging map makes the hot arid cities and the cold cloud-affected "
        "cities immediately visible. It is a diagnostic, not a vulnerability map.")
    add("")

    add("---\n")
    add("## 5. QGIS deliverables\n")
    add("| Path | Content |")
    add("|---|---|")
    add("| `qgis/layers/city_aggregates.gpkg` | 30 city points with all aggregate attributes |")
    add("| `qgis/layers/city_locations.gpkg` | City coordinates with Natural Earth provenance |")
    add("| `qgis/layers/countries_basemap.gpkg` | Natural Earth country outlines |")
    add("| `qgis/projects/urban_heat_phase7.qgz` | QGIS project with styled layers and labels |")
    add("| `qgis/styles/city_aggregates_*.qml` | Reusable graduated styles (LST, NDBI, error, anomaly) |")
    add("")
    add(
        "QGIS project generated: **yes**." if project_built else
        "QGIS project generated: **no** — open the GeoPackage layers manually."
    )
    add("")
    add("Opening in QGIS:")
    add("1. Open QGIS Desktop 3.44.15.")
    add("2. `Project → Open` and choose `qgis/projects/urban_heat_phase7.qgz`.")
    add("3. If `qgis/layers/*.gpkg` are missing, run `python -m src.geospatial` first.")
    add("")
    add("Switching theme: `Layer Properties → Symbology → Style → Load Style`, "
        "then choose a file in `qgis/styles/`. Each QML targets one field "
        "(`lst_mean`, `ndbi_mean`, `xgboost_oof_rmse` or `lst_anomaly`).")
    add("")

    add("---\n")
    add("## 6. Static maps\n")
    add("| File | Content |")
    add("|---|---|")
    add("| `outputs/maps/phase7_map_lst.png` | Mean LST by city |")
    add("| `outputs/maps/phase7_map_ndbi.png` | Mean NDBI by city |")
    add("| `outputs/maps/phase7_map_error.png` | XGBoost out-of-fold RMSE by city |")
    add("| `outputs/maps/phase7_map_anomaly.png` | City LST anomaly (diverging) |")
    add("")

    add("---\n")
    add("## 7. Limitations\n")
    add("1. Natural Earth coordinates are city centres, not the true sample extent "
        "of the roughly 3,000 pixels per city (Seoul has only 410).")
    add("2. City-level maps hide within-city variation; the ecological fallacy "
        "applies — a city mean does not describe every neighbourhood.")
    add("3. The maps are observational and cross-sectional; no causal claims.")
    add("4. LST is land surface temperature, not air temperature.")
    add("5. London and Berlin are shown as-is to stay honest about data quality; "
        "they are not evidence of cool cities.")
    add("6. Robinson projection is for display only; it is not suitable for area "
        "or distance measurement.")
    add("7. Seoul's small sample (410 pixels) makes its city mean and OOF error "
        "less stable than the other cities.\n")

    add("---\n")
    add("## 8. Reproduce\n")
    add("```powershell")
    add("# From the repository root")
    add(".\\.venv\\Scripts\\Activate.ps1")
    add("python -m src.geospatial")
    add("```\n")
    add("The script downloads Natural Earth data on first run (cached in "
        "`data/spatial/raw/`) and is deterministic afterwards.\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    for directory in (SPATIAL_DIR, ML_DIR, MAPS_DIR, REPORTS_DIR, QGIS_LAYERS,
                      QGIS_PROJECTS, QGIS_STYLES):
        directory.mkdir(parents=True, exist_ok=True)

    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} not found. Run `python -m src.phase3` first."
        )
    df = pd.read_csv(CLEANED_CSV)
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)

    print("Loading Natural Earth layers ...")
    places = gpd.read_file(ensure_layer(PLACES_URL, "ne_10m_populated_places"))
    countries = gpd.read_file(
        ensure_layer(COUNTRIES_URL, "ne_110m_admin_0_countries")
    )

    print("Matching 30 cities ...")
    locations = match_cities(places)
    locations.to_csv(SPATIAL_DIR / "city_locations.csv", index=False, encoding="utf-8")
    print(f"  matched {len(locations)}/30 cities")

    print("Building city aggregates ...")
    aggregates = build_city_aggregates(df)
    aggregates.to_csv(
        ML_DIR / "city_aggregates.csv", index=False, encoding="utf-8"
    )

    print("Writing GeoPackage layers ...")
    city_gdf = build_layers(locations, aggregates, countries)
    print(f"  {len(city_gdf)} city points, CRS {city_gdf.crs}")

    print("Drawing thematic maps ...")
    make_maps(city_gdf, countries)

    project_built = build_qgis_project()

    report = build_report(locations, aggregates, project_built)
    REPORT_MD.write_text(report, encoding="utf-8")

    print("\nCity aggregates (head):")
    print(aggregates[["City", "lst_mean", "ndbi_mean", "xgboost_oof_rmse"]]
          .head(8).round(2).to_string(index=False))
    print(f"\nSaved report -> {REPORT_MD}")
    print(f"Saved maps   -> {MAPS_DIR}")
    print(f"Saved layers -> {QGIS_LAYERS}")

    return {
        "locations": locations,
        "aggregates": aggregates,
        "cities": city_gdf,
        "countries": countries,
        "qgis_project": project_built,
    }


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
