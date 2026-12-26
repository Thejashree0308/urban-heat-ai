"""
Phase 4 - exploratory data analysis helpers and figure generation.

Run from the repository root with the venv active:

    python -m src.feature_analysis

Outputs
-------
outputs/figures/eda_01 ... eda_20 *.png
outputs/reports/eda_correlations.csv
outputs/reports/eda_city_summary.csv
outputs/reports/eda_city_correlations.csv
outputs/reports/eda_feature_summary.csv

The notebook notebooks/02_eda.ipynb calls generate_all() and displays the
figures with interpretation. Correlations are explicitly separated into:
  * pooled     : all observations together,
  * within     : deviations from each city's mean (relationship inside cities),
  * between    : the 30 city means (ecological relationship).
This avoids presenting one pooled number as a universal law.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "urban_heat_cleaned.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

CITY = "City"
TARGET = "LST"
FEATURES = ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"]
PLOT_SAMPLE_CITIES = ["Riyadh", "London", "Berlin", "Tokyo", "Dubai", "Moscow"]


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.dpi": 150,
        }
    )


def load_analysis_data() -> pd.DataFrame:
    """Cleaned data, restricted to rows with a usable LST target."""
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} not found. Run `python -m src.data_quality` first."
        )
    df = pd.read_csv(CLEANED_CSV)
    return df.loc[df[TARGET].notna()].copy()


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_distribution(
    df: pd.DataFrame,
    column: str,
    filename: str,
    xlabel: str | None = None,
    log1p: bool = False,
) -> None:
    s = df[column].dropna()
    values = np.log10(1 + s) if log1p else s

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(values, bins=60, color="#5b8db8", edgecolor="white", linewidth=0.3)
    ax.axvline(values.mean(), color="#c44e52", linestyle="--", linewidth=1.2,
               label=f"mean {values.mean():,.2f}")
    ax.axvline(values.median(), color="black", linestyle=":", linewidth=1.2,
               label=f"median {values.median():,.2f}")

    note = f"n = {len(s):,} | skew = {s.skew():.2f}"
    if log1p:
        note += "\nplotted as log10(1 + x)"
    if df[column].isna().any():
        note += f" | missing = {int(df[column].isna().sum()):,}"
    ax.text(
        0.98, 0.96, note, transform=ax.transAxes, ha="right", va="top",
        fontsize=8, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )

    ax.set_xlabel(xlabel or column)
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of {column}")
    ax.legend(fontsize=8)
    save_figure(fig, FIGURES_DIR / filename)


def save_built_fraction_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].hist(df["Built_Fraction"], bins=60, color="#c08552",
                 edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Built surface (m² per 100 m cell)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Supplied encoding: 0–10,000 m² per cell")
    axes[0].text(
        0.98, 0.95,
        f"zeros = {int(df['Built_Fraction'].eq(0).sum()):,} "
        f"({df['Built_Fraction'].eq(0).mean():.1%})",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=8,
    )

    axes[1].hist(df["Built_Fraction_ratio"], bins=60, color="#6a9f58",
                 edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("Built fraction (m² / 10,000)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Derived 0–1 fraction")
    axes[1].axvline(df["Built_Fraction_ratio"].median(), color="black",
                    linestyle=":", linewidth=1.2,
                    label=f"median {df['Built_Fraction_ratio'].median():.2f}")
    axes[1].legend(fontsize=8)

    fig.suptitle("Built_Fraction: decoding the supplied integer", y=1.02,
                 fontsize=13, fontweight="bold")
    save_figure(fig, FIGURES_DIR / "eda_09_built_fraction_distribution.png")


def save_lst_by_city(df: pd.DataFrame) -> None:
    order = df.groupby(CITY)[TARGET].median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 9.5))
    sns.boxplot(
        data=df, y=CITY, x=TARGET, order=order, ax=ax,
        color="#7aa6c2", width=0.7, linewidth=0.6,
        fliersize=1.0, flierprops={"alpha": 0.35, "marker": "."},
    )
    ax.axvline(df[TARGET].median(), color="#c44e52", linestyle="--",
               linewidth=1.2, label=f"pooled median {df[TARGET].median():.1f} °C")
    ax.set_xlabel("LST (°C)")
    ax.set_ylabel("")
    ax.set_title("LST by city (box = IQR, line = median, dots = outliers)")
    labels = [f"{city} (n={int(df[CITY].eq(city).sum()):,})" for city in order]
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, FIGURES_DIR / "eda_02_lst_by_city.png")


def save_correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df[[TARGET, *FEATURES]].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Pearson correlation matrix (pairwise complete observations)")
    save_figure(fig, FIGURES_DIR / "eda_10_correlation_heatmap.png")


def save_relationship(
    df: pd.DataFrame,
    feature: str,
    filename: str,
    xlabel: str | None = None,
    log1p: bool = False,
) -> None:
    sub = df[[TARGET, feature]].dropna()
    x = np.log10(1 + sub[feature]) if log1p else sub[feature]
    y = sub[TARGET]

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    hb = ax.hexbin(x, y, gridsize=45, cmap="viridis", mincnt=1, bins="log")
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("Samples per hexagon (log scale)")

    # Binned medians show non-linearity that a single Pearson r hides.
    bin_ids = pd.qcut(x, 10, duplicates="drop")
    medians = (
        pd.DataFrame({"x": x, "y": y, "bin": bin_ids})
        .groupby("bin", observed=True)
        .agg(x=("x", "median"), y=("y", "median"))
    )
    ax.plot(medians["x"], medians["y"], color="#e45756", marker="o",
            linewidth=2, label="decile median")

    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 100)
    ax.plot(grid, intercept + slope * grid, color="white", linestyle="--",
            linewidth=2, label="linear fit")

    spearman = sub[feature].corr(sub[TARGET], method="spearman")
    pearson = x.corr(y)
    ax.set_title(f"LST vs {feature}   |   Spearman ρ = {spearman:+.2f}, "
                 f"Pearson = {pearson:+.2f}")
    ax.set_xlabel(xlabel or feature)
    ax.set_ylabel("LST (°C)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    save_figure(fig, FIGURES_DIR / filename)


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled, within-city and between-city Pearson/Spearman correlations."""
    rows = []
    for feature in FEATURES:
        pair = df[[TARGET, feature]].dropna()
        within = df[[CITY, TARGET, feature]].dropna()
        within = within.assign(
            lst_within=within[TARGET] - within.groupby(CITY)[TARGET].transform("mean"),
            x_within=within[feature] - within.groupby(CITY)[feature].transform("mean"),
        )
        city_means = df.groupby(CITY)[[TARGET, feature]].mean().dropna()

        rows.append(
            {
                "feature": feature,
                "pooled_pearson": pair[TARGET].corr(pair[feature]),
                "pooled_spearman": pair[TARGET].corr(pair[feature], method="spearman"),
                "within_city_pearson": within["lst_within"].corr(within["x_within"]),
                "between_city_pearson": city_means[TARGET].corr(city_means[feature]),
                "n_pooled": len(pair),
                "n_cities_between": len(city_means),
            }
        )
    return pd.DataFrame(rows).set_index("feature")


def city_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson LST-vs-feature correlation computed separately per city."""
    records = {}
    for city, group in df.groupby(CITY):
        row = {}
        for feature in FEATURES:
            pair = group[[TARGET, feature]].dropna()
            row[feature] = pair[TARGET].corr(pair[feature]) if len(pair) > 30 else np.nan
        records[city] = row
    return pd.DataFrame.from_dict(records, orient="index")


def city_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(CITY)
    table = grouped.agg(
        n=(TARGET, "size"),
        lst_mean=(TARGET, "mean"),
        lst_median=(TARGET, "median"),
        lst_std=(TARGET, "std"),
        lst_min=(TARGET, "min"),
        lst_max=(TARGET, "max"),
        lst_q25=(TARGET, lambda s: s.quantile(0.25)),
        lst_q75=(TARGET, lambda s: s.quantile(0.75)),
    )
    for feature in FEATURES:
        table[f"{feature}_mean"] = grouped[feature].mean()
    return table.sort_values("lst_mean", ascending=False)


def feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in [TARGET, *FEATURES]:
        s = df[column].dropna()
        rows.append(
            {
                "variable": column,
                "n": len(s),
                "missing": int(df[column].isna().sum()),
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "p05": s.quantile(0.05),
                "median": s.median(),
                "p95": s.quantile(0.95),
                "max": s.max(),
                "skew": s.skew(),
                "zeros": int(s.eq(0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


def save_city_means_grid(df: pd.DataFrame) -> None:
    means = df.groupby(CITY)[[TARGET, *FEATURES]].mean()
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    for ax, feature in zip(axes.ravel(), FEATURES):
        x = means[feature]
        y = means[TARGET]
        ax.scatter(x, y, s=42, color="#4c72b0", edgecolor="white",
                   linewidth=0.7, alpha=0.9, zorder=3)
        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 50)
        ax.plot(grid, intercept + slope * grid, color="#c44e52",
                linestyle="--", linewidth=1.5)
        for city in PLOT_SAMPLE_CITIES:
            if city in means.index:
                ax.annotate(
                    city, (means.loc[city, feature], means.loc[city, TARGET]),
                    xytext=(4, 4), textcoords="offset points", fontsize=7,
                    color="#333333",
                )
        ax.set_xlabel(feature)
        ax.set_ylabel("City mean LST (°C)")
        ax.set_title(f"{feature}: r = {x.corr(y):+.2f} (n=30)", fontsize=10)

    axes.ravel()[-1].axis("off")
    fig.suptitle(
        "Between-city (ecological) associations of 30 city means",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, FIGURES_DIR / "eda_18_city_means_grid.png")


def save_correlation_comparison(corr: pd.DataFrame) -> None:
    order = corr.sort_values("pooled_pearson").index
    y = np.arange(len(order))
    height = 0.26

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y - height, corr.loc[order, "pooled_pearson"], height=height,
            color="#4c72b0", label="Pooled (all rows)")
    ax.barh(y, corr.loc[order, "within_city_pearson"], height=height,
            color="#dd8452", label="Within-city (demeaned)")
    ax.barh(y + height, corr.loc[order, "between_city_pearson"], height=height,
            color="#55a868", label="Between-city (n=30 means)")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Pearson correlation with LST")
    ax.set_xlim(-1, 1)
    ax.set_title("The same relationship can change sign depending on the comparison")
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, FIGURES_DIR / "eda_19_correlation_comparison.png")


def save_city_correlation_heatmap(city_corr: pd.DataFrame, city_order: list[str]) -> None:
    table = city_corr.loc[city_order, FEATURES]
    fig, ax = plt.subplots(figsize=(10, 11))
    sns.heatmap(
        table, annot=True, fmt=".1f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        linewidths=0.4, cbar_kws={"shrink": 0.7, "label": "Pearson r with LST"},
        annot_kws={"fontsize": 7}, ax=ax,
    )
    ax.set_title("Within-city LST correlations: one global number hides 30 stories")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)
    save_figure(fig, FIGURES_DIR / "eda_20_within_city_correlation_heatmap.png")


def generate_all() -> dict[str, object]:
    apply_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_analysis_data()
    corr = correlation_table(df)
    city_corr = city_correlations(df)
    cities = city_summary(df)
    features = feature_summary(df)

    distribution_specs = [
        ("LST", "eda_01_lst_distribution.png", "LST (°C)", False),
        ("NDVI", "eda_03_ndvi_distribution.png", "NDVI (unitless, −1 to 1)", False),
        ("NDBI", "eda_04_ndbi_distribution.png", "NDBI (unitless, −1 to 1)", False),
        ("MNDWI", "eda_05_mndwi_distribution.png", "MNDWI (unitless, −1 to 1)", False),
        ("Albedo", "eda_06_albedo_distribution.png", "Albedo (0–1)", False),
        ("DEM", "eda_07_dem_distribution.png", "Elevation (m)", False),
        ("Pop_Density", "eda_08_pop_density_distribution.png",
         "log10(1 + population count per 100 m cell)", True),
    ]
    for column, filename, xlabel, log1p in distribution_specs:
        save_distribution(df, column, filename, xlabel=xlabel, log1p=log1p)

    save_lst_by_city(df)
    save_built_fraction_distribution(df)
    save_correlation_heatmap(df)

    relationship_specs = [
        ("NDVI", "eda_11_lst_vs_ndvi.png", "NDVI", False),
        ("NDBI", "eda_12_lst_vs_ndbi.png", "NDBI", False),
        ("MNDWI", "eda_13_lst_vs_mndwi.png", "MNDWI", False),
        ("Albedo", "eda_14_lst_vs_albedo.png", "Albedo (0–1)", False),
        ("Pop_Density", "eda_15_lst_vs_pop_density.png",
         "log10(1 + population count per 100 m cell)", True),
        ("Built_Fraction", "eda_16_lst_vs_built_fraction.png",
         "Built surface (m² per 100 m cell; 10,000 = fully built)", False),
        ("DEM", "eda_17_lst_vs_dem.png", "Elevation (m)", False),
    ]
    for feature, filename, xlabel, log1p in relationship_specs:
        save_relationship(df, feature, filename, xlabel=xlabel, log1p=log1p)

    save_city_means_grid(df)
    save_correlation_comparison(corr)
    save_city_correlation_heatmap(city_corr, cities.index.tolist())

    corr.to_csv(REPORTS_DIR / "eda_correlations.csv", encoding="utf-8")
    cities.to_csv(REPORTS_DIR / "eda_city_summary.csv", encoding="utf-8")
    city_corr.to_csv(REPORTS_DIR / "eda_city_correlations.csv", encoding="utf-8")
    features.to_csv(REPORTS_DIR / "eda_feature_summary.csv", encoding="utf-8")

    return {
        "data": df,
        "correlations": corr,
        "city_summary": cities,
        "city_correlations": city_corr,
        "feature_summary": features,
    }


def main() -> None:
    results = generate_all()
    df = results["data"]
    corr = results["correlations"]
    cities = results["city_summary"]

    print("=" * 78)
    print("URBAN HEAT AI - PHASE 4 EDA")
    print("=" * 78)
    print(f"Rows with usable LST : {len(df):,}")
    print(f"Cities               : {df[CITY].nunique()}")
    print(f"Figures written      : {len(list(FIGURES_DIR.glob('eda_*.png')))}")
    print("\nLST correlations (pooled / within / between):")
    print(corr[["pooled_pearson", "within_city_pearson",
                "between_city_pearson"]].round(3).to_string())
    print("\nCity mean LST range:")
    print(f"  hottest: {cities.index[0]} {cities['lst_mean'].iloc[0]:.2f} °C")
    print(f"  coldest: {cities.index[-1]} {cities['lst_mean'].iloc[-1]:.2f} °C")
    print("\nSaved tables in outputs/reports/eda_*.csv")


if __name__ == "__main__":
    main()
