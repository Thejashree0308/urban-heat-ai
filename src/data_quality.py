"""
Phase 3 - data quality diagnostics and cleaning report.

Run from the repository root with the venv active:

    python -m src.data_quality

Outputs:
  data/processed/urban_heat_cleaned.csv
  outputs/reports/data_quality_report.txt
  outputs/reports/phase3_feature_summary.csv
  outputs/reports/phase3_lst_outliers_by_city.csv
  outputs/reports/phase3_missing_by_city.csv
  outputs/figures/phase3_feature_distributions.png

The original combined table (urban_heat_30_cities.csv) is never modified.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __package__ in (None, ""):
    from preprocessing import (  # type: ignore[no-redef]
        CITY,
        FEATURES,
        POP_NO_DATA,
        TARGET,
        prepare_cleaned_dataset,
    )
else:
    from .preprocessing import (
        CITY,
        FEATURES,
        POP_NO_DATA,
        TARGET,
        prepare_cleaned_dataset,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "urban_heat_30_cities.csv"
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "urban_heat_cleaned.csv"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

REPORT_TXT = REPORTS_DIR / "data_quality_report.txt"
FEATURE_SUMMARY_CSV = REPORTS_DIR / "phase3_feature_summary.csv"
LST_OUTLIERS_CSV = REPORTS_DIR / "phase3_lst_outliers_by_city.csv"
MISSING_BY_CITY_CSV = REPORTS_DIR / "phase3_missing_by_city.csv"
DIST_FIGURE = FIGURES_DIR / "phase3_feature_distributions.png"

SUMMARY_COLUMNS = ["LST", *FEATURES, "Built_Fraction_ratio"]
DUPLICATE_KEY = [CITY, TARGET, *FEATURES]


def load_combined() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"{INPUT_CSV} not found. Run `python -m src.data_loader` first."
        )
    return pd.read_csv(INPUT_CSV)


def feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Distribution summary used both in the report and as a CSV."""
    rows = []
    for column in SUMMARY_COLUMNS:
        s = df[column]
        rows.append(
            {
                "variable": column,
                "n": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "p01": s.quantile(0.01),
                "median": s.median(),
                "p99": s.quantile(0.99),
                "max": s.max(),
                "skew": s.skew(),
                "zeros": int(s.eq(0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


def missing_by_city(raw: pd.DataFrame) -> pd.DataFrame:
    """Sentinels and out-of-range values by city (raw inputs only)."""
    grouped = raw.groupby(CITY)
    table = pd.DataFrame(
        {
            "Pop_-200": grouped["Pop_Density"].apply(lambda s: int(s.eq(POP_NO_DATA).sum())),
            "LST_fill": grouped[TARGET].apply(lambda s: int(s.le(-50).sum())),
            "Albedo_out_of_range": grouped["Albedo"].apply(
                lambda s: int((s.lt(0) | s.gt(1)).sum())
            ),
        }
    )
    table["total_flags"] = table.sum(axis=1)
    table = table.loc[table["total_flags"] > 0]
    return table.sort_values("total_flags", ascending=False)


def lst_outliers_by_city(cleaned: pd.DataFrame) -> pd.DataFrame:
    """1.5 x IQR outliers per city, computed after fill values were removed."""
    records = []
    for city, group in cleaned.groupby(CITY, sort=True):
        s = group[TARGET].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int((s.lt(lower) | s.gt(upper)).sum())
        records.append(
            {
                "City": city,
                "n": len(s),
                "q1": q1,
                "q3": q3,
                "lower_fence": lower,
                "upper_fence": upper,
                "outliers": count,
                "outlier_pct": 100 * count / len(s),
                "min": s.min(),
                "max": s.max(),
            }
        )
    return (
        pd.DataFrame(records)
        .sort_values("outliers", ascending=False)
        .reset_index(drop=True)
    )


def save_distribution_figure(cleaned: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for ax, column in zip(axes.ravel(), SUMMARY_COLUMNS):
        s = cleaned[column].dropna()
        ax.hist(s, bins=60, color="#4c72b0", alpha=0.85)
        ax.axvline(s.mean(), color="#c44e52", linestyle="--", linewidth=1, label="mean")
        ax.axvline(s.median(), color="black", linestyle=":", linewidth=1, label="median")
        ax.set_title(
            f"{column}\nskew={s.skew():.2f} | n={len(s):,} | "
            f"missing={int(cleaned[column].isna().sum()):,}",
            fontsize=10,
        )
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Phase 3 - feature distributions after documented cleaning", fontsize=14
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(DIST_FIGURE, dpi=150)
    plt.close(fig)


def build_report(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
    summary: pd.DataFrame,
    outliers: pd.DataFrame,
    missing_city: pd.DataFrame,
) -> str:
    lines: list[str] = []
    add = lines.append

    pop_sentinel = int(raw["Pop_Density"].eq(POP_NO_DATA).sum())
    lst_fill_mask = raw[TARGET].le(-50)
    lst_fill = int(lst_fill_mask.sum())
    lst_fill_values = sorted(raw.loc[lst_fill_mask, TARGET].unique())
    lst_below = int(raw[TARGET].lt(0).sum())
    lst_below_retained = lst_below - lst_fill
    lst_above_60 = int(raw[TARGET].gt(60).sum())
    albedo_low = int(raw["Albedo"].lt(0).sum())
    albedo_high = int(raw["Albedo"].gt(1).sum())
    dup_excess = int(raw.duplicated(DUPLICATE_KEY).sum())
    dup_rows = int(raw.duplicated(DUPLICATE_KEY, keep=False).sum())
    dup_city = (
        raw.loc[raw.duplicated(DUPLICATE_KEY, keep=False)]
        .groupby(CITY)
        .size()
        .sort_values(ascending=False)
    )
    total_outliers = int(outliers["outliers"].sum())
    zero_built = int(raw["Built_Fraction"].eq(0).sum())

    add("=" * 82)
    add("URBAN HEAT AI - PHASE 3 DATA QUALITY AND CLEANING REPORT")
    add("=" * 82)
    add("")
    add(f"Input table          : {INPUT_CSV}")
    add(f"Input rows x columns : {raw.shape[0]:,} x {raw.shape[1]}")
    add(f"Cleaned table        : {CLEANED_CSV}")
    add(f"Cleaned rows x cols  : {cleaned.shape[0]:,} x {cleaned.shape[1]}")
    add("The combined input table is preserved unchanged; cleaning writes a new file.")
    add("")

    add("-" * 82)
    add("0. SOURCE EVIDENCE READ BEFORE ANY TRANSFORMATION")
    add("-" * 82)
    add("Only GEE_Codes.txt accompanies the CSVs. Relevant statements:")
    add("  LST      : ST_B10 * 0.00341802 + 149.0 - 273.15          (line 68)")
    add("  GHSL pop : JRC/GHSL/P2023A/GHS_POP, band 0               (line 43)")
    add("  GHSL bld : JRC/GHSL/P2023A/GHS_BUILT_S, band 0           (line 44)")
    add("  Albedo   : weighted reflectance, .clamp(0, 1)            (lines 76-88)")
    add("  Sample   : numPixels 3000, scale 30, geometries false    (lines 105-106)")
    add("  Region   : point.buffer(20000).bounds()                  (line 54)")
    add("Consequence: no pixel coordinates and no pixel QA band were exported,")
    add("so residual cloud contamination cannot be removed definitively.")
    add("")

    add("-" * 82)
    add("1. MISSING VALUES AND SENTINELS")
    add("-" * 82)
    add(f"Raw NaN cells                    : {int(raw.isna().sum().sum()):,}")
    add(f"Pop_Density == -200 (GHSL no-data): {pop_sentinel:,} "
        f"({pop_sentinel / len(raw):.2%} of rows)")
    add(f"LST Landsat fill (<= -50 C)       : {lst_fill:,} rows, values {lst_fill_values}")
    add("Missing values after cleaning:")
    for column, count in cleaned.isna().sum().items():
        if count:
            add(f"  {column:<18} {count:,}")
    add("")
    add("Pop_Density no-data by city (only affected cities):")
    pop_city = missing_city[missing_city["Pop_-200"] > 0]["Pop_-200"]
    for city, count in pop_city.items():
        add(f"  {city:<20} {count:>6,}")
    add("")
    add("DECISION D1: -200 is a GHSL no-data code, not a temperature or density.")
    add("It is converted to NaN and marked by Pop_Density_missing. No global")
    add("imputation is performed here; Phase 5 fits a median imputer on training")
    add("data only, preventing test-set leakage.")
    add("")
    add("DECISION D2: the two LST values near -123.15 C are Landsat ST_B10 fill")
    add("(DN 0). They are set to NaN and marked by LST_fill. They are retained in")
    add("the cleaned file for traceability but cannot be used as model targets.")
    add("")

    add("-" * 82)
    add("2. DUPLICATE OBSERVATIONS")
    add("-" * 82)
    add(f"Excess duplicate rows           : {dup_excess:,}")
    add(f"Rows involved in duplicates     : {dup_rows:,} "
        f"({dup_rows / len(raw):.3%} of data)")
    add("Duplicates by city (top):")
    for city, count in dup_city.head(8).items():
        add(f"  {city:<20} {count:>5,}")
    add("")
    add("DECISION D3: duplicates are NOT deleted. The export has no coordinates")
    add("or pixel IDs, so identical rows may represent distinct homogeneous")
    add("pixels. All involved rows receive is_exact_duplicate=1. Phase 5 will")
    add("report a sensitivity check trained without flagged duplicates.")
    add("")

    add("-" * 82)
    add("3. LST EXTREMES")
    add("-" * 82)
    add(f"Minimum LST                  : {raw[TARGET].min():.2f} C")
    add(f"Maximum LST                  : {raw[TARGET].max():.2f} C")
    add(f"Rows <= 0 C                  : {lst_below:,} "
        f"({lst_below / len(raw):.2%}), of which fill = {lst_fill}")
    add(f"Rows > 60 C                  : {lst_above_60:,} (kept: plausible for arid")
    add("                               impervious surfaces)")
    add("")
    add("Sub-zero LST by city (raw):")
    sub = raw.loc[raw[TARGET].lt(0)].groupby(CITY)[TARGET].agg(["count", "min", "max"])
    for city, row in sub.iterrows():
        add(f"  {city:<20} n={int(row['count']):>4}  "
            f"min={row['min']:>9.2f}  max={row['max']:>7.2f}")
    add("")
    add("Most negative retained values (excluding fill):")
    lowest = raw.loc[raw[TARGET].gt(-50), TARGET].nsmallest(8).tolist()
    add("  " + ", ".join(f"{v:.2f}" for v in lowest) + " C")
    add("")
    add(f"Per-city 1.5 x IQR LST outliers: {total_outliers:,} rows "
        f"({total_outliers / len(raw):.2%})")
    add("Top cities by outlier count:")
    for row in outliers.head(10).itertuples(index=False):
        add(f"  {row.City:<20} {row.outliers:>5,} "
            f"({row.outlier_pct:4.1f}%)  fences [{row.lower_fence:.1f}, "
            f"{row.upper_fence:.1f}] C")
    add("")
    add("DECISION D4: apart from the two fill values, NO LST value is removed,")
    add("clipped or winsorised. The 148 retained sub-zero values (mostly Berlin")
    add("and London) are likely residual cloud/water contamination but cannot be")
    add("proven without a QA band. They are flagged by LST_below_zero and kept.")
    add("Phase 5 will test model sensitivity to them.")
    add("")

    add("-" * 82)
    add("4. POPULATION DENSITY")
    add("-" * 82)
    add("Source: GHSL GHS_POP band 0, a per-cell population count on a 100 m grid.")
    add("It is NOT persons/km2 despite the supplied column name.")
    add(f"Only negative value            : {POP_NO_DATA:g} "
        f"({pop_sentinel:,} rows, handled in D1)")
    add(f"Skewness after cleaning        : {summary.loc['Pop_Density', 'skew']:.2f}")
    add(f"Median / p99 / max             : "
        f"{summary.loc['Pop_Density', 'median']:.2f} / "
        f"{summary.loc['Pop_Density', 'p99']:.2f} / "
        f"{summary.loc['Pop_Density', 'max']:.2f}")
    add("")
    add("DECISION D5: keep the per-cell count scale; do not multiply by 100 or")
    add("log-transform in the cleaned file. Any model-time transform is fitted")
    add("inside the pipeline. A persons/km2 figure can be derived later for maps.")
    add("")

    add("-" * 82)
    add("5. BUILT_FRACTION DISTRIBUTION AND ENCODING")
    add("-" * 82)
    add("Source: GHSL GHS_BUILT_S band 0 = built surface area in m2 per 100 m")
    add("cell. Therefore the supplied name 'fraction' is misleading.")
    add(f"Observed range                 : "
        f"{raw['Built_Fraction'].min():,.0f} to {raw['Built_Fraction'].max():,.0f}")
    add(f"Integer dtype                  : {raw['Built_Fraction'].dtype}")
    add(f"Zero cells                     : {zero_built:,} "
        f"({zero_built / len(raw):.2%})")
    add(f"Median / p99                   : "
        f"{summary.loc['Built_Fraction', 'median']:,.0f} / "
        f"{summary.loc['Built_Fraction', 'p99']:,.0f}")
    add("")
    add("DECISION D6: the raw column is preserved untouched. A correctly derived")
    add("Built_Fraction_ratio = Built_Fraction / 10000 is added (0 = no built")
    add("surface, 1 = fully built cell). The division is justified by the GHSL")
    add("definition and the observed exact maximum of 10,000 m2, not guessed.")
    add("")

    add("-" * 82)
    add("6. ALBEDO RANGE")
    add("-" * 82)
    add(f"Raw minimum / maximum          : "
        f"{raw['Albedo'].min():.4f} / {raw['Albedo'].max():.4f}")
    add(f"Below 0                        : {albedo_low:,}")
    add(f"Above 1                        : {albedo_high:,}")
    add("Largest offenders by city:")
    alb_city = (
        raw.loc[raw["Albedo"].lt(0) | raw["Albedo"].gt(1)]
        .groupby(CITY)
        .size()
        .sort_values(ascending=False)
    )
    for city, count in alb_city.head(8).items():
        add(f"  {city:<20} {count:>5,}")
    add("")
    add("DECISION D7: albedo is clipped to [0, 1], the physical range the GEE")
    add("script explicitly intended via .clamp(0, 1). All 465 adjusted rows carry")
    add("Albedo_out_of_range=1. No other scaling is applied.")
    add("")

    add("-" * 82)
    add("7. FEATURE DISTRIBUTION SUMMARY (cleaned data)")
    add("-" * 82)
    display = summary[
        ["n", "missing", "mean", "std", "min", "median", "max", "skew", "zeros"]
    ].copy()
    add(display.to_string(float_format=lambda value: f"{value:,.3f}"))
    add("")
    add("Interpretation notes:")
    add(f"  * Pop_Density is strongly right-skewed "
        f"({summary.loc['Pop_Density', 'skew']:.1f}); robust/tree models are")
    add("    preferable, or a log transform must be fitted inside the pipeline.")
    add("  * DEM is right-skewed (2.3) because most cities are lowland.")
    add("  * Albedo is right-skewed after clipping (1.8).")
    add("  * NDVI is low overall (median 0.12): these are built-up urban samples.")
    add("")

    add("-" * 82)
    add("8. DECISION LOG")
    add("-" * 82)
    decisions = [
        ("D1", "Pop_Density -200 -> NaN + flag", f"{pop_sentinel:,} rows"),
        ("D2", "LST <= -50 C -> NaN + flag", f"{lst_fill} rows"),
        ("D3", "Duplicates kept + flag", f"{dup_excess} excess / {dup_rows} rows"),
        ("D4", "No LST trimming apart from fill", f"{lst_below_retained} sub-zero kept"),
        ("D5", "No population rescaling or global imputation", "raw count scale kept"),
        ("D6", "Built_Fraction kept + true ratio added", "0-10,000 m2 per cell"),
        ("D7", "Albedo clipped to [0,1] + flag", f"{albedo_low + albedo_high} rows"),
    ]
    for code, decision, detail in decisions:
        add(f"  {code}  {decision:<48} {detail}")
    add("")

    add("-" * 82)
    add("9. OUTPUT COLUMNS AND LIMITATIONS")
    add("-" * 82)
    add("Cleaned columns:")
    for column in cleaned.columns:
        add(f"  {column}")
    add("")
    add("Limitations:")
    add("  * No pixel QA band was exported, so cloud contamination and fill in")
    add("    predictors cannot be fully diagnosed.")
    add("  * The two LST fill rows and 5,693 population no-data rows remain in")
    add("    the cleaned table with NaN so that every row is traceable.")
    add("  * City-level comparisons remain estimates from ~3,000 sampled pixels.")
    add("  * Cleaning decisions are associations with data quality, not causal")
    add("    statements about urban heat.")
    add("  * LST is land surface temperature, not air temperature.")
    add("")
    add("=" * 82)
    add("END OF REPORT")
    add("=" * 82)
    return "\n".join(lines)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_combined()
    cleaned = prepare_cleaned_dataset(raw)

    summary = feature_summary(cleaned)
    outliers = lst_outliers_by_city(cleaned)
    missing_city = missing_by_city(raw)
    report = build_report(raw, cleaned, summary, outliers, missing_city)

    cleaned.to_csv(CLEANED_CSV, index=False, encoding="utf-8")
    summary.to_csv(FEATURE_SUMMARY_CSV, encoding="utf-8")
    outliers.to_csv(LST_OUTLIERS_CSV, index=False, encoding="utf-8")
    missing_city.to_csv(MISSING_BY_CITY_CSV, encoding="utf-8")
    REPORT_TXT.write_text(report, encoding="utf-8")
    save_distribution_figure(cleaned)

    print(report)
    print()
    print(f"Saved cleaned dataset -> {CLEANED_CSV}")
    print(f"Saved report          -> {REPORT_TXT}")
    print(f"Saved figure          -> {DIST_FIGURE}")


if __name__ == "__main__":
    main()
