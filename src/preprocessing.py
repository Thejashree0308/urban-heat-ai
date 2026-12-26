"""
Reusable cleaning transformations - Urban Heat AI (Phase 3).

This module contains *only* deterministic, row-wise cleaning and feature
engineering. It does not fit imputers, scalers or models, so it cannot leak
test information. Model-time imputation lives in the Phase 5 pipeline.

Every transformation is justified in outputs/reports/data_quality_report.txt:

  * Pop_Density = -200 is the GHSL no-data code -> NaN + missing flag.
  * LST <= -50 C is physically impossible for these cities and matches the
    Landsat ST_B10 fill value (0 DN -> -123.15 C) -> NaN + fill flag.
  * Albedo outside [0, 1] is non-physical; the GEE script intended
    .clamp(0, 1) -> clipped back to the physical range + flag.
  * Built_Fraction is GHSL built-surface area in m2 per 100 m cell
    (0-10,000), not a 0-1 fraction -> a correctly derived ratio is added.
  * Duplicates are flagged, never dropped silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CITY = "City"
TARGET = "LST"
FEATURES = ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"]

# GHSL P2023A uses -200 as its no-data value.
POP_NO_DATA = -200.0

# Landsat ST_B10 fill (DN 0) maps to 149.0 - 273.15 = -124.15 C; the observed
# fill rows are -123.15 C. -50 C is a conservative separator: no city in this
# summer composite can have a real land surface at -50 C.
LST_FILL_THRESHOLD = -50.0

ALBEDO_MIN = 0.0
ALBEDO_MAX = 1.0

# GHSL GHS_BUILT_S band 0: m2 of built surface per 100 m cell (max 10,000).
BUILT_CELL_MAX_M2 = 10_000.0

FLAG_COLUMNS = [
    "Pop_Density_missing",
    "LST_fill",
    "LST_below_zero",
    "Albedo_out_of_range",
    "is_exact_duplicate",
]


def mark_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Flag every row that duplicates another row within the same city."""
    out = df.copy()
    key = [CITY, TARGET, *FEATURES]
    out["is_exact_duplicate"] = out.duplicated(subset=key, keep=False).astype("int8")
    return out


def clean_population(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the GHSL no-data sentinel with NaN and record where it occurred."""
    out = df.copy()
    missing = out["Pop_Density"].eq(POP_NO_DATA)
    out["Pop_Density_missing"] = missing.astype("int8")
    out.loc[missing, "Pop_Density"] = np.nan
    return out


def clean_lst(df: pd.DataFrame) -> pd.DataFrame:
    """Set Landsat fill LST to NaN; flag (but keep) other sub-zero values."""
    out = df.copy()
    fill = out[TARGET].le(LST_FILL_THRESHOLD)
    below_zero = out[TARGET].lt(0) & ~fill

    out["LST_fill"] = fill.astype("int8")
    out["LST_below_zero"] = below_zero.astype("int8")
    out.loc[fill, TARGET] = np.nan
    return out


def clean_albedo(df: pd.DataFrame) -> pd.DataFrame:
    """Clip albedo to its physical [0, 1] range, preserving an audit flag."""
    out = df.copy()
    outside = out["Albedo"].lt(ALBEDO_MIN) | out["Albedo"].gt(ALBEDO_MAX)
    out["Albedo_out_of_range"] = outside.astype("int8")
    out["Albedo"] = out["Albedo"].clip(ALBEDO_MIN, ALBEDO_MAX)
    return out


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a true 0-1 built fraction from the GHSL m2-per-cell value."""
    out = df.copy()
    out["Built_Fraction_ratio"] = out["Built_Fraction"] / BUILT_CELL_MAX_M2
    return out


def prepare_cleaned_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all Phase 3 decisions in a fixed, auditable order."""
    out = mark_duplicates(df)          # flag on the raw values, before transforms
    out = clean_population(out)
    out = clean_lst(out)
    out = clean_albedo(out)
    out = add_derived_features(out)

    ordered = [
        CITY,
        TARGET,
        *FEATURES,
        "Built_Fraction_ratio",
        *FLAG_COLUMNS,
    ]
    return out[ordered]


def feature_columns(include_derived: bool = False) -> list[str]:
    """
    Predictors for modelling. Quality flags are deliberately excluded.

    `Built_Fraction_ratio` is not included by default because it is a linear
    rescaling of `Built_Fraction`; using both would create perfect collinearity
    in the linear model. Keep the raw 7-feature set for comparable experiments.
    """
    cols = list(FEATURES)
    if include_derived:
        cols.append("Built_Fraction_ratio")
    return cols


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return X, y and drop only rows where the target itself is missing."""
    usable = df.loc[df[TARGET].notna()].copy()
    return usable[feature_columns()], usable[TARGET]
