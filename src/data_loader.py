"""
Phase 2 - data ingestion for Urban Heat AI.

Reads the 30 per-city CSV files produced by the Google Earth Engine workflow
(`data/raw/City_<name>.csv`), validates the schema, attaches a human-readable
`City` column derived from the filename, concatenates the files and writes one
processed table.

Guarantees:
  * raw files are opened read-only and hashed before and after reading,
  * every raw file must contain exactly the 8 documented variables,
  * no coordinates are created (the source has none),
  * duplicates and missing values are reported, not silently removed.

Usage (from the repository root, venv active):

    python -m src.data_loader

Importable helpers:

    from src.data_loader import load_all_cities
    df, profile = load_all_cities()
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

COMBINED_CSV = PROCESSED_DIR / "urban_heat_30_cities.csv"
REPORT_TXT = REPORTS_DIR / "data_ingestion_report.txt"
MANIFEST_CSV = REPORTS_DIR / "raw_file_manifest.csv"

# Column order documented by the GEE export statement.
FEATURES = ["NDVI", "NDBI", "MNDWI", "Albedo", "DEM", "Pop_Density", "Built_Fraction"]
TARGET = "LST"
RAW_COLUMNS = [TARGET, *FEATURES]
REQUIRED_COLUMNS = ["City", *RAW_COLUMNS]

# Cross-check list from GEE_Codes.txt. The files present are authoritative.
EXPECTED_CITIES = [
    "Bangkok", "Berlin", "Buenos Aires", "Cairo", "Chicago", "Delhi", "Dhaka",
    "Dubai", "Istanbul", "Jakarta", "Johannesburg", "Lagos", "London",
    "Los Angeles", "Madrid", "Manila", "Mexico City", "Moscow", "Mumbai",
    "Nairobi", "New York", "Paris", "Rio de Janeiro", "Riyadh", "Sao Paulo",
    "Seoul", "Shanghai", "Sydney", "Tokyo", "Toronto",
]
EXPECTED_FILES = 30
EXPECTED_SAMPLES_PER_CITY = 3000


def city_name_from_path(path: Path) -> str:
    """`City_Buenos_Aires.csv` -> `Buenos Aires`."""
    stem = re.sub(r"^City_", "", path.stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").strip()


def sha256_file(path: Path) -> str:
    """Stream a file through SHA-256 without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_city_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Return sorted city CSVs, with a clear error if the folder is wrong."""
    files = sorted(p for p in raw_dir.glob("City_*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(
            f"No City_*.csv files in {raw_dir}. "
            "Extract the Zenodo archive there; do not rename the files."
        )
    if len(files) != EXPECTED_FILES:
        raise ValueError(
            f"Expected {EXPECTED_FILES} city files, found {len(files)} in {raw_dir}."
        )
    return files


def validate_schema(df: pd.DataFrame, source: str) -> None:
    """Require exactly the eight raw variables, once each."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing required columns {missing}")

    duplicated = df.columns[df.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"{source}: duplicated column names {duplicated}")

    unexpected = [c for c in df.columns if c not in RAW_COLUMNS]
    if unexpected:
        raise ValueError(f"{source}: unexpected columns {unexpected}")

    if df.empty:
        raise ValueError(f"{source}: file contains no data rows")


def load_city_csv(path: Path) -> pd.DataFrame:
    """Read one raw file, validate it, add `City`, reorder columns."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    validate_schema(df, path.name)
    df.insert(0, "City", city_name_from_path(path))
    return df[REQUIRED_COLUMNS]


def load_all_cities(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and concatenate all city files.

    Returns
    -------
    combined : 85k-ish rows with City first and the eight variables.
    profile  : per-file audit table (rows, missing, duplicates, hashes).
    """
    files = discover_city_files(raw_dir)
    frames: list[pd.DataFrame] = []
    audit: list[dict] = []

    for path in files:
        digest_before = sha256_file(path)
        city_df = load_city_csv(path)
        digest_after = sha256_file(path)

        if digest_before != digest_after:
            raise RuntimeError(f"{path.name} changed while it was being read.")

        frames.append(city_df)
        audit.append(
            {
                "City": city_df["City"].iloc[0],
                "source_file": path.name,
                "bytes": path.stat().st_size,
                "rows": len(city_df),
                "missing_cells": int(city_df.isna().sum().sum()),
                "duplicate_rows": int(city_df.drop(columns="City").duplicated().sum()),
                "sha256": digest_before,
                "unchanged_during_read": True,
            }
        )

    combined = pd.concat(frames, ignore_index=True)
    profile = pd.DataFrame(audit)

    found = set(profile["City"])
    expected = set(EXPECTED_CITIES)
    if found != expected:
        raise ValueError(
            f"City names do not match GEE_Codes.txt. "
            f"Missing={sorted(expected - found)}, unexpected={sorted(found - expected)}"
        )

    return combined, profile


def build_summary(df: pd.DataFrame, profile: pd.DataFrame) -> str:
    """Plain-text audit report saved to outputs/reports/."""
    lines: list[str] = []
    add = lines.append

    add("=" * 80)
    add("URBAN HEAT AI - PHASE 2 DATA INGESTION REPORT")
    add("=" * 80)
    add("")
    add(f"Raw directory          : {RAW_DIR}")
    add(f"Source files           : {len(profile)}")
    add(f"Unique cities          : {df['City'].nunique()}")
    add(f"Combined rows          : {len(df):,}")
    add(f"Combined columns       : {df.shape[1]}  (City + 8 variables)")
    add(f"Nominal design         : {EXPECTED_FILES} x "
        f"{EXPECTED_SAMPLES_PER_CITY:,} = {EXPECTED_FILES * EXPECTED_SAMPLES_PER_CITY:,}")
    add(f"Difference vs nominal  : "
        f"{len(df) - EXPECTED_FILES * EXPECTED_SAMPLES_PER_CITY:+,}")
    add("")
    add("Archive documentation  : only GEE_Codes.txt was shipped; no README or")
    add("                         codebook. Units below are taken from that script.")
    add("")
    add("-" * 80)
    add("SOURCE FILES AND OBSERVATIONS PER CITY")
    add("-" * 80)
    add(f"{'source_file':<28}{'City':<20}{'rows':>7}  {'sha256[:12]':<14}")
    for row in profile.sort_values("City").itertuples(index=False):
        flag = "" if row.rows == EXPECTED_SAMPLES_PER_CITY else "  below nominal"
        add(f"{row.source_file:<28}{row.City:<20}{row.rows:>7,}  "
            f"{row.sha256[:12]:<14}{flag}")
    add("")
    add(f"Min / median / max rows per city: {profile['rows'].min():,} / "
        f"{profile['rows'].median():,.0f} / {profile['rows'].max():,}")
    short = profile.loc[profile["rows"] < EXPECTED_SAMPLES_PER_CITY, ["City", "rows"]]
    if not short.empty:
        add("Cities below the nominal 3,000: " +
            ", ".join(f"{r.City} {r.rows:,}" for r in short.itertuples(index=False)))
    add("")
    add("-" * 80)
    add("COLUMN NAMES, ORDER AND DATA TYPES")
    add("-" * 80)
    for column, dtype in df.dtypes.items():
        add(f"{column:<16} {str(dtype):<10} non-null={df[column].notna().sum():,}")
    add("")
    add("-" * 80)
    add("MISSING VALUES (NaN)")
    add("-" * 80)
    if int(df.isna().sum().sum()) == 0:
        add("No NaN values. WARNING: missingness may be encoded as sentinel values")
        add("(e.g. -200), which cannot be detected by isna(). Phase 3 handles this.")
    else:
        for column, count in df.isna().sum().items():
            if count:
                add(f"{column:<16} {count:,} ({count / len(df):.2%})")
    add("")
    add("-" * 80)
    add("DUPLICATE OBSERVATIONS")
    add("-" * 80)
    add(f"Exact duplicate rows, all 8 variables + City: {df.duplicated().sum():,}")
    add(f"Duplicate share: {df.duplicated().mean():.4%}")
    add("Duplicates are reported, not removed, at this stage.")
    add("")
    add("-" * 80)
    add("CITY NAME CROSS-CHECK")
    add("-" * 80)
    add(f"Found {df['City'].nunique()} cities; set matches GEE_Codes.txt: "
        f"{set(df['City']) == set(EXPECTED_CITIES)}")
    add("")
    add("-" * 80)
    add("RAW FILE INTEGRITY")
    add("-" * 80)
    add("Each file was SHA-256 hashed before and after reading; all hashes matched.")
    add(f"Full manifest: {MANIFEST_CSV}")
    add(f"Combined table: {COMBINED_CSV}")
    add("")
    add("=" * 80)
    add("END OF REPORT")
    add("=" * 80)
    return "\n".join(lines)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df, profile = load_all_cities()
    report = build_summary(df, profile)

    df.to_csv(COMBINED_CSV, index=False, encoding="utf-8")
    profile.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")
    REPORT_TXT.write_text(report, encoding="utf-8")

    print(report)
    print()
    print(f"Saved combined dataset -> {COMBINED_CSV}")
    print(f"Saved report           -> {REPORT_TXT}")
    print(f"Saved raw manifest     -> {MANIFEST_CSV}")


if __name__ == "__main__":
    main()
