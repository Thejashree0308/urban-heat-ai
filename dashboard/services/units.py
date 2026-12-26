"""Authoritative unit registry for the Urban Heat AI dashboard.

One source of truth for labels shown in metric cards, charts, tables,
tooltips, explanations, methods, and exports.  Units follow the Phase 10.5A
dataset audit and ``src.preprocessing`` / ``src.ai_insights.FEATURE_UNITS``.

Important definitions
----------------------
* LST is land surface temperature in degrees Celsius, **not** air temperature.
* NDVI, NDBI and MNDWI are unitless indices.
* Albedo is a unitless reflectance fraction clipped to ``[0, 1]``.
* DEM is elevation in metres.
* Pop_Density is a GHSL population count per 100 m cell (not persons/km²).
* Built_Fraction is GHSL built surface area in m² per 100 m cell (0-10,000),
  not a 0-1 fraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import math


@dataclass(frozen=True)
class UnitDefinition:
    field: str
    display_name: str
    long_name: str
    unit: str
    short_unit: str
    description: str
    hint: str = ""
    decimals: int = 2
    is_temperature: bool = False


LST_UNIT = UnitDefinition(
    field="LST",
    display_name="LST",
    long_name="Land surface temperature",
    unit="°C",
    short_unit="°C",
    description=(
        "Land surface temperature in degrees Celsius (°C). This is the radiative "
        "temperature of the surface, not air temperature."
    ),
    hint="Not air temperature; not a weather forecast.",
    decimals=1,
    is_temperature=True,
)

FEATURE_UNIT_DEFINITIONS: tuple[UnitDefinition, ...] = (
    UnitDefinition(
        field="NDVI",
        display_name="NDVI",
        long_name="Normalized Difference Vegetation Index",
        unit="Unitless",
        short_unit="unitless",
        description="NDVI (unitless vegetation index). Higher values indicate more vegetation.",
        hint="Higher = more vegetation.",
        decimals=3,
    ),
    UnitDefinition(
        field="NDBI",
        display_name="NDBI",
        long_name="Normalized Difference Built-up Index",
        unit="Unitless",
        short_unit="unitless",
        description="NDBI (unitless built-up index). Higher values indicate more built-up surface.",
        hint="Higher = more built-up surface.",
        decimals=3,
    ),
    UnitDefinition(
        field="MNDWI",
        display_name="MNDWI",
        long_name="Modified Normalized Difference Water Index",
        unit="Unitless",
        short_unit="unitless",
        description="MNDWI (unitless water-related spectral index).",
        hint="Higher = more water-related spectral response.",
        decimals=3,
    ),
    UnitDefinition(
        field="Albedo",
        display_name="Albedo",
        long_name="Surface albedo",
        unit="Unitless reflectance fraction",
        short_unit="unitless (0-1)",
        description=(
            "Surface albedo is a unitless reflectance fraction, clipped to [0, 1] "
            "during cleaning with an audit flag."
        ),
        hint="Reflectance fraction; values outside [0, 1] are clipped and flagged.",
        decimals=3,
    ),
    UnitDefinition(
        field="DEM",
        display_name="DEM",
        long_name="Digital elevation model",
        unit="Metres",
        short_unit="m",
        description="Elevation in metres above sea level (SRTM DEM).",
        hint="Metres above sea level.",
        decimals=1,
    ),
    UnitDefinition(
        field="Pop_Density",
        display_name="Population density",
        long_name="GHSL population count per 100 m cell",
        unit="GHSL population count per 100 m cell",
        short_unit="GHSL count per 100 m cell",
        description=(
            "GHSL population count per 100 m cell (not persons/km²). "
            "-200 is the GHSL no-data sentinel and is converted to missing."
        ),
        hint="GHSL population count per 100 m cell, not persons/km².",
        decimals=1,
    ),
    UnitDefinition(
        field="Built_Fraction",
        display_name="Built fraction",
        long_name="GHSL built surface area per 100 m cell",
        unit="Built surface area in m² per 100 m cell",
        short_unit="m² per 100 m cell",
        description=(
            "Built surface area in m² per 100 m cell (GHSL GHS_BUILT_S, 0-10,000); "
            "not a 0-1 fraction."
        ),
        hint="Built surface area in m² per 100 m cell, not a 0-1 fraction.",
        decimals=0,
    ),
)

UNIT_REGISTRY: dict[str, UnitDefinition] = {
    LST_UNIT.field: LST_UNIT,
    **{definition.field: definition for definition in FEATURE_UNIT_DEFINITIONS},
}

FEATURE_UNIT_REGISTRY: dict[str, UnitDefinition] = {
    definition.field: definition for definition in FEATURE_UNIT_DEFINITIONS
}

# Long-form disclosure strings aligned verbatim with
# src.ai_insights.FEATURE_UNITS so dashboard and insight wording cannot drift.
FEATURE_UNITS: dict[str, str] = {
    "NDVI": "NDVI (unitless vegetation index)",
    "NDBI": "NDBI (unitless built-up index)",
    "MNDWI": "MNDWI (unitless water-related index)",
    "Albedo": "albedo (unitless reflectance, clipped to [0, 1])",
    "DEM": "elevation in metres above sea level",
    "Pop_Density": "GHSL population count per 100 m cell (not persons/km²)",
    "Built_Fraction": (
        "built surface area in m² per 100 m cell (GHSL GHS_BUILT_S, 0-10,000)"
    ),
}

# Compatibility shape used by dashboard.components.config.FEATURE_INFO.
FEATURE_INFO: dict[str, dict[str, str]] = {
    definition.field: {
        "name": definition.display_name,
        "long": definition.long_name,
        "unit": definition.unit,
        "hint": definition.hint,
    }
    for definition in FEATURE_UNIT_DEFINITIONS
}


class UnknownUnitError(KeyError):
    """Raised when a field has no authoritative unit definition."""


def get_unit_definition(field: str) -> UnitDefinition:
    """Return the unit definition for ``field`` (e.g. ``LST`` or ``NDVI``)."""
    key = str(field)
    if key in UNIT_REGISTRY:
        return UNIT_REGISTRY[key]
    upper = key.upper()
    if upper in UNIT_REGISTRY:
        return UNIT_REGISTRY[upper]
    raise UnknownUnitError(
        f"No authoritative unit is registered for field {field!r}. "
        f"Known fields: {', '.join(UNIT_REGISTRY)}"
    )


def unit_for(field: str) -> str:
    """Short unit label for a field."""
    return get_unit_definition(field).unit


def unit_description(field: str) -> str:
    """Full scientific description of a field's unit and meaning."""
    return get_unit_definition(field).description


def field_label(field: str) -> str:
    """Readable label combining display name and unit, e.g. ``LST (°C)``."""
    definition = get_unit_definition(field)
    if definition.field == "LST":
        return f"LST ({definition.short_unit})"
    if definition.field in {"NDVI", "NDBI", "MNDWI", "Albedo"}:
        return f"{definition.display_name} ({definition.short_unit})"
    return f"{definition.display_name} ({definition.short_unit})"


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(math.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def format_measurement(
    field: str,
    value: Any,
    *,
    decimals: int | None = None,
    signed: bool = False,
    include_unit: bool = True,
) -> str:
    """Format a numeric value with its authoritative unit (or ``Not available``)."""
    definition = get_unit_definition(field)
    if _is_missing(value):
        return "Not available"
    digits = definition.decimals if decimals is None else int(decimals)
    number = float(value)
    format_spec = f"{{:{'+' if signed else ''}.{digits}f}}"
    text = format_spec.format(number)
    if include_unit:
        return f"{text} {definition.short_unit}"
    return text


def format_temperature(
    value: Any,
    *,
    decimals: int = 2,
    signed: bool = False,
    include_unit: bool = True,
) -> str:
    """Format a temperature value in °C."""
    return format_measurement(
        "LST",
        value,
        decimals=decimals,
        signed=signed,
        include_unit=include_unit,
    )


def format_feature_value(
    feature: str,
    value: Any,
    *,
    decimals: int | None = None,
    signed: bool = False,
    include_unit: bool = True,
) -> str:
    """Format one of the seven model predictors with its authoritative unit."""
    definition = get_unit_definition(feature)
    if definition.field == "LST":
        raise UnknownUnitError("format_feature_value expects a model feature, not LST.")
    return format_measurement(
        feature,
        value,
        decimals=decimals,
        signed=signed,
        include_unit=include_unit,
    )


def unit_table() -> list[dict[str, str]]:
    """Rows describing every registered field for methods pages and exports."""
    rows: list[dict[str, str]] = []
    ordered = [LST_UNIT, *FEATURE_UNIT_DEFINITIONS]
    for definition in ordered:
        rows.append(
            {
                "field": definition.field,
                "display_name": definition.display_name,
                "long_name": definition.long_name,
                "unit": definition.unit,
                "short_unit": definition.short_unit,
                "description": definition.description,
                "hint": definition.hint,
            }
        )
    return rows


__all__ = [
    "FEATURE_INFO",
    "FEATURE_UNITS",
    "FEATURE_UNIT_DEFINITIONS",
    "FEATURE_UNIT_REGISTRY",
    "LST_UNIT",
    "UNIT_REGISTRY",
    "UnitDefinition",
    "UnknownUnitError",
    "field_label",
    "format_feature_value",
    "format_measurement",
    "format_temperature",
    "get_unit_definition",
    "unit_description",
    "unit_for",
    "unit_table",
]
