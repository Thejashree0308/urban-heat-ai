"""Shared read-only service layer for the Urban Heat AI dashboard.

Public modules
--------------
* :mod:`dashboard.services.config` - canonical paths, model/GIS locations,
  case-tolerant Windows resolution, required-file validation, page registry.
* :mod:`dashboard.services.units` - authoritative unit registry and formatting.
* :mod:`dashboard.services.provenance` - source classification and caveats
  for every displayed prediction/evaluation/SHAP/GIS value.
* :mod:`dashboard.services.data_service` - cached, schema-validated loaders
  for static CSV/JSON exports and authoritative processed data.
* :mod:`dashboard.services.prediction_service` - thin read-only
  ``PredictionEngine`` adapter returning structured envelopes + provenance.
* :mod:`dashboard.services.explanation_service` - thin read-only
  ``ShapInferenceEngine`` + deterministic ``AIInsightsEngine`` adapter
  (Ollama disabled; no LLM import/call).
* :mod:`dashboard.services.gis_service` - read-only city-level GeoPackage and
  GeoJSON loaders with CRS/field/city validation and lazy GIS imports.

Heavier or optional modules are loaded lazily through ``__getattr__`` so that
importing the package for config/unit/provenance checks remains lightweight.
"""

from __future__ import annotations

import importlib
from typing import Any

from . import config, data_service, provenance, units

_LAZY_SUBMODULES = {
    "prediction_service",
    "explanation_service",
    "gis_service",
}

__all__ = [
    "config",
    "data_service",
    "explanation_service",
    "gis_service",
    "prediction_service",
    "provenance",
    "units",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
