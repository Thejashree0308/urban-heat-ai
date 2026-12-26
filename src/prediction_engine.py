"""Reusable inference for the saved Urban Heat AI model pipelines.

Phase 10.1 prediction engine.  It loads the existing trained scikit-learn
pipelines read-only, validates new city-level inputs, applies the documented
Phase 3 row-wise cleaning transformations and returns LST predictions in
degrees Celsius.  It never retrains a model and never treats city names or
other metadata columns as predictors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import joblib
import numpy as np
import pandas as pd

try:
    from .preprocessing import (
        ALBEDO_MAX,
        ALBEDO_MIN,
        FEATURES,
        POP_NO_DATA,
        clean_albedo,
        clean_population,
    )
except ImportError:
    from preprocessing import (
        ALBEDO_MAX,
        ALBEDO_MIN,
        FEATURES,
        POP_NO_DATA,
        clean_albedo,
        clean_population,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"
MODEL_METADATA = PROJECT_ROOT / "outputs" / "ml_results" / "model_metadata.json"

MODEL_FILES = {
    "dummy_random": "dummy_random.joblib",
    "linear_random": "linear_random.joblib",
    "random_forest_random": "random_forest_random.joblib",
    "xgboost_random": "xgboost_random.joblib",
    "xgboost_group": "xgboost_group.joblib",
}

# Explicit aliases for saved pipeline keys.  Aliases that refer to the
# unseen-city/transfer recommendation are resolved from model metadata in
# ``_resolve_metadata_transfer_model`` rather than hard-coded here.
MODEL_ALIASES = {
    "xgboost_group": "xgboost_group",
    "xgboost_random": "xgboost_random",
    "random": "random_forest_random",
    "best_random": "random_forest_random",
    "random_forest": "random_forest_random",
    "random_forest_random": "random_forest_random",
    "linear": "linear_random",
    "linear_random": "linear_random",
    "dummy": "dummy_random",
    "dummy_random": "dummy_random",
}
METADATA_RECOMMENDED_ALIASES = {
    "best_transfer",
    "transfer",
    "unseen_city",
    "recommended",
    "default",
}
# Shorthand kept for backward compatibility: before Phase 10.1 "xgboost"
# resolved to the group-split transfer pipeline.
LEGACY_ALIASES = {"xgboost": "xgboost_group"}

CLEANING_FLAG_COLUMNS = ["pop_density_missing", "albedo_clipped"]
RESERVED_OUTPUT_COLUMNS = (
    "City",
    "model",
    "lst_pred_c",
    "status",
    *CLEANING_FLAG_COLUMNS,
)


class PredictionError(ValueError):
    """Base error for prediction-engine failures."""


class InputValidationError(PredictionError):
    """Raised when caller-supplied prediction input is invalid."""


class ModelLoadError(PredictionError):
    """Raised when model metadata or a saved pipeline cannot be loaded."""


class ModelPredictionError(PredictionError):
    """Raised when a loaded pipeline fails to score validated input."""


class PredictionEngine:
    """Load saved pipelines and perform validated LST predictions."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        model: str | None = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.models_dir = self.project_root / "models" / "saved_models"
        self.metadata_path = (
            self.project_root / "outputs" / "ml_results" / "model_metadata.json"
        )
        self.metadata = self._load_metadata()
        self._validate_metadata()
        self.features = list(FEATURES)

        self._pipelines: dict[str, object] = {}
        self._recommended_model_key = self._resolve_metadata_transfer_model()
        self.model = self.resolve_model(model)

    def _load_metadata(self) -> dict:
        if not self.metadata_path.exists():
            raise ModelLoadError(
                f"Model metadata not found: {self.metadata_path}. "
                "Run `python -m src.modeling` first."
            )
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelLoadError(
                f"Model metadata is not valid JSON or cannot be read: "
                f"{self.metadata_path}"
            ) from exc
        if not isinstance(metadata, dict):
            raise ModelLoadError(
                f"Model metadata must be a JSON object: {self.metadata_path}"
            )
        return metadata

    def _validate_metadata(self) -> None:
        metadata_features = self.metadata.get("features")
        if not isinstance(metadata_features, list) or not metadata_features:
            raise ModelLoadError(
                "Model metadata is missing a valid 'features' list; "
                "cannot verify the predictor schema."
            )
        if list(metadata_features) != list(FEATURES):
            raise ModelLoadError(
                f"Saved model metadata feature order differs from preprocessing: "
                f"{metadata_features} != {list(FEATURES)}"
            )

        target = self.metadata.get("target")
        if target != "LST":
            raise ModelLoadError(
                "Model metadata target must be 'LST' (degrees Celsius), "
                f"found {target!r}."
            )

        for key in ("random_best_model", "selected_transfer_model"):
            value = self.metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ModelLoadError(
                    f"Model metadata key '{key}' is missing or invalid; "
                    "cannot determine the validated model selection."
                )

    def _resolve_metadata_transfer_model(self) -> str:
        selected = str(self.metadata["selected_transfer_model"]).strip()
        normalized = selected.lower().replace("-", "_").replace(" ", "_")
        if normalized in MODEL_FILES and normalized.endswith("_group"):
            return normalized
        candidate = f"{normalized}_group"
        if candidate in MODEL_FILES:
            return candidate
        raise ModelLoadError(
            f"Model metadata selects transfer model '{selected}', but no matching "
            f"saved group-split pipeline is available (expected '{candidate}' or a "
            f"saved *_group pipeline key). Known pipelines: {sorted(MODEL_FILES)}."
        )

    @property
    def recommended_model(self) -> str:
        """Saved pipeline key selected from the evaluation metadata."""
        return self._recommended_model_key

    def resolve_model(self, model: str | None) -> str:
        if model is None:
            key = self._recommended_model_key
        else:
            if not isinstance(model, str) or not model.strip():
                raise ModelLoadError("Model name must be a non-empty string or None.")
            requested = model.strip().lower()
            if requested in METADATA_RECOMMENDED_ALIASES:
                key = self._recommended_model_key
            elif requested in MODEL_ALIASES:
                key = MODEL_ALIASES[requested]
            elif requested in LEGACY_ALIASES:
                key = LEGACY_ALIASES[requested]
            else:
                raise ModelLoadError(
                    f"Unknown model '{model}'. Available models: "
                    f"{sorted(MODEL_FILES)}"
                )
        self._load_pipeline(key)
        return key

    def _load_pipeline(self, key: str) -> object:
        if key in self._pipelines:
            return self._pipelines[key]
        if key not in MODEL_FILES:
            raise ModelLoadError(f"Unknown model key: {key}")

        path = self.models_dir / MODEL_FILES[key]
        if not path.exists():
            raise ModelLoadError(
                f"Saved model not found: {path}. Run `python -m src.modeling` first."
            )
        try:
            pipeline = joblib.load(path)
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load saved model {path}: {exc}"
            ) from exc

        required_steps = {"imputer", "model"}
        if not hasattr(pipeline, "named_steps"):
            raise ModelLoadError(
                f"Saved object is not a scikit-learn pipeline: {path}"
            )
        missing_steps = required_steps - set(pipeline.named_steps)
        if missing_steps:
            raise ModelLoadError(
                f"Saved pipeline {path.name} is missing steps: {sorted(missing_steps)}"
            )

        for source_name, source in (
            ("pipeline", pipeline),
            ("imputer", pipeline.named_steps["imputer"]),
        ):
            source_features = getattr(source, "feature_names_in_", None)
            if source_features is not None:
                actual = list(source_features)
                if actual != self.features:
                    raise ModelLoadError(
                        f"Saved pipeline feature order mismatch for {path.name} "
                        f"({source_name}): {actual} != {self.features}"
                    )

        self._pipelines[key] = pipeline
        return pipeline

    @property
    def available_models(self) -> list[str]:
        """Saved model keys whose joblib files exist on disk."""
        return sorted(
            key
            for key, filename in MODEL_FILES.items()
            if (self.models_dir / filename).is_file()
        )

    def best_validated_models(self) -> dict[str, str]:
        return {
            "random_split": str(self.metadata["random_best_model"]),
            "unseen_city": str(self.metadata["selected_transfer_model"]),
        }

    def _prepare_frame_details(
        self,
        frame: pd.DataFrame,
        city_column: str = "City",
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        if not isinstance(frame, pd.DataFrame):
            raise InputValidationError("Batch input must be a pandas DataFrame.")
        if city_column not in frame.columns:
            raise InputValidationError(
                f"Missing city identifier column: '{city_column}'"
            )
        if frame.empty:
            raise InputValidationError("Prediction input contains no rows.")

        duplicate_columns = frame.columns[frame.columns.duplicated()].tolist()
        if duplicate_columns:
            raise InputValidationError(
                "Input contains duplicate column names: "
                f"{sorted({str(column) for column in duplicate_columns})}"
            )

        missing_features = [
            feature for feature in self.features if feature not in frame.columns
        ]
        if missing_features:
            raise InputValidationError(
                f"Missing required predictor columns: {missing_features}"
            )

        out = frame.copy().reset_index(drop=True)
        city_values = out[city_column]
        if (
            city_values.isna().any()
            or city_values.astype(str).str.strip().eq("").any()
        ):
            raise InputValidationError("City identifiers must not be empty.")

        data = out[[city_column, *self.features]].copy()
        for feature in self.features:
            try:
                numeric = pd.to_numeric(data[feature], errors="raise")
                data[feature] = numeric.astype("float64").to_numpy()
            except (TypeError, ValueError) as exc:
                raise InputValidationError(
                    f"Column '{feature}' contains non-numeric values."
                ) from exc
            if np.isinf(data[feature].to_numpy(dtype=float)).any():
                raise InputValidationError(
                    f"Column '{feature}' contains positive or negative infinity."
                )

        # Reuse the Phase 3 transformations without fitting or altering a model.
        # The documented GHSL no-data sentinel is the only negative population
        # value that is converted to NaN; any other negative value is rejected.
        raw_population = data["Pop_Density"]
        sentinel_mask = raw_population.eq(POP_NO_DATA)
        invalid_negative = raw_population.lt(0) & ~sentinel_mask
        if invalid_negative.any():
            bad_values = raw_population[invalid_negative].unique().tolist()[:5]
            raise InputValidationError(
                "Column 'Pop_Density' contains negative values other than the "
                f"documented GHSL no-data sentinel {POP_NO_DATA:g}: {bad_values}. "
                "Correct the input instead of letting the model score it as valid."
            )

        population_frame = data[[city_column, "Pop_Density"]].copy()
        population_frame = clean_population(population_frame)
        data["Pop_Density"] = population_frame["Pop_Density"].to_numpy(dtype=float)
        population_missing = (
            population_frame["Pop_Density_missing"].astype("int8").to_numpy()
        )

        albedo_frame = data[[city_column, "Albedo"]].copy()
        albedo_frame = clean_albedo(albedo_frame)
        data["Albedo"] = albedo_frame["Albedo"].to_numpy(dtype=float)
        albedo_clipped = (
            albedo_frame["Albedo_out_of_range"].astype("int8").to_numpy()
        )

        metadata_columns = [
            column
            for column in out.columns
            if column not in {city_column, *self.features}
        ]
        reserved = set(RESERVED_OUTPUT_COLUMNS)
        collisions = [column for column in metadata_columns if column in reserved]
        if collisions:
            raise InputValidationError(
                "Input metadata columns collide with reserved output columns: "
                f"{[str(column) for column in collisions]}. Rename them before "
                "prediction."
            )
        metadata = out[metadata_columns].copy() if metadata_columns else None

        flags = pd.DataFrame(
            {
                "pop_density_missing": population_missing,
                "albedo_clipped": albedo_clipped,
            },
            index=data.index,
        )
        return data[[city_column, *self.features]].copy(), flags, metadata

    def _prepare_frame(
        self,
        frame: pd.DataFrame,
        city_column: str = "City",
    ) -> pd.DataFrame:
        data, _, _ = self._prepare_frame_details(frame, city_column=city_column)
        return data

    def predict_single(
        self,
        city: str,
        values: Mapping[str, float | int | None],
        model: str | None = None,
    ) -> dict:
        if not isinstance(city, str) or not city.strip():
            raise InputValidationError("A non-empty city identifier is required.")
        if not isinstance(values, Mapping):
            raise InputValidationError(
                "Single prediction values must be a mapping of feature names to values."
            )

        row = {"City": city.strip()}
        for feature in self.features:
            if feature not in values:
                raise InputValidationError(f"Missing required predictor: '{feature}'")
            row[feature] = values[feature]

        result = self.predict_batch(pd.DataFrame([row]), model=model)
        record = result.iloc[0].to_dict()
        record["lst_pred_c"] = float(record["lst_pred_c"])
        record["pop_density_missing"] = int(record["pop_density_missing"])
        record["albedo_clipped"] = int(record["albedo_clipped"])
        return record

    def predict_batch(
        self,
        frame: pd.DataFrame,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise InputValidationError("Batch input must be a pandas DataFrame.")

        model_key = self.resolve_model(model) if model is not None else self.model
        data, flags, metadata = self._prepare_frame_details(
            frame, city_column=city_column
        )
        X = data.loc[:, self.features]
        if list(X.columns) != self.features:
            raise ModelPredictionError(
                "Internal feature matrix does not match the training feature order."
            )

        try:
            predictions = self._pipelines[model_key].predict(X)
        except Exception as exc:
            raise ModelPredictionError(
                f"Prediction failed with saved model '{model_key}': {exc}"
            ) from exc

        predictions = np.asarray(predictions, dtype=float).reshape(-1)
        if predictions.shape[0] != len(data):
            raise ModelPredictionError(
                "Saved model returned an unexpected prediction count."
            )
        if not np.isfinite(predictions).all():
            raise ModelPredictionError("Saved model produced a non-finite prediction.")

        # Keep the original output prefix (City, model, lst_pred_c, features) so
        # existing positional callers remain compatible; new columns are appended.
        output = pd.DataFrame({"City": data[city_column].to_numpy()})
        output["model"] = model_key
        output["lst_pred_c"] = predictions
        for feature in self.features:
            output[feature] = data[feature].to_numpy()
        output["status"] = "ok"
        output["pop_density_missing"] = flags["pop_density_missing"].to_numpy()
        output["albedo_clipped"] = flags["albedo_clipped"].to_numpy()
        if metadata is not None:
            for column in metadata.columns:
                output[column] = metadata[column].to_numpy()
        return output.reset_index(drop=True)

    def compare_models(
        self,
        frame: pd.DataFrame,
        city_column: str = "City",
        models: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        if models is None:
            selected_models = self.available_models
        elif isinstance(models, str):
            selected_models = [models]
        else:
            selected_models = list(models)
        if not selected_models:
            raise ModelLoadError("No saved models are available for comparison.")

        frames = []
        for model in selected_models:
            frames.append(
                self.predict_batch(frame, model=model, city_column=city_column)
            )
        combined = pd.concat(frames, ignore_index=True)
        return combined

    def predict_csv(
        self,
        input_csv: str | Path,
        output_csv: str | Path | None = None,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        input_path = Path(input_csv)
        if not input_path.exists():
            raise InputValidationError(f"Input CSV not found: {input_path}")
        try:
            frame = pd.read_csv(input_path)
        except Exception as exc:
            raise InputValidationError(
                f"Could not read input CSV {input_path}: {exc}"
            ) from exc

        output = self.predict_batch(frame, model=model, city_column=city_column)
        if output_csv is not None:
            destination = Path(output_csv)
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                output.to_csv(destination, index=False)
            except OSError as exc:
                raise InputValidationError(
                    f"Could not write predictions CSV {destination}: {exc}"
                ) from exc
        return output
