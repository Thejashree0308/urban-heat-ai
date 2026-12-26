"""Dynamic SHAP explanations for saved Urban Heat AI pipelines.

Phase 10.2 extends the existing dynamic explainer without retraining or
duplicating preprocessing:

* the default model is the metadata-selected transfer pipeline
  (``xgboost_group``), explained with ``shap.TreeExplainer`` on imputed
  features (the same TreeSHAP approach used in Phase 6);
* input validation, cleaning flags and predictions come from the Phase 10.1
  ``PredictionEngine`` so explanations and predictions stay consistent;
* tree models use ``shap.TreeExplainer``; linear models use
  ``shap.LinearExplainer`` with a verified, deterministic reference sample
  from the existing Phase 3 cleaned dataset (or a caller-supplied background);
* original input values, Phase 10.1 cleaned values and values actually passed
  to the explainer are reported separately.

SHAP values describe how features contribute to the model's output for these
city-level inputs.  They are not causal effects and are not pixel-level or
neighbourhood-level explanations.  For linear models, contributions are
computed in standardised feature space; they remain additive in degrees C.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import shap

try:
    from .prediction_engine import (
        InputValidationError,
        ModelLoadError,
        PredictionEngine,
        PredictionError,
    )
except ImportError:
    from prediction_engine import (
        InputValidationError,
        ModelLoadError,
        PredictionEngine,
        PredictionError,
    )


class ShapInferenceError(RuntimeError):
    """Raised when dynamic SHAP inference cannot be completed."""


class ShapInferenceEngine:
    """Create SHAP explanations using the saved preprocessing and estimators."""

    UNSUPPORTED_MODELS = {"dummy_random"}
    MAX_RECONCILIATION_ERROR = 2e-2
    REFERENCE_BACKGROUND_ROWS = 1000
    REFERENCE_BACKGROUND_SEED = 42

    def __init__(
        self,
        project_root: str | Path | None = None,
        model: str | None = None,
        reconciliation_tolerance: float = MAX_RECONCILIATION_ERROR,
    ) -> None:
        self.prediction_engine = PredictionEngine(project_root, model=model)
        self.model = self.prediction_engine.model
        self.features = list(self.prediction_engine.features)
        self.reconciliation_tolerance = float(reconciliation_tolerance)
        if (
            not np.isfinite(self.reconciliation_tolerance)
            or self.reconciliation_tolerance < 0
        ):
            raise ShapInferenceError(
                "SHAP reconciliation tolerance must be a finite, non-negative number."
            )
        if self.model in self.UNSUPPORTED_MODELS:
            raise ShapInferenceError(
                f"SHAP is not supported for the dummy model '{self.model}'. "
                "Use xgboost, random_forest or linear."
            )

        self.pipeline = self.prediction_engine._load_pipeline(self.model)
        steps = self.pipeline.named_steps
        model_object = steps["model"]
        model_type = type(model_object).__name__
        if "XGB" in model_type or "Forest" in model_type:
            self.explainer_kind = "tree"
        elif "Linear" in model_type:
            if "scaler" not in steps:
                raise ShapInferenceError(
                    f"Linear pipeline '{self.model}' is missing its fitted scaler step; "
                    "SHAP explanations require the saved imputer -> scaler order."
                )
            self.explainer_kind = "linear"
        else:
            raise ShapInferenceError(
                f"SHAP is unsupported for model type '{model_type}' "
                f"in saved pipeline '{self.model}'."
            )

        self.reference_data_path = (
            self.prediction_engine.project_root
            / "data"
            / "processed"
            / "urban_heat_cleaned.csv"
        )
        self.explainer = None
        self._base_value: float | None = None
        self._transformed_predictor = None

    def _prepare_batch(
        self,
        frame: pd.DataFrame,
        city_column: str = "City",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        data = self.prediction_engine._prepare_frame(
            frame,
            city_column=city_column,
        )
        return data[[city_column]].copy().rename(columns={city_column: "City"}), data[
            self.features
        ].copy()

    def _explicit_background_hint(self) -> str:
        return (
            "Supply an explicit numeric pandas DataFrame with columns "
            f"{self.features} via initialize_explainer(background=...)."
        )

    def _validate_background_frame(
        self,
        background: object,
        label: str = "SHAP background",
        hint: str | None = None,
    ) -> pd.DataFrame:
        hint_text = f" {hint}" if hint else ""
        if not isinstance(background, pd.DataFrame):
            raise ShapInferenceError(
                f"{label} must be a pandas DataFrame with numeric feature columns."
                f"{hint_text}"
            )
        if background.empty:
            raise ShapInferenceError(f"{label} contains no rows.{hint_text}")
        duplicate_columns = background.columns[background.columns.duplicated()].tolist()
        if duplicate_columns:
            raise ShapInferenceError(
                f"{label} contains duplicate columns: "
                f"{sorted({str(column) for column in duplicate_columns})}.{hint_text}"
            )
        missing = [feature for feature in self.features if feature not in background]
        if missing:
            raise ShapInferenceError(
                f"{label} is missing required feature columns: {missing}.{hint_text}"
            )

        validated = background[self.features].copy()
        for feature in self.features:
            series = validated[feature]
            if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(
                series.dtype
            ):
                raise ShapInferenceError(
                    f"{label} column '{feature}' must have a numeric dtype; "
                    f"found '{series.dtype}'.{hint_text}"
                )
            if not series.notna().any():
                raise ShapInferenceError(
                    f"{label} column '{feature}' has no observed values for imputation."
                    f"{hint_text}"
                )
        validated = validated.astype("float64")
        if not np.isfinite(validated.to_numpy(dtype=float)[~validated.isna().to_numpy()]).all():
            raise ShapInferenceError(
                f"{label} contains positive or negative infinity.{hint_text}"
            )
        return validated

    def _load_reference_background(self) -> pd.DataFrame:
        path = Path(self.reference_data_path)
        hint = self._explicit_background_hint()
        if not path.is_file():
            raise ShapInferenceError(
                f"LinearExplainer reference background not found: {path}. {hint}"
            )
        try:
            raw = pd.read_csv(path)
        except Exception as exc:
            raise ShapInferenceError(
                f"Could not read the LinearExplainer reference background {path}: "
                f"{exc}. {hint}"
            ) from exc
        if raw.empty:
            raise ShapInferenceError(
                f"LinearExplainer reference background is empty: {path}. {hint}"
            )
        missing = [feature for feature in self.features if feature not in raw.columns]
        if missing:
            raise ShapInferenceError(
                f"LinearExplainer reference background {path} is missing feature "
                f"columns {missing}. {hint}"
            )
        validated = self._validate_background_frame(
            raw,
            label=f"LinearExplainer reference background ({path.name})",
            hint=hint,
        )
        row_count = min(self.REFERENCE_BACKGROUND_ROWS, len(validated))
        return validated.sample(
            n=row_count,
            random_state=self.REFERENCE_BACKGROUND_SEED,
        ).reset_index(drop=True)

    def _transform_linear_background(self, background: pd.DataFrame) -> np.ndarray:
        steps = self.pipeline.named_steps
        imputer = steps["imputer"]
        scaler = steps["scaler"]
        expected_shape = (len(background), len(self.features))
        for name, step in (("imputer", imputer), ("scaler", scaler), ("model", steps["model"])):
            n_features = getattr(step, "n_features_in_", None)
            if n_features is not None and int(n_features) != len(self.features):
                raise ShapInferenceError(
                    f"Saved pipeline '{self.model}' step '{name}' expects "
                    f"{n_features} features, not {len(self.features)}."
                )

        try:
            imputed_values = imputer.transform(background)
        except Exception as exc:
            raise ShapInferenceError(
                f"Saved imputer from '{self.model}' is incompatible with the SHAP "
                f"background: {exc}. {self._explicit_background_hint()}"
            ) from exc
        if isinstance(imputed_values, pd.DataFrame):
            if list(imputed_values.columns) != self.features:
                raise ShapInferenceError(
                    f"Saved imputer from '{self.model}' returned columns "
                    f"{list(imputed_values.columns)} instead of {self.features}."
                )
        else:
            imputed_values = np.asarray(imputed_values, dtype=float)
            if imputed_values.shape != expected_shape:
                raise ShapInferenceError(
                    f"Saved imputer from '{self.model}' returned shape "
                    f"{imputed_values.shape} instead of {expected_shape}."
                )
        imputed_frame = pd.DataFrame(
            np.asarray(imputed_values, dtype=float),
            columns=self.features,
        )
        if not np.isfinite(imputed_frame.to_numpy(dtype=float)).all():
            raise ShapInferenceError(
                f"Saved imputer from '{self.model}' left missing or non-finite values "
                f"in the SHAP background. {self._explicit_background_hint()}"
            )

        try:
            scaled_values = scaler.transform(imputed_frame.to_numpy(dtype=float))
        except Exception as exc:
            raise ShapInferenceError(
                f"Saved scaler from '{self.model}' is incompatible with the SHAP "
                f"background: {exc}. {self._explicit_background_hint()}"
            ) from exc
        scaled = np.asarray(scaled_values, dtype=float)
        if scaled.shape != expected_shape:
            raise ShapInferenceError(
                f"Saved scaler from '{self.model}' returned shape {scaled.shape} "
                f"instead of {expected_shape}."
            )
        if not np.isfinite(scaled).all():
            raise ShapInferenceError(
                f"Saved scaler from '{self.model}' produced non-finite values in the "
                f"SHAP background. {self._explicit_background_hint()}"
            )
        return scaled

    def initialize_explainer(self, background: pd.DataFrame | None = None) -> None:
        """Initialize the appropriate SHAP explainer for the saved estimator."""
        steps = self.pipeline.named_steps
        imputer = steps["imputer"]
        model_object = steps["model"]

        if self.explainer_kind == "tree":
            if background is not None:
                validated_background = self._validate_background_frame(
                    background,
                    label="SHAP background",
                    hint=self._explicit_background_hint(),
                )
                try:
                    imputer.transform(validated_background)
                except Exception as exc:
                    raise ShapInferenceError(
                        f"Saved imputer from '{self.model}' is incompatible with the "
                        f"SHAP background: {exc}"
                    ) from exc
            try:
                explainer = shap.TreeExplainer(model_object)
                self.explainer = explainer
                self._base_value = self._extract_base_value(explainer.expected_value)
                self._transformed_predictor = lambda X: model_object.predict(
                    np.asarray(X, dtype=float)
                )
            except ShapInferenceError:
                raise
            except Exception as exc:
                raise ShapInferenceError(
                    f"Could not initialize SHAP explainer for '{self.model}': {exc}"
                ) from exc
            return

        if background is None:
            reference_background = self._load_reference_background()
        else:
            reference_background = self._validate_background_frame(
                background,
                label="SHAP background",
                hint=self._explicit_background_hint(),
            )

        try:
            transformed = self._transform_linear_background(reference_background)
            masker = shap.maskers.Independent(
                transformed,
                max_samples=len(transformed),
            )
            explainer = shap.LinearExplainer(model_object, masker)
            base_value = self._extract_base_value(explainer.expected_value)
            expected_mean = float(
                np.mean(np.asarray(model_object.predict(transformed), dtype=float))
            )
            if not np.isfinite(expected_mean) or abs(base_value - expected_mean) > max(
                1e-6,
                1e-8 * abs(expected_mean),
            ):
                raise ShapInferenceError(
                    f"LinearExplainer base value ({base_value:.6f}) does not match the "
                    f"mean prediction of its reference background ({expected_mean:.6f})."
                )
            self.explainer = explainer
            self._base_value = base_value
            self._transformed_predictor = lambda X: model_object.predict(X)
        except ShapInferenceError:
            raise
        except Exception as exc:
            raise ShapInferenceError(
                f"Could not initialize SHAP explainer for '{self.model}': {exc}"
            ) from exc

    @staticmethod
    def _extract_base_value(value: object) -> float:
        array = np.asarray(value).reshape(-1)
        if array.size != 1:
            raise ShapInferenceError(
                "SHAP base value is not scalar; only single-output regression is supported."
            )
        return float(array[0])

    def _extract_values(
        self,
        shap_result: object,
        row_count: int,
    ) -> np.ndarray:
        values = shap_result.values if hasattr(shap_result, "values") else shap_result
        array = np.asarray(values)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim == 3:
            if array.shape[-1] == 1:
                array = array[:, :, 0]
            elif array.shape[0] == 1:
                array = array[0]
            else:
                raise ShapInferenceError(
                    "SHAP returned multiple outputs; single-output regression is required."
                )
        if array.ndim != 2:
            raise ShapInferenceError(f"Unexpected SHAP value shape: {array.shape}")
        if array.shape != (row_count, len(self.features)):
            raise ShapInferenceError(
                f"SHAP values shape {array.shape} does not match "
                f"{(row_count, len(self.features))}."
            )
        return array

    @staticmethod
    def _python_scalar(value: object) -> object:
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _metadata_columns(self, predictions: pd.DataFrame) -> list[str]:
        core = {
            "City",
            "model",
            "lst_pred_c",
            "status",
            "pop_density_missing",
            "albedo_clipped",
            *self.features,
        }
        return [column for column in predictions.columns if column not in core]

    @staticmethod
    def _build_summary(
        city: str,
        model: str,
        prediction: float,
        base_value: float,
        reconstructed: float,
        reconciliation_error: float,
        tolerance: float,
        total_positive: float,
        total_negative: float,
        positive: list[tuple[str, float]],
        negative: list[tuple[str, float]],
    ) -> str:
        net = total_positive + total_negative
        parts = [
            f"Model '{model}' predicts LST {prediction:.2f} °C for {city}.",
            (
                f"SHAP base value {base_value:.2f} °C plus all feature contributions "
                f"({net:+.2f} °C) reconstructs {reconstructed:.2f} °C "
                f"(reconciliation error {reconciliation_error:.4f} °C; "
                f"tolerance {tolerance:g} °C)."
            ),
            (
                f"Largest positive contribution: {positive[0][0]} "
                f"({positive[0][1]:+.2f} °C)."
                if positive
                else "No feature has a positive contribution."
            ),
            (
                f"Largest negative contribution: {negative[0][0]} "
                f"({negative[0][1]:+.2f} °C)."
                if negative
                else "No feature has a negative contribution."
            ),
            (
                f"Total positive contribution: {total_positive:+.2f} °C; "
                f"total negative contribution: {total_negative:+.2f} °C."
            ),
            "SHAP values describe model feature contributions, not causal effects.",
        ]
        return " ".join(parts)

    def _raw_feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = frame.reset_index(drop=True)
        return pd.DataFrame(
            {
                feature: pd.to_numeric(raw[feature], errors="raise")
                .astype("float64")
                .to_numpy()
                for feature in self.features
            }
        )

    def explain_single(
        self,
        city: str,
        values: Mapping[str, float | int | None],
        model: str | None = None,
    ) -> dict:
        if not isinstance(city, str) or not city.strip():
            raise InputValidationError("A non-empty city identifier is required.")
        if not isinstance(values, Mapping):
            raise InputValidationError(
                "Single explanation values must be a mapping of feature names to values."
            )
        row = {"City": city.strip()}
        for feature in self.features:
            if feature not in values:
                raise InputValidationError(f"Missing required predictor: '{feature}'")
            row[feature] = values[feature]
        return self.explain_batch(
            pd.DataFrame([row]),
            model=model,
        )[0]

    def explain_batch(
        self,
        frame: pd.DataFrame,
        model: str | None = None,
        city_column: str = "City",
    ) -> list[dict]:
        if not isinstance(frame, pd.DataFrame):
            raise InputValidationError("Batch input must be a pandas DataFrame.")

        requested_model = (
            self.prediction_engine.resolve_model(model) if model is not None else self.model
        )
        if requested_model != self.model:
            return ShapInferenceEngine(
                project_root=self.prediction_engine.project_root,
                model=requested_model,
                reconciliation_tolerance=self.reconciliation_tolerance,
            ).explain_batch(frame, city_column=city_column)

        # Phase 10.1 is the authority for validation, cleaning, flags, metadata
        # passthrough and the prediction that SHAP must reconstruct.
        predictions = self.prediction_engine.predict_batch(
            frame,
            model=self.model,
            city_column=city_column,
        )
        raw_features = self._raw_feature_frame(frame)
        cleaned_features = (
            predictions.loc[:, self.features].astype("float64").reset_index(drop=True)
        )
        if len(raw_features) != len(predictions) or len(cleaned_features) != len(predictions):
            raise ShapInferenceError(
                "Aligned input, cleaned and prediction tables have different row counts."
            )

        if self.explainer is None:
            self.initialize_explainer()
        if self.explainer is None or self._base_value is None:
            raise ShapInferenceError(
                f"SHAP explainer for '{self.model}' was not initialized correctly."
            )
        base_value = float(self._base_value)
        if not np.isfinite(base_value):
            raise ShapInferenceError("SHAP base value is not finite.")

        steps = self.pipeline.named_steps
        imputer = steps["imputer"]
        expected_shape = (len(cleaned_features), len(self.features))
        try:
            imputed_values = imputer.transform(cleaned_features)
        except Exception as exc:
            raise ShapInferenceError(
                f"Saved imputer from '{self.model}' failed during SHAP explanation: {exc}"
            ) from exc
        imputed_array = np.asarray(imputed_values, dtype=float)
        if imputed_array.shape != expected_shape:
            raise ShapInferenceError(
                f"Saved imputer from '{self.model}' returned shape "
                f"{imputed_array.shape} instead of {expected_shape}."
            )
        if not np.isfinite(imputed_array).all():
            raise ShapInferenceError(
                f"Saved imputer from '{self.model}' left missing or non-finite values "
                "while preparing SHAP inputs."
            )
        imputed_frame = pd.DataFrame(
            imputed_array,
            columns=self.features,
            index=cleaned_features.index,
        )

        if self.explainer_kind == "tree":
            transformed_array = imputed_array
            transformed = imputed_frame
            explained_space = "imputed_feature"
        else:
            try:
                scaled_values = steps["scaler"].transform(imputed_array)
            except Exception as exc:
                raise ShapInferenceError(
                    f"Saved scaler from '{self.model}' failed during SHAP explanation: {exc}"
                ) from exc
            transformed_array = np.asarray(scaled_values, dtype=float)
            if transformed_array.shape != expected_shape:
                raise ShapInferenceError(
                    f"Saved scaler from '{self.model}' returned shape "
                    f"{transformed_array.shape} instead of {expected_shape}."
                )
            if not np.isfinite(transformed_array).all():
                raise ShapInferenceError(
                    f"Saved scaler from '{self.model}' produced non-finite values "
                    "while preparing SHAP inputs."
                )
            transformed = transformed_array
            explained_space = "imputed_standardized"

        try:
            shap_result = self.explainer(transformed)
        except Exception as exc:
            raise ShapInferenceError(
                f"SHAP explanation failed for '{self.model}': {exc}"
            ) from exc

        values = self._extract_values(shap_result, len(cleaned_features))
        if not np.isfinite(values).all():
            raise ShapInferenceError("SHAP returned non-finite contribution values.")

        metadata_columns = self._metadata_columns(predictions)
        results: list[dict] = []
        for row_index in range(len(cleaned_features)):
            city_name = str(predictions.at[row_index, "City"])
            contributions = values[row_index]
            contribution_map = {
                feature: float(contribution)
                for feature, contribution in zip(self.features, contributions)
            }
            reconstructed = float(base_value + sum(contribution_map.values()))
            prediction = float(predictions.at[row_index, "lst_pred_c"])
            reconciliation_error = abs(reconstructed - prediction)
            if reconciliation_error > self.reconciliation_tolerance:
                raise ShapInferenceError(
                    f"SHAP reconciliation failed for {city_name}: "
                    f"base + contributions={reconstructed:.6f}, "
                    f"prediction={prediction:.6f}, "
                    f"error={reconciliation_error:.6f}."
                )

            positive = sorted(
                (
                    (feature, amount)
                    for feature, amount in contribution_map.items()
                    if amount > 0
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            negative = sorted(
                (
                    (feature, amount)
                    for feature, amount in contribution_map.items()
                    if amount < 0
                ),
                key=lambda item: item[1],
            )
            total_positive = float(sum(amount for _, amount in positive))
            total_negative = float(sum(amount for _, amount in negative))

            ranked_indices = sorted(
                range(len(self.features)),
                key=lambda index: (-abs(float(contributions[index])), index),
            )
            feature_contributions = []
            for rank, feature_index in enumerate(ranked_indices, start=1):
                feature = self.features[feature_index]
                shap_value = contribution_map[feature]
                if shap_value > 0:
                    direction = "increases"
                elif shap_value < 0:
                    direction = "decreases"
                else:
                    direction = "no effect"
                feature_contributions.append(
                    {
                        "rank": rank,
                        "feature": feature,
                        "original_value": float(
                            raw_features.at[row_index, feature]
                        ),
                        "cleaned_value": float(
                            cleaned_features.at[row_index, feature]
                        ),
                        "explained_value": float(
                            transformed_array[row_index, feature_index]
                        ),
                        "explained_value_space": explained_space,
                        "shap_value_c": shap_value,
                        "abs_shap_c": abs(shap_value),
                        "direction": direction,
                    }
                )

            input_metadata = {
                str(column): self._python_scalar(predictions.at[row_index, column])
                for column in metadata_columns
            }
            summary = self._build_summary(
                city=city_name,
                model=self.model,
                prediction=prediction,
                base_value=base_value,
                reconstructed=reconstructed,
                reconciliation_error=reconciliation_error,
                tolerance=self.reconciliation_tolerance,
                total_positive=total_positive,
                total_negative=total_negative,
                positive=positive,
                negative=negative,
            )
            results.append(
                {
                    "City": city_name,
                    "model": self.model,
                    "base_value_c": base_value,
                    "lst_pred_c": prediction,
                    "reconstructed_pred_c": reconstructed,
                    "reconciliation_error_c": reconciliation_error,
                    "contributions": contribution_map,
                    "most_influential_positive": positive[0] if positive else None,
                    "most_influential_negative": negative[0] if negative else None,
                    "status": str(predictions.at[row_index, "status"]),
                    "pop_density_missing": int(
                        predictions.at[row_index, "pop_density_missing"]
                    ),
                    "albedo_clipped": int(
                        predictions.at[row_index, "albedo_clipped"]
                    ),
                    "total_positive_c": total_positive,
                    "total_negative_c": total_negative,
                    "feature_contributions": feature_contributions,
                    "summary": summary,
                    "input_metadata": input_metadata,
                    "explainer_kind": self.explainer_kind,
                }
            )
        return results

    def explanation_frame(
        self,
        frame: pd.DataFrame,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        explanations = self.explain_batch(
            frame,
            model=model,
            city_column=city_column,
        )
        records = []
        for explanation in explanations:
            record = {
                "City": explanation["City"],
                "model": explanation["model"],
                "base_value_c": explanation["base_value_c"],
                "lst_pred_c": explanation["lst_pred_c"],
                "reconstructed_pred_c": explanation["reconstructed_pred_c"],
                "reconciliation_error_c": explanation["reconciliation_error_c"],
            }
            record.update(explanation["contributions"])
            records.append(record)
        return pd.DataFrame(records)

    def feature_contribution_frame(
        self,
        frame: pd.DataFrame,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        """Tidy one-row-per-city-feature table with values, ranking and direction."""
        explanations = self.explain_batch(
            frame,
            model=model,
            city_column=city_column,
        )
        records = []
        for explanation in explanations:
            base = {
                "City": explanation["City"],
                "model": explanation["model"],
                "status": explanation["status"],
                "base_value_c": explanation["base_value_c"],
                "lst_pred_c": explanation["lst_pred_c"],
                "reconstructed_pred_c": explanation["reconstructed_pred_c"],
                "reconciliation_error_c": explanation["reconciliation_error_c"],
                "total_positive_c": explanation["total_positive_c"],
                "total_negative_c": explanation["total_negative_c"],
                "pop_density_missing": explanation["pop_density_missing"],
                "albedo_clipped": explanation["albedo_clipped"],
            }
            for item in explanation["feature_contributions"]:
                record = dict(base)
                for key in (
                    "rank",
                    "feature",
                    "original_value",
                    "cleaned_value",
                    "explained_value",
                    "explained_value_space",
                    "shap_value_c",
                    "abs_shap_c",
                    "direction",
                ):
                    record[key] = item[key]
                records.append(record)
        columns = [
            "City",
            "model",
            "status",
            "base_value_c",
            "lst_pred_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "total_positive_c",
            "total_negative_c",
            "pop_density_missing",
            "albedo_clipped",
            "rank",
            "feature",
            "original_value",
            "cleaned_value",
            "explained_value",
            "explained_value_space",
            "shap_value_c",
            "abs_shap_c",
            "direction",
        ]
        return pd.DataFrame(records, columns=columns)

    def explanation_summary_frame(
        self,
        frame: pd.DataFrame,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        """One-row-per-city summary of predictions, SHAP totals and text."""
        explanations = self.explain_batch(
            frame,
            model=model,
            city_column=city_column,
        )
        core_columns = [
            "City",
            "model",
            "status",
            "base_value_c",
            "lst_pred_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "total_positive_c",
            "total_negative_c",
            "most_influential_positive_feature",
            "most_influential_positive_c",
            "most_influential_negative_feature",
            "most_influential_negative_c",
            "pop_density_missing",
            "albedo_clipped",
            "summary",
        ]
        core_set = set(core_columns)
        metadata_columns: list[str] = []
        raw_records: list[tuple[dict, dict]] = []
        for explanation in explanations:
            positive = explanation["most_influential_positive"]
            negative = explanation["most_influential_negative"]
            metadata = explanation["input_metadata"]
            for column in metadata:
                if column not in core_set and column not in metadata_columns:
                    metadata_columns.append(column)
            record = {
                "City": explanation["City"],
                "model": explanation["model"],
                "status": explanation["status"],
                "base_value_c": explanation["base_value_c"],
                "lst_pred_c": explanation["lst_pred_c"],
                "reconstructed_pred_c": explanation["reconstructed_pred_c"],
                "reconciliation_error_c": explanation["reconciliation_error_c"],
                "total_positive_c": explanation["total_positive_c"],
                "total_negative_c": explanation["total_negative_c"],
                "most_influential_positive_feature": positive[0] if positive else None,
                "most_influential_positive_c": positive[1] if positive else None,
                "most_influential_negative_feature": negative[0] if negative else None,
                "most_influential_negative_c": negative[1] if negative else None,
                "pop_density_missing": explanation["pop_density_missing"],
                "albedo_clipped": explanation["albedo_clipped"],
                "summary": explanation["summary"],
            }
            raw_records.append((record, metadata))
        records = []
        for record, metadata in raw_records:
            row = dict(record)
            for column in metadata_columns:
                row[column] = metadata.get(column)
            records.append(row)
        return pd.DataFrame(records, columns=[*core_columns, *metadata_columns])

    def batch_comparison_frame(
        self,
        frame: pd.DataFrame,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        """Wide City x feature SHAP contribution matrix for batch comparison."""
        explanations = self.explain_batch(
            frame,
            model=model,
            city_column=city_column,
        )
        records = []
        for explanation in explanations:
            record = {
                "City": explanation["City"],
                "model": explanation["model"],
                "status": explanation["status"],
                "base_value_c": explanation["base_value_c"],
                "lst_pred_c": explanation["lst_pred_c"],
                "reconstructed_pred_c": explanation["reconstructed_pred_c"],
                "reconciliation_error_c": explanation["reconciliation_error_c"],
                "total_positive_c": explanation["total_positive_c"],
                "total_negative_c": explanation["total_negative_c"],
                "pop_density_missing": explanation["pop_density_missing"],
                "albedo_clipped": explanation["albedo_clipped"],
            }
            for feature in self.features:
                record[feature] = explanation["contributions"][feature]
            records.append(record)
        columns = [
            "City",
            "model",
            "status",
            "base_value_c",
            "lst_pred_c",
            "reconstructed_pred_c",
            "reconciliation_error_c",
            "total_positive_c",
            "total_negative_c",
            "pop_density_missing",
            "albedo_clipped",
            *self.features,
        ]
        return pd.DataFrame(records, columns=columns)

    def save_explanation_csv(
        self,
        frame: pd.DataFrame,
        output_csv: str | Path,
        model: str | None = None,
        city_column: str = "City",
    ) -> pd.DataFrame:
        output = self.explanation_frame(
            frame,
            model=model,
            city_column=city_column,
        )
        destination = Path(output_csv)
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(destination, index=False)
        return output

    def _contribution_items(
        self,
        explanation: object,
    ) -> tuple[Mapping[str, object], list[tuple[str, float]]]:
        if not isinstance(explanation, Mapping):
            raise ShapInferenceError("Explanation must be a mapping.")
        contributions = explanation.get("contributions")
        if not isinstance(contributions, Mapping) or not contributions:
            raise ShapInferenceError("Explanation has no valid contribution mapping.")
        items: list[tuple[str, float]] = []
        for feature, raw_value in contributions.items():
            try:
                amount = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ShapInferenceError(
                    f"Contribution for feature '{feature}' is not numeric."
                ) from exc
            if not np.isfinite(amount):
                raise ShapInferenceError(
                    f"Contribution for feature '{feature}' is not finite."
                )
            items.append((str(feature), amount))
        return explanation, items

    @staticmethod
    def _save_figure(fig: plt.Figure, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.savefig(destination, dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)
        return destination

    def save_contribution_chart(
        self,
        explanation: Mapping[str, object],
        output_path: str | Path,
    ) -> Path:
        """Save a signed horizontal bar chart sorted by absolute SHAP value."""
        explanation, items = self._contribution_items(explanation)
        items = sorted(items, key=lambda item: abs(item[1]), reverse=True)
        labels = [feature for feature, _ in items]
        values = [amount for _, amount in items]
        colors = [
            "#2166ac" if value > 0 else ("#b2182b" if value < 0 else "#777777")
            for value in values
        ]
        max_abs = max((abs(value) for value in values), default=0.0)
        offset = max(max_abs * 0.015, 0.01)

        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        bars = ax.barh(labels, values, color=colors)
        ax.axvline(0, color="#555555", linewidth=0.8)
        ax.invert_yaxis()
        if max_abs > 0:
            ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
        for bar, value in zip(bars, values):
            ax.text(
                value + (offset if value >= 0 else -offset),
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.2f}",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=8,
            )
        ax.set_xlabel("SHAP contribution to predicted LST (°C)")
        ax.set_title(
            f"{explanation.get('City', 'Unknown city')} - "
            f"{explanation.get('model', 'model')} SHAP contributions"
        )
        fig.text(
            0.5,
            0.01,
            "SHAP values describe model feature contributions, not causal effects.",
            ha="center",
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        return self._save_figure(fig, Path(output_path))

    def save_positive_negative_chart(
        self,
        explanation: Mapping[str, object],
        output_path: str | Path,
    ) -> Path:
        """Save a chart separating contributions that increase/decrease prediction."""
        explanation, items = self._contribution_items(explanation)
        items = sorted(items, key=lambda item: item[1], reverse=True)
        labels = [feature for feature, _ in items]
        values = [amount for _, amount in items]
        colors = [
            "#2166ac" if value > 0 else ("#b2182b" if value < 0 else "#777777")
            for value in values
        ]
        total_positive = float(
            explanation.get(
                "total_positive_c",
                sum(value for value in values if value > 0),
            )
        )
        total_negative = float(
            explanation.get(
                "total_negative_c",
                sum(value for value in values if value < 0),
            )
        )
        max_abs = max((abs(value) for value in values), default=0.0)
        offset = max(max_abs * 0.015, 0.01)

        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        bars = ax.barh(labels, values, color=colors)
        ax.axvline(0, color="#555555", linewidth=0.8)
        ax.invert_yaxis()
        if max_abs > 0:
            ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
        for bar, value in zip(bars, values):
            ax.text(
                value + (offset if value >= 0 else -offset),
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.2f}",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=8,
            )
        ax.set_xlabel("SHAP contribution to predicted LST (°C)")
        ax.set_title(
            f"{explanation.get('City', 'Unknown city')} - features increasing or "
            f"decreasing predicted LST ({explanation.get('model', 'model')})"
        )
        base_value = explanation.get("base_value_c")
        prediction = explanation.get("lst_pred_c")
        equation_parts = []
        if isinstance(base_value, (int, float, np.floating)):
            equation_parts.append(f"Base value: {float(base_value):.2f} °C")
        equation_parts.append(f"Total positive: {total_positive:+.2f} °C")
        equation_parts.append(f"Total negative: {total_negative:+.2f} °C")
        if isinstance(prediction, (int, float, np.floating)):
            equation_parts.append(f"Prediction: {float(prediction):.2f} °C")
        fig.text(
            0.5,
            0.055,
            " | ".join(equation_parts),
            ha="center",
            fontsize=8.5,
            color="#333333",
        )
        fig.text(
            0.5,
            0.015,
            "SHAP values describe model feature contributions, not causal effects.",
            ha="center",
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        return self._save_figure(fig, Path(output_path))

    def save_batch_comparison_chart(
        self,
        explanations: Sequence[Mapping[str, object]] | pd.DataFrame,
        output_path: str | Path,
        model: str | None = None,
        city_column: str = "City",
    ) -> Path:
        """Save a City x feature heatmap comparing SHAP contributions in a batch."""
        if isinstance(explanations, pd.DataFrame):
            items_list = self.explain_batch(
                explanations,
                model=model,
                city_column=city_column,
            )
        else:
            items_list = list(explanations)
        if not items_list:
            raise ShapInferenceError(
                "At least one explanation is required for a batch comparison chart."
            )

        cities: list[str] = []
        matrix: list[list[float]] = []
        for explanation in items_list:
            if not isinstance(explanation, Mapping):
                raise ShapInferenceError("Each explanation must be a mapping.")
            contributions = explanation.get("contributions")
            if not isinstance(contributions, Mapping):
                raise ShapInferenceError(
                    "Each explanation must contain a contribution mapping."
                )
            missing = [
                feature for feature in self.features if feature not in contributions
            ]
            if missing:
                raise ShapInferenceError(
                    f"Explanation for '{explanation.get('City', 'Unknown city')}' "
                    f"is missing features: {missing}"
                )
            row: list[float] = []
            for feature in self.features:
                try:
                    amount = float(contributions[feature])
                except (TypeError, ValueError) as exc:
                    raise ShapInferenceError(
                        f"Contribution for feature '{feature}' is not numeric."
                    ) from exc
                if not np.isfinite(amount):
                    raise ShapInferenceError(
                        f"Contribution for feature '{feature}' is not finite."
                    )
                row.append(amount)
            cities.append(str(explanation.get("City", "Unknown city")))
            matrix.append(row)

        matrix_array = np.asarray(matrix, dtype=float)
        n_cities, n_features = matrix_array.shape
        max_abs = float(np.max(np.abs(matrix_array))) if matrix_array.size else 0.0
        bound = max(max_abs, 1e-9)
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
        fig_width = max(8.0, 0.95 * n_features + 3.0)
        fig_height = max(4.5, 0.45 * n_cities + 2.0)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        image = ax.imshow(matrix_array, aspect="auto", cmap="RdBu", norm=norm)
        ax.set_xticks(range(n_features))
        ax.set_xticklabels(self.features, rotation=30, ha="right")
        ax.set_yticks(range(n_cities))
        ax.set_yticklabels(cities)
        ax.set_title("SHAP contributions to predicted LST by city and feature")
        if n_cities * n_features <= 400:
            for row_index in range(n_cities):
                for column_index in range(n_features):
                    value = matrix_array[row_index, column_index]
                    text_color = (
                        "white"
                        if max_abs > 0 and abs(value) >= 0.6 * bound
                        else "black"
                    )
                    ax.text(
                        column_index,
                        row_index,
                        f"{value:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color=text_color,
                    )
        colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
        colorbar.set_label("SHAP contribution to predicted LST (°C)")
        fig.text(
            0.5,
            0.01,
            "SHAP values describe model feature contributions, not causal effects.",
            ha="center",
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        return self._save_figure(fig, Path(output_path))
