"""Phase 10.5C tests: Overview dashboard and City Explorer direct prediction.

Run from the project root with the project virtual environment:

    python -m unittest tests.test_dashboard_phase10_5c -v

Every test is read-only.  Pages are exercised with Streamlit's official
``AppTest`` harness; direct predictions call the existing saved pipelines via
``dashboard.services.prediction_service`` (no retraining, no LLM).
"""

from __future__ import annotations

import ast
import html
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from dashboard.services import config as svc_config  # noqa: E402
from dashboard.services import data_service  # noqa: E402
from dashboard.services import prediction_service  # noqa: E402
from dashboard.services import provenance as svc_provenance  # noqa: E402
from dashboard.services import units  # noqa: E402

DASHBOARD = ROOT / "dashboard"
OVERVIEW = DASHBOARD / "views" / "0_Overview.py"
CITY_EXPLORER = DASHBOARD / "views" / "1_City_Explorer.py"

MODEL_FEATURES = tuple(svc_config.MODEL_FEATURES)
EXPECTED_FEATURE_UNITS = {
    "NDVI": "Unitless",
    "NDBI": "Unitless",
    "MNDWI": "Unitless",
    "Albedo": "Unitless reflectance fraction",
    "DEM": "Metres",
    "Pop_Density": "GHSL population count per 100 m cell",
    "Built_Fraction": "Built surface area in m² per 100 m cell",
}


def markdown_text(app: AppTest) -> str:
    parts = [block.value for block in app.markdown]
    parts.extend(block.value for block in app.caption)
    parts.extend(block.value for block in app.title)
    parts.extend(block.value for block in app.subheader)
    parts.extend(block.value for block in app.header)
    return html.unescape("\n".join(str(part) for part in parts))


def run_app(path: Path, timeout: int = 180) -> AppTest:
    app = AppTest.from_file(str(path), default_timeout=timeout)
    app.run()
    return app


def button(app: AppTest, label: str, *, prefix: bool = False):
    for candidate in app.button:
        if (candidate.label.startswith(label) if prefix else candidate.label == label):
            return candidate
    raise AssertionError(f"Button not found: {label!r}; available={[b.label for b in app.button]}")


def input_by_feature(app: AppTest, feature: str):
    for widget in app.number_input:
        if widget.label.split(" — ")[0] == feature:
            return widget
    raise AssertionError(f"No predictor input for {feature!r}")


def session_value(app: AppTest, key: str, default=None):
    try:
        return app.session_state[key]
    except KeyError:
        return default


def details_table(app: AppTest) -> dict[str, str]:
    for frame in app.dataframe:
        value = frame.value
        columns = list(getattr(value, "columns", []))
        if "Field" in columns and "Value" in columns:
            return {str(row["Field"]): str(row["Value"]) for _, row in value.iterrows()}
    raise AssertionError("Field/Value details table not found")


def prediction_metadata(app):
    source = app.session_state["explorer_prediction_result"]["envelope"]["provenance"]
    return {"Source type": source["source_type"].replace("_", " "),
            "Saved pipeline artifact": source["artifact"],
            "Prediction method": source["prediction_method"],
            "Validation context": source["validation_context"]}


def submit_prediction(app: AppTest, edits: dict[str, float] | None = None) -> AppTest:
    for feature, value in (edits or {}).items():
        input_by_feature(app, feature).set_value(value)
    button(app, "Predict Land Surface Temperature", prefix=True).click().run()
    return app


class OverviewPhase105CTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = run_app(OVERVIEW)
        cls.text = markdown_text(cls.app)
        cls.cities = data_service.load_cities()
        cls.cleaned = data_service.load_cleaned_data()
        cls.integration = data_service.load_integration_metadata()
        cls.model_meta = data_service.load_model_metadata()
        cls.random_metrics = data_service.load_model_comparison("random")
        cls.group_summary = data_service.load_group_summary()
        cls.catalog = prediction_service.model_catalog()

    def test_overview_renders_without_exception_or_error_banner(self) -> None:
        self.assertFalse(self.app.exception, [e.value for e in self.app.exception])
        self.assertEqual(len(self.app.error), 0, [e.value for e in self.app.error])
        self.assertIn("Urban Heat AI", self.text)
        self.assertIn("City centroids only", self.text)
        self.assertNotIn("Dataset overview", self.text)
        self.assertNotIn("{city_count", self.text)

    def test_overview_kpis_come_from_saved_artifacts(self) -> None:
        city_count = int(len(self.cities))
        country_count = int(self.cities["country"].nunique())
        rows = int(self.integration["rows"])
        cleaned_rows = int(len(self.cleaned))
        predictors = int(len(self.model_meta["features"]))
        self.assertEqual(city_count, 30)
        self.assertEqual(rows, 85573)
        self.assertEqual(predictors, 7)
        self.assertIn(f"{city_count}-city thermal map", self.text)
        self.assertIn(f"{country_count} countries", self.text)
        self.assertIn(f"{rows:,}", self.text)
        self.assertIn(f"{cleaned_rows:,} cleaned rows", self.text)
        self.assertIn("Environmental predictors", self.text)
        self.assertEqual(self.catalog["recommended_model"], prediction_service.resolve_model(self.model_meta["selected_transfer_model"]))
        self.assertIn("Selected unseen-city model", self.text)
        self.assertIn("Available saved models", self.text)
        self.assertIn("Unseen-city RMSE", self.text)
        mean = float(self.model_meta["transfer_group_cv_rmse_mean"])
        std = float(self.model_meta["transfer_group_cv_rmse_std"])
        self.assertIn(f"{mean:.2f} °C", self.text)
        self.assertIn(f"±{std:.2f} °C", self.text)

    def test_overview_saved_model_catalog_table(self) -> None:
        catalog_frames = [
            frame.value
            for frame in self.app.dataframe
            if "Model key" in getattr(frame.value, "columns", [])
        ]
        self.assertFalse(catalog_frames)
        available = self.catalog["available_models"]
        self.assertEqual(len(available), 5)
        for key in available:
            self.assertTrue(self.catalog["model_files"][key]["exists"])
        self.assertEqual(self.catalog["recommended_model"], "xgboost_group")
        self.assertIn(prediction_service.resolve_model(self.model_meta["random_best_model"]), available)

    def test_overview_distinguishes_validation_designs_and_direct_prediction(self) -> None:
        self.assertIn("GroupKFold", self.text)

        performance_frames = [
            frame.value
            for frame in self.app.dataframe
            if "Product / design" in getattr(frame.value, "columns", [])
        ]
        self.assertEqual(len(performance_frames), 1)
        table = performance_frames[0]
        self.assertEqual(len(table), 4)
        row = {str(r["Product / design"]): r for _, r in table.iterrows()}

        mean = float(self.model_meta["transfer_group_cv_rmse_mean"])
        std = float(self.model_meta["transfer_group_cv_rmse_std"])
        self.assertIn(
            f"XGBoost RMSE {mean:.2f} ± {std:.2f} °C",
            str(row["GroupKFold unseen-city validation"]["Value from artifacts"]),
        )

        random_best_meta = str(self.model_meta["random_best_model"])
        random_row = self.random_metrics.loc[self.random_metrics["model"] == random_best_meta].iloc[0]
        random_value = str(row["Random 80/20 holdout"]["Value from artifacts"])
        self.assertIn(f"{float(random_row['rmse']):.2f} °C", random_value)
        self.assertIn(f"{int(random_row['n']):,}", str(row["Random 80/20 holdout"]["Evidence / scope"]))

        calibration = self.integration["calibration"]
        city_value = str(row["City-level OOF summary"]["Value from artifacts"])
        self.assertIn(f"MAE {float(calibration['city_mean_mae']):.2f} °C", city_value)
        self.assertIn(f"Pearson r = {float(calibration['pearson_r']):.2f}", city_value)

        direct_value = str(row["Direct saved-pipeline prediction"]["Value from artifacts"])
        self.assertIn("Available in City Explorer", direct_value)
        self.assertIn(str(self.catalog["recommended_model"]), direct_value)

    def test_overview_dataset_schema_units_and_missingness(self) -> None:
        schema_frames = [
            frame.value
            for frame in self.app.dataframe
            if "Authoritative unit" in getattr(frame.value, "columns", [])
            and "Role" in getattr(frame.value, "columns", [])
        ]
        self.assertFalse(schema_frames)
        from runpy import run_path
        table = run_path(str(OVERVIEW))["_feature_table"](self.cleaned, list(MODEL_FEATURES))
        self.assertEqual(list(table["Field"]), ["LST", *MODEL_FEATURES])
        rows = {str(r["Field"]): r for _, r in table.iterrows()}
        self.assertIn("Target (never a model input)", rows["LST"]["Role"])
        self.assertEqual(rows["LST"]["Authoritative unit"], "°C")
        for feature in MODEL_FEATURES:
            self.assertEqual(rows[feature]["Role"], "Predictor")
            self.assertEqual(rows[feature]["Authoritative unit"], units.unit_for(feature))
            missing = int(self.cleaned[feature].isna().sum())
            self.assertEqual(rows[feature]["Missing rows (cleaned)"], f"{missing:,}")
            pct = missing / len(self.cleaned) * 100.0
            self.assertEqual(rows[feature]["Missing %"], f"{pct:.2f}%")
        missing_lst = int(self.cleaned["LST"].isna().sum())
        self.assertEqual(rows["LST"]["Missing rows (cleaned)"], f"{missing_lst:,}")

        self.assertIn("reflectance", units.unit_for("Albedo").lower())
        self.assertEqual(units.unit_for("Pop_Density"), "GHSL population count per 100 m cell")
        self.assertIn("m²", units.unit_for("Built_Fraction"))

    def test_overview_data_quality_flags_match_cleaned_table(self) -> None:
        quality_frames = [
            frame.value
            for frame in self.app.dataframe
            if "Treatment and audit flag" in getattr(frame.value, "columns", [])
        ]
        self.assertFalse(quality_frames)
        from runpy import run_path
        table = run_path(str(OVERVIEW))["_quality_table"](self.cleaned)
        expected_columns = [
            ("Pop_Density_missing", "Pop_Density = -200"),
            ("LST_fill", "Landsat fill"),
            ("LST_below_zero", "Sub-zero LST"),
            ("Albedo_out_of_range", "Albedo outside [0, 1]"),
            ("is_exact_duplicate", "Exact duplicate rows"),
        ]
        self.assertEqual(len(table), len(expected_columns))
        counts = list(table.iloc[:, 1])
        for (column, issue_prefix), issue, rendered in zip(
            expected_columns, table.iloc[:, 0], counts
        ):
            self.assertIn(issue_prefix, str(issue), f"{column}: {issue}")
            self.assertEqual(rendered, f"{int(self.cleaned[column].sum()):,}", column)
        treatments = " ".join(str(v) for v in table.iloc[:, 2])
        for phrase in (
            "median-imputed",
            "excluded from the modelled target",
            "flagged `LST_below_zero`",
            "Clipped to the physical [0, 1]",
            "never silently dropped",
        ):
            self.assertIn(phrase, treatments)
        self.assertTrue(set(MODEL_FEATURES).isdisjoint(c for c, _ in expected_columns))

    def test_overview_charts_map_and_scientific_guardrails(self) -> None:
        self.assertGreaterEqual(len(self.app.get("arrow_vega_lite_chart")), 3)
        self.assertGreaterEqual(len(self.app.get("deck_gl_json_chart")), 1)
        self.assertIn("24 in-sample + 6 unseen", self.text)
        self.assertNotIn("About this study", self.text)
        self.assertIn("City centroids only", self.text)
        self.assertEqual(len(self.app.selectbox), 1)
        self.assertEqual(self.app.selectbox[0].label, "Colour cities by")


class CityExplorerSelectorTests(unittest.TestCase):
    def test_selector_population_default_and_no_session_warning(self) -> None:
        app = run_app(CITY_EXPLORER)
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(len(app.text_input), 1)
        self.assertEqual(app.text_input[0].label, "Search cities")
        city_select = app.selectbox[0]
        self.assertEqual(city_select.label, "City")
        self.assertEqual(len(list(city_select.options)), 30)
        self.assertEqual(city_select.value, "Riyadh")
        expected_cities = sorted(data_service.load_cities()["City"].tolist())
        self.assertEqual(list(city_select.options), expected_cities)
        self.assertEqual([w.value for w in app.warning], [])

    def test_search_filters_city_selector_and_reset_restores_state(self) -> None:
        app = run_app(CITY_EXPLORER)
        app.text_input[0].set_value("lon").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(list(app.selectbox[0].options), ["London"])
        self.assertEqual(app.selectbox[0].value, "London")
        self.assertIn("1 of 30 cities match", markdown_text(app))
        self.assertIn("cloud contamination", markdown_text(app))

        app.text_input[0].set_value("BER").run()
        self.assertEqual(list(app.selectbox[0].options), ["Berlin"])
        self.assertEqual(app.selectbox[0].value, "Berlin")

        button(app, "Reset selection").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(app.text_input[0].value, "")
        self.assertEqual(len(list(app.selectbox[0].options)), 30)
        self.assertEqual(app.selectbox[0].value, "Riyadh")
        self.assertEqual([w.value for w in app.warning], [])

    def test_no_match_message_falls_back_to_all_cities(self) -> None:
        app = run_app(CITY_EXPLORER)
        app.text_input[0].set_value("zzzz").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertIn("No city matches", text)
        self.assertIn("showing all 30 cities", text)
        self.assertEqual(len(list(app.selectbox[0].options)), 30)
        self.assertEqual(app.selectbox[0].value, "Riyadh")

    def test_query_param_selects_default_city(self) -> None:
        app = AppTest.from_file(str(CITY_EXPLORER), default_timeout=180)
        app.query_params["city"] = "Bangkok"
        app.run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(app.selectbox[0].value, "Bangkok")
        self.assertEqual(len(list(app.selectbox[0].options)), 30)


class CityExplorerFeatureSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = run_app(CITY_EXPLORER)
        cls.text = markdown_text(cls.app)

    def test_seven_predictor_inputs_and_no_lst_input(self) -> None:
        self.assertFalse(self.app.exception, [e.value for e in self.app.exception])
        self.assertEqual(len(self.app.number_input), 7)
        labels = [widget.label for widget in self.app.number_input]
        feature_labels = [label.split(" — ")[0] for label in labels]
        self.assertEqual(sorted(feature_labels), sorted(MODEL_FEATURES))
        self.assertNotIn("LST", feature_labels)
        for label in labels:
            self.assertNotIn("Target", label)
            self.assertNotIn("lst_mean", label)
        self.assertFalse(self.app.caption)

    def test_authoritative_units_in_feature_labels(self) -> None:
        self.assertEqual(tuple(MODEL_FEATURES), tuple(EXPECTED_FEATURE_UNITS))
        for feature, expected_unit in EXPECTED_FEATURE_UNITS.items():
            with self.subTest(feature=feature):
                self.assertEqual(units.unit_for(feature), expected_unit)
                widget = input_by_feature(self.app, feature)
                self.assertEqual(widget.label, f"{feature} — {expected_unit}")
        self.assertNotIn("All values come from", self.text)

    def test_prefilled_values_come_from_selected_city_mean_row(self) -> None:
        city_values = data_service.city_feature_values("Riyadh")
        self.assertEqual(set(city_values), set(MODEL_FEATURES))
        self.assertNotIn("LST", city_values)
        for feature in MODEL_FEATURES:
            with self.subTest(feature=feature):
                widget = input_by_feature(self.app, feature)
                self.assertAlmostEqual(float(widget.value), float(city_values[feature]), places=6)
        self.assertNotIn("LST", MODEL_FEATURES)

    def test_changing_city_prefills_that_city_without_lst(self) -> None:
        app = run_app(CITY_EXPLORER)
        app.selectbox[0].set_value("Bangkok").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        bangkok = data_service.city_feature_values("Bangkok")
        for feature in MODEL_FEATURES:
            with self.subTest(feature=feature):
                widget = input_by_feature(app, feature)
                self.assertAlmostEqual(float(widget.value), float(bangkok[feature]), places=6)
        self.assertIn("Bangkok", markdown_text(app))


class CityExplorerDirectPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = run_app(CITY_EXPLORER)
        cls.app.selectbox[0].set_value("Bangkok").run()
        submit_prediction(cls.app)
        cls.text = markdown_text(cls.app)
        cls.expected_values = data_service.city_feature_values("Bangkok")
        cls.expected_envelope = prediction_service.predict_single(
            "Bangkok", cls.expected_values, model="xgboost_group"
        )
        cls.expected_prediction = float(cls.expected_envelope["data"]["lst_pred_c"])
        cls.observed_row = data_service.city_row("Bangkok")

    def test_default_model_and_prediction_card_match_service(self) -> None:
        self.assertFalse(self.app.exception, [e.value for e in self.app.exception])
        self.assertEqual(len(self.app.error), 0, [e.value for e in self.app.error])
        self.assertTrue(self.expected_envelope["ok"])
        self.assertEqual(self.app.selectbox[1].value, "xgboost_group")
        self.assertEqual(self.app.selectbox[1].label, "Saved model for direct prediction")
        catalog = prediction_service.model_catalog()
        self.assertEqual(
            list(self.app.selectbox[1].options),
            [catalog["model_display_names"][key] for key in catalog["available_models"]],
        )
        expected_card = f"Predicted Land Surface Temperature (LST): {self.expected_prediction:.2f} °C"
        self.assertIn(expected_card, self.text)
        self.assertEqual(expected_card, "Predicted Land Surface Temperature (LST): 39.56 °C")
        self.assertIn("XGBoost (unseen-city group split)", self.text)
        self.assertIn("xgboost_group", self.text)
        self.assertIn("Pipeline status: ok", self.text)
        self.assertEqual(len(self.app.error), 0)

    def test_direct_prediction_provenance_and_artifact(self) -> None:
        details = details_table(self.app)
        self.assertNotIn("Source type", details)
        details.update(prediction_metadata(self.app))
        self.assertEqual(details["City label"], "Bangkok")
        self.assertEqual(details["Model key"], "xgboost_group")
        self.assertEqual(details["Source type"], "direct prediction")
        self.assertEqual(details["Saved pipeline artifact"], "models/saved_models/xgboost_group.joblib")
        self.assertIn("PredictionEngine.predict_single", details["Prediction method"])
        self.assertIn("saved pipeline; no retraining", details["Prediction method"])
        self.assertTrue(details["Validation context"])
        self.assertEqual(details["Pipeline status"], "ok")
        self.assertEqual(details["Cleaning flags"], "pop_density_missing = 0; albedo_clipped = 0")
        self.assertNotIn("Data sources", self.text)
        self.assertIn("Validation context", details)
        self.assertGreaterEqual(len(self.app.button), 3)
        stored = self.app.session_state["explorer_prediction_result"]
        self.assertEqual(stored["city"], "Bangkok")
        self.assertEqual(stored["model"], "xgboost_group")
        self.assertEqual(set(stored["values"]), set(MODEL_FEATURES))
        self.assertNotIn("LST", stored["values"])
        self.assertNotIn("lst_pred_c", stored["values"])

    def test_observed_and_predicted_are_displayed_separately(self) -> None:
        self.assertIn("Observed mean LST (city-level reference)", self.text)
        self.assertIn(f"{float(self.observed_row['lst_mean']):.2f} °C", self.text)
        self.assertNotIn("LST", self.app.session_state["explorer_prediction_result"]["values"])
        self.assertNotEqual(
            round(self.expected_prediction, 2),
            round(float(self.observed_row["lst_mean"]), 2),
        )
        # No single-city accuracy / error score is fabricated for a direct prediction.
        for forbidden in ("Prediction MAE", "Prediction RMSE", "Prediction accuracy", "Prediction error"):
            self.assertNotIn(forbidden, self.text)
        predicted_card = (
            f'<span class="uh-kpi-label">Predicted Land Surface Temperature (LST)</span>'
        )
        observed_card = (
            f'<span class="uh-kpi-label">Observed mean LST (city-level reference)</span>'
        )
        self.assertIn(predicted_card, self.text)
        self.assertIn(observed_card, self.text)

    def test_direct_prediction_kept_separate_from_oof_and_shap(self) -> None:
        details = prediction_metadata(self.app)
        self.assertEqual(details["Source type"], "direct prediction")
        self.assertNotIn("source: dynamic shap", self.text)
        self.assertNotIn("source: oof prediction", details["Source type"])
        self.assertNotIn("shap", details["Source type"])

    def test_city_prediction_scope(self) -> None:
        self.assertIn("Predicted Land Surface Temperature (LST)", self.text)
        self.assertIn("Observed mean LST (city-level reference)", self.text)
        for claim in ("heat-risk score:", "air temperature forecast:", "causes cooling"):
            self.assertNotIn(claim, self.text.lower())

    def test_ollama_disabled_and_no_llm_or_http_imports_in_phase_pages(self) -> None:
        catalog = prediction_service.model_catalog()
        self.assertIs(catalog["ollama_enabled"], False)
        forbidden_roots = {"ollama", "requests", "httpx", "urllib3", "openai", "anthropic"}
        for path in (OVERVIEW, CITY_EXPLORER, DASHBOARD / "services" / "prediction_service.py"):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("ollama_explainer", source)
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0].lower() for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    roots = [(node.module or "").split(".")[0].lower()]
                else:
                    continue
                for root_module in roots:
                    self.assertNotIn(root_module, forbidden_roots, f"{path.name}:{node.lineno}")
        self.assertFalse(self.app.get("chat_message"))

    def test_direct_prediction_uses_service_with_only_seven_predictors(self) -> None:
        calls: list[tuple] = []
        original = prediction_service.predict_single

        def wrapped(city, values, **kwargs):
            calls.append((city, dict(values), dict(kwargs)))
            return original(city, values, **kwargs)

        app = AppTest.from_file(str(CITY_EXPLORER), default_timeout=180)
        with mock.patch(
            "dashboard.services.prediction_service.predict_single", side_effect=wrapped
        ):
            app.run()
            app.selectbox[0].set_value("Bangkok").run()
            submit_prediction(app)
            self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(len(calls), 1)
        city, values, kwargs = calls[0]
        self.assertEqual(city, "Bangkok")
        self.assertEqual(set(values), set(MODEL_FEATURES))
        self.assertNotIn("LST", values)
        self.assertNotIn("lst_pred_c", values)
        self.assertNotIn("City", values)
        self.assertEqual(kwargs, {"model": "xgboost_group"})
        expected = prediction_service.predict_single("Bangkok", values, model="xgboost_group")
        self.assertIn(
            f"Predicted Land Surface Temperature (LST): {float(expected['data']['lst_pred_c']):.2f} °C",
            markdown_text(app),
        )

    def test_alternate_saved_model_uses_that_artifact_and_provenance(self) -> None:
        app = run_app(CITY_EXPLORER)
        app.selectbox[0].set_value("Bangkok").run()
        app.selectbox[1].set_value("random_forest_random").run()
        submit_prediction(app)
        self.assertFalse(app.exception, [e.value for e in app.exception])
        envelope = prediction_service.predict_single(
            "Bangkok", data_service.city_feature_values("Bangkok"), model="random_forest_random"
        )
        self.assertTrue(envelope["ok"])
        text = markdown_text(app)
        value = float(envelope["data"]["lst_pred_c"])
        self.assertIn(f"Predicted Land Surface Temperature (LST): {value:.2f} °C", text)
        self.assertEqual(prediction_metadata(app)["Saved pipeline artifact"], "models/saved_models/random_forest_random.joblib")
        details = details_table(app)
        details.update(prediction_metadata(app))
        self.assertEqual(details["Model key"], "random_forest_random")
        self.assertEqual(details["Source type"], "direct prediction")
        self.assertIn("PredictionEngine.predict_single", details["Prediction method"])

    def test_changing_city_clears_stale_prediction_and_clear_button_works(self) -> None:
        app = run_app(CITY_EXPLORER)
        submit_prediction(app)
        self.assertIn("Predicted Land Surface Temperature (LST):", markdown_text(app))
        self.assertIsNotNone(session_value(app, "explorer_prediction_result"))
        self.assertTrue(any(b.label == "Clear prediction result" for b in app.button))

        button(app, "Clear prediction result").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertNotIn("Predicted Land Surface Temperature (LST):", text)
        self.assertNotIn("No direct prediction yet", text)
        self.assertIsNone(session_value(app, "explorer_prediction_result"))

        submit_prediction(app)
        self.assertIn("Predicted Land Surface Temperature (LST):", markdown_text(app))
        app.selectbox[0].set_value("Bangkok").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertNotIn("Predicted Land Surface Temperature (LST):", text)
        self.assertNotIn("No direct prediction yet", text)
        self.assertIsNone(session_value(app, "explorer_prediction_result"))

    def test_reset_selection_clears_stored_prediction_result(self) -> None:
        app = run_app(CITY_EXPLORER)
        submit_prediction(app)
        self.assertIsNotNone(session_value(app, "explorer_prediction_result"))
        button(app, "Reset selection").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(app.selectbox[0].value, "Riyadh")
        self.assertIsNone(session_value(app, "explorer_prediction_result"))
        self.assertNotIn("Predicted Land Surface Temperature (LST):", markdown_text(app))

    def test_invalid_negative_population_is_rejected_not_replaced(self) -> None:
        app = run_app(CITY_EXPLORER)
        submit_prediction(app, {"Pop_Density": -5.0})
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertIn("Direct prediction rejected by the saved pipeline", text)
        self.assertIn("Error type: validation_error", text)
        self.assertIn("Exception: InputValidationError", text)
        self.assertIn("negative values other than the documented GHSL no-data sentinel -200", text)
        self.assertIn("No value was replaced and no prediction was produced", text)
        self.assertIn("the dashboard does not clamp, impute or silently replace them", text)
        self.assertNotIn("Predicted Land Surface Temperature (LST):", text)
        stored = app.session_state["explorer_prediction_result"]
        self.assertFalse(stored["envelope"]["ok"])
        self.assertEqual(stored["envelope"]["error"]["type"], "validation_error")
        self.assertIsNone(stored["envelope"]["data"])

    def test_missing_or_non_numeric_feature_is_blocked_in_ui(self) -> None:
        app = run_app(CITY_EXPLORER)
        dem_key = input_by_feature(app, "DEM").key
        app.session_state[dem_key] = float("nan")
        button(app, "Predict Land Surface Temperature", prefix=True).click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertIn("Direct prediction not run: missing or non-numeric input", text)
        self.assertIn("Missing or non-numeric predictor value(s): DEM", text)
        self.assertIn("All seven predictors are required", text)
        self.assertIn("Missing values are not silently imputed by the direct prediction form", text)
        self.assertNotIn("Predicted Land Surface Temperature (LST):", text)
        stored = app.session_state["explorer_prediction_result"]
        self.assertIsNone(stored["envelope"])
        self.assertIn("DEM", stored["ui_error"])

    def test_missing_predictor_key_is_rejected_by_prediction_service(self) -> None:
        values = dict(data_service.city_feature_values("Riyadh"))
        values.pop("DEM")
        envelope = prediction_service.predict_single("Riyadh", values, model="xgboost_group")
        self.assertFalse(envelope["ok"])
        self.assertIsNone(envelope["data"])
        self.assertIsNone(envelope["provenance"])
        self.assertEqual(envelope["warnings"], [])
        self.assertEqual(envelope["error"]["type"], "validation_error")
        self.assertEqual(envelope["error"]["exception"], "InputValidationError")
        self.assertIn("Missing required predictor: 'DEM'", envelope["error"]["message"])

    def test_pop_density_sentinel_warning_and_flag_are_surfaced(self) -> None:
        app = run_app(CITY_EXPLORER)
        submit_prediction(app, {"Pop_Density": -200.0})
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertIn("Data-quality warning(s) from the saved pipeline", text)
        self.assertIn(
            "GHSL Pop_Density no-data sentinel (-200) was replaced by missing and "
            "imputed inside the saved pipeline",
            text,
        )
        self.assertIn("Pop_Density GHSL sentinel flag = 1; Albedo clipping flag = 0", text)
        details = details_table(app)
        self.assertEqual(details["Cleaning flags"], "pop_density_missing = 1; albedo_clipped = 0")
        self.assertIn("GHSL Pop_Density no-data sentinel (-200) converted to missing", details["Cleaning status"])
        values = dict(data_service.city_feature_values("Riyadh"))
        values["Pop_Density"] = -200.0
        expected = prediction_service.predict_single("Riyadh", values, model="xgboost_group")
        self.assertTrue(expected["ok"])
        self.assertIn(
            f"Predicted Land Surface Temperature (LST): {float(expected['data']['lst_pred_c']):.2f} °C",
            text,
        )
        input_frames = [
            frame.value
            for frame in app.dataframe
            if "Predictor" in getattr(frame.value, "columns", [])
        ]
        self.assertEqual(len(input_frames), 1)
        table = input_frames[0]
        pop_row = table.loc[table["Predictor"] == "Pop_Density"].iloc[0]
        self.assertIn("-200", str(pop_row["Submitted value"]))
        self.assertEqual(str(pop_row["Engine-processed value"]), "Not available")
        self.assertEqual(int(expected["data"]["pop_density_missing"]), 1)

    def test_albedo_clipping_warning_and_processed_value_are_surfaced(self) -> None:
        app = run_app(CITY_EXPLORER)
        submit_prediction(app, {"Albedo": 1.5})
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertIn("Data-quality warning(s) from the saved pipeline", text)
        self.assertIn(
            "Albedo outside the physical [0, 1] reflectance range was clipped by the "
            "saved prediction cleaning rules and flagged.",
            text,
        )
        self.assertIn("Pop_Density GHSL sentinel flag = 0; Albedo clipping flag = 1", text)
        details = details_table(app)
        self.assertEqual(details["Cleaning flags"], "pop_density_missing = 0; albedo_clipped = 1")
        values = dict(data_service.city_feature_values("Riyadh"))
        values["Albedo"] = 1.5
        expected = prediction_service.predict_single("Riyadh", values, model="xgboost_group")
        self.assertTrue(expected["ok"])
        self.assertIn(
            f"Predicted Land Surface Temperature (LST): {float(expected['data']['lst_pred_c']):.2f} °C",
            text,
        )
        input_frames = [
            frame.value
            for frame in app.dataframe
            if "Predictor" in getattr(frame.value, "columns", [])
        ]
        table = input_frames[0]
        albedo_row = table.loc[table["Predictor"] == "Albedo"].iloc[0]
        self.assertEqual(str(albedo_row["Submitted value"]), "1.500 unitless (0-1)")
        self.assertEqual(str(albedo_row["Engine-processed value"]), "1.000 unitless (0-1)")
        self.assertEqual(int(expected["data"]["albedo_clipped"]), 1)


if __name__ == "__main__":
    unittest.main()
