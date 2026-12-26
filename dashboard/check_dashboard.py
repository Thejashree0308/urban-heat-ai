"""Smoke-test the six-page dashboard without opening a browser.

Uses Streamlit's official AppTest harness:

    python dashboard/check_dashboard.py

Checks the navigation registry, every canonical page and the legacy
compatibility routes for uncaught exceptions / error banners, exercises the
preserved Phase 9 controls, confirms placeholders, units and provenance text
render, and validates the key tables.  Exits non-zero if anything fails.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from dashboard.services import config as svc_config  # noqa: E402
from dashboard.services import provenance as svc_provenance  # noqa: E402
from dashboard.services import units as svc_units  # noqa: E402

EXPECTED_TITLES = [
    "Overview",
    "City Explorer",
    "AI Explainability",
    "City Comparison",
    "GIS Explorer",
    "Model Evaluation",
]

PAGES = [
    ("views/0_Overview.py", "Overview"),
    ("views/1_City_Explorer.py", "City Explorer"),
    ("views/2_AI_Explainability.py", "AI Explainability"),
    ("views/3_City_Comparison.py", "City Comparison"),
    ("views/4_GIS_Explorer.py", "GIS Explorer"),
    ("views/5_Model_Evaluation.py", "Model Evaluation"),
]

LEGACY_ROUTES = [
    ("views/2_Model_Performance.py", "Model Evaluation"),
    ("views/3_Drivers_SHAP.py", "AI Explainability"),
    ("views/4_Geospatial.py", "GIS Explorer"),
    ("views/5_Methods_Limits.py", "Reports & Methods"),
]

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    status = "ok" if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        FAILURES.append(message)


def markdown_text(app: AppTest) -> str:
    parts = [block.value for block in app.markdown]
    parts.extend(block.value for block in app.caption)
    parts.extend(block.value for block in app.title)
    return html.unescape("\n".join(str(part) for part in parts))


def run_page(filename: str, label: str) -> AppTest:
    print(f"\n{label}  ({filename})")
    app = AppTest.from_file(str(ROOT / "dashboard" / filename), default_timeout=180)
    app.run()
    check(not app.exception, f"{label}: no uncaught exception")
    check(len(app.error) == 0, f"{label}: no error banners")
    check(len(app.dataframe) > 0 or any(b.key == "cmp_generate" for b in app.button) or len(app.markdown) > 5, f"{label}: content rendered")
    return app


def main() -> None:
    print("Registry and service contracts")
    registry = svc_config.navigation_pages()
    check(
        [page.title for page in registry] == EXPECTED_TITLES,
        "Registry: six visible pages in canonical order",
    )
    check(
        len({page.key for page in registry}) == 6
        and len({page.file for page in registry}) == 6,
        "Registry: unique page keys and files",
    )
    check(
        all((ROOT / "dashboard" / page.file).is_file() for page in registry),
        "Registry: every registered page file exists",
    )
    check(
        all((ROOT / "dashboard" / filename).is_file() for filename, _ in LEGACY_ROUTES),
        "Legacy routes: all compatibility shims exist",
    )
    check(
        svc_units.unit_for("LST") == "°C"
        and svc_units.unit_for("NDVI") == "Unitless"
        and svc_units.unit_for("Albedo") == "Unitless reflectance fraction"
        and svc_units.unit_for("DEM") == "Metres"
        and "GHSL population count per 100 m cell" == svc_units.unit_for("Pop_Density")
        and "Built surface area in m² per 100 m cell" == svc_units.unit_for("Built_Fraction"),
        "Units: authoritative registry returns expected units",
    )
    check(
        svc_provenance.get_provenance("direct_xgboost_group_citymean_c").source_type
        is svc_provenance.SourceType.DIRECT_PREDICTION
        and svc_provenance.get_provenance("oof_pred_mean_c").source_type
        is svc_provenance.SourceType.OOF_PREDICTION
        and svc_provenance.get_provenance("mean_abs_shap").source_type
        is svc_provenance.SourceType.STATIC_SHAP,
        "Provenance: direct, OOF and static SHAP sources are classified separately",
    )

    print("\nEntrypoint  (app.py)")
    entry = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    entry.run()
    check(not entry.exception, "Entrypoint: navigation loads without exception")

    page_apps: dict[str, AppTest] = {}
    for filename, label in PAGES:
        app = run_page(filename, label)
        check("about this study" not in markdown_text(app).lower(), f"{label}: no study footer")
        captions = [
            img.caption for group in app.get("imgs") for img in group.proto.imgs if img.caption
        ]
        expected = []
        if label == "AI Explainability":
            expected = [
                "Moscow: largest error among the six held-out cities",
                "London: a data-quality outlier",
            ]
        check(captions == expected, f"{label}: image captions")
        page_apps[label] = app
        for exception in app.exception:
            print("    exception:", exception.value)
        check(
            ("Urban Heat AI" if label == "Overview" else label) in markdown_text(app),
            f"{label}: canonical page title rendered",
        )

    print("\nContent and foundation checks")
    overview = page_apps["Overview"]
    overview_text = markdown_text(overview)
    check(
        "30-city thermal map" in overview_text and "City centroids only" in overview_text,
        "Overview: thermal map heading and subtitle",
    )
    check(
        len(overview.get("deck_gl_json_chart")) == 1 and len(overview.dataframe) == 1,
        "Overview: map and model table",
    )

    explorer = page_apps["City Explorer"]
    explorer_text = markdown_text(explorer)
    check(
        "Predict Land Surface Temperature" in explorer_text
        and any(
            button.label.startswith("Predict Land Surface Temperature")
            for button in explorer.button
        ),
        "City Explorer: direct saved-pipeline prediction workflow shown",
    )
    check(
        not explorer.caption, "City Explorer: no redundant captions",
    )
    check(
        "Prediction Limits" not in explorer_text, "City Explorer: no prediction limits section",
    )
    check(
        len({w.label for w in explorer.number_input}) == 7, "City Explorer: seven distinct predictor controls",
    )
    check(
        len(explorer.text_input) == 1
        and len(explorer.number_input) == 7
        and len(explorer.selectbox) == 2,
        "City Explorer: search box, seven predictor inputs and model selector rendered",
    )

    drivers = page_apps["AI Explainability"]
    drivers_text = markdown_text(drivers)
    check(
        "SHAP archive" in drivers_text
        and "Dynamic explanation for one city" in drivers_text
        and "Direction is the sign of the city-mean SHAP." in drivers_text,
        "AI Explainability: dynamic workflow and preserved static archive shown",
    )
    check(
        not drivers.caption, "AI Explainability: no sampling captions",
    )
    check(
        not any(x.label == "Sampling details" for x in drivers.expander), "AI Explainability: no sampling panel",
    )
    check(
        len(drivers.selectbox) == 2
        and len(drivers.selectbox[1].options) == 5
        and drivers.selectbox[1].value == "xgboost_group",
        "AI Explainability: city selector and five saved models (default xgboost_group) rendered",
    )

    comparison = page_apps["City Comparison"]
    comparison_text = markdown_text(comparison)
    check(
        "Select cities and one saved model" in comparison_text
        and "cmp_result" not in comparison.session_state,
        "City Comparison: functional selection workflow with honest empty state shown",
    )
    check(
        not comparison.caption, "City Comparison: no initial captions",
    )
    check(
        len(comparison.multiselect) == 1
        and comparison.multiselect[0].value == ["Riyadh", "London", "Tokyo"]
        and len(comparison.selectbox) == 1
        and len(comparison.selectbox[0].options) == 5
        and comparison.selectbox[0].value == "xgboost_group"
        and len(comparison.toggle) == 3
        and len(comparison.button) == 3,
        "City Comparison: default 3 cities, five saved models (default xgboost_group) and toggles rendered",
    )
    check(
        len(comparison.dataframe) == 0
        and len(comparison.get("arrow_vega_lite_chart")) == 0
        and "cmp_result" not in comparison.session_state,
        "City Comparison: no charts, tables or stored results before explicit generation",
    )

    gis = page_apps["GIS Explorer"]
    gis_text = markdown_text(gis)
    check(
        "Spatial diagnostics" in gis_text and not gis.caption, "GIS Explorer: spatial results without captions",
    )
    check(
        len(__import__("json").loads((ROOT / "dashboard/layout_points.json").read_bytes())) == 12, "GIS Explorer: 12 saved project layers",
    )
    selectors = {widget.label: widget.options for widget in gis.selectbox}
    check(len(selectors.get("Published layout", [])) == 12, "GIS Explorer: 12 published maps")
    check(
        "Surface Reflectance (Mean Albedo)" in selectors.get("Published layout", [])
        and not any(button.label == "Refresh from QGIS" for button in gis.button)
        and [tab.label for tab in gis.tabs] == ["Interactive cities", "Layout"]
        and len(gis.get("imgs")) == 6
        and len(gis.get("deck_gl_json_chart")) == 2,
        "GIS Explorer: layout and interactive cities load automatically",
    )
    check(len(gis.get("download_button")) == 6, "GIS Explorer: all six downloads")
    status_frames = [
        frame.value for frame in gis.dataframe
        if "Status" in getattr(frame.value, "columns", [])
    ]
    if status_frames:
        status_frame = status_frames[0]
        check(
            len(status_frame) >= 5 and set(status_frame["Status"]) == {"Validated"},
            "GIS Explorer: packaged GIS layers validated read-only",
        )
        check(
            set(status_frame["CRS"]) == {"EPSG:4326"},
            "GIS Explorer: all validated layers are EPSG:4326",
        )
    else:
        check(
            "GIS Python packages are not available" in gis_text,
            "GIS Explorer: missing dependency handled with explicit empty state",
        )

    model_eval = page_apps["Model Evaluation"]
    model_text = markdown_text(model_eval)
    check(
        len(model_eval.dataframe) >= 4 and not model_eval.caption, "Model Evaluation: results without captions",
    )
    check(
        "Direct session differences" in model_text,
        "Model Evaluation: direct session section shown",
    )
    check(len(model_eval.tabs) == 3, "Model Evaluation: three tabs render")

    methods = run_page("views/6_Reports_Methods.py", "Reports & Methods")
    methods_text = markdown_text(methods)
    check(
        "Authoritative units" in methods_text
        and "land surface temperature in °C, not air temperature" in methods_text,
        "Reports & Methods: authoritative units display",
    )
    check(
        "Ollama LLM narratives are disabled" in methods_text,
        "Reports & Methods: deterministic-only LLM policy displayed",
    )
    check(
        "Session result downloads" in methods_text,
        "Reports & Methods: session downloads shown",
    )
    check(len(methods.tabs) == 4, "Reports & Methods: four tabs render")
    unit_frames = [
        frame.value for frame in methods.dataframe
        if "Authoritative unit" in getattr(frame.value, "columns", [])
    ]
    check(len(unit_frames) == 1, "Reports & Methods: unit registry table present")
    if unit_frames:
        unit_text = unit_frames[0].to_string()
        check(
            "GHSL population count per 100 m cell" in unit_text
            and "Built surface area in m² per 100 m cell" in unit_text
            and "Unitless reflectance fraction" in unit_text,
            "Reports & Methods: unit table carries authoritative GHSL and albedo units",
        )

    print("\nLegacy compatibility routes")
    for filename, label in LEGACY_ROUTES:
        legacy_app = AppTest.from_file(
            str(ROOT / "dashboard" / filename), default_timeout=180
        )
        legacy_app.run()
        check(not legacy_app.exception, f"Legacy {filename}: no uncaught exception")
        check(len(legacy_app.error) == 0, f"Legacy {filename}: no error banners")
        check(
            label in markdown_text(legacy_app),
            f"Legacy {filename}: renders canonical {label} content",
        )

    # --- interactive checks -------------------------------------------------
    print("\nInteractions")

    explorer = AppTest.from_file(
        str(ROOT / "dashboard" / "views" / "1_City_Explorer.py"), default_timeout=180
    )
    explorer.run()
    explorer.selectbox[0].set_value("London").run()
    check(not explorer.exception, "City Explorer: London selection renders")
    check(
        any("cloud contamination" in block.value for block in explorer.markdown),
        "City Explorer: London context note is shown",
    )
    explorer.radio[0].set_value("Random-split model").run()
    check(not explorer.exception, "City Explorer: random-split SHAP renders")
    explorer.selectbox[0].set_value("Riyadh").run()
    explorer.text_input[0].set_value("bang").run()
    check(
        not explorer.exception
        and len(explorer.selectbox[0].options) == 1
        and explorer.selectbox[0].value == "Bangkok",
        "City Explorer: city search filters the selector to Bangkok",
    )
    reset_button = next(button for button in explorer.button if button.label == "Reset selection")
    reset_button.click().run()
    check(
        not explorer.exception
        and explorer.selectbox[0].value == "Riyadh"
        and explorer.text_input[0].value == ""
        and len(explorer.selectbox[0].options) == 30,
        "City Explorer: reset clears search and returns to the default city",
    )
    predict_button = next(
        button for button in explorer.button if button.label.startswith("Predict Land Surface Temperature")
    )
    predict_button.click().run()
    explorer_after_predict = markdown_text(explorer)
    check(
        not explorer.exception
        and explorer_after_predict.count("Predicted Land Surface Temperature (LST)") >= 2
        and any("Authoritative unit" in block.value.columns for block in explorer.dataframe)
        and "xgboost_group" in explorer_after_predict,
        "City Explorer: prediction and units render",
    )
    check(
        "Observed mean LST (city-level reference)" in explorer_after_predict
        and len(explorer.number_input) == 7,
        "City Explorer: observed and predicted values are shown separately",
    )

    performance = AppTest.from_file(
        str(ROOT / "dashboard" / "views" / "5_Model_Evaluation.py"), default_timeout=180
    )
    performance.run()
    check(not performance.exception, "Model Evaluation: three tabs render")
    check(len(performance.dataframe) >= 4, "Model Evaluation: metric tables present")

    drivers = AppTest.from_file(
        str(ROOT / "dashboard" / "views" / "2_AI_Explainability.py"), default_timeout=240
    )
    drivers.run()
    generate_button = next(
        button for button in drivers.button if button.label == "Generate explanation"
    )
    generate_button.click().run()
    drivers_dynamic_text = markdown_text(drivers)
    check(
        not drivers.exception
        and "Prediction summary" in drivers_dynamic_text
        and "Dynamic SHAP contributions" in drivers_dynamic_text
        and "Feature details (all seven predictors)" in drivers_dynamic_text
        and "City insights" in drivers_dynamic_text
        and "Baseline and reconciliation" in drivers_dynamic_text
        and "Selected transfer model used: yes" in drivers_dynamic_text,
        "AI Explainability: dynamic SHAP + deterministic insights render for default Riyadh/xgboost_group",
    )
    drivers.radio[0].set_value("Random-split model (all 30 cities)").run()
    check(not drivers.exception, "AI Explainability: random-split model renders")
    drivers.toggle[0].set_value(True).run()
    check(not drivers.exception, "AI Explainability: disagreement filter renders")
    disagreements = drivers.dataframe[0].value
    check(len(disagreements) == 4, "AI Explainability: exactly four disagreement cities")

    comparison = AppTest.from_file(
        str(ROOT / "dashboard" / "views" / "3_City_Comparison.py"), default_timeout=240
    )
    comparison.run()
    next(button for button in comparison.button if button.key == "cmp_generate").click().run()
    comparison_text = markdown_text(comparison)
    comparison_result = comparison.session_state["cmp_result"]
    check(
        not comparison.exception
        and comparison_result["model"] == "xgboost_group"
        and comparison_result["requested_cities"] == ["Riyadh", "London", "Tokyo"]
        and comparison_result["summary"]["all_complete"]
        and comparison_result["summary"]["complete_cities"] == 3
        and all(len(city["feature_contributions"]) == 7 for city in comparison_result["cities"])
        and len(comparison.get("arrow_vega_lite_chart")) == 9
        and len(comparison.dataframe) >= 20,
        "City Comparison: default 3-city xgboost_group comparison validates predictions, SHAP, insights, charts and tables",
    )
    check(
        comparison_result["disclosures"]["ollama_enabled"] is False
        and comparison_result["disclosures"]["shap_non_causal_caveat"] == svc_provenance.SHAP_NON_CAUSAL_CAVEAT
        and "Environmental predictor comparison" in comparison_text,
        "City Comparison: deterministic output, SHAP caveat and predictor charts",
    )
    check(
        set(comparison.session_state["cmp_exports"].keys())
        == {
            "comparison_summary_csv",
            "predictor_comparison_csv",
            "shap_comparison_csv",
            "insights_json",
            "comparison_report_json",
        }
        and len(comparison.get("download_button")) == 5,
        "City Comparison: five in-memory export downloads available after generation",
    )
    comparison.multiselect[0].set_value(["Riyadh", "London"]).run()
    check(
        not comparison.exception
        and "cmp_result" not in comparison.session_state
        and "cmp_exports" not in comparison.session_state
        and len(comparison.dataframe) == 0
        and len(comparison.get("arrow_vega_lite_chart")) == 0,
        "City Comparison: city selection change clears stale stored results and exports",
    )
    next(button for button in comparison.button if button.key == "cmp_generate").click().run()
    comparison_two = comparison.session_state["cmp_result"]
    check(
        not comparison.exception
        and comparison_two["requested_cities"] == ["Riyadh", "London"]
        and comparison_two["summary"]["complete_cities"] == 2
        and len(comparison.get("arrow_vega_lite_chart")) == 9,
        "City Comparison: regenerated two-city comparison validates",
    )
    comparison.selectbox(key="cmp_model").set_value("dummy_random").run()
    check(
        not comparison.exception
        and "cmp_result" not in comparison.session_state
        and "cmp_exports" not in comparison.session_state,
        "City Comparison: model change clears stale stored results and exports",
    )
    next(button for button in comparison.button if button.key == "cmp_generate").click().run()
    comparison_dummy = comparison.session_state["cmp_result"]
    comparison_dummy_text = markdown_text(comparison)
    check(
        not comparison.exception
        and all(city["status"] == "prediction_only" for city in comparison_dummy["cities"])
        and all(city["predicted_lst_c"] is not None for city in comparison_dummy["cities"])
        and all(city["feature_contributions"] == [] for city in comparison_dummy["cities"])
        and all(
            any(error.get("type") == "unsupported_model_error" for error in city["errors"])
            for city in comparison_dummy["cities"]
        )
        and "unsupported_model_error" in comparison_dummy_text
        and "dummy_random is a saved mean baseline and is not explainable by SHAP" in comparison_dummy_text
        and len(comparison.session_state["cmp_exports"]["shap_comparison_csv"]["data"].splitlines()) == 1,
        "City Comparison: dummy_random shows validated predictions separately from structured SHAP failure with no invented SHAP",
    )
    next(button for button in comparison.button if button.label == "Reset selection").click().run()
    check(
        not comparison.exception
        and comparison.multiselect[0].value == ["Riyadh", "London", "Tokyo"]
        and comparison.selectbox(key="cmp_model").value == "xgboost_group"
        and all(toggle.value is True for toggle in comparison.toggle)
        and "cmp_result" not in comparison.session_state
        and "cmp_exports" not in comparison.session_state,
        "City Comparison: reset restores default cities/model/toggles and clears stored results",
    )

    geospatial = AppTest.from_file(
        str(ROOT / "dashboard" / "views" / "4_GIS_Explorer.py"), default_timeout=180
    )
    geospatial.run()
    for layer in ["Prediction bias (°C)", "Dominant SHAP driver"]:
        geospatial.radio[0].set_value(layer).run()
        check(not geospatial.exception, f"GIS Explorer: '{layer}' layer renders")

    methods = AppTest.from_file(
        str(ROOT / "dashboard" / "views" / "6_Reports_Methods.py"), default_timeout=180
    )
    methods.run()
    check(not methods.exception, "Reports & Methods: four tabs render without exception")
    check(len(methods.dataframe) >= 2, "Reports & Methods: cleaning and evaluation tables present")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed:")
        for failure in FAILURES:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("All dashboard checks passed.")


if __name__ == "__main__":
    main()
