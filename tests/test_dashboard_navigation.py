"""Phase 10.5B foundation tests: navigation, seven canonical pages, legacy
compatibility routes, reusable UI states and preserved Phase 9 interactions.

Run from the project root with the project virtual environment:

    python -m unittest tests.test_dashboard_navigation -v

Everything is read-only.  Pages are exercised through Streamlit's official
``AppTest`` harness, the same approach used by ``dashboard/check_dashboard.py``.
"""

from __future__ import annotations

import html
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from dashboard.services import config as svc_config  # noqa: E402
from dashboard.services import provenance as svc_provenance  # noqa: E402
from dashboard.services import units as svc_units  # noqa: E402

DASHBOARD = ROOT / "dashboard"

EXPECTED_TITLES = [
    "Overview",
    "City Explorer",
    "AI Explainability",
    "City Comparison",
    "GIS Explorer",
    "Model Evaluation",
]

LEGACY_ROUTES = [
    ("views/2_Model_Performance.py", "views/5_Model_Evaluation.py", "Model Evaluation"),
    ("views/3_Drivers_SHAP.py", "views/2_AI_Explainability.py", "AI Explainability"),
    ("views/4_Geospatial.py", "views/4_GIS_Explorer.py", "GIS Explorer"),
    ("views/5_Methods_Limits.py", "views/6_Reports_Methods.py", "Reports & Methods"),
]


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


class NavigationSourceTests(unittest.TestCase):
    def test_registry_matches_canonical_six_pages(self) -> None:
        pages = svc_config.navigation_pages()
        self.assertEqual([page.title for page in pages], EXPECTED_TITLES)
        self.assertEqual(
            [page.file for page in pages],
            [
                "views/0_Overview.py",
                "views/1_City_Explorer.py",
                "views/2_AI_Explainability.py",
                "views/3_City_Comparison.py",
                "views/4_GIS_Explorer.py",
                "views/5_Model_Evaluation.py",
            ],
        )
        self.assertEqual([page.key for page in pages if page.default], ["overview"])
        self.assertEqual([page.key for page in pages if page.foundation_placeholder], [])
        self.assertEqual(svc_config.PAGE_TITLES, tuple(EXPECTED_TITLES))
        for page in pages:
            self.assertTrue((DASHBOARD / page.file).is_file(), page.file)
            self.assertFalse(page.file.startswith("pages/"), "Streamlit auto-discovery directory must not exist")

        # No legacy views auto-discovery directory competes with st.navigation.
        self.assertFalse((DASHBOARD / "pages").exists())
        view_files = sorted(path.name for path in (DASHBOARD / "views").glob("*.py"))
        self.assertEqual(
            view_files,
            sorted(
                [
                    "0_Overview.py",
                    "1_City_Explorer.py",
                    "2_AI_Explainability.py",
                    "3_City_Comparison.py",
                    "4_GIS_Explorer.py",
                    "5_Model_Evaluation.py",
                    "6_Reports_Methods.py",
                    "2_Model_Performance.py",
                    "3_Drivers_SHAP.py",
                    "4_Geospatial.py",
                    "5_Methods_Limits.py",
                ]
            ),
        )

    def test_entrypoint_uses_navigation_registry(self) -> None:
        text = (DASHBOARD / "app.py").read_text(encoding="utf-8")
        self.assertIn("st.set_page_config", text)
        self.assertIn("st.Page", text)
        self.assertIn("st.navigation", text)
        self.assertIn("navigation_pages", text)
        self.assertIn('position="sidebar"', text)
        self.assertEqual(text.count("st.set_page_config("), 1)

    def test_set_page_config_only_in_entrypoint(self) -> None:
        offenders = []
        for path in [
            *DASHBOARD.glob("views/*.py"),
            *DASHBOARD.glob("components/*.py"),
            *DASHBOARD.glob("services/*.py"),
            DASHBOARD / "check_dashboard.py",
        ]:
            if "set_page_config" in path.read_text(encoding="utf-8"):
                offenders.append(path.name)
        self.assertEqual(offenders, [], "st.set_page_config must live only in dashboard/app.py")

    def test_legacy_routes_are_thin_shims_without_duplicate_content(self) -> None:
        for legacy, canonical, label in LEGACY_ROUTES:
            with self.subTest(legacy=legacy):
                text = (DASHBOARD / legacy).read_text(encoding="utf-8")
                self.assertIn("runpy.run_path", text)
                self.assertIn(Path(canonical).name, text)
                self.assertNotIn("st.set_page_config", text)
                for duplicate_marker in ("st.tabs(", "st.dataframe(", "st.altair_chart(", "st.pydeck_chart("):
                    self.assertNotIn(duplicate_marker, text)
                non_comment_lines = [
                    line for line in text.splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
                self.assertLess(len(non_comment_lines), 30, f"{legacy} looks like a full page, not a shim")

    def test_no_plotly_or_llm_imports_in_dashboard(self) -> None:
        import ast

        forbidden_roots = {"plotly", "ollama", "langchain", "openai", "anthropic"}
        for path in DASHBOARD.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0].lower() for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    roots = [(node.module or "").split(".")[0].lower()]
                else:
                    continue
                for root_module in roots:
                    self.assertNotIn(
                        root_module,
                        forbidden_roots,
                        f"{path.relative_to(DASHBOARD)}:{node.lineno} imports {root_module}",
                    )

    def test_theme_config_exists(self) -> None:
        theme = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('base = "light"', theme)
        self.assertIn('primaryColor = "#0f766e"', theme)
        self.assertIn('backgroundColor = "#f4f6f8"', theme)
        self.assertIn('textColor = "#0f172a"', theme)
        self.assertNotIn("plotly", theme.lower())


class RenderedPagesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entry = run_app(DASHBOARD / "app.py")
        cls.apps: dict[str, AppTest] = {}
        for page in svc_config.navigation_pages():
            app = run_app(DASHBOARD / page.file)
            cls.apps[page.title] = app
        cls.legacy_apps: dict[str, AppTest] = {}
        for legacy, _canonical, label in LEGACY_ROUTES:
            cls.legacy_apps[legacy] = run_app(DASHBOARD / legacy)

    def test_entrypoint_loads_without_exception(self) -> None:
        self.assertFalse(self.entry.exception, [e.value for e in self.entry.exception])
        self.assertEqual(len(self.entry.error), 0)

    def test_all_six_pages_render_without_errors(self) -> None:
        self.assertEqual(len(self.apps), 6)
        for title, app in self.apps.items():
            with self.subTest(page=title):
                self.assertFalse(app.exception, [e.value for e in app.exception])
                self.assertEqual(len(app.error), 0, [e.value for e in app.error])
                text = markdown_text(app)
                self.assertIn("Urban Heat AI" if title == "Overview" else title, text)
                self.assertNotIn("about this study", text.lower())
                self.assertFalse(any("about this study" in x.label.lower() for x in app.expander))
                self.assertNotIn("Reports & Methods", [x.label for x in app.get("page_link")])
                self.assertNotIn("Reports & Methods", EXPECTED_TITLES)

    def test_overview_foundation_content(self) -> None:
        app = self.apps["Overview"]
        text = markdown_text(app)
        self.assertIn("Urban Heat AI", text)
        self.assertIn("City centroids only", text)
        self.assertIn("30-city thermal map", text)
        self.assertEqual(len(app.get("deck_gl_json_chart")), 1)
        self.assertIn("GroupKFold", text)
        self.assertEqual(len(app.get("arrow_vega_lite_chart")), 3)
        self.assertEqual(len(app.dataframe), 1)
        self.assertTrue(len(app.markdown) > 10)

    def test_city_explorer_foundation_content(self) -> None:
        app = self.apps["City Explorer"]
        text = markdown_text(app)
        self.assertIn("Predict Land Surface Temperature", text)
        self.assertTrue(
            any(
                button.label.startswith("Predict Land Surface Temperature")
                for button in app.button
            ),
            "City Explorer must expose the direct-prediction submit control",
        )
        self.assertNotIn("Prediction Limits", text)
        self.assertFalse(app.caption)
        self.assertNotIn("source: dynamic shap", text)
        self.assertGreaterEqual(len(app.dataframe), 2)
        self.assertEqual(len(app.selectbox), 2)
        self.assertEqual(len(app.radio), 1)
        self.assertEqual(len(app.number_input), 7)
        self.assertEqual(len(app.text_input), 1)

    def test_ai_explainability_foundation_content(self) -> None:
        app = self.apps["AI Explainability"]
        text = markdown_text(app)
        self.assertIn("Direction is the sign of the city-mean SHAP.", text)
        captions = [image.caption for block in app.get("imgs") for image in block.proto.imgs]
        self.assertIn("Moscow: largest error among the six held-out cities", captions)
        self.assertIn("London: a data-quality outlier", captions)
        self.assertIn("Dynamic explanation for one city", text)
        self.assertIn("SHAP archive", text)
        self.assertFalse(app.caption)
        self.assertNotIn("Planned for a later phase", text)
        self.assertTrue(any(button.label == "Generate explanation" for button in app.button))
        self.assertEqual(len(app.selectbox[1].options), 5)
        self.assertEqual(app.selectbox[1].value, "xgboost_group")
        self.assertFalse(app.exception)

    def test_city_comparison_is_functional_not_placeholder(self) -> None:
        app = self.apps["City Comparison"]
        text = markdown_text(app)
        self.assertIn("Select cities and one saved model", text)
        self.assertNotIn("cmp_result", app.session_state)
        self.assertFalse(app.caption)
        self.assertNotIn("Planned for a later phase", text)
        self.assertNotIn("scheduled for a later phase", text)
        self.assertEqual(len(app.multiselect), 1)
        self.assertEqual(app.multiselect[0].value, ["Riyadh", "London", "Tokyo"])
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(len(app.selectbox[0].options), 5)
        self.assertEqual(app.selectbox[0].value, "xgboost_group")
        self.assertEqual(len(app.toggle), 3)
        self.assertEqual(
            len(app.dataframe), 0, "City Comparison must not fabricate comparison tables before generation"
        )
        self.assertTrue(any(b.key == "cmp_generate" for b in app.button))

    def test_gis_explorer_foundation_content(self) -> None:
        app = self.apps["GIS Explorer"]
        text = markdown_text(app)
        self.assertIn("Spatial diagnostics", text)
        self.assertIn("Read-only layer validation", text)
        self.assertFalse(app.caption)
        self.assertNotIn("urban_heat_phase8.qgz", text)
        self.assertIn("Moran's I", text)
        self.assertIn("exploratory", text.lower())
        self.assertIn("Published maps", text)
        radio = app.radio[0]
        for option in ("Mean LST (°C)", "Prediction bias (°C)", "Within-city RMSE (°C)", "Dominant SHAP driver"):
            self.assertIn(option, list(radio.options))
        self.assertIn("Prediction bias (°C)", list(radio.options))
        self.assertIn("Dominant SHAP driver", list(radio.options))

        status_frames = [
            block.value
            for block in app.dataframe
            if "Status" in getattr(block.value, "columns", [])
        ]
        if status_frames:
            frame = status_frames[0]
            self.assertGreaterEqual(len(frame), 5)
            self.assertEqual(set(frame["Status"]), {"Validated"})
            self.assertEqual(set(frame["CRS"]), {"EPSG:4326"})
            for layer in ("city_master", "city_predictions", "city_spatial_analysis", "city_ml_integration", "countries_basemap"):
                self.assertTrue(frame["Source"].str.contains(layer).any(), layer)
        else:
            self.assertIn("GIS Python packages are not available", text)

    def test_model_evaluation_foundation_content(self) -> None:
        app = self.apps["Model Evaluation"]
        text = markdown_text(app)
        self.assertFalse(app.caption)
        self.assertIn("Direct session differences", text)
        self.assertNotIn("Planned for a later phase", text)
        self.assertIn("GroupKFold", text)
        self.assertIn("°C", text)
        self.assertFalse(any(im.caption for group in app.get("imgs") for im in group.proto.imgs))
        self.assertEqual(len(app.tabs), 3)
        self.assertGreaterEqual(len(app.dataframe), 4)

    def test_reports_methods_foundation_content(self) -> None:
        app = run_app(DASHBOARD / "views" / "6_Reports_Methods.py")
        text = markdown_text(app)
        self.assertIn("Authoritative units", text)
        self.assertIn("land surface temperature in °C, not air temperature", text)
        self.assertIn("ghsl population count per 100 m cell", text.lower())
        self.assertIn("built surface area in m", text.lower())
        self.assertIn("per 100 m cell", text.lower())
        self.assertIn("Ollama LLM narratives are disabled", text)
        self.assertIn("Session result downloads", text)
        self.assertNotIn("Planned for a later phase", text)
        self.assertIn("24 in-sample", text)
        self.assertIn("6 unseen", text)
        self.assertIn("No risk classes", text)
        self.assertIn("No causal claims", text)
        self.assertEqual(len(app.tabs), 4)
        self.assertGreaterEqual(len(app.dataframe), 3)

        unit_frames = [
            block.value
            for block in app.dataframe
            if "Authoritative unit" in getattr(block.value, "columns", [])
        ]
        self.assertEqual(len(unit_frames), 1)
        unit_frame = unit_frames[0]
        self.assertEqual(len(unit_frame), 8)
        unit_rows = {row["Field"]: row["Authoritative unit"] for _, row in unit_frame.iterrows()}
        self.assertEqual(unit_rows["LST"], "°C")
        self.assertEqual(unit_rows["NDVI"], "Unitless")
        self.assertEqual(unit_rows["NDBI"], "Unitless")
        self.assertEqual(unit_rows["MNDWI"], "Unitless")
        self.assertEqual(unit_rows["Albedo"], "Unitless reflectance fraction")
        self.assertEqual(unit_rows["DEM"], "Metres")
        self.assertEqual(unit_rows["Pop_Density"], "GHSL population count per 100 m cell")
        self.assertEqual(unit_rows["Built_Fraction"], "Built surface area in m² per 100 m cell")

        provenance_frames = [
            block.value
            for block in app.dataframe
            if "Source type" in getattr(block.value, "columns", [])
        ]
        self.assertEqual(len(provenance_frames), 1)
        source_types = set(provenance_frames[0]["Source type"])
        for expected in (
            "observed",
            "direct_prediction",
            "oof_prediction",
            "saved_metric",
            "static_shap",
            "dynamic_shap",
            "deterministic_ai_explanation",
            "reference_cohort",
            "gis_value",
        ):
            self.assertIn(expected, source_types)
        # The direct / OOF provenance lines render separately with their source types.
        self.assertIn("source: direct prediction", text)
        self.assertIn("source: oof prediction", text)
        self.assertIn("never be mixed", text)

    def test_legacy_routes_render_canonical_content(self) -> None:
        for legacy, _canonical, label in LEGACY_ROUTES:
            with self.subTest(legacy=legacy):
                app = self.legacy_apps[legacy]
                self.assertFalse(app.exception, [e.value for e in app.exception])
                self.assertEqual(len(app.error), 0)
                text = markdown_text(app)
                self.assertIn(label, text)
                if label != "Reports & Methods":
                    self.assertNotIn("About this study", text)

    def test_legacy_gis_route_renders_layers(self) -> None:
        app = self.legacy_apps["views/4_Geospatial.py"]
        options = list(app.radio[0].options)
        self.assertIn("Prediction bias (°C)", options)
        self.assertIn("Dominant SHAP driver", options)
        self.assertEqual(markdown_text(app).count("GIS Explorer"), 1)


class InteractionTests(unittest.TestCase):
    def test_city_explorer_london_and_random_split(self) -> None:
        app = run_app(DASHBOARD / "views" / "1_City_Explorer.py")
        self.assertFalse(app.exception)
        selectbox = app.selectbox[0]
        self.assertEqual(len(list(selectbox.options)), 30)
        self.assertEqual(selectbox.value, "Riyadh")
        selectbox.set_value("London").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        text = markdown_text(app)
        self.assertIn("cloud contamination", text)
        self.assertIn("London", text)
        self.assertTrue("Seen city" in text or "Unseen city" in text, "city KPI must state seen/unseen status")
        app.radio[0].set_value("Random-split model").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(app.radio[0].value, "Random-split model")
        self.assertGreaterEqual(len(app.get("arrow_vega_lite_chart")), 2)

    def test_ai_explainability_model_toggle_and_disagreement_filter(self) -> None:
        app = run_app(DASHBOARD / "views" / "2_AI_Explainability.py")
        self.assertFalse(app.exception)
        app.radio[0].set_value("Random-split model (all 30 cities)").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertIn("Random-split", markdown_text(app))
        all_rows = app.dataframe[0].value
        self.assertEqual(len(all_rows), 30)
        app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        disagreements = app.dataframe[0].value
        self.assertEqual(len(disagreements), 4)
        self.assertEqual(set(disagreements["Agreement"].astype(str)), {"False"})
        self.assertEqual(disagreements["City"].nunique(), 4)

    def test_model_evaluation_tabs_and_tables(self) -> None:
        app = run_app(DASHBOARD / "views" / "5_Model_Evaluation.py")
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 3)
        self.assertGreaterEqual(len(app.dataframe), 4)
        labels = [tab.label for tab in app.tabs]
        self.assertEqual(labels, ["Random 80/20", "Unseen cities (GroupKFold)", "City-level errors"])

    def test_albedo_layout_uses_albedo_points(self):
        app = run_app(DASHBOARD / "views" / "4_GIS_Explorer.py")
        selector = next(w for w in app.selectbox if w.label == "Published layout")
        selector.set_value("Urban_Heat_Albedo_Map").run()
        self.assertFalse(app.exception)
        import json
        points = json.loads(app.get("deck_gl_json_chart")[-1].proto.json)["layers"][-1]["data"]
        self.assertEqual(len(points), 30)
        self.assertEqual({p["layer"] for p in points}, {"Mean albedo (0-1)"})
        self.assertEqual(next(p["value"] for p in points if p["city"] == "Bangkok"), "0.188")

    def test_gis_explorer_all_layer_options(self) -> None:
        app = run_app(DASHBOARD / "views" / "4_GIS_Explorer.py")
        self.assertFalse(app.exception)
        options = list(app.radio[0].options)
        self.assertEqual(
            options,
            [
                "Mean LST (°C)",
                "LST anomaly (°C)",
                "Prediction bias (°C)",
                "Within-city RMSE (°C)",
                "GroupKFold OOF prediction (°C)",
                "NDVI (unitless)", "NDBI (unitless)", "MNDWI (unitless)",
                "Albedo (unitless)", "DEM (m)",
                "GHSL population (count per 100 m cell)",
                "GHSL built surface (m² per 100 m cell)",
                "Dominant SHAP driver",
            ],
        )
        for option in options:
            with self.subTest(layer=option):
                app.radio[0].set_value(option).run()
                self.assertFalse(app.exception, [e.value for e in app.exception])
                self.assertEqual(len(app.error), 0)
                self.assertEqual(len(app.get("deck_gl_json_chart")), 2)
                self.assertEqual([tab.label for tab in app.tabs], ["Interactive cities", "Layout"])
                self.assertFalse(any(b.label == "Refresh from QGIS" for b in app.button))

    def test_reports_methods_tabs_and_frames(self) -> None:
        app = run_app(DASHBOARD / "views" / "6_Reports_Methods.py")
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Pipeline", "Evaluation design", "Limitations", "Reproduce"],
        )
        self.assertGreaterEqual(len(app.dataframe), 2)

    def test_city_comparison_initial_state_has_functional_widgets_no_results(self) -> None:
        app = run_app(DASHBOARD / "views" / "3_City_Comparison.py")
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 0)
        self.assertEqual(len(app.radio), 0)
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(len(app.multiselect), 1)
        self.assertEqual(app.multiselect[0].value, ["Riyadh", "London", "Tokyo"])
        self.assertEqual(len(app.toggle), 3)
        self.assertEqual(len(app.get("arrow_vega_lite_chart")), 0)


class UiHelperStateTests(unittest.TestCase):
    def test_reusable_ui_helpers_render_and_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_figure = (Path(tmp) / "missing_figure.png").as_posix()
            script = f"""
import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, {str(ROOT)!r})
from dashboard.components import ui

ui.setup_page("Synthetic")
ui.page_header("Synthetic <Title>", "Subtitle & scope")
ui.hero("Hero title", "Hero subtitle", chips=["chip one", "chip <two>"], eyebrow="Eyebrow")
ui.section("Section title", "Section caption")
ui.kpis([
    {{"label": "A & B", "value": "<1>", "note": "note & more", "tone": "teal"}},
    {{"label": "Second", "value": "2 °C", "note": "note"}},
])
ui.metric_card("Single card", "42", "unitless")
ui.note("Plain note <b>safe</b>")
ui.note("Teal note", teal=True)
ui.caption("Caption line")
ui.status_badge("Validated", "green")
ui.empty_state("Empty <x>", "No data <script>alert(1)</script>", "Hint text")
ui.error_state("Synthetic error", "Something failed", ["detail <one>", "detail two"])
ui.loading_state("Loading synthetic data")
ui.placeholder_card(
    "Planned feature",
    "Will arrive later",
    bullets=["bullet <a>", "bullet two"],
    footnotes=["footnote text"],
)
with ui.chart_container("Chart card", "Card caption"):
    st.write("Chart body")
ui.provenance_block("lst_mean")
ui.provenance_block("not_a_registered_key")
ui.figure(Path({missing_figure!r}), "Missing figure")
ui.color_legend("low", "high", ["#000", "#fff"])
ui.chip_legend([("Driver A", "#123456"), ("Driver B", "#654321")])
ui.footer()
"""
            app = AppTest.from_string(script, default_timeout=90)
            app.run()
            self.assertFalse(app.exception, [e.value for e in app.exception])
            self.assertEqual(len(app.error), 0)
            raw = "\n".join(str(block.value) for block in app.markdown)
            text = html.unescape(raw)

            self.assertIn("Synthetic &lt;Title&gt;", raw)
            self.assertIn("Synthetic <Title>", text)
            self.assertIn("Subtitle &amp; scope", raw)
            self.assertIn("Hero title", text)
            self.assertIn("chip one", text)
            self.assertIn("Eyebrow", text)
            self.assertIn("Section caption", text)
            self.assertIn("A &amp; B", raw)
            self.assertIn("&lt;1&gt;", raw)
            self.assertIn("42", text)
            self.assertIn("Single card", text)
            self.assertIn("Teal note", text)
            self.assertIn("Caption line", text)
            self.assertIn("Validated", text)
            self.assertIn("uh-badge green", raw)
            self.assertIn("Empty &lt;x&gt;", raw)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", raw)
            self.assertNotIn("<script>alert(1)</script>", raw)
            self.assertIn("uh-state empty", raw)
            self.assertIn("Synthetic error", text)
            self.assertIn("uh-state error", raw)
            self.assertIn("detail &lt;one&gt;", raw)
            self.assertIn("Loading synthetic data", text)
            self.assertIn("uh-state loading", raw)
            self.assertIn("Planned feature", text)
            self.assertIn("Planned for a later phase", text)
            self.assertIn("uh-state placeholder", raw)
            self.assertIn("bullet &lt;a&gt;", raw)
            self.assertIn("footnote text", text)
            self.assertIn("Chart card", text)
            self.assertIn("Chart body", text)
            self.assertIn("Card caption", text)
            self.assertIn("uh-chart-title", raw)
            self.assertIn("Provenance:", text)
            self.assertIn("source: observed", text)
            self.assertIn("not_a_registered_key", text)
            self.assertIn("unregistered key", text)
            self.assertIn("Figure not available", text)
            self.assertIn("missing_figure.png", text)
            self.assertIn("uh-legend", raw)
            self.assertIn("Driver A", text)
            self.assertIn("Phase 10.5B", text)
            self.assertIn("Ollama disabled", text)
            self.assertIn("land surface temperature", text.lower())

    def test_provenance_block_accepts_objects_and_dicts(self) -> None:
        from dashboard.components import ui

        rendered: list[str] = []
        original = ui.st.markdown

        def fake_markdown(body, *args, **kwargs):  # noqa: ANN001
            rendered.append(str(body))

        ui.st.markdown = fake_markdown
        try:
            ui.provenance_block(svc_provenance.get_provenance("direct_xgboost_group_citymean_c"))
            ui.provenance_block(svc_provenance.get_provenance("oof_pred_mean_c").to_dict())
            ui.provenance_block("definitely_missing_key")
            ui.provenance_block(12345)
        finally:
            ui.st.markdown = original
        self.assertEqual(len(rendered), 4)
        self.assertIn("source: direct prediction", rendered[0])
        self.assertIn("direct_xgboost_group_citymean_c", rendered[0])
        self.assertIn("never be mixed", rendered[0])
        self.assertIn("source: oof prediction", rendered[1])
        self.assertNotEqual(rendered[0], rendered[1])
        self.assertIn("unregistered key", rendered[2])
        self.assertIn("definitely_missing_key", rendered[2])
        self.assertIn("not available", rendered[3])

    def test_ui_figure_and_legend_helpers(self) -> None:
        from dashboard.components import ui

        rendered: list[str] = []
        images: list[str] = []
        original_md, original_image = ui.st.markdown, ui.st.image
        ui.st.markdown = lambda body, *a, **k: rendered.append(str(body))
        ui.st.image = lambda image, *a, **k: images.append(str(image))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                missing = Path(tmp) / "nope.png"
                ui.figure(missing, "Missing caption")
                self.assertTrue(rendered and "Figure not available" in rendered[-1])
                self.assertIn("nope.png", rendered[-1])
                present = Path(tmp) / "figure.png"
                present.write_bytes(b"not-a-real-image")
                ui.figure(present, "Present caption")
                self.assertEqual(images, [str(present)])
            ui.color_legend("low", "high", ["#111", "#eee"])
            self.assertIn("uh-legend", rendered[-1])
            self.assertIn("#111", rendered[-1])
            ui.chip_legend([("A", "#123456"), ("B", "#abcdef")])
            self.assertIn("uh-swatch", rendered[-1])
            self.assertIn("A", rendered[-1])
        finally:
            ui.st.markdown = original_md
            ui.st.image = original_image


if __name__ == "__main__":
    unittest.main(verbosity=2)
