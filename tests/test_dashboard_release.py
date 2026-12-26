import csv
import json
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest
from dashboard.components.release import direct_table, session_files

ROOT = Path(__file__).resolve().parents[1]


def page(name):
    return AppTest.from_file(str(ROOT / "dashboard/views" / (name + ".py")), default_timeout=150)


class ReleaseTests(unittest.TestCase):
    def test_offline_map(self):
        app = page("4_GIS_Explorer").run()
        for mode, count in [("Local country outlines", 2), ("Points only", 1)]:
            app.selectbox[0].set_value(mode).run()
            self.assertFalse(app.exception)
            spec = json.loads(app.get("deck_gl_json_chart")[0].proto.json)
            self.assertNotIn("cartocdn", json.dumps(spec))
            self.assertEqual(spec["mapStyle"]["sources"], {})
            self.assertEqual(len(spec["layers"]), count)
            self.assertEqual(len(spec["layers"][-1]["data"]), 30)

    def test_gallery(self):
        layouts = list((ROOT / "outputs/maps").glob("Urban_Heat_*.png"))
        self.assertEqual(len(layouts), 12)
        for path in layouts:
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(path.with_suffix(".pdf").read_bytes().startswith(b"%PDF"))

    def test_session_exports(self):
        reports = page("6_Reports_Methods").run()
        initial = len(reports.get("download_button"))
        for view, action, key in [
            ("1_City_Explorer", "Predict Land Surface Temperature", "explorer_prediction_result"),
            ("2_AI_Explainability", "Generate explanation", "ai_explanation_result"),
        ]:
            app = page(view).run()
            next(b for b in app.button if b.label.startswith(action)).click().run()
            result = app.session_state[key]
            files = session_files(result)
            obj = json.loads(files["json"])
            row = next(csv.DictReader(files["csv"].decode().splitlines()))
            self.assertEqual(json.loads(row["envelope"]), obj["envelope"])
            self.assertTrue(obj["envelope"]["ok"])
            self.assertTrue(obj["envelope"]["provenance"])
            self.assertTrue(obj["units"] and obj["caveats"])
            self.assertFalse(obj["ollama_enabled"])
            reports.session_state[key] = result
        compare = page("3_City_Comparison").run()
        compare.button(key="cmp_generate").click().run()
        for key in ("cmp_result", "cmp_exports"):
            reports.session_state[key] = compare.session_state[key]
        reports.run()
        self.assertFalse(reports.exception)
        self.assertEqual(len(reports.get("download_button")), initial + 9)
        evaluation = page("5_Model_Evaluation")
        evaluation.session_state["cmp_result"] = compare.session_state["cmp_result"]
        evaluation.run()
        self.assertFalse(evaluation.exception)
        table = direct_table(compare.session_state["cmp_result"])
        self.assertTrue(any(d.value.equals(table) for d in evaluation.dataframe))
        self.assertEqual(len(table), 3)
        self.assertAlmostEqual(table.iloc[0, 4], table.iloc[0, 3] - table.iloc[0, 2])

    def test_partial_result(self):
        frame = direct_table({"model": "dummy_random", "cities": [{"city":"London", "observed_lst_c":0}]})
        self.assertTrue(frame.iloc[:, 4].isna().all())
