from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from skim import logger
from skim.api import condense
from skim.gui.file_dialog import pick_document
from skim.gui.parameter_help import HELP, TAU_OFF_NOTE, policy_help
from skim.gui.view_model import build_segments, group_heat, heat_values, unit_details
from skim.models import BudgetSpec, SelectionParams
from skim.store import ResultStore

from fake_embedder import FakeEmbeddingClient
from support import analyze_text, make_settings
from test_api import DOC

logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
logging.getLogger("streamlit").setLevel(logging.ERROR)

APP = Path(__file__).resolve().parent.parent / "skim" / "gui" / "app.py"


def _result(params: SelectionParams | None = None):
    logger.set_backend("silent")
    analysis = analyze_text(DOC)
    result = condense(analysis=analysis, settings=make_settings(), store=ResultStore(),
                      params=params or SelectionParams(budget=BudgetSpec(ratio=0.5), tau=0.5))
    logger.set_backend("console")
    return analysis, result


class ViewModelTest(unittest.TestCase):
    def test_heat_values(self) -> None:
        _analysis, result = _result()
        for mode in ("coverage", "relevance", "combined"):
            with self.subTest(mode=mode):
                values = [v for v in heat_values(result.units, mode) if v is not None]
                self.assertTrue(all(0 <= v <= 1 for v in values))
                self.assertEqual(max(values), 1.0)
        residual = heat_values(result.units, "residual")
        for unit, value in zip(result.units, residual):
            if unit.kept:
                self.assertIsNone(value)
            else:
                self.assertEqual(value, unit.residual)
        weighted = [v for v in heat_values(result.units, "residual", weighted_residual=True) if v is not None]
        self.assertEqual(max(weighted), 1.0)
        with self.assertRaises(ValueError):
            heat_values(result.units, "bogus")

    def test_degenerate_heat(self) -> None:
        self.assertEqual(heat_values([], "coverage"), [])
        _analysis, result = _result(SelectionParams(budget=BudgetSpec(min_coverage=1.0)))
        self.assertTrue(all(v is None for v in heat_values(result.units, "residual", weighted_residual=True)))
        self.assertEqual(group_heat([], result.units, weighted_residual=True), {})

    def test_group_heat(self) -> None:
        _analysis, result = _result()
        plain = group_heat(result.groups, result.units)
        self.assertEqual(plain, {g.id: g.residual_max for g in result.groups})
        weighted = group_heat(result.groups, result.units, weighted_residual=True)
        self.assertEqual(max(weighted.values()), 1.0)

    def test_segments_full_view(self) -> None:
        analysis, result = _result()
        segments = build_segments(DOC, analysis.document.spans, result, heatmap="coverage", condensed=False,
                                  selected=[0])
        self.assertEqual("".join(s["text"] for s in segments), DOC)
        units = [s for s in segments if s["kind"] == "unit"]
        self.assertEqual(len(units), len(result.units))
        self.assertTrue(units[0]["selected"])
        self.assertEqual([s["cut"] for s in units], [not u.kept for u in result.units])
        self.assertTrue(any(s["kind"] == "heading" for s in segments))

    def test_segments_condensed_view(self) -> None:
        analysis, result = _result()
        segments = build_segments(DOC, analysis.document.spans, result, heatmap="residual", condensed=True)
        self.assertEqual("".join(s["text"] for s in segments), result.text)
        markers = [s for s in segments if s["kind"] == "marker"]
        self.assertEqual([m["id"] for m in markers], [g.id for g in result.groups])
        self.assertEqual([m["heat"] for m in markers], [g.residual_max for g in result.groups])
        first = result.groups[0].id
        opened = build_segments(DOC, analysis.document.spans, result, heatmap=None, condensed=True, expanded=[first])
        self.assertEqual(opened[[s["kind"] for s in opened].index("collapse")]["id"], first)
        visible = "".join(s["text"] for s in opened if s["kind"] != "collapse")
        from skim.rendering import render
        self.assertEqual(visible, render(DOC, result.groups, {first}))
        self.assertTrue(all(s["heat"] is None for s in opened))

    def test_unit_details(self) -> None:
        _analysis, result = _result()
        cut = next(u for u in result.units if not u.kept and u.covered_by is not None)
        details = unit_details(DOC, result, cut.id)
        self.assertEqual(details.text, DOC[cut.start:cut.end])
        self.assertAlmostEqual(details.covered_similarity, 1 - cut.residual)
        kept = next(u for u in result.units if u.kept)
        self.assertIsNone(unit_details(DOC, result, kept.id).covered_by)


class ParameterHelpTest(unittest.TestCase):
    def test_every_key_used_by_the_app_exists(self) -> None:
        source = APP.read_text(encoding="utf-8")
        used = set(re.findall(r'HELP\["([a-z_]+)"\]', source))
        used |= {f"budget_{mode}" for mode in ("min_coverage", "ratio")}
        self.assertTrue(used)
        self.assertEqual(sorted(used - set(HELP)), [])
        self.assertEqual(sorted(set(HELP) - used), [])

    def test_texts(self) -> None:
        for key, text in HELP.items():
            with self.subTest(key=key):
                self.assertTrue(text.strip())
                self.assertNotIn("—", text)
        self.assertIn("front matter blocks", policy_help("front_matter"))
        self.assertNotIn("—", TAU_OFF_NOTE)


class FileDialogTest(unittest.TestCase):
    def test_paths(self) -> None:
        inside = str(Path.cwd() / "docs" / "a.md")
        with mock.patch("skim.gui.file_dialog.subprocess.run",
                        return_value=subprocess.CompletedProcess([], 0, stdout=inside + "\n")):
            self.assertEqual(pick_document(), str(Path("docs") / "a.md"))
        outside = str(Path(tempfile.gettempdir()).resolve().parent / "elsewhere.md")
        with mock.patch("skim.gui.file_dialog.subprocess.run",
                        return_value=subprocess.CompletedProcess([], 0, stdout=outside)):
            self.assertEqual(pick_document(), outside)
        with mock.patch("skim.gui.file_dialog.subprocess.run",
                        return_value=subprocess.CompletedProcess([], 0, stdout="")):
            self.assertIsNone(pick_document())
        with mock.patch("skim.gui.file_dialog.subprocess.run", side_effect=OSError("no display")):
            self.assertIsNone(pick_document())


class AppTest(unittest.TestCase):
    def setUp(self) -> None:
        from streamlit.testing.v1 import AppTest as StreamlitAppTest

        self.AppTest = StreamlitAppTest
        self.tmp = tempfile.TemporaryDirectory()
        self.doc = Path(self.tmp.name) / "doc.md"
        self.doc.write_text(DOC, encoding="utf-8")
        self.config = Path(self.tmp.name) / "config.json"
        self.config.write_text(json.dumps({"implementation": "python"}), encoding="utf-8")
        patcher = mock.patch("skim.embedding.UacEmbeddingClient",
                             side_effect=lambda provider, model: FakeEmbeddingClient())
        patcher.start()
        self.addCleanup(patcher.stop)
        argv = mock.patch("sys.argv", ["app.py", "--config", str(self.config)])
        argv.start()
        self.addCleanup(argv.stop)

    def tearDown(self) -> None:
        import streamlit as st

        st.cache_resource.clear()
        logger.set_backend("console")
        self.tmp.cleanup()

    def _app(self):
        return self.AppTest.from_file(str(APP), default_timeout=30).run()

    def test_starts_without_document(self) -> None:
        at = self._app()
        self.assertFalse(at.exception)
        self.assertIn("Analyse", at.info[0].value)

    def test_analyse_and_change_parameters(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["analysis"])
        labels = [m.label for m in at.metric]
        self.assertIn("Coverage", labels)
        first = at.session_state["result"]
        at.segmented_control(key="budget_mode").set_value("ratio").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["result"].report.budget_mode, "ratio")
        self.assertNotEqual(first.result_id, at.session_state["result"].result_id)
        at.toggle(key="use_tau").set_value(True).run()
        at.segmented_control(key="theme_mode").set_value("mixed").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("requires a query" in e.value for e in at.error))
        at.text_input(key="query_input").set_value("cosine similarity")
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["result"].report.query, "cosine similarity")
        at.toggle(key="condensed").set_value(True).run()
        at.segmented_control(key="heatmap_mode").set_value("residual").run()
        at.toggle(key="weighted_residual").set_value(True).run()
        self.assertFalse(at.exception)

    def test_selection_panel_and_budget_error(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        at.session_state["selected"] = [0, 1]
        at.run()
        self.assertFalse(at.exception)
        self.assertIn("Similarity of the two units", [m.label for m in at.metric])
        at.segmented_control(key="budget_mode").set_value("max_tokens").run()
        at.number_input(key="budget_tokens").set_value(3).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("minimum reachable size" in e.value for e in at.error))

    def test_controls_have_help_and_tau_note(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        main = [at.toggle(key="heatmap_on"), at.segmented_control(key="heatmap_mode"),
                at.toggle(key="weighted_residual"), at.toggle(key="condensed"), at.button(key="collapse_all")]
        at.segmented_control(key="theme_mode").set_value("mixed").run()
        widgets = [*at.sidebar.slider, *at.sidebar.toggle, *at.sidebar.segmented_control,
                   *at.sidebar.selectbox, *at.sidebar.text_input, *at.sidebar.checkbox, *at.sidebar.button, *main]
        self.assertIn("gamma", [w.key for w in widgets])
        missing = [w.label for w in widgets if not w.help]
        self.assertEqual(missing, [])
        self.assertIn(TAU_OFF_NOTE, [c.value for c in at.sidebar.caption])
        at.toggle(key="use_tau").set_value(True).run()
        self.assertFalse(at.exception)
        self.assertNotIn(TAU_OFF_NOTE, [c.value for c in at.sidebar.caption])
        self.assertEqual(at.select_slider(key="tau").help, HELP["tau"])

    def test_split_list_items_applies_at_analyse(self) -> None:
        self.doc.write_text("# List\n\n- First sentence. Second sentence.\n- Other item.\n", encoding="utf-8")
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertEqual([u.kind for u in at.session_state["analysis"].document.units],
                         ["sentence", "sentence", "list_item"])
        at.checkbox(key="split_list_items").uncheck().run()
        self.assertEqual(len(at.session_state["analysis"].document.units), 3)
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertEqual([u.kind for u in at.session_state["analysis"].document.units], ["list_item", "list_item"])

    def test_missing_file_reports_error(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc.with_name("missing.md")))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("FileNotFoundError" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
