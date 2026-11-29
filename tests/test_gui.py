from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from unified_ai_client import ModelInfo

from skim import logger
from skim.api import condense
from skim.gui.file_dialog import pick_document
from skim.gui.parameter_help import HELP, TAU_OFF_NOTE, policy_help
from skim.gui.view_model import build_segments, group_heat, heat_values, unit_details
from skim.models import BudgetSpec, SelectionParams
from skim.settings import SkimSettings
from skim.store import ResultStore

from fake_embedder import FakeEmbeddingClient
from support import analyze_text, make_settings
from test_api import DOC

# Streamlit resets the level of its loggers whenever an app starts, so its
# bare-mode warnings are muted with filters, which it leaves alone.
for _name in ("streamlit", "streamlit.runtime.caching.cache_data_api",
              "streamlit.runtime.scriptrunner_utils.script_run_context"):
    logging.getLogger(_name).addFilter(lambda record: record.levelno >= logging.ERROR)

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
        self.assertIn("Bibliography", policy_help("references"))
        self.assertNotIn("—", policy_help("references"))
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
        self.models = mock.patch("unified_ai_client.list_models", return_value=[
            ModelInfo(id="nomic-embed-text:latest", provider="ollama"),
            ModelInfo(id="llama3:8b", provider="ollama", embeddings=False),
            ModelInfo(id="bge-m3", provider="ollama", embeddings=True),
        ]).start()
        self.addCleanup(mock.patch.stopall)
        argv = mock.patch("sys.argv", ["app.py", "--config", str(self.config)])
        argv.start()
        self.addCleanup(argv.stop)

    def tearDown(self) -> None:
        import streamlit as st

        st.cache_resource.clear()
        st.cache_data.clear()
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
        at.segmented_control(key="theme_mode").set_value("query").run()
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
        at.segmented_control(key="theme_mode").set_value("section").run()
        widgets = [*at.sidebar.slider, *at.sidebar.toggle, *at.sidebar.segmented_control,
                   *at.sidebar.selectbox, *at.sidebar.text_input, *at.sidebar.checkbox, *at.sidebar.button, *main]
        keys = [w.key for w in widgets]
        self.assertIn("lexical_weight", keys)
        for removed in ("gamma", "mixed_centroid", "cost_exponent", "dependency_penalty"):
            self.assertNotIn(removed, keys)
        self.assertNotIn("mixed", at.segmented_control(key="theme_mode").options)
        missing = [w.label for w in widgets if not w.help]
        self.assertEqual(missing, [])
        self.assertTrue(at.toggle(key="use_tau").value)  # the bge-m3 profile sets tau 3
        self.assertNotIn(TAU_OFF_NOTE, [c.value for c in at.sidebar.caption])
        at.toggle(key="use_tau").set_value(False).run()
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

    def test_device_and_save_settings(self) -> None:
        at = self._app()
        self.assertEqual(at.segmented_control(key="device").value, "cpu")
        at.segmented_control(key="device").set_value("gpu").run()
        self.assertIn("on gpu", " ".join(c.value for c in at.sidebar.caption))
        at.toggle(key="use_tau").set_value(True).run()
        at.select_slider(key="tau").set_value(0.3).run()
        at.segmented_control(key="budget_mode").set_value("ratio").run()
        at.slider(key="budget_ratio").set_value(0.4).run()
        at.checkbox(key="split_list_items").uncheck().run()
        at.button(key="save_settings").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.sidebar.error), 0)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["implementation"], "python")
        self.assertEqual(saved["embedding"]["device"], "gpu")
        self.assertFalse(saved["segmentation"]["split_list_items"])
        self.assertEqual(saved["selection"]["tau"], 0.3)
        self.assertEqual(saved["selection"]["budget"], {"ratio": 0.4, "max_tokens": None, "min_coverage": None})
        self.assertEqual(saved["query_selection"], {})
        # with a query applied the controls switch to the query defaults, and saving writes query_selection
        at.text_input(key="query_input").set_value("never saved")
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        self.assertEqual(at.select_slider(key="tau").value, 0.3)  # the profile's query layer
        at.select_slider(key="tau").set_value(0.5).run()
        at.button(key="save_settings").click().run()
        self.assertFalse(at.exception)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["query_selection"]["tau"], 0.5)
        self.assertEqual(saved["selection"]["tau"], 0.3)
        self.assertNotIn("never saved", self.config.read_text(encoding="utf-8"))
        at = self._app()
        self.assertEqual(at.segmented_control(key="device").value, "gpu")
        self.assertEqual(at.segmented_control(key="budget_mode").value, "ratio")

    def test_query_switches_to_the_query_defaults(self) -> None:
        self.config.write_text(json.dumps({"implementation": "python", "query_selection": {"tau": 0.3}}),
                               encoding="utf-8")
        at = self._app()
        self.assertEqual((at.toggle(key="use_tau").value, at.select_slider(key="tau").value), (True, 3.0))
        self.assertEqual(at.segmented_control(key="theme_mode").value, "section")
        at.text_input(key="query_input").set_value("cosine similarity")
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.select_slider(key="tau").value, 0.3)
        self.assertEqual(at.segmented_control(key="theme_mode").value, "auto")
        self.assertEqual(at.segmented_control(key="budget_mode").value, "ratio")
        at.text_input(key="query_input").set_value("")
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        self.assertEqual(at.select_slider(key="tau").value, 3.0)
        at.checkbox(key="load_model_defaults").uncheck().run()
        at.select_slider(key="tau").set_value(1.0).run()
        at.text_input(key="query_input").set_value("again")
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        self.assertEqual(at.select_slider(key="tau").value, 1.0)  # kept: the defaults are not reloaded

    def test_model_defaults_load_and_save(self) -> None:
        at = self._app()
        self.assertEqual(at.slider(key="budget_min_coverage").value, 0.87)
        self.assertEqual(at.slider(key="lexical_weight").value, 0.5)
        self.assertEqual((at.slider(key="budget_min_coverage").min, at.slider(key="budget_min_coverage").max,
                          at.slider(key="budget_min_coverage").step), (0.7, 0.99, 0.01))
        at.slider(key="lexical_weight").set_value(1.2).run()
        at.selectbox(key="embedding_model").set_value("nomic-embed-text:latest").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.slider(key="lexical_weight").value, 0.5)  # no profile: the global default
        self.assertEqual(at.slider(key="budget_min_coverage").value, 0.9)
        self.assertFalse(at.toggle(key="use_tau").value)
        at.checkbox(key="load_model_defaults").uncheck().run()
        at.slider(key="lexical_weight").set_value(0.7).run()
        at.selectbox(key="embedding_model").set_value("bge-m3").run()
        self.assertEqual(at.slider(key="lexical_weight").value, 0.7)
        at.slider(key="budget_min_coverage").set_value(0.86).run()
        at.button(key="save_model_defaults").click().run()
        self.assertFalse(at.exception)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["selection"], {})
        self.assertEqual(saved["embedding"]["model"], "bge-m3")
        profile = saved["embedding"]["models"]["bge-m3"]
        self.assertEqual(profile["context_tokens"], 8192)
        self.assertEqual(profile["selection"]["lexical_weight"], 0.7)
        self.assertEqual(profile["selection"]["budget"]["min_coverage"], 0.86)
        reloaded = SkimSettings.load(self.config)
        self.assertEqual(reloaded.selection_defaults().budget.min_coverage, 0.86)
        at.selectbox(key="embedding_model").set_value("nomic-embed-text:latest").run()
        at.button(key="save_model_defaults").click().run()
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertIn("lexical_weight", saved["embedding"]["models"]["nomic-embed-text"]["selection"])
        # with a query applied the profile's query defaults are written instead
        at.text_input(key="query_input").set_value("anything")
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        at.toggle(key="use_tau").set_value(True).run()
        at.select_slider(key="tau").set_value(0.3).run()
        at.button(key="save_model_defaults").click().run()
        self.assertFalse(at.exception)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        profile = saved["embedding"]["models"]["nomic-embed-text"]
        self.assertEqual(profile["query_selection"]["tau"], 0.3)
        self.assertIsNone(profile["selection"]["tau"])

    def test_embedding_model_menu(self) -> None:
        at = self._app()
        menu = at.selectbox(key="embedding_model")
        self.assertEqual(menu.options, ["bge-m3", "nomic-embed-text:latest"])
        self.assertEqual(menu.value, "bge-m3")
        menu.set_value("nomic-embed-text:latest").run()
        self.assertIn("context 8192 tok · model prefixes", " ".join(c.value for c in at.sidebar.caption))
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["result"].report.model, "nomic-embed-text:latest")
        at.button(key="save_settings").click().run()
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["embedding"]["model"], "nomic-embed-text:latest")
        self.models.return_value = [ModelInfo(id="all-minilm", provider="ollama", context_length=512),
                                    ModelInfo(id="mystery", provider="ollama"),
                                    ModelInfo(id="wide", provider="ollama", context_length=262144)]
        at.button(key="refresh_models").click().run()
        menu = at.selectbox(key="embedding_model")
        self.assertEqual(menu.options, ["nomic-embed-text:latest", "all-minilm", "mystery", "wide"])
        self.assertIn("is not offered by 'ollama' now", " ".join(c.value for c in at.sidebar.caption))
        menu.set_value("all-minilm").run()
        self.assertIn("No profile for 'all-minilm': no prefixes and the 512-token context reported by 'ollama'",
                      " ".join(c.value for c in at.sidebar.caption))
        at.selectbox(key="embedding_model").set_value("mystery").run()
        self.assertIn("no prefixes and a 2048-token context", " ".join(c.value for c in at.sidebar.caption))
        at.selectbox(key="embedding_model").set_value("wide").run()
        self.assertIn("a 8192-token context ('ollama' reports 262144, capped)",
                      " ".join(c.value for c in at.sidebar.caption))

    def test_embedding_model_typed_when_listing_fails(self) -> None:
        self.models.side_effect = OSError("connection refused")
        at = self._app()
        self.assertFalse(at.exception)
        self.assertEqual(at.text_input(key="embedding_model").value, "bge-m3")
        self.assertIn("could not be listed (connection refused)", " ".join(c.value for c in at.sidebar.caption))
        at.text_input(key="embedding_model").set_value("mxbai-embed-large").run()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertEqual(at.session_state["result"].report.model, "mxbai-embed-large")

    def test_missing_file_reports_error(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc.with_name("missing.md")))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("FileNotFoundError" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
