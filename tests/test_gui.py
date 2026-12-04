from __future__ import annotations

import ast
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
from skim.gui.parameter_help import HELP, policy_help
from skim.gui.view_model import (
    budget_start,
    build_segments,
    group_heat,
    heat_values,
    heatmap_caption,
    on_grid,
    output_name,
    resolved_caption,
    unit_details,
)
from skim.models import BudgetSpec, SelectionParams
from skim.settings import DEFAULT_LENGTH_TARGETS, QUERY_LENGTH_RATIOS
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
                      params=params or SelectionParams(budget=BudgetSpec(ratio=0.5)))
    logger.set_backend("console")
    return analysis, result


class ViewModelTest(unittest.TestCase):
    def test_heat_values(self) -> None:
        _analysis, result = _result()
        for mode in ("coverage", "adherence", "combined"):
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

    def test_output(self) -> None:
        _analysis, result = _result()
        first = result.groups[0].id
        self.assertEqual(result.render(), result.text)
        opened = result.render([first])
        self.assertNotIn(f"[…#{first} ", opened)
        plain = result.render(plain=True)
        self.assertNotIn("[…#", plain)
        self.assertEqual(plain.count("[...]"), len(result.groups))
        self.assertEqual(result.render([g.id for g in result.groups], plain=True), DOC)
        self.assertEqual(output_name(Path("notes/doc.md"), "markdown"), "doc.skim.md")
        self.assertEqual(output_name("a/b.txt", "text"), "b.skim.txt")
        self.assertEqual(output_name(None, "markdown"), "document.skim.md")

    def test_captions_and_starting_values(self) -> None:
        self.assertEqual(resolved_caption(BudgetSpec(ratio=0.2), True), "Ceiling 20% of the original (query).")
        self.assertEqual(resolved_caption(BudgetSpec(min_coverage=0.87), False), "Coverage target 0.87 for this model.")
        self.assertEqual(on_grid(0.8149, 0.65, 0.99, 0.005), 0.815)
        self.assertEqual(on_grid(2.0, 0.05, 1.0, 0.05), 1.0)
        self.assertIn("closer to the topic", heatmap_caption("adherence"))
        _analysis, result = _result()
        report = result.report
        self.assertEqual(budget_start(BudgetSpec(ratio=0.3), "ratio", report), 0.3)
        self.assertEqual(budget_start(BudgetSpec(min_coverage=0.9), "ratio", report), report.ratio)
        self.assertEqual(budget_start(BudgetSpec(min_coverage=0.9), "max_tokens", report), report.result_tokens)
        self.assertEqual(budget_start(BudgetSpec(ratio=0.3), "min_coverage", None), DEFAULT_LENGTH_TARGETS["medium"])
        self.assertEqual(budget_start(BudgetSpec(min_coverage=0.9), "ratio", None), QUERY_LENGTH_RATIOS["medium"])
        self.assertEqual(budget_start(BudgetSpec(), "max_tokens", None), 1000)

    def test_unit_details(self) -> None:
        _analysis, result = _result()
        cut = next(u for u in result.units if not u.kept and u.covered_by is not None)
        details = unit_details(DOC, result, cut.id)
        self.assertEqual(details.text, DOC[cut.start:cut.end])
        self.assertAlmostEqual(details.covered_similarity, 1 - cut.residual)
        kept = next(u for u in result.units if u.kept)
        self.assertIsNone(unit_details(DOC, result, kept.id).covered_by)


class ScriptTest(unittest.TestCase):
    def test_no_bare_strings_at_module_level(self) -> None:
        # Streamlit shows every bare string of the script on the page; only the module docstring is exempt
        body = ast.parse(APP.read_text(encoding="utf-8")).body
        strings = [node.lineno for node in body[1:]
                   if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                   and isinstance(node.value.value, str)]
        self.assertEqual(strings, [])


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
            ModelInfo(id="embeddinggemma:latest", provider="ollama"),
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
        self.assertEqual([m.value for m in at.markdown if "slider" in m.value], [])

    def test_analyse_embeds_the_section_topics(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        analysis = at.session_state["analysis"]
        # embedded during the analysis, not by the selection: asking again embeds nothing
        with mock.patch.object(analysis.embedder, "embed_passages", side_effect=AssertionError("re-embedded")):
            analysis.text_themes()
        # the report comes first; the analysis box, with its log, sits below everything else
        body, log_area = list(at.main.children.values())
        self.assertEqual(len(body.metric), 7)
        self.assertEqual([type(c).__name__ for c in log_area.children.values()], ["Status"])
        self.assertTrue(next(iter(log_area.children.values())).proto.label.startswith("Analysed: "))
        at.toggle(key="condensed").set_value(True).run()  # the next run does not analyse again
        self.assertIs(at.session_state["analysis"], analysis)
        self.assertEqual(at.sidebar.subheader[0].value, "Document")
        self.assertEqual([m.value for m in at.markdown if "slider" in m.value], [])

    def _apply_query(self, at, query: str):
        at.text_input(key="query_input").set_value(query)
        at.button[[b.label for b in at.button].index("Apply query")].click().run()
        return at

    def test_analyse_and_change_parameters(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["analysis"])
        labels = [m.label for m in at.metric]
        self.assertEqual(labels, ["Original", "Result", "Ratio", "Coverage", "Min coverage", "Cut groups", "Language"])
        values = {m.label: m.value for m in at.metric}
        self.assertEqual((values["Min coverage"], values["Language"]), ("0.87", "en"))
        self.assertFalse(any("topic" in c.value for c in at.caption))
        self.assertEqual([h.value for h in at.sidebar.header], ["Skim"])
        self.assertEqual(len(at.title), 0)
        first = at.session_state["result"]
        self.assertEqual((first.report.budget_length, first.report.focus), ("medium", "section"))
        at.segmented_control(key="length").set_value("short").run()
        self.assertEqual(at.session_state["result"].report.budget_length, "short")
        self.assertNotEqual(first.result_id, at.session_state["result"].result_id)
        at.segmented_control(key="length").set_value("custom").run()
        at.segmented_control(key="budget_mode").set_value("ratio").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["result"].report.budget_mode, "ratio")
        self.assertIn("Max ratio", [m.label for m in at.metric])
        self._apply_query(at, "cosine similarity")
        self.assertFalse(at.exception)
        report = at.session_state["result"].report
        self.assertEqual((report.query, report.focus), ("cosine similarity", "query"))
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
        at.segmented_control(key="length").set_value("custom").run()
        at.segmented_control(key="budget_mode").set_value("max_tokens").run()
        at.number_input(key="budget_tokens").set_value(3).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("minimum reachable size" in e.value for e in at.error))

    def test_controls_have_help(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        at.segmented_control(key="length").set_value("custom").run()
        main = [at.toggle(key="heatmap_on"), at.segmented_control(key="heatmap_mode"),
                at.toggle(key="weighted_residual"), at.toggle(key="condensed"), at.button(key="collapse_all"),
                at.checkbox(key="output_detailed")]
        widgets = [*at.sidebar.slider, *at.sidebar.toggle, *at.sidebar.segmented_control, *at.sidebar.number_input,
                   *at.sidebar.selectbox, *at.sidebar.text_input, *at.sidebar.checkbox, *at.sidebar.button, *main]
        keys = [w.key for w in widgets]
        self.assertIn("lexical_weight", keys)
        self.assertIn("budget_min_coverage", keys)
        for absent in ("theme_mode", "use_tau", "tau", "normalization", "load_model_defaults", "save_model_defaults"):
            self.assertNotIn(absent, keys)
        missing = [w.label for w in widgets if not w.help]
        self.assertEqual(missing, [])
        self.assertEqual(at.segmented_control(key="length").options, ["short", "medium", "long", "custom"])

    def test_length_caption_follows_model_and_query(self) -> None:
        at = self._app()
        captions = lambda: " ".join(c.value for c in at.sidebar.caption)  # noqa: E731
        self.assertEqual(at.segmented_control(key="length").value, "medium")
        self.assertIn("Coverage target 0.87 for this model.", captions())
        at.selectbox(key="embedding_model").set_value("embeddinggemma:latest").run()
        self.assertIn("Coverage target 0.84 for this model.", captions())
        at.segmented_control(key="length").set_value("short").run()
        self.assertIn("Coverage target 0.775 for this model.", captions())
        self._apply_query(at, "cosine similarity")
        self.assertIn("Ceiling 20% of the original (query).", captions())
        # a custom budget starts from what the preset meant, here the query ceiling
        at.segmented_control(key="length").set_value("custom").run()
        self.assertEqual(at.segmented_control(key="budget_mode").value, "ratio")
        self.assertEqual(at.slider(key="budget_ratio").value, 0.2)
        at.segmented_control(key="budget_mode").set_value("min_coverage").run()
        self.assertIn(HELP["coverage_with_query"], captions())
        self.assertFalse(at.exception)

    def test_custom_budget_ranges_and_start(self) -> None:
        at = self._app()
        lexical = at.slider(key="lexical_weight")
        self.assertEqual((lexical.min, lexical.max, lexical.step, lexical.value), (0.0, 1.0, 0.05, 0.5))
        at.segmented_control(key="length").set_value("short").run()
        at.segmented_control(key="length").set_value("custom").run()
        coverage = at.slider(key="budget_min_coverage")
        self.assertEqual((coverage.min, coverage.max, coverage.step), (0.65, 0.99, 0.005))
        self.assertEqual(coverage.value, 0.815)  # bge-m3's short preset, not rounded
        coverage.set_value(0.905).run()
        self.assertEqual(at.session_state["length"], "custom")
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        report = at.session_state["result"].report
        self.assertEqual((report.budget_mode, report.budget_value), ("min_coverage", 0.905))
        # switching mode starts from what the current result reached
        at.segmented_control(key="budget_mode").set_value("max_tokens").run()
        self.assertEqual(at.number_input(key="budget_tokens").value, report.result_tokens)
        self.assertEqual(at.number_input(key="budget_tokens").step, 100)
        at.segmented_control(key="budget_mode").set_value("ratio").run()
        ratio = at.slider(key="budget_ratio")
        self.assertEqual((ratio.min, ratio.max, ratio.step), (0.05, 1.0, 0.05))
        self.assertAlmostEqual(ratio.value, round(report.ratio / 0.05) * 0.05, places=9)
        self.assertFalse(at.exception)

    def test_save_output(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        buttons = at.get("download_button")
        self.assertEqual(len(buttons), 1)
        self.assertIn("Save output", str(buttons[0].proto))
        at.checkbox(key="output_detailed").uncheck().run()
        self.assertFalse(at.exception)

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

    def test_spare_gpu_and_save_settings(self) -> None:
        at = self._app()
        self.assertTrue(at.checkbox(key="spare_gpu").value)
        self.assertIn("Sparing the GPU", " ".join(c.value for c in at.sidebar.caption))
        at.checkbox(key="spare_gpu").uncheck().run()
        self.assertIn("GPU as the server decides", " ".join(c.value for c in at.sidebar.caption))
        at.segmented_control(key="length").set_value("custom").run()
        at.segmented_control(key="budget_mode").set_value("ratio").run()
        at.slider(key="budget_ratio").set_value(0.4).run()
        at.slider(key="lexical_weight").set_value(0.8).run()
        at.checkbox(key="split_list_items").uncheck().run()
        self._apply_query(at, "never saved")
        at.button(key="save_settings").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.sidebar.error), 0)
        text = self.config.read_text(encoding="utf-8")
        saved = json.loads(text)
        self.assertEqual(saved["implementation"], "python")
        self.assertIs(saved["embedding"]["spare_gpu"], False)
        self.assertFalse(saved["segmentation"]["split_list_items"])
        self.assertEqual(saved["selection"]["lexical_weight"], 0.8)
        self.assertEqual(saved["selection"]["budget"], {"length": None, "ratio": 0.4, "max_tokens": None,
                                                         "min_coverage": None})
        self.assertNotIn("never saved", text)
        at = self._app()
        self.assertFalse(at.checkbox(key="spare_gpu").value)
        self.assertEqual(at.segmented_control(key="length").value, "custom")
        self.assertEqual(at.segmented_control(key="budget_mode").value, "ratio")
        at.segmented_control(key="length").set_value("long").run()
        at.button(key="save_settings").click().run()
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["selection"]["budget"]["length"], "long")

    def test_embedding_model_menu(self) -> None:
        at = self._app()
        menu = at.selectbox(key="embedding_model")
        self.assertEqual(menu.options, ["bge-m3", "embeddinggemma:latest"])
        self.assertEqual(menu.value, "bge-m3")
        menu.set_value("embeddinggemma:latest").run()
        self.assertIn("context 2048 tok · model prefixes", " ".join(c.value for c in at.sidebar.caption))
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["result"].report.model, "embeddinggemma:latest")
        at.button(key="save_settings").click().run()
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["embedding"]["model"], "embeddinggemma:latest")
        self.models.return_value = [ModelInfo(id="all-minilm", provider="ollama", context_length=512),
                                    ModelInfo(id="mystery", provider="ollama"),
                                    ModelInfo(id="wide", provider="ollama", context_length=262144)]
        at.button(key="refresh_models").click().run()
        menu = at.selectbox(key="embedding_model")
        self.assertEqual(menu.options, ["embeddinggemma:latest", "all-minilm", "mystery", "wide"])
        self.assertIn("is not offered by 'ollama' now", " ".join(c.value for c in at.sidebar.caption))
        menu.set_value("all-minilm").run()
        # the same note the analysis report gives
        self.assertIn("No profile for embedding model 'all-minilm': no prefixes, context of 512 tokens "
                      "(as reported by 'ollama').", " ".join(c.value for c in at.sidebar.caption))
        at.selectbox(key="embedding_model").set_value("mystery").run()
        self.assertIn("no prefixes, context assumed 2048 tokens", " ".join(c.value for c in at.sidebar.caption))
        at.selectbox(key="embedding_model").set_value("wide").run()
        self.assertIn("context of 8192 tokens ('ollama' reports 262144, capped by embedding.max_reported_context)",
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

    def test_provider_failures_are_shown_not_raised(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        with mock.patch.object(FakeEmbeddingClient, "embed_batch", side_effect=ConnectionError("refused")):
            at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("EmbeddingProviderError" in e.value and "refused" in e.value for e in at.error))
        at.button(key="analyse").click().run()
        self.assertIsNotNone(at.session_state["result"])
        # a new query is embedded during the selection: its failure is shown once, not retried
        with mock.patch.object(FakeEmbeddingClient, "embed_one", side_effect=ConnectionError("refused")) as embed:
            self._apply_query(at, "a new query")
            at.run()
        self.assertFalse(at.exception)
        self.assertEqual(embed.call_count, 1)
        self.assertTrue(any("EmbeddingProviderError" in e.value for e in at.error))

    def test_unreadable_settings_fall_back_to_defaults(self) -> None:
        self.config.write_text("{not json", encoding="utf-8")
        at = self._app()
        self.assertFalse(at.exception)
        self.assertTrue(any("ConfigurationError" in e.value for e in at.error))
        self.assertEqual(at.segmented_control(key="length").value, "medium")

    def test_presets_follow_the_analysed_model(self) -> None:
        at = self._app()
        captions = lambda: " ".join(c.value for c in at.sidebar.caption)  # noqa: E731
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        self.assertIn("Coverage target 0.87 for this model.", captions())
        # another model chosen but not analysed yet: the selection still uses bge-m3's targets
        at.selectbox(key="embedding_model").set_value("embeddinggemma:latest").run()
        self.assertIn("Coverage target 0.87 for this model.", captions())
        self.assertEqual(at.session_state["result"].report.budget_value, 0.87)

    def test_results_are_not_saved_next_to_the_document(self) -> None:
        self.config.write_text(json.dumps({"implementation": "python", "state": {"sidecar": True}}), encoding="utf-8")
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc))
        at.button(key="analyse").click().run()
        at.segmented_control(key="length").set_value("short").run()
        self.assertFalse(at.exception)
        self.assertEqual(sorted(p.name for p in self.doc.parent.iterdir()), ["config.json", "doc.md"])

    def test_missing_file_reports_error(self) -> None:
        at = self._app()
        at.text_input(key="source_path").set_value(str(self.doc.with_name("missing.md")))
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Input file not found" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
