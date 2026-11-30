from __future__ import annotations

import json
import math
import random
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from skim import logger
from skim.analysis import prepare_analysis
from skim.api import AnalysisCache, analyze, build_params, condense, expand, load_source, render_partial
from skim.errors import BudgetTooSmallError, ParameterError, UnknownResultError
from skim.models import BudgetSpec, SelectionParams
from skim.rendering import PLAIN_MARKER, render
from skim.scoring import Focus
from skim.store import ResultStore, StoredResult, sidecar_path_for

from fake_embedder import FakeEmbeddingClient
from support import backends, make_settings, topic_vector, with_focus

MARKER_RE = re.compile(r"[\[⟦⟪]…#(\d+) · [^\]⟧⟫]* · ~\d+ tok[\]⟧⟫]")

DOC = """# Overview

Embeddings map text to vectors of numbers. Similar texts get similar vectors in that space. However, numbers are hard to capture for them. A model reads the text once and returns one vector. Distances between vectors measure how related two passages are. Search engines rank documents by such distances.

## Details

- First detail about vectors and their dimensions.
- Second detail about cosine similarity between vectors.
- Third detail about clustering similar passages together.
- Fourth detail about the cost of computing embeddings.

| a | b |
|---|---|
| 1 | 2 |

```python
print("hello")
```

> A quoted remark about models and their limits. Another remark follows the first one. A third remark closes the quote.

## Ending

Final thoughts on embeddings and their uses. They are useful for many retrieval tasks. They are cheap to compute on a CPU. Coverage of a document can be measured with them. Redundant sentences can be dropped safely. Rare details may still be lost.
"""


def generated_document(seed: int) -> str:
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "vector", "model", "token", "budget", "cover", "topic",
             "marker", "section", "graph", "noise", "signal"]

    def sentence() -> str:
        body = " ".join(rng.choice(words) for _ in range(rng.randint(3, 12)))
        return body[0].upper() + body[1:] + rng.choice([".", ".", ".", "!", "?"])

    parts: list[str] = []
    if rng.random() < 0.3:
        parts.append("---\ntitle: generated\n---")
    for _ in range(rng.randint(1, 4)):
        if rng.random() < 0.8:
            parts.append("#" * rng.randint(1, 3) + " " + sentence().rstrip(".!?"))
        for _ in range(rng.randint(1, 4)):
            choice = rng.random()
            if choice < 0.55:
                parts.append(" ".join(sentence() for _ in range(rng.randint(1, 5))))
            elif choice < 0.7:
                parts.append("\n".join(f"- {sentence()}" for _ in range(rng.randint(1, 4))))
            elif choice < 0.8:
                parts.append("> " + " ".join(sentence() for _ in range(rng.randint(1, 3))))
            elif choice < 0.87:
                parts.append("```\ncode line\nother line\n```")
            elif choice < 0.94:
                parts.append("| x | y |\n|---|---|\n| 1 | 2 |")
            else:
                parts.append("Ellipsis [...] stays " + sentence())
    return "\n\n".join(parts) + "\n"


class ApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.store = ResultStore()

    def tearDown(self) -> None:
        logger.set_backend("console")

    def run_condense(self, text: str = DOC, implementation: str = "python", client=None, settings=None, **kwargs):
        settings = settings or make_settings(implementation)
        return condense(text, settings=settings, client=client or FakeEmbeddingClient(), store=self.store, **kwargs)

    def assert_extractive(self, text: str, result) -> None:
        rebuilt = []
        position = 0
        for group in result.groups:
            self.assertGreaterEqual(group.start, position)
            rebuilt.append(text[position:group.start])
            rebuilt.append(group.marker + group.tail)
            if group.tail:
                self.assertIn(group.tail, text[group.start:group.end])
            position = group.end
        rebuilt.append(text[position:])
        self.assertEqual("".join(rebuilt), result.text)
        self.assertEqual(render(text, result.groups, {g.id for g in result.groups}), text)
        self.assertEqual(self.store.render_partial(result.result_id, [g.id for g in result.groups]), text)
        markers = [int(m.group(1)) for m in MARKER_RE.finditer(result.text)]
        self.assertEqual(markers, [g.id for g in result.groups])


class ExtractiveInvariantTest(ApiTestCase):
    def test_generated_documents(self) -> None:
        budgets = [BudgetSpec(ratio=0.3), BudgetSpec(ratio=0.6), BudgetSpec(min_coverage=0.5),
                   BudgetSpec(min_coverage=0.95), BudgetSpec(max_tokens=120)]
        for seed in range(25):
            text = generated_document(seed)
            for k, budget in enumerate(budgets):
                params = SelectionParams(budget=budget, lexical_weight=0.3 * (k % 2))
                query = [None, "alpha beta"][k % 2]
                with self.subTest(seed=seed, budget=budget, query=query):
                    try:
                        result = self.run_condense(text, params=params, query=query)
                    except BudgetTooSmallError as exc:
                        self.assertGreater(exc.min_tokens, budget.max_tokens or 0)
                        continue
                    self.assert_extractive(text, result)
                    estimated = result.report.result_tokens
                    factor = make_settings().languages[result.report.language].token_chars
                    self.assertEqual(estimated, math.ceil(len(result.text) / factor - 1e-9))
                    if result.report.budget_tokens is not None:
                        self.assertLessEqual(estimated, result.report.budget_tokens)
                    if budget.min_coverage is not None:
                        self.assertGreaterEqual(result.report.coverage, budget.min_coverage - 1e-9)

    def test_headings_always_present(self) -> None:
        result = self.run_condense(params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        for heading in ("# Overview", "## Details", "## Ending"):
            self.assertIn(heading, result.text)


class MarkerTest(ApiTestCase):
    def test_section_cut_whole_shows_heading_and_marker(self) -> None:
        noise_one = "Beta noise that goes on for quite a while without saying much at all."
        noise_two = "Beta more noise that also goes on for a while and adds nothing new."
        text = f"# Keep\n\nImportant alpha content here. More alpha here.\n\n# Drop\n\n{noise_one} {noise_two}"
        explicit = {"Important alpha content here.": topic_vector(0), "More alpha here.": topic_vector(0, 1),
                    noise_one: topic_vector(1), noise_two: topic_vector(1, 1),
                    "alpha": topic_vector(0)}
        params = SelectionParams(budget=BudgetSpec(min_coverage=0.6))
        with with_focus(Focus("query", 0.05, "zscore"), "alpha"):
            result = self.run_condense(text, client=FakeEmbeddingClient(explicit=explicit), params=params,
                                       query="alpha")
        section_groups = [g for g in result.groups if g.level == "section"]
        self.assertEqual(len(section_groups), 1)
        self.assertIn("# Drop\n\n[…#", result.text)
        self.assertIn("section · 2 sentences", section_groups[0].marker)
        self.assertEqual(result.groups[-1].residual_max, 1.0)

    def test_group_ending_inside_a_list_keeps_the_visible_item_number(self) -> None:
        from skim.rendering import build_groups
        from support import analyze_text

        text = ("Intro sentence here.\n\n1. First step.\n2. Second step. More on two.\n3. Third step.\n"
                "4. Fourth step.\n")
        analysis = analyze_text(text, client=FakeEmbeddingClient())
        layout = analysis.layout()
        units = [analysis.document.unit_text(u.id) for u in analysis.document.units]
        self.assertEqual(units, ["Intro sentence here.", "First step.", "Second step.", "More on two.",
                                 "Third step.", "Fourth step."])
        for kept, expected in (([False, False, False, False, True, True], "\n3. Third step."),
                               ([False, False, False, True, True, True], "\n2. More on two.")):
            with self.subTest(kept=kept):
                groups = build_groups(layout, kept, [0.5] * len(kept))
                rendered = render(text, groups)
                self.assertIn(expected, rendered)
                self.assertNotIn("1. Third", rendered)
                self.assertNotIn("1. More", rendered)
                self.assertEqual(render(text, groups, {g.id for g in groups}), text)
                self.assertEqual(len(rendered), layout.rendered_length(kept, exact=True))

    def test_levels_and_contiguous_groups(self) -> None:
        text = ("# T\n\nA one here. B two here. C three here.\n\nD four here. E five here.\n\n"
                "- item one\n- item two\n- item three\n\n```\ncode\n```\n\nF six here.")
        sentences = ["A one here.", "B two here.", "C three here.", "D four here.", "E five here.",
                     "item one", "item two", "item three", "code", "F six here."]
        explicit = {s: topic_vector(k % 8) for k, s in enumerate(sentences)}
        from skim.rendering import build_groups
        from support import analyze_text

        analysis = analyze_text(text, client=FakeEmbeddingClient(explicit=explicit))
        layout = analysis.layout()
        kept = [True, False, True, False, True, True, False, False, False, True]
        groups = build_groups(layout, kept, [0.5] * 10)
        rendered = render(text, groups)
        self.assertEqual([(g.unit_ids, g.level) for g in groups],
                         [([1], "inline"), ([3], "inline"), ([6, 7, 8], "inline")])
        self.assertIn("A one here. […#1 · 1 sentence · ~", rendered)
        self.assertIn("- item one\n- […#3 · 2 list items, 1 code block · ~", rendered)
        kept = [True, True, True, False, False, True, True, True, False, True]
        groups = build_groups(layout, kept, [0.0] * 10)
        rendered = render(text, groups)
        self.assertEqual([g.level for g in groups], ["paragraph", "block"])
        self.assertIn("C three here.\n\n[…#1 · 2 sentences · ~", rendered)
        self.assertIn("[…#2 · code block · ~", rendered)
        kept = [True, True, False, False, True, True, True, True, True, True]
        groups = build_groups(layout, kept, [0.0] * 10)
        rendered = render(text, groups)
        self.assertEqual(groups[0].tail, "\n\n")
        self.assertRegex(rendered, r"B two here\. \[…#1 · 2 sentences · ~\d+ tok\]\n\nE five here\.")
        self.assertEqual(render(text, groups, {1}), text)

    def test_ellipsis_in_original_is_not_ambiguous(self) -> None:
        text = "# T\n\nQuoted [...] text here. Another […] one. " + " ".join(
            f"Sentence {k} is a somewhat longer one." for k in range(8))
        result = self.run_condense(text, params=SelectionParams(budget=BudgetSpec(ratio=0.5)))
        self.assertEqual(result.report.marker_style, "square")
        self.assertEqual(len(MARKER_RE.findall(result.text)), len(result.groups))

    def test_marker_lookalike_switches_style(self) -> None:
        text = "# T\n\nThis line has […#1 · 2 sentences · ~5 tok] inside. Second line here. Third line here."
        result = self.run_condense(text, params=SelectionParams(budget=BudgetSpec(ratio=0.5)))
        self.assertEqual(result.report.marker_style, "double")
        self.assertTrue(all(g.marker.startswith("⟦…#") for g in result.groups))
        self.assertTrue(any("⟦" in w for w in result.report.warnings))
        text2 = text + " Also ⟦…#9 x⟧ here."
        result2 = self.run_condense(text2, params=SelectionParams(budget=BudgetSpec(ratio=0.5)))
        self.assertEqual(result2.report.marker_style, "angle")
        text3 = text2 + " And ⟪…#1 y⟫ too."
        result3 = self.run_condense(text3, params=SelectionParams(budget=BudgetSpec(ratio=0.5)))
        self.assertEqual(result3.report.marker_style, "angle")


class AtomicPolicyTest(ApiTestCase):
    TEXT = "# T\n\nIntro sentence here. Second sentence here.\n\n```\nprint(1)\n```\n\n| a |\n|---|\n| 1 |\n\nLast sentence."

    def test_keep_drop_select(self) -> None:
        params = SelectionParams(atomic_policies={"code": "keep", "table": "drop"}, budget=BudgetSpec(min_coverage=0.5))
        result = self.run_condense(self.TEXT, params=params)
        code = next(u for u in result.units if u.kind == "code")
        table = next(u for u in result.units if u.kind == "table")
        self.assertTrue(code.kept)
        self.assertFalse(table.kept)
        self.assertIn("```\nprint(1)\n```", result.text)
        table_group = next(g for g in result.groups if table.id in g.unit_ids)
        self.assertIn("table", table_group.marker)
        params = SelectionParams(atomic_policies={"code": "select", "table": "select"},
                                 budget=BudgetSpec(min_coverage=1.0))
        result = self.run_condense(self.TEXT, params=params)
        self.assertTrue(result.report.unchanged)
        self.assertEqual(result.text, self.TEXT)


class ReferencePolicyTest(ApiTestCase):
    ENTRIES = "\n".join(f"- Author {i}, Title of work number {i}, Journal {i}, {2000 + i}." for i in range(30))
    TEXT = (DOC + "\n## References\n\n" + ENTRIES + "\n")

    def test_dropped_by_default_outside_coverage(self) -> None:
        for implementation in backends():
            with self.subTest(implementation=implementation):
                result = self.run_condense(self.TEXT, implementation=implementation,
                                           params=SelectionParams(budget=BudgetSpec(min_coverage=0.93)))
                refs = [u for u in result.units if u.section_path and "References" in
                        [s.title for s in result.sections if s.id in u.section_path]]
                self.assertEqual(len(refs), 30)
                self.assertTrue(all(not u.kept and u.weight == 0 and u.residual == 0 for u in refs))
                self.assertGreaterEqual(result.report.coverage, 0.93)
                group = next(g for g in result.groups if refs[0].id in g.unit_ids)
                self.assertEqual(set(g.id for g in result.groups if set(g.unit_ids) & {u.id for u in refs}), {group.id})
                self.assertEqual(group.residual_max, 0)
                self.assertIn("## References\n\n", result.text)
                hidden = expand(result.result_id, [group.id], store=self.store)[group.id]
                self.assertTrue(self.ENTRIES.endswith(hidden.strip()))
                self.assertIn("30 list items", group.marker)
                self.assert_extractive(self.TEXT, result)

    def test_link_list_is_collapsed_like_references(self) -> None:
        menu = "".join(f"- [Page number {i}](/page-{i}/)\n" for i in range(8))
        text = menu + "\n" + DOC
        for implementation in backends():
            with self.subTest(implementation=implementation):
                result = self.run_condense(text, implementation=implementation,
                                           params=SelectionParams(budget=BudgetSpec(min_coverage=0.9)))
                links = [u for u in result.units if u.start < len(menu)]
                self.assertEqual(len(links), 8)
                self.assertTrue(all(not u.kept and u.weight == 0 and u.residual == 0 for u in links))
                groups = {g.id for g in result.groups if set(g.unit_ids) & {u.id for u in links}}
                self.assertEqual(len(groups), 1)
                self.assertIn("8 list items", next(g.marker for g in result.groups if g.id in groups))
                self.assertEqual(render_partial(result.result_id, [g.id for g in result.groups], store=self.store),
                                 text)
                self.assert_extractive(text, result)

    def test_select_brings_them_back(self) -> None:
        params = SelectionParams(atomic_policies={"references": "select"}, budget=BudgetSpec(min_coverage=1.0))
        result = self.run_condense(self.TEXT, params=params)
        self.assertTrue(result.report.unchanged)
        params = build_params(make_settings(), min_coverage=0.5, atomic_policies={"references": "keep"})
        result = self.run_condense(self.TEXT, params=params)
        self.assertIn(self.ENTRIES, result.text)


class EdgeCaseTest(ApiTestCase):
    def test_unchanged_when_within_budget(self) -> None:
        result = self.run_condense(params=SelectionParams(budget=BudgetSpec(max_tokens=100_000)))
        self.assertTrue(result.report.unchanged)
        self.assertEqual(result.text, DOC)
        self.assertEqual(result.groups, [])
        self.assertTrue(any("unchanged" in w for w in result.report.warnings))

    def test_mandatory_over_ceiling(self) -> None:
        with self.assertRaises(BudgetTooSmallError) as caught:
            self.run_condense(params=SelectionParams(budget=BudgetSpec(max_tokens=3)))
        result = self.run_condense(params=SelectionParams(budget=BudgetSpec(max_tokens=caught.exception.min_tokens)))
        self.assertLessEqual(result.report.result_tokens, caught.exception.min_tokens)

    def test_empty_document(self) -> None:
        result = self.run_condense("")
        self.assertEqual(result.text, "")
        self.assertTrue(result.report.unchanged)
        self.assertTrue(any("no selectable units" in w for w in result.report.warnings))
        self.assertEqual(result.report.ratio, 1.0)

    def test_parameter_errors(self) -> None:
        with self.assertRaises(ParameterError):
            self.run_condense(params=SelectionParams(budget=BudgetSpec(ratio=0.5, min_coverage=0.5)))
        with self.assertRaises(ParameterError):
            self.run_condense(params=SelectionParams(budget=BudgetSpec(length="tiny")))
        with self.assertRaises(ParameterError):
            self.run_condense(params=SelectionParams(lexical_weight=-1), query="cosine")
        with self.assertRaises(ParameterError):
            condense(None, settings=make_settings(), client=FakeEmbeddingClient(), store=self.store)

    def test_text_file_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("# not a heading\n\nPlain words here. More words there.", encoding="utf-8")
            result = condense(path=path, settings=make_settings(), client=FakeEmbeddingClient(), store=self.store)
            self.assertEqual(result.report.input_format, "text")
            with self.assertRaises(ParameterError):
                load_source(path=Path(tmp) / "missing.md")
            (Path(tmp) / "latin.md").write_bytes("caff\u00e8".encode("latin-1"))
            with self.assertRaises(ParameterError):
                load_source(path=Path(tmp) / "latin.md")

    def test_line_endings_and_byte_order_mark_are_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, raw in (("crlf.md", DOC.replace("\n", "\r\n")), ("bom.md", "\ufeff" + DOC)):
                with self.subTest(file=name):
                    path = Path(tmp) / name
                    path.write_bytes(raw.encode("utf-8"))
                    self.assertEqual(load_source(path=path)[0], raw)
                    result = condense(path=path, settings=make_settings(), client=FakeEmbeddingClient(),
                                      store=self.store, params=SelectionParams(budget=BudgetSpec(ratio=0.5)))
                    self.assertEqual(result.render([g.id for g in result.groups]), raw)
                    for unit in result.units:
                        self.assertEqual(raw[unit.start:unit.end].strip(), raw[unit.start:unit.end])
                    self.assertEqual(result.sections[1].title, "Overview")

    def test_one_warning_per_fact(self) -> None:
        # a document of headings only says once that it is unchanged; a single synthetic section
        # of a document without headings is not worth a warning
        headings = self.run_condense("# A\n\n## B\n\n### C\n")
        self.assertEqual(headings.report.warnings, ["The document has no selectable units; it is returned unchanged."])
        front = self.run_condense("---\ntitle: x\n---\n")
        self.assertEqual(front.report.warnings, [])

    def test_a_ready_analysis_fixes_the_document(self) -> None:
        settings = make_settings()
        analysis = prepare_analysis(DOC, settings, client=FakeEmbeddingClient())
        for extra in ({"text": "Other text."}, {"path": "doc.md"}, {"language": "it"}, {"input_format": "text"},
                      {"cache": AnalysisCache()}, {"client": FakeEmbeddingClient()}):
            with self.subTest(extra=list(extra)):
                with self.assertRaises(ParameterError) as caught:
                    condense(analysis=analysis, settings=settings, store=self.store, **extra)
                self.assertIn(next(iter(extra)), str(caught.exception))
                with self.assertRaises(ParameterError):
                    analyze(analysis=analysis, settings=settings, **extra)
        self.assertEqual(condense(analysis=analysis, settings=settings, store=self.store).original, DOC)

    def test_blank_query_is_no_query(self) -> None:
        blank = self.run_condense(query="   ")
        none = self.run_condense()
        self.assertEqual((blank.report.query, blank.report.focus), (None, "section"))
        self.assertEqual(blank.result_id, none.result_id)
        self.assertEqual(self.run_condense(query="  vectors ").report.query, "vectors")


class DeterminismTest(ApiTestCase):
    def test_result_ids_differ_when_the_groups_differ(self) -> None:
        # The id covers what expand returns: a language or segmentation change that moves the
        # groups gives another id, so a stored result is never overwritten by a different one.
        params = SelectionParams(budget=BudgetSpec(max_tokens=120))
        english = self.run_condense(params=params, language="en")
        italian = self.run_condense(params=params, language="it")
        self.assertNotEqual([(g.start, g.end) for g in english.groups], [(g.start, g.end) for g in italian.groups])
        self.assertNotEqual(english.result_id, italian.result_id)
        self.assertEqual(self.store.expand(english.result_id, [2])[2], english.expand([2])[2])
        references = make_settings(segmentation={"reference_headings": ["Details"]})
        moved = condense(DOC, settings=references, client=FakeEmbeddingClient(), store=self.store, params=params,
                         language="en")
        self.assertNotEqual(moved.result_id, english.result_id)

    def test_identical_runs(self) -> None:
        params = SelectionParams(budget=BudgetSpec(ratio=0.5), lexical_weight=0.2)
        first = self.run_condense(params=params, query="vectors")
        second = self.run_condense(params=params, query="vectors")
        self.assertEqual(first.to_json(), second.to_json())
        third = self.run_condense(params=SelectionParams(budget=BudgetSpec(ratio=0.6)), query="vectors")
        self.assertNotEqual(first.result_id, third.result_id)

    def test_backends_agree(self) -> None:
        results = []
        for name in backends():
            for seed in range(6):
                text = generated_document(seed)
                params = SelectionParams(budget=BudgetSpec(ratio=0.5), lexical_weight=0.3)
                try:
                    results.append((name, seed, self.run_condense(text, implementation=name, params=params,
                                                                  query=["alpha", None][seed % 2])))
                except BudgetTooSmallError:
                    continue
        by_seed: dict[int, list] = {}
        for name, seed, result in results:
            by_seed.setdefault(seed, []).append(result)
        for seed, items in by_seed.items():
            reference = items[0]
            for other in items[1:]:
                with self.subTest(seed=seed):
                    self.assertEqual(reference.text, other.text)
                    self.assertEqual([u.kept for u in reference.units], [u.kept for u in other.units])
                    for a, b in zip(reference.units, other.units):
                        self.assertAlmostEqual(a.coverage_gain, b.coverage_gain, places=9)
                        self.assertAlmostEqual(a.adherence, b.adherence, places=9)
                        self.assertAlmostEqual(a.combined, b.combined, places=9)
                        self.assertAlmostEqual(a.residual, b.residual, places=9)
                    self.assertAlmostEqual(reference.report.coverage, other.report.coverage, places=9)


class SeparationTest(ApiTestCase):
    def test_parameter_changes_need_no_new_embeddings(self) -> None:
        client = FakeEmbeddingClient()
        cache = AnalysisCache()
        settings = make_settings()
        condense(DOC, settings=settings, client=client, cache=cache, store=self.store)
        calls = client.call_count
        variants = [
            SelectionParams(budget=BudgetSpec(length="short")),
            SelectionParams(budget=BudgetSpec(ratio=0.4)),
            SelectionParams(lexical_weight=0.9, budget=BudgetSpec(max_tokens=150)),
            SelectionParams(atomic_policies={"code": "keep", "table": "drop"}),
            SelectionParams(lexical_weight=1.0, budget=BudgetSpec(min_coverage=0.7)),
        ]
        for params in variants:
            condense(DOC, settings=settings, client=client, cache=cache, store=self.store, params=params)
            analyze(DOC, settings=settings, client=client, cache=cache, params=params)
        self.assertEqual(client.call_count, calls)
        condense(DOC, settings=settings, client=client, cache=cache, store=self.store, query="cosine")
        self.assertEqual(client.call_count, calls + 1)
        condense(DOC, settings=settings, client=client, cache=cache, store=self.store, query="cosine",
                 params=SelectionParams(budget=BudgetSpec(length="long")))
        self.assertEqual(client.call_count, calls + 1)
        self.assertEqual(len(cache), 1)

    def test_cache_is_bounded(self) -> None:
        cache = AnalysisCache(max_entries=2)
        for k in range(3):
            condense(f"Text number {k}. More.", settings=make_settings(), client=FakeEmbeddingClient(),
                     cache=cache, store=self.store)
        self.assertEqual(len(cache), 2)

    def test_cache_shared_by_threads_analyses_once(self) -> None:
        client = FakeEmbeddingClient()
        cache = AnalysisCache(max_entries=2)
        settings = make_settings()
        barrier = threading.Barrier(6)
        found: list[object] = []

        def call() -> None:
            barrier.wait()
            found.append(cache.get_or_create(DOC, settings, client=client))

        threads = [threading.Thread(target=call) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len({id(a) for a in found}), 1)
        self.assertEqual(client.call_count, 1)  # one batch of units, embedded once


class ExpandTest(ApiTestCase):
    def test_expand_and_partial(self) -> None:
        result = self.run_condense(params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        self.assertGreaterEqual(len(result.groups), 2)
        texts = expand(result.result_id, [g.id for g in result.groups], store=self.store)
        for group in result.groups:
            self.assertEqual(texts[group.id], DOC[group.start:group.end])
        first = result.groups[0]
        partial = render_partial(result.result_id, [first.id], store=self.store)
        self.assertNotIn(first.marker, partial)
        for group in result.groups[1:]:
            self.assertIn(group.marker, partial)

    def test_unknown_ids(self) -> None:
        with self.assertRaises(UnknownResultError) as caught:
            expand("deadbeef", [1], store=self.store)
        self.assertIn("Run the condensation again", str(caught.exception))
        result = self.run_condense(params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        with self.assertRaises(UnknownResultError):
            expand(result.result_id, [999], store=self.store)
        with self.assertRaises(UnknownResultError):
            render_partial(result.result_id, [999], store=self.store)

    def test_default_store(self) -> None:
        result = condense(DOC, settings=make_settings(), client=FakeEmbeddingClient(),
                          params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        self.assertEqual(expand(result.result_id, [1])[1], DOC[result.groups[0].start:result.groups[0].end])
        self.assertIn(result.groups[1].marker, render_partial(result.result_id, [1]))


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()
        logger.set_backend("console")

    def test_lru_eviction(self) -> None:
        store = ResultStore(max_results=2)
        for k in range(3):
            store.put(StoredResult(f"{k:08x}", "text"))
        self.assertEqual(len(store), 2)
        with self.assertRaises(UnknownResultError):
            store.get("00000000")

    def test_sidecar_round_trip(self) -> None:
        doc = self.dir / "doc.md"
        doc.write_text(DOC, encoding="utf-8")
        settings = make_settings(state={"sidecar": True})
        result = condense(path=doc, settings=settings, client=FakeEmbeddingClient(),
                          store=ResultStore.from_settings(settings), params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        sidecar = sidecar_path_for(doc, result.result_id)
        self.assertTrue(sidecar.is_file())
        fresh = ResultStore()
        texts = fresh.expand(result.result_id, [1], path=doc)
        original = doc.read_bytes().decode("utf-8")  # offsets point into the file's own text
        self.assertEqual(texts[1], original[result.groups[0].start:result.groups[0].end])
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data["future_key"] = 1
        data["groups"][0]["future_field"] = 2
        sidecar.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(StoredResult.load(sidecar).groups[0].id, 1)
        with self.assertRaises(UnknownResultError):
            ResultStore().get("not-an-id", path=doc)
        with self.assertRaises(UnknownResultError):
            ResultStore().get("0123456789abcdef", path=doc)

    def test_a_store_without_sidecars_writes_none(self) -> None:
        doc = self.dir / "doc.md"
        doc.write_bytes(DOC.encode("utf-8"))
        condense(path=doc, settings=make_settings(state={"sidecar": True}), client=FakeEmbeddingClient(),
                 store=ResultStore(), params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["doc.md"])

    def test_unreadable_sidecar_is_an_unknown_result(self) -> None:
        doc = self.dir / "doc.md"
        result_id = "0123456789abcdef"
        for content in ("{oops", "[1, 2]", json.dumps({"result_id": result_id, "text": "x", "groups": [{"id": 1}]})):
            with self.subTest(content=content):
                sidecar_path_for(doc, result_id).write_text(content, encoding="utf-8")
                with self.assertRaises(UnknownResultError):
                    ResultStore().get(result_id, path=doc)

    def test_unwritable_sidecar_only_warns(self) -> None:
        store = ResultStore(sidecar=True)
        missing_dir = self.dir / "gone" / "doc.md"
        with mock.patch("skim.store.log_warning") as warn:
            store.put(StoredResult("0123456789abcdef", "text", [], str(missing_dir)))
        warn.assert_called_once()
        self.assertEqual(store.get("0123456789abcdef").text, "text")

    def test_concurrent_use(self) -> None:
        store = ResultStore(max_results=2)
        errors: list[BaseException] = []
        stop = threading.Event()

        def writer(offset: int) -> None:
            k = offset
            while not stop.is_set():
                store.put(StoredResult(f"{k % 5:016x}", "t"))
                k += 1

        def reader() -> None:
            while not stop.is_set():
                try:
                    store.get(f"{3:016x}")
                except UnknownResultError:
                    pass
                except BaseException as exc:  # noqa: BLE001 - any other error is the failure
                    errors.append(exc)

        previous = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        threads = [threading.Thread(target=writer, args=(k,)) for k in range(2)]
        threads += [threading.Thread(target=reader) for _ in range(2)]
        try:
            for thread in threads:
                thread.start()
            time.sleep(0.5)
        finally:
            stop.set()
            for thread in threads:
                thread.join()
            sys.setswitchinterval(previous)
        self.assertEqual(errors, [])


class AnalyzeTest(ApiTestCase):
    def test_scores_without_cuts(self) -> None:
        analysis_result = analyze(DOC, settings=make_settings(), client=FakeEmbeddingClient())
        self.assertFalse(analysis_result.has_selection)
        self.assertTrue(all(u.kept and u.residual == 0 for u in analysis_result.units))
        self.assertEqual(analysis_result.groups, [])
        self.assertEqual(analysis_result.report.budget_mode, "none")
        self.assertEqual(analysis_result.report.result_tokens, analysis_result.report.original_tokens)
        # the report shows the budget that was applied: none
        self.assertEqual((analysis_result.report.params.budget, analysis_result.report.budget_length),
                         (BudgetSpec(), None))
        json.loads(analysis_result.to_json())

    def test_the_settings_budget_does_not_make_a_selection(self) -> None:
        settings = make_settings(selection={"budget": {"ratio": 0.4}})
        self.assertFalse(analyze(DOC, settings=settings, client=FakeEmbeddingClient()).has_selection)
        chosen = analyze(DOC, settings=settings, client=FakeEmbeddingClient(), params=build_params(settings, length="short"))
        self.assertTrue(chosen.has_selection)
        self.assertEqual(chosen.report.budget_length, "short")

    def test_consistent_with_condense(self) -> None:
        for name in backends():
            for budget in (BudgetSpec(ratio=0.5), BudgetSpec(min_coverage=0.8)):
                with self.subTest(implementation=name, budget=budget):
                    params = SelectionParams(budget=budget)
                    settings = make_settings(name)
                    condensed = condense(DOC, settings=settings, client=FakeEmbeddingClient(), params=params,
                                         store=self.store, query="similarity")
                    plain = analyze(DOC, settings=settings, client=FakeEmbeddingClient(), params=SelectionParams(),
                                    query="similarity")
                    hypothetical = analyze(DOC, settings=settings, client=FakeEmbeddingClient(), params=params,
                                           query="similarity")
                    self.assertFalse(plain.has_selection)
                    self.assertTrue(hypothetical.has_selection)
                    for c, p, h in zip(condensed.units, plain.units, hypothetical.units):
                        self.assertEqual((c.coverage_gain, c.adherence, c.combined, c.rank),
                                         (p.coverage_gain, p.adherence, p.combined, p.rank))
                        self.assertEqual((c.kept, c.residual, c.covered_by, c.group_id),
                                         (h.kept, h.residual, h.covered_by, h.group_id))
                    self.assertEqual(condensed.groups, hypothetical.groups)
                    self.assertEqual(condensed.report.result_tokens, hypothetical.report.result_tokens)


class PlainMarkersTest(ApiTestCase):
    def test_generated_documents(self) -> None:
        for seed in range(15):
            text = generated_document(seed)
            try:
                result = self.run_condense(text, params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
            except BudgetTooSmallError:
                continue
            with self.subTest(seed=seed):
                plain = render(text, result.groups, plain=True)
                self.assertNotIn("[…#", plain)
                # only the marker text changes: same layout as the numbered markers
                self.assertEqual(MARKER_RE.sub(PLAIN_MARKER, result.text), plain)
                self.assertEqual(render(text, result.groups, {g.id for g in result.groups}, plain=True), text)
                first = result.groups[0].id
                self.assertEqual(render_partial(result.result_id, [first], store=self.store, plain=True),
                                 MARKER_RE.sub(PLAIN_MARKER, render(text, result.groups, {first})))


class ResidualGroupTest(ApiTestCase):
    def test_group_statistics(self) -> None:
        result = self.run_condense(params=SelectionParams(budget=BudgetSpec(ratio=0.4)))
        by_id = {u.id: u for u in result.units}
        for group in result.groups:
            values = [by_id[u].residual for u in group.unit_ids]
            self.assertAlmostEqual(group.residual_max, max(values))
            self.assertAlmostEqual(group.residual_mean, sum(values) / len(values))
            for unit_id in group.unit_ids:
                self.assertEqual(by_id[unit_id].group_id, group.id)
                self.assertFalse(by_id[unit_id].kept)
        for unit in result.units:
            if unit.kept:
                self.assertEqual(unit.residual, 0.0)
                self.assertIsNone(unit.group_id)


class BuildParamsTest(unittest.TestCase):
    def test_overrides(self) -> None:
        settings = make_settings(selection={"lexical_weight": 0.7, "atomic_policies": {"code": "keep"}})
        params = build_params(settings, ratio=0.3, atomic_policies={"table": "drop"})
        self.assertEqual(params.lexical_weight, 0.7)
        self.assertEqual(params.budget, BudgetSpec(ratio=0.3))
        self.assertEqual(params.atomic_policies["code"], "keep")
        self.assertEqual(params.atomic_policies["table"], "drop")
        self.assertEqual(settings.selection.atomic_policies.get("table"), "select")
        self.assertEqual(build_params(settings, lexical_weight=0.2).lexical_weight, 0.2)
        # no budget given: empty, so condense applies the settings' budget and analyze selects nothing
        self.assertEqual(build_params(settings).budget, BudgetSpec())
        self.assertEqual(settings.requested_budget(build_params(settings).budget), BudgetSpec(length="medium"))
        self.assertEqual(build_params(settings, length="short").budget, BudgetSpec(length="short"))

    def test_defaults_come_from_the_config_file(self) -> None:
        # like condense, build_params without settings reads config.json
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"selection": {"lexical_weight": 0.15}}), encoding="utf-8")
            with mock.patch("skim.settings._PROJECT_ROOT", Path(tmp)), mock.patch("pathlib.Path.cwd", return_value=Path(tmp)):
                self.assertEqual(build_params().lexical_weight, 0.15)

    def test_the_model_resolves_the_preset(self) -> None:
        gemma = make_settings(embedding={"model": "embeddinggemma-2:270m"})
        self.assertEqual(build_params(gemma), build_params(make_settings()))
        pinned = make_settings(embedding={"model": "embeddinggemma-2:270m"},
                               selection={"lexical_weight": 0.0, "budget": {"ratio": 0.4}})
        self.assertEqual((pinned.requested_budget(build_params(pinned).budget), build_params(pinned).lexical_weight),
                         (BudgetSpec(ratio=0.4), 0.0))
        logger.set_backend("silent")
        self.addCleanup(logger.set_backend, "console")
        result = condense(DOC, settings=gemma, client=FakeEmbeddingClient(), store=ResultStore())
        self.assertEqual((result.report.budget_mode, result.report.budget_value), ("min_coverage", 0.93))
        result = condense(DOC, settings=pinned, client=FakeEmbeddingClient(), store=ResultStore())
        self.assertEqual((result.report.budget_mode, result.report.budget_length), ("ratio", None))


if __name__ == "__main__":
    unittest.main()
