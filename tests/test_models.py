from __future__ import annotations

import json
import unittest

from skim.errors import BudgetTooSmallError, EmbeddingContextError, ParameterError, UnknownResultError
from skim.settings import SkimSettings
from skim.models import (
    DEFAULT_LENGTH,
    LENGTHS,
    CutGroup,
    BudgetSpec,
    ParsedDocument,
    Report,
    Section,
    SelectionParams,
    SkimResult,
    Span,
    Unit,
)


class BudgetSpecTest(unittest.TestCase):
    def test_mode_and_value(self) -> None:
        self.assertIsNone(BudgetSpec().mode)
        self.assertIsNone(BudgetSpec().value)
        self.assertEqual(BudgetSpec(ratio=0.3).mode, "ratio")
        self.assertEqual(BudgetSpec(max_tokens=50).value, 50)
        self.assertEqual(BudgetSpec(length="short").mode, "length")
        self.assertIsNone(BudgetSpec(length="short").value)

    def test_mutually_exclusive(self) -> None:
        for spec in (BudgetSpec(ratio=0.5, min_coverage=0.9), BudgetSpec(length="long", max_tokens=100)):
            with self.subTest(spec=spec), self.assertRaises(ParameterError):
                spec.validate()

    def test_lengths(self) -> None:
        for length in LENGTHS:
            BudgetSpec(length=length).validate()
        with self.assertRaises(ParameterError):
            BudgetSpec(length="tiny").validate()

    def test_ranges(self) -> None:
        for spec in (BudgetSpec(ratio=0), BudgetSpec(ratio=1.2), BudgetSpec(min_coverage=0),
                     BudgetSpec(max_tokens=0), BudgetSpec(max_tokens=2.5), BudgetSpec(max_tokens=True)):
            with self.subTest(spec=spec):
                with self.assertRaises(ParameterError):
                    spec.validate()
        BudgetSpec(ratio=1).validate()
        BudgetSpec(min_coverage=1).validate()
        BudgetSpec(max_tokens=1).validate()


class SelectionParamsTest(unittest.TestCase):
    def test_default_budget(self) -> None:
        # no budget in the parameters; the settings' default budget is the medium length
        self.assertEqual(SelectionParams().budget, BudgetSpec())
        self.assertEqual(SkimSettings().selection.budget, BudgetSpec(length=DEFAULT_LENGTH))
        self.assertEqual(DEFAULT_LENGTH, "medium")

    def test_invalid_values(self) -> None:
        cases = [
            SelectionParams(lexical_weight=-1),
            SelectionParams(lexical_weight=float("nan")),
            SelectionParams(lexical_weight=float("inf")),
            SelectionParams(atomic_policies={"video": "keep"}),
            SelectionParams(atomic_policies={"code": "maybe"}),
            SelectionParams(budget=BudgetSpec(ratio=0.5, max_tokens=10)),
        ]
        for params in cases:
            with self.subTest(params=params):
                with self.assertRaises(ParameterError):
                    params.validate()

    def test_defaults_valid(self) -> None:
        SelectionParams().validate()


class ParsedDocumentTest(unittest.TestCase):
    def _doc(self) -> ParsedDocument:
        text = "# A\n\n## B\n\nHello."
        sections = [
            Section(id=0, title=None, level=0, children=[1]),
            Section(id=1, title="A", level=1, parent_id=0, heading_start=0, heading_end=4, children=[2]),
            Section(id=2, title="B", level=2, parent_id=1, heading_start=5, heading_end=10),
        ]
        unit = Unit(id=0, kind="sentence", start=11, end=17, section_id=2, paragraph_id=0, embed_text="Hello.", tokens=2)
        spans = [Span("heading", 0, 4, 1), Span("glue", 4, 5), Span("heading", 5, 10, 2),
                 Span("glue", 10, 11), Span("unit", 11, 17, 0)]
        return ParsedDocument(text=text, input_format="markdown", language="en", sections=sections,
                              paragraphs=[], units=[unit], spans=spans)

    def test_helpers(self) -> None:
        doc = self._doc()
        self.assertEqual(doc.unit_text(0), "Hello.")
        self.assertEqual(doc.section_path(2), [1, 2])
        self.assertEqual(doc.section_path(0), [])
        self.assertTrue(doc.has_headings)
        self.assertFalse(doc.units[0].atomic)
        self.assertEqual("".join(doc.text[s.start:s.end] for s in doc.spans), doc.text)


class SerialisationTest(unittest.TestCase):
    def test_result_round_trips_through_json(self) -> None:
        report = Report(
            original_tokens=10, result_tokens=5, ratio=0.5, coverage=0.9, budget_mode="min_coverage",
            budget_value=0.9, budget_tokens=None, budget_length=None, unchanged=False, query=None,
            focus="section",
            params=SelectionParams(budget=BudgetSpec(min_coverage=0.9)), provider="ollama", model="bge-m3", spare_gpu=True,
            implementation="python", language="it", input_format="markdown", marker_style="square",
            token_estimate="chars/3.6", warnings=["w"],
        )
        result = SkimResult(result_id="abc", text="t", units=[], groups=[], sections=[], report=report)
        data = json.loads(result.to_json())
        self.assertEqual(data["report"]["params"]["budget"]["min_coverage"], 0.9)
        self.assertEqual(data["result_id"], "abc")
        self.assertEqual(result.to_dict()["report"]["warnings"], ["w"])

    def test_result_renders_and_expands_itself(self) -> None:
        original = "Keep this. Cut this part. Keep too."
        group = CutGroup(id=1, unit_ids=[1], level="inline", start=11, end=25, tokens=4, residual_max=0.5,
                         residual_mean=0.5, marker="[…#1 · 1 sentence · ~4 tok]")
        result = SkimResult(result_id="abc", text="", units=[], groups=[group], sections=[], report=None,  # type: ignore[arg-type]
                            original=original)
        self.assertEqual(result.render(), "Keep this. […#1 · 1 sentence · ~4 tok] Keep too.")
        self.assertEqual(result.render(plain=True), "Keep this. [...] Keep too.")
        self.assertEqual(result.render([1]), original)
        self.assertEqual(result.expand([1]), {1: "Cut this part."})
        for call in (lambda: result.render([2]), lambda: result.expand([2])):
            with self.assertRaises(UnknownResultError):
                call()
        self.assertNotIn("original", repr(result))


class ErrorsTest(unittest.TestCase):
    def test_messages_carry_actionable_values(self) -> None:
        err = BudgetTooSmallError(min_tokens=120, budget_tokens=80)
        self.assertEqual(err.min_tokens, 120)
        self.assertIn("120", str(err))
        ctx = EmbeddingContextError([3, 7], 2048)
        self.assertEqual(ctx.unit_ids, [3, 7])
        self.assertIn("3, 7", str(ctx))


if __name__ == "__main__":
    unittest.main()
