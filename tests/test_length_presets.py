"""Length presets: per-model coverage targets without a query, ratios with one."""
from __future__ import annotations

import json
import unittest

from skim import logger
from skim.api import build_params, condense
from skim.models import LENGTHS, BudgetSpec
from skim.settings import DEFAULT_LENGTH_TARGETS, QUERY_LENGTH_RATIOS, SkimSettings
from skim.store import ResultStore

from fake_embedder import FakeEmbeddingClient
from test_api import DOC
from test_interfaces import InterfaceTestCase

BUILT_IN = {
    "bge-m3": (0.815, 0.87, 0.925),
    "embeddinggemma:latest": (0.775, 0.84, 0.91),
    "embeddinggemma-2:270m": (0.89, 0.93, 0.955),
}


def settings_with(**data) -> SkimSettings:
    return SkimSettings.from_dict({"implementation": "python", **data})


class ResolveBudgetTest(unittest.TestCase):
    def test_built_in_targets(self) -> None:
        settings = SkimSettings()
        for model, targets in BUILT_IN.items():
            for length, target in zip(LENGTHS, targets):
                with self.subTest(model=model, length=length):
                    budget = settings.resolve_budget(BudgetSpec(length=length), model)
                    self.assertEqual(budget, BudgetSpec(min_coverage=target))

    def test_with_a_query_the_presets_are_ratios_for_every_model(self) -> None:
        settings = SkimSettings()
        self.assertEqual(QUERY_LENGTH_RATIOS, {"short": 0.2, "medium": 0.3, "long": 0.4})
        for model in (*BUILT_IN, "unknown-model"):
            for length in LENGTHS:
                with self.subTest(model=model, length=length):
                    budget = settings.resolve_budget(BudgetSpec(length=length), model, has_query=True)
                    self.assertEqual(budget, BudgetSpec(ratio=QUERY_LENGTH_RATIOS[length]))

    def test_model_without_targets_takes_the_mean(self) -> None:
        self.assertEqual(DEFAULT_LENGTH_TARGETS, {"short": 0.825, "medium": 0.88, "long": 0.93})
        for index, length in enumerate(LENGTHS):
            mean = sum(targets[index] for targets in BUILT_IN.values()) / len(BUILT_IN)
            self.assertAlmostEqual(DEFAULT_LENGTH_TARGETS[length], mean, delta=0.0025 + 1e-9)
        settings = settings_with(embedding={"models": {"plain": {"context_tokens": 512}}})
        for model in ("unknown-model", "plain"):
            with self.subTest(model=model):
                self.assertEqual(settings.length_targets(model), DEFAULT_LENGTH_TARGETS)

    def test_file_profile_targets(self) -> None:
        settings = settings_with(embedding={"models": {
            "bge-m3": {"length_targets": {"short": 0.7, "medium": 0.8, "long": 0.9}},
            "mine": {"length_targets": {"short": 0.5, "medium": 0.6, "long": 0.7}},
        }})
        self.assertEqual(settings.length_targets("bge-m3"), {"short": 0.7, "medium": 0.8, "long": 0.9})
        self.assertEqual(settings.embedding.models["bge-m3"].context_tokens, 8192)
        self.assertEqual(settings.resolve_budget(BudgetSpec(length="long"), "mine:q4").min_coverage, 0.7)

    def test_other_budgets_pass_through(self) -> None:
        settings = SkimSettings()
        for budget in (BudgetSpec(ratio=0.5), BudgetSpec(max_tokens=100), BudgetSpec(min_coverage=0.6)):
            for has_query in (False, True):
                with self.subTest(budget=budget, query=has_query):
                    self.assertEqual(settings.resolve_budget(budget, "bge-m3", has_query), budget)

    def test_empty_budget_is_medium(self) -> None:
        settings = SkimSettings()
        self.assertEqual(settings.resolve_budget(BudgetSpec(), "bge-m3"), BudgetSpec(min_coverage=0.87))
        self.assertEqual(settings.resolve_budget(BudgetSpec(), "bge-m3", True), BudgetSpec(ratio=0.3))


class CondenseTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.store = ResultStore(8)

    def tearDown(self) -> None:
        logger.set_backend("console")

    def run_condense(self, query=None, settings=None, **values):
        settings = settings or settings_with()
        return condense(DOC, query=query, params=build_params(settings, **values), settings=settings,
                        client=FakeEmbeddingClient(), store=self.store).report

    def test_the_query_switches_focus_and_preset(self) -> None:
        plain = self.run_condense()
        self.assertEqual((plain.theme_mode, plain.budget_length, plain.budget_mode, plain.budget_value),
                         ("section", "medium", "min_coverage", 0.87))
        self.assertEqual(plain.params.budget, BudgetSpec(min_coverage=0.87))
        query = self.run_condense(query="cosine similarity")
        self.assertEqual((query.theme_mode, query.budget_length, query.budget_mode, query.budget_value),
                         ("query", "medium", "ratio", 0.3))
        blank = self.run_condense(query="   ")
        self.assertEqual((blank.theme_mode, blank.budget_mode), ("section", "min_coverage"))

    def test_presets_and_explicit_budgets(self) -> None:
        short = self.run_condense(length="short")
        self.assertEqual((short.budget_length, short.budget_value), ("short", 0.815))
        explicit = self.run_condense(min_coverage=0.6)
        self.assertEqual((explicit.budget_length, explicit.budget_mode, explicit.budget_value),
                         (None, "min_coverage", 0.6))
        default = self.run_condense(settings=settings_with(selection={"budget": {"length": "long"}}))
        self.assertEqual((default.budget_length, default.budget_value), ("long", 0.925))

    def test_longer_presets_keep_more(self) -> None:
        for query in (None, "cosine similarity"):
            with self.subTest(query=query):
                tokens = [self.run_condense(query=query, length=length).result_tokens for length in LENGTHS]
                self.assertEqual(tokens, sorted(tokens))


class InterfacesTest(InterfaceTestCase):
    def test_cli_and_mcp_resolve_the_same_preset(self) -> None:
        tools = self.tools()
        for query in (None, "cosine"):
            with self.subTest(query=query):
                extra = ["--query", query] if query else []
                _code, out, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--json",
                                            "--length", "short", *extra)
                cli = json.loads(out)
                mcp = json.loads(tools["skim_condense_text"](path=str(self.doc), structured=True, query=query,
                                                             length="short"))
                self.assertEqual(cli, mcp)
                self.assertEqual(cli["report"]["budget_length"], "short")
                self.assertEqual(cli["report"]["budget_mode"], "ratio" if query else "min_coverage")

    def test_analyze_with_a_preset(self) -> None:
        _code, out, _err = self.cli("analyze", str(self.doc), "--config", str(self.config), "--length", "long")
        report = json.loads(out)["report"]
        self.assertEqual((report["budget_length"], report["budget_mode"]), ("long", "min_coverage"))
        _code, out, _err = self.cli("analyze", str(self.doc), "--config", str(self.config))
        self.assertEqual(json.loads(out)["report"]["budget_mode"], "none")


if __name__ == "__main__":
    unittest.main()
