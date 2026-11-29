"""Selection defaults for calls with a query (``query_selection``)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skim import logger
from skim.api import build_params, condense
from skim.errors import ConfigurationError
from skim.settings import SkimSettings
from skim.store import ResultStore

from fake_embedder import FakeEmbeddingClient
from test_api import DOC
from test_interfaces import InterfaceTestCase


def settings_with(**data) -> SkimSettings:
    return SkimSettings.from_dict({"implementation": "python", **data})


class PrecedenceTest(unittest.TestCase):
    PROFILE = {"embedding": {"model": "m", "models": {"m": {
        "selection": {"tau": 1.0, "lexical_weight": 0.5},
        "query_selection": {"tau": 0.3, "theme_mode": "query"},
    }}}}

    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_without_query_only_selection_layers_apply(self) -> None:
        settings = settings_with(**self.PROFILE, selection={"tau": 2.0}, query_selection={"tau": 0.4})
        params = settings.selection_defaults()
        self.assertEqual((params.tau, params.lexical_weight, params.theme_mode), (2.0, 0.5, None))

    def test_with_query_the_specific_layer_wins(self) -> None:
        # the profile's query layer beats the file's general layer
        settings = settings_with(**self.PROFILE, selection={"tau": 2.0, "theme_mode": "section"})
        params = settings.selection_defaults(query=True)
        self.assertEqual((params.tau, params.theme_mode, params.lexical_weight), (0.3, "query", 0.5))
        # the file's query layer beats everything
        settings = settings_with(**self.PROFILE, query_selection={"tau": 0.4, "budget": {"ratio": 0.3}})
        params = settings.selection_defaults(query=True)
        self.assertEqual((params.tau, params.budget.ratio, params.budget.min_coverage), (0.4, 0.3, None))
        # include_file=False gives the model's defaults alone
        self.assertEqual(settings.selection_defaults(include_file=False, query=True).tau, 0.3)

    def test_null_theme_mode_restores_auto(self) -> None:
        settings = settings_with(selection={"theme_mode": "section"}, query_selection={"theme_mode": None})
        self.assertEqual(settings.selection_defaults().theme_mode, "section")
        self.assertIsNone(settings.selection_defaults(query=True).theme_mode)

    def test_empty_layers_change_nothing(self) -> None:
        # a model without a profile: no query layer anywhere
        settings = settings_with(embedding={"model": "plain"})
        self.assertEqual(settings.selection_defaults(), settings.selection_defaults(query=True))

    def test_built_in_profiles_have_a_query_layer(self) -> None:
        for model in ("bge-m3", "embeddinggemma:latest", "embeddinggemma-2:270m"):
            with self.subTest(model=model):
                settings = settings_with(embedding={"model": model})
                plain, query = settings.selection_defaults(), settings.selection_defaults(query=True)
                self.assertEqual((plain.theme_mode, plain.tau, plain.budget.mode), ("section", 3.0, "min_coverage"))
                self.assertEqual((query.theme_mode, query.tau, query.relevance_normalization, query.budget.ratio),
                                 (None, 0.3, "rank", 0.3))

    def test_validation(self) -> None:
        for data in (
            {"query_selection": {"tau": -1}},
            {"query_selection": {"colour": 1}},
            {"query_selection": []},
            {"embedding": {"models": {"m": {"query_selection": {"lexical_weight": -3}}}}},
            {"embedding": {"models": {"m": {"query_selection": {"gamma": 0.5}}}}},
        ):
            with self.subTest(data=data):
                with self.assertRaises(ConfigurationError):
                    settings_with(**data)
        # the query mode is fine in a query layer
        settings_with(query_selection={"theme_mode": "query"})

    def test_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            settings = settings_with(query_selection={"tau": 0.3, "relevance_normalization": "rank"})
            settings.save(path)
            data = json.loads(path.read_text("utf-8"))
            self.assertEqual(data["query_selection"], {"tau": 0.3, "relevance_normalization": "rank"})
            self.assertEqual(SkimSettings.load(path).selection_defaults(query=True).relevance_normalization, "rank")


class BuildParamsTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_query_chooses_the_defaults(self) -> None:
        settings = settings_with(embedding={"model": "plain"}, query_selection={"tau": 0.3})
        self.assertIsNone(build_params(settings).tau)
        self.assertIsNone(build_params(settings, query="   ").tau)
        self.assertEqual(build_params(settings, query="cats").tau, 0.3)
        self.assertEqual(build_params(settings, query="cats", tau=0.8).tau, 0.8)

    def test_condense_uses_the_query_layer(self) -> None:
        settings = settings_with(query_selection={"tau": 0.3, "budget": {"ratio": 0.5}})
        store = ResultStore(8)
        with_query = condense(DOC, query="cosine similarity", settings=settings, client=FakeEmbeddingClient(),
                              store=store)
        self.assertEqual(with_query.report.params.tau, 0.3)
        self.assertEqual(with_query.report.budget_mode, "ratio")
        without = condense(DOC, settings=settings, client=FakeEmbeddingClient(), store=store)
        self.assertEqual(without.report.params.tau, 3.0)  # the bge-m3 profile without a query
        self.assertEqual(without.report.budget_mode, "min_coverage")


class InterfacesTest(InterfaceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.config.write_text(json.dumps({"implementation": "python", "query_selection": {"tau": 0.3}}),
                               encoding="utf-8")

    def test_cli_and_mcp_apply_the_query_layer(self) -> None:
        tools = self.tools()
        _code, out, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--json",
                                    "--query", "cosine", "--ratio", "0.5")
        cli = json.loads(out)
        self.assertEqual(cli["report"]["params"]["tau"], 0.3)
        mcp = json.loads(tools["skim_condense_text"](path=str(self.doc), structured=True, query="cosine", ratio=0.5))
        self.assertEqual(cli, mcp)
        _code, out, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--json",
                                    "--ratio", "0.5")
        self.assertEqual(json.loads(out)["report"]["params"]["tau"], 3.0)  # the bge-m3 profile without a query
        _code, out, _err = self.cli("analyze", str(self.doc), "--config", str(self.config), "--query", "cosine")
        self.assertEqual(json.loads(out)["report"]["params"]["tau"], 0.3)


if __name__ == "__main__":
    unittest.main()
