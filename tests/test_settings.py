from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from skim import logger
from skim.errors import ConfigurationError
from skim.models import BudgetSpec
from skim.settings import (
    EmbeddingSettings,
    ModelProfile,
    SkimSettings,
    resolve_config_path,
)
from skim.embedding import apply_to_client
import skim.embedding as embedding_module
import skim.serialization as serialization_module
import skim.settings as settings_module

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write(directory: Path, data: object, name: str = "config.json") -> Path:
    path = directory / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class SettingsLoadTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()
        logger.set_backend("console")

    def test_defaults_are_valid(self) -> None:
        settings = SkimSettings()
        settings.validate()
        self.assertEqual(settings.embedding.model, "bge-m3")
        self.assertIs(settings.embedding.spare_gpu, True)
        self.assertEqual(settings.selection.budget, BudgetSpec(length="medium"))
        self.assertEqual(set(settings.embedding.models), {"bge-m3", "embeddinggemma", "embeddinggemma-2"})

    def test_example_file_matches_defaults(self) -> None:
        example = SkimSettings.load(PROJECT_ROOT / "config.json.example")
        self.assertEqual(example, SkimSettings())

    def test_save_round_trip(self) -> None:
        settings = SkimSettings.load(_write(self.dir, {"embedding": {"model": "embeddinggemma-2:270m"},
                                                       "selection": {"lexical_weight": 0.3,
                                                                     "budget": {"length": "short"}}}))
        path = self.dir / "saved.json"
        settings.save(path)
        self.assertEqual(SkimSettings.load(path), settings)
        self.assertFalse(path.with_name("saved.json.tmp").exists())
        example = json.loads((PROJECT_ROOT / "config.json.example").read_text("utf-8"))
        self.assertEqual(SkimSettings().to_dict(), example)
        saved = json.loads(path.read_text("utf-8"))
        self.assertEqual(saved["selection"]["budget"]["length"], "short")
        self.assertEqual(saved["selection"]["lexical_weight"], 0.3)

    def test_selection_defaults_are_a_copy(self) -> None:
        settings = SkimSettings.load(_write(self.dir, {"selection": {"lexical_weight": 0.2}}))
        params = settings.selection_defaults()
        self.assertEqual((params.budget, params.lexical_weight), (BudgetSpec(length="medium"), 0.2))
        params.atomic_policies["code"] = "drop"
        params.budget.length = "long"
        self.assertEqual(settings.selection.atomic_policies["code"], "select")
        self.assertEqual(settings.selection.budget.length, "medium")

    def test_profile_key(self) -> None:
        embedding = SkimSettings().embedding
        self.assertEqual(embedding.profile_key("embeddinggemma-2:270m"), "embeddinggemma-2")
        self.assertEqual(embedding.profile_key("embeddinggemma-2:740m"), "embeddinggemma-2")
        self.assertEqual(embedding.profile_key("embeddinggemma:latest"), "embeddinggemma")
        self.assertEqual(embedding.profile_key("bge-m3-custom:q8"), "bge-m3")
        self.assertEqual(embedding.profile_key("bge-m3:latest"), "bge-m3")
        self.assertIsNone(embedding.profile_key("unknown"))

    def test_save_refuses_invalid_settings(self) -> None:
        path = _write(self.dir, {"implementation": "python"})
        settings = SkimSettings.load(path)
        settings.embedding.spare_gpu = "yes"  # type: ignore[assignment]
        with self.assertRaises(ConfigurationError):
            settings.save(path)
        self.assertEqual(json.loads(path.read_text("utf-8")), {"implementation": "python"})

    def test_missing_keys_fall_back_to_defaults(self) -> None:
        path = _write(self.dir, {"embedding": {"model": "embeddinggemma-2:270m"}})
        settings = SkimSettings.load(path)
        self.assertEqual(settings.embedding.model, "embeddinggemma-2:270m")
        self.assertEqual(settings.embedding.batch_size, 32)
        self.assertIn("bge-m3", settings.embedding.models)

    def test_unknown_keys_are_dropped_with_warning(self) -> None:
        path = _write(self.dir, {"bogus": 1, "embedding": {"nonsense": True, "device": "gpu"}})
        with mock.patch.object(serialization_module, "log_warning") as warn:
            settings = SkimSettings.load(path)
        self.assertEqual(settings, SkimSettings())
        messages = " ".join(call.args[0] for call in warn.call_args_list)
        for key in ("bogus", "nonsense", "device"):
            self.assertIn(key, messages)

    def test_unsupported_selection_keys_are_dropped_with_warning(self) -> None:
        path = _write(self.dir, {"selection": {"tau": 0.3, "theme_mode": "section", "relevance_normalization": "rank",
                                               "gamma": 0.2},
                                 "query_selection": {"tau": 0.3},
                                 "segmentation": {"atomic_chunk_tokens": 20}})
        with mock.patch.object(serialization_module, "log_warning") as warn:
            settings = SkimSettings.load(path)
        self.assertEqual(settings, SkimSettings())
        messages = " ".join(call.args[0] for call in warn.call_args_list)
        for key in ("tau", "theme_mode", "relevance_normalization", "gamma", "query_selection", "atomic_chunk_tokens"):
            self.assertIn(key, messages)

    def test_profile_selection_layers_are_rejected(self) -> None:
        for key in ("selection", "query_selection"):
            with self.subTest(key=key):
                path = _write(self.dir, {"embedding": {"models": {"bge-m3": {key: {"tau": 0.4}}}}})
                with self.assertRaisesRegex(ConfigurationError, "length_targets"):
                    SkimSettings.load(path)

    def test_model_entries_merge_over_builtin(self) -> None:
        path = _write(self.dir, {"embedding": {"models": {
            "embeddinggemma": {"context_tokens": 1024},
            "custom": {"query_prefix": "q: "},
        }}})
        models = SkimSettings.load(path).embedding.models
        self.assertEqual(models["embeddinggemma"].context_tokens, 1024)
        self.assertEqual(models["embeddinggemma"].query_prefix, "task: search result | query: ")
        self.assertEqual(models["custom"], ModelProfile(query_prefix="q: "))
        self.assertIn("bge-m3", models)

    def test_budget_is_replaced_not_merged(self) -> None:
        path = _write(self.dir, {"selection": {"budget": {"ratio": 0.4}}})
        budget = SkimSettings.load(path).selection.budget
        self.assertEqual(budget.mode, "ratio")
        self.assertIsNone(budget.min_coverage)

    def test_atomic_policies_merge(self) -> None:
        path = _write(self.dir, {"selection": {"atomic_policies": {"code": "drop"}}})
        policies = SkimSettings.load(path).selection.atomic_policies
        self.assertEqual(policies["code"], "drop")
        self.assertEqual(policies["front_matter"], "drop")
        self.assertEqual(policies["image"], "keep")

    def test_invalid_values_raise(self) -> None:
        cases = [
            {"embedding": {"spare_gpu": "yes"}},
            {"embedding": {"spare_gpu": 1}},
            {"embedding": {"oversize_policy": "truncate"}},
            {"embedding": {"batch_size": 0}},
            {"embedding": {"max_reported_context": 0}},
            {"embedding": {"isolate_ratio": 1.5}},
            {"embedding": {"model": ""}},
            {"embedding": {"models": {"x": {"context_tokens": -1}}}},
            {"implementation": "cuda"},
            {"segmentation": {"default_language": "fr"}},
            {"segmentation": {"max_section_tokens": 0}},
            {"segmentation": {"split_list_items": "yes"}},
            {"segmentation": {"reference_headings": "References"}},
            {"segmentation": {"reference_headings": ["References", ""]}},
            {"selection": {"atomic_policies": {"references": "maybe"}}},
            {"embedding": {"models": {"bge-m3": {"length_targets": {"short": 0.8, "medium": 0.9}}}}},
            {"embedding": {"models": {"bge-m3": {"length_targets": {"short": 0.8, "medium": 0.9, "long": 1.2}}}}},
            {"embedding": {"models": {"bge-m3": {"length_targets": {"short": 0.9, "medium": 0.9, "long": 0.95}}}}},
            {"embedding": {"models": {"bge-m3": {"length_targets": {"short": "a", "medium": 0.9, "long": 0.95}}}}},
            {"embedding": {"models": {"bge-m3": {"length_targets": [0.8, 0.9, 0.95]}}}},
            {"languages": {"en": {"token_chars": 0}}},
            {"state": {"max_results": 0}},
            {"selection": {"budget": {"ratio": 0.5, "max_tokens": 100}}},
            {"selection": {"budget": {"length": "tiny"}}},
            {"selection": {"lexical_weight": -1}},
            {"selection": {"atomic_policies": {"code": "maybe"}}},
            {"embedding": "not an object"},
            {"embedding": {"models": {"x": 3}}},
            {"embedding": {"models": []}},
        ]
        for data in cases:
            with self.subTest(data=data):
                with self.assertRaises(ConfigurationError):
                    SkimSettings.load(_write(self.dir, data))

    def test_invalid_json_raises(self) -> None:
        path = self.dir / "config.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ConfigurationError):
            SkimSettings.load(path)
        path.write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(ConfigurationError):
            SkimSettings.load(path)

    def test_from_dict(self) -> None:
        settings = SkimSettings.from_dict({"implementation": "python"})
        self.assertEqual(settings.implementation, "python")
        round_trip = SkimSettings.from_dict(settings.to_dict())
        self.assertEqual(round_trip, settings)


class ConfigPathTest(unittest.TestCase):
    def test_explicit_missing_path_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_config_path("does/not/exist.json")

    def test_cwd_has_priority_over_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd_file = _write(Path(tmp), {})
            with mock.patch.object(Path, "cwd", return_value=Path(tmp)):
                self.assertEqual(resolve_config_path(), cwd_file)

    def test_no_file_gives_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(Path, "cwd", return_value=Path(tmp)), \
                    mock.patch.object(settings_module, "_PROJECT_ROOT", Path(tmp)):
                self.assertIsNone(resolve_config_path())
                self.assertEqual(SkimSettings.load(), SkimSettings())


class ModelProfileTest(unittest.TestCase):
    def test_lookup_order(self) -> None:
        emb = EmbeddingSettings()
        self.assertEqual(emb.profile("bge-m3")[0].context_tokens, 8192)
        self.assertEqual(emb.profile("bge-m3:latest")[0].context_tokens, 8192)
        profile, found = emb.profile("embeddinggemma-2:270m")
        self.assertTrue(found)
        self.assertEqual(profile.document_prefix, "title: none | text: ")
        profile, found = emb.profile("unknown-model")
        self.assertFalse(found)
        self.assertEqual(profile, ModelProfile())

    def test_longest_prefix_wins(self) -> None:
        emb = EmbeddingSettings(models={"e5": ModelProfile(context_tokens=1), "e5-large": ModelProfile(context_tokens=2)})
        self.assertEqual(emb.profile("e5-large-v2")[0].context_tokens, 2)


class ApplyToClientTest(unittest.TestCase):
    def setUp(self) -> None:
        embedding_module._applied = None

    def tearDown(self) -> None:
        embedding_module._applied = None

    def test_registers_only_set_values_once(self) -> None:
        with mock.patch("unified_ai_client.configure_provider") as configure:
            apply_to_client(EmbeddingSettings(url="http://host:1", timeout=30))
            apply_to_client(EmbeddingSettings(url="http://host:1", timeout=30))
        configure.assert_called_once_with("ollama", url="http://host:1", timeout=30)

    def test_nothing_registered_without_url_or_timeout(self) -> None:
        with mock.patch("unified_ai_client.configure_provider") as configure:
            apply_to_client(EmbeddingSettings())
        configure.assert_not_called()

    def test_reregisters_on_change(self) -> None:
        with mock.patch("unified_ai_client.configure_provider") as configure:
            apply_to_client(EmbeddingSettings(url="http://a"))
            apply_to_client(EmbeddingSettings(url="http://b"))
        self.assertEqual(configure.call_count, 2)


if __name__ == "__main__":
    unittest.main()
