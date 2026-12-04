from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from unified_ai_client import ModelInfo

from skim import logger
from skim.embedding import Embedder, EmbeddingCacheFile, UacEmbeddingClient, cache_path_for, listed_name
from skim.errors import EmbeddingContextError, EmbeddingProviderError, ParameterError, SkimError
from skim.settings import EmbeddingSettings, SkimSettings
from skim.tokens import TokenEstimator

from fake_embedder import FakeEmbeddingClient

EST = TokenEstimator(4.0)
_GEMMA = SkimSettings().embedding.models["embeddinggemma"]
GEMMA_DOC = _GEMMA.document_prefix
GEMMA_QUERY = _GEMMA.query_prefix


def make(client: FakeEmbeddingClient | None = None, **overrides: object) -> tuple[Embedder, FakeEmbeddingClient]:
    client = client or FakeEmbeddingClient(prefixes=(GEMMA_DOC, GEMMA_QUERY))
    settings = EmbeddingSettings(**overrides)
    return Embedder(settings, client), client


class OptionsTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_options_and_spare_gpu_on_every_call(self) -> None:
        embedder, client = make(keep_alive="30s", batch_size=2)
        embedder.embed_units(["a b", "c d", "e f"], EST)
        embedder.embed_query("q", EST)
        self.assertEqual(client.call_count, 3)
        for _kind, _texts, options in client.calls:
            self.assertEqual(options, {"truncate": False, "keep_alive": "30s", "context_size": 8192,
                                       "num_batch": 8192})
        self.assertEqual(client.spare_gpu_flags, [True, True, True])
        self.assertTrue(embedder.spare_gpu)

    def test_spare_gpu_reaches_retries_and_splits(self) -> None:
        client = FakeEmbeddingClient(max_chars=40)
        embedder, _ = make(client, model="bge-m3", batch_size=4)
        embedder.embed_units(["short", "x " * 40], EST)
        self.assertGreater(client.call_count, 2)
        self.assertTrue(all(client.spare_gpu_flags))

    def test_without_spare_gpu_and_threads(self) -> None:
        embedder, client = make(spare_gpu=False, num_thread=4)
        options = embedder.request_options()
        self.assertNotIn("num_gpu", options)
        self.assertEqual(options["num_thread"], 4)
        self.assertFalse(embedder.spare_gpu)
        embedder.embed_query("q", EST)
        self.assertEqual(client.spare_gpu_flags, [False])

    def test_other_provider_gets_no_model_options(self) -> None:
        embedder, client = make(provider="openai", model="text-embedding-3-small")
        embedder.embed_units(["x"], EST)
        self.assertEqual(client.calls[0][2], {})
        self.assertEqual(client.spare_gpu_flags, [False])
        self.assertFalse(embedder.spare_gpu)
        self.assertFalse(embedder.profile_found)


class PrefixTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_document_and_query_prefixes(self) -> None:
        embedder, client = make(model="embeddinggemma-2:270m")
        embedder.embed_units(["unit text"], EST)
        embedder.embed_query("the query", EST)
        self.assertEqual(client.calls[0], ("batch", [GEMMA_DOC + "unit text"], client.calls[0][2]))
        self.assertEqual(client.calls[1][0:2], ("one", [GEMMA_QUERY + "the query"]))

    def test_no_prefix_for_bge(self) -> None:
        embedder, client = make()
        embedder.embed_units(["unit"], EST)
        self.assertEqual(client.texts_sent(), ["unit"])


class BatchingTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_one_call_per_batch_in_order(self) -> None:
        embedder, client = make(batch_size=4)
        texts = [f"text number {i}" for i in range(10)]
        outcome = embedder.embed_units(texts, EST)
        self.assertEqual([len(t) for _k, t, _o in client.calls], [4, 4, 2])
        self.assertEqual(outcome.vectors, [client.vector(t) for t in texts])
        self.assertEqual(outcome.warnings, [])

    def test_long_units_are_isolated(self) -> None:
        long_text = "word " * 400
        from skim.settings import ModelProfile

        embedder, client = make(batch_size=8, model="tiny", models={"tiny": ModelProfile(context_tokens=100)})
        embedder.embed_units(["short one", long_text, "short two"], EST)
        self.assertEqual([t for _k, t, _o in client.calls], [["short one", "short two"], [long_text]])

    def test_empty_input(self) -> None:
        embedder, client = make()
        self.assertEqual(embedder.embed_units([], EST).vectors, [])
        self.assertEqual(client.call_count, 0)


class ContextOverflowTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.texts = [f"sentence {i} " + ("long " * 40 if i == 5 else "short") for i in range(10)]

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_culprit_found_and_split_without_resending_good_batches(self) -> None:
        client = FakeEmbeddingClient(max_chars=120)
        embedder, _ = make(client, batch_size=4)
        outcome = embedder.embed_units(self.texts, EST, ids=list(range(100, 110)))
        sent = client.texts_sent()
        for i in (0, 1, 2, 3, 8, 9):
            self.assertEqual(sent.count(self.texts[i]), 1, f"text {i} was requested again")
        for i in (4, 6, 7):
            self.assertEqual(sent.count(self.texts[i]), 2)
        self.assertEqual(outcome.split_positions, [5])
        self.assertEqual(len(outcome.warnings), 1)
        self.assertIn("Unit 105", outcome.warnings[0])
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in outcome.vectors[5])), 1.0)
        pieces = [t for t in sent if t != self.texts[5] and t in self.texts[5]]
        self.assertGreaterEqual(len(pieces), 2)
        self.assertGreaterEqual(len([t for t in pieces if len(t) <= 120]), 2)

    def test_error_policy(self) -> None:
        client = FakeEmbeddingClient(max_chars=120)
        embedder, _ = make(client, batch_size=4, oversize_policy="error")
        with self.assertRaises(EmbeddingContextError) as caught:
            embedder.embed_units(self.texts, EST, ids=list(range(100, 110)))
        self.assertEqual(caught.exception.unit_ids, [105])

    def test_piece_that_cannot_shrink(self) -> None:
        client = FakeEmbeddingClient(max_chars=5)
        embedder, _ = make(client)
        with self.assertRaises(EmbeddingContextError):
            embedder.embed_units(["a moderately long sentence that never fits"], EST)

    def test_query_overflow(self) -> None:
        client = FakeEmbeddingClient(max_chars=60)
        embedder, _ = make(client)
        vector = embedder.embed_query("a query that is definitely longer than sixty characters in total", EST)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in vector)), 1.0)
        embedder_err, _ = make(FakeEmbeddingClient(max_chars=60), oversize_policy="error")
        with self.assertRaises(ParameterError):
            embedder_err.embed_query("a query that is definitely longer than sixty characters in total", EST)
        embedder_tiny, _ = make(FakeEmbeddingClient(max_chars=3))
        with self.assertRaises(ParameterError):
            embedder_tiny.embed_query("a query that is definitely longer than sixty characters", EST)

    def test_passage_that_cannot_shrink_names_the_section_text(self) -> None:
        # Passages are split whatever the policy; one that never fits is not reported as a query.
        embedder, _ = make(FakeEmbeddingClient(max_chars=5), oversize_policy="error")
        with self.assertRaises(SkimError) as caught:
            embedder.embed_passages(["a moderately long section text that never fits"], EST)
        self.assertNotIsInstance(caught.exception, ParameterError)
        self.assertIn("section text", str(caught.exception))


class ProviderErrorTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_provider_failures_become_one_error_type(self) -> None:
        client = FakeEmbeddingClient()
        embedder, _ = make(client)
        failure = ConnectionError("connection refused")
        with mock.patch.object(client, "embed_batch", side_effect=failure):
            for call in (lambda: embedder.embed_units(["a"], EST), lambda: embedder.embed_passages(["a"], EST)):
                with self.assertRaises(EmbeddingProviderError) as caught:
                    call()
                self.assertIs(caught.exception.cause, failure)
                self.assertIn("connection refused", str(caught.exception))
        with mock.patch.object(client, "embed_one", side_effect=TimeoutError()):
            with self.assertRaises(EmbeddingProviderError) as caught:
                embedder.embed_query("q", EST)
        self.assertIn("'ollama' failed with model 'bge-m3': TimeoutError", str(caught.exception))


class MalformedClientTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_wrong_count_empty_and_mixed_dimensions(self) -> None:
        client = FakeEmbeddingClient()
        embedder, _ = make(client)
        with mock.patch.object(client, "embed_batch", return_value=[[1.0]]):
            with self.assertRaises(SkimError):
                embedder.embed_units(["a", "b"], EST)
        with mock.patch.object(client, "embed_batch", return_value=[[]]):
            with self.assertRaises(SkimError):
                embedder.embed_units(["a"], EST)
        with mock.patch.object(client, "embed_batch", return_value=[[1.0], [1.0, 2.0]]):
            with self.assertRaises(SkimError):
                embedder.embed_units(["a", "b"], EST)

    def test_single_retry_wrong_count(self) -> None:
        client = FakeEmbeddingClient(max_chars=10)
        embedder, _ = make(client)
        original = client.embed_batch

        def flaky(texts: list[str], options: dict) -> list[list[float]]:
            if len(texts) == 1:
                return []
            return original(texts, options)

        with mock.patch.object(client, "embed_batch", side_effect=flaky):
            with self.assertRaises(SkimError):
                embedder.embed_units(["short", "much longer text"], EST)


class CacheTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()
        logger.set_backend("console")

    def test_path_and_round_trip(self) -> None:
        path = cache_path_for(self.dir / "doc.md")
        self.assertEqual(path.name, "doc.md.skim-embeddings.json")
        EmbeddingCacheFile(key="k", model="m", vectors=[[1.0, 2.0]], warnings=["w"]).save(path)
        loaded = EmbeddingCacheFile.load(path)
        self.assertEqual(loaded, EmbeddingCacheFile(key="k", model="m", vectors=[[1.0, 2.0]], warnings=["w"]))

    def test_missing_corrupt_and_unknown(self) -> None:
        path = self.dir / "c.json"
        self.assertIsNone(EmbeddingCacheFile.load(path))
        path.write_text("{oops", encoding="utf-8")
        self.assertIsNone(EmbeddingCacheFile.load(path))
        path.write_text("[]", encoding="utf-8")
        self.assertIsNone(EmbeddingCacheFile.load(path))
        path.write_text(json.dumps({"key": "x", "extra": 1}), encoding="utf-8")
        self.assertEqual(EmbeddingCacheFile.load(path).key, "x")

    def test_key_changes_with_text_model_and_prefix(self) -> None:
        base, _ = make()
        key = base.cache_key(["a", "b"])
        self.assertEqual(key, make()[0].cache_key(["a", "b"]))
        self.assertNotEqual(key, base.cache_key(["a", "c"]))
        self.assertNotEqual(key, make(model="other")[0].cache_key(["a", "b"]))
        gemma, _ = make(model="embeddinggemma")
        changed, _ = make(model="embeddinggemma")
        changed.profile = type(changed.profile)(document_prefix="x: ", context_tokens=2048)
        self.assertNotEqual(gemma.cache_key(["a"]), changed.cache_key(["a"]))


class UacClientTest(unittest.TestCase):
    def test_delegates_to_library(self) -> None:
        client = UacEmbeddingClient("ollama", "bge-m3")
        with mock.patch("unified_ai_client.get_embeddings", return_value=[[1.0]]) as batch, \
                mock.patch("unified_ai_client.get_embedding", return_value=[2.0]) as one:
            self.assertEqual(client.embed_batch(["a"], {"truncate": False}, spare_gpu=True), [[1.0]])
            self.assertEqual(client.embed_one("q", {}), [2.0])
        batch.assert_called_once_with("ollama", "bge-m3", ["a"], extra_options={"truncate": False}, spare_gpu=True)
        one.assert_called_once_with("ollama", "bge-m3", "q", extra_options=None, spare_gpu=False)

    def test_context_length_lookup(self) -> None:
        listed = [ModelInfo(id="mystery:latest", provider="ollama", context_length=4096),
                  ModelInfo(id="silent:1b", provider="ollama")]
        cases = [("mystery", (4096, "")), ("mystery:latest", (4096, "")), ("silent:1b", (None, "does not report")),
                 ("absent", (None, "does not list it"))]
        with mock.patch("unified_ai_client.list_models", return_value=listed):
            for model, (tokens, note) in cases:
                with self.subTest(model=model):
                    found, reason = UacEmbeddingClient("ollama", model).context_length()
                    self.assertEqual(found, tokens)
                    self.assertIn(note, reason)
        with mock.patch("unified_ai_client.list_models", side_effect=OSError("refused")):
            self.assertEqual(UacEmbeddingClient("ollama", "x").context_length(),
                             (None, "the models of 'ollama' could not be listed: refused"))


class ReportedContextTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_unknown_model_uses_reported_context(self) -> None:
        embedder, _client = make(FakeEmbeddingClient(context=4096), model="mystery")
        self.assertFalse(embedder.profile_found)
        self.assertEqual(embedder.profile.context_tokens, 4096)
        self.assertEqual(embedder.request_options()["context_size"], 4096)
        self.assertEqual(embedder.request_options()["num_batch"], 4096)
        self.assertIn("context of 4096 tokens (as reported by 'ollama')", embedder.profile_warning())

    def test_reported_context_is_capped(self) -> None:
        embedder, _client = make(FakeEmbeddingClient(context=262144), model="mystery")
        self.assertEqual(embedder.profile.context_tokens, 8192)
        self.assertEqual(embedder.request_options()["context_size"], 8192)
        self.assertIn("'ollama' reports 262144, capped by embedding.max_reported_context", embedder.profile_warning())
        embedder, _client = make(FakeEmbeddingClient(context=262144), model="mystery", max_reported_context=32768)
        self.assertEqual(embedder.profile.context_tokens, 32768)

    def test_unknown_model_without_report_keeps_default(self) -> None:
        embedder, _client = make(FakeEmbeddingClient(), model="mystery")
        self.assertEqual(embedder.profile.context_tokens, 2048)
        self.assertIn("context assumed 2048 tokens (the fake does not report it)", embedder.profile_warning())

    def test_effective_profile_is_what_the_embedder_uses(self) -> None:
        settings = EmbeddingSettings(model="mystery")
        for reported, reason in ((4096, ""), (262144, ""), (None, "the fake does not report it")):
            with self.subTest(reported=reported):
                embedder, _client = make(FakeEmbeddingClient(context=reported), model="mystery")
                profile, note = settings.effective_profile("mystery", reported, reason)
                self.assertEqual(embedder.profile, profile)
                self.assertEqual(embedder.profile_warning(), note)
        self.assertEqual(settings.effective_profile("bge-m3", 4096)[1], None)

    def test_listed_name(self) -> None:
        self.assertEqual(listed_name(["mystery:latest", "x"], "mystery"), "mystery:latest")
        self.assertEqual(listed_name(["mystery", "mystery:latest"], "mystery"), "mystery")
        self.assertIsNone(listed_name(["other"], "mystery"))

    def test_profile_wins_over_report(self) -> None:
        client = FakeEmbeddingClient(context=4096)
        with mock.patch.object(client, "context_length", wraps=client.context_length) as lookup:
            embedder, _client = make(client, model="bge-m3")
        lookup.assert_not_called()
        self.assertEqual(embedder.profile.context_tokens, 8192)
        self.assertIsNone(embedder.profile_warning())


if __name__ == "__main__":
    unittest.main()
