from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from skim import logger
from skim.analysis import detect_input_format, prepare_analysis
from skim.errors import BackendUnavailableError, ConfigurationError, ParameterError
from skim.segmentation import gap_depths
from skim.settings import SkimSettings
from skim.vector_ops import NumpyBackend, PythonBackend, get_backend, numpy_available
import skim.vector_ops as vector_ops
import skim.embedding as embedding_module

from fake_embedder import FakeEmbeddingClient
from support import analyze_text, backends, make_settings, topic_vector

_GEMMA = SkimSettings().embedding.models["embeddinggemma"]
GEMMA_DOC = _GEMMA.document_prefix
GEMMA_QUERY = _GEMMA.query_prefix


class BackendTest(unittest.TestCase):
    ROWS = [[3.0, 4.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]

    def _all(self) -> list:
        return [get_backend(name) for name in backends()]

    def test_operations_agree(self) -> None:
        results = []
        for backend in self._all():
            matrix = backend.normalize_rows(self.ROWS)
            block = backend.similarity_block(matrix, [0, 1, 2, 3, 4])
            size = 5
            sims = [[backend.block_value(block, i, j) for j in range(size)] for i in range(size)]
            weights = [1.0, 2.0, 0.5, 1.0, 0.0]
            cover = [0.0, 0.3, 0.0, 0.0, 0.2]
            results.append({
                "row": backend.row(matrix, 0),
                "sims": sims,
                "cosines": backend.cosines(matrix, [0, 2], backend.normalize([1.0, 0.0, 0.0])),
                "pair": backend.pair_cosine(matrix, 0, 4),
                "centroid": backend.centroid(matrix, [0, 1]),
                "gains": backend.gains(block, weights, cover),
                "cover": backend.cover_update(block, cover, 0),
                "zero": backend.normalize([0.0, 0.0]),
            })
        reference = results[0]
        self.assertEqual(reference["row"], [0.6, 0.8, 0.0])
        self.assertEqual(reference["sims"][0][2], 0.0)
        self.assertEqual(reference["sims"][3][3], 0.0)
        self.assertEqual(reference["sims"][1][1], 1.0)
        self.assertEqual(reference["zero"], [0.0, 0.0])
        self.assertAlmostEqual(reference["cosines"][1], -1.0)
        for other in results[1:]:
            for key, value in reference.items():
                flat_ref = _flatten(value)
                flat_other = _flatten(other[key])
                self.assertEqual(len(flat_ref), len(flat_other), key)
                for a, b in zip(flat_ref, flat_other):
                    self.assertAlmostEqual(a, b, places=12, msg=key)

    def test_python_gain_formula(self) -> None:
        backend = PythonBackend()
        block = [[1.0, 0.5], [0.5, 1.0]]
        self.assertEqual(backend.gains(block, [1.0, 1.0], [0.0, 0.0]), [1.5, 1.5])
        gains = backend.gains(block, [1.0, 0.0], [0.8, 0.0])
        self.assertAlmostEqual(gains[0], 0.2)
        self.assertEqual(gains[1], 0.0)

    def test_centroid_of_nothing(self) -> None:
        for backend in self._all():
            with self.assertRaises(ValueError):
                backend.centroid(backend.normalize_rows([[1.0]]), [])

    def test_weighted_direction(self) -> None:
        self.assertEqual(vector_ops.weighted_direction([[3.0, 0.0], [0.0, 2.0]], [1.0, 2.0]), [0.6, 0.8])
        # each vector scaled to unit length first: the weights alone decide
        self.assertEqual(vector_ops.weighted_direction([[3.0, 0.0], [0.0, 1.0]], [3.0, 4.0], normalize_each=True),
                         [0.6, 0.8])
        self.assertEqual(vector_ops.weighted_direction([[0.0, 0.0]], [1.0], normalize_each=True), [0.0, 0.0])
        with self.assertRaises(ValueError):
            vector_ops.weighted_direction([], [])

    def test_backend_selection(self) -> None:
        self.assertEqual(get_backend("python").name, "python")
        self.assertEqual(get_backend("auto").name, "numpy" if numpy_available() else "python")
        with self.assertRaises(ConfigurationError):
            get_backend("gpu")

    def test_forced_numpy_without_numpy(self) -> None:
        with mock.patch.object(vector_ops, "_import_numpy", side_effect=ImportError("no numpy")):
            self.assertFalse(numpy_available())
            self.assertEqual(get_backend("auto").name, "python")
            with self.assertRaises(BackendUnavailableError) as caught:
                get_backend("numpy")
            self.assertIn("pip install numpy", str(caught.exception))

    @unittest.skipUnless(numpy_available(), "numpy not installed")
    def test_numpy_empty_matrix(self) -> None:
        self.assertEqual(NumpyBackend().normalize_rows([]).shape, (0, 0))


def _flatten(value: object) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    out: list[float] = []
    for item in value:  # type: ignore[union-attr]
        out.extend(_flatten(item))
    return out


class AnalysisTest(unittest.TestCase):
    TEXT = "# Cats\n\nCats purr. Cats sleep a lot.\n\n# Dogs\n\nDogs bark loudly. Dogs run fast.\n"

    def setUp(self) -> None:
        logger.set_backend("silent")
        embedding_module._applied = None

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_blocks_follow_leaf_sections(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis = analyze_text(self.TEXT, implementation=name)
                self.assertEqual([b.unit_ids for b in analysis.blocks], [[0, 1], [2, 3]])
                self.assertEqual(analysis.block_of, [0, 0, 1, 1])
                self.assertEqual(analysis.local_index, [0, 1, 0, 1])
                self.assertEqual(analysis.backend.name, name)
                self.assertEqual(analysis.document.language, "en")
                self.assertAlmostEqual(analysis.similarity(0, 0), 1.0)
                self.assertGreater(analysis.similarity(0, 1), analysis.similarity(0, 2))
                self.assertEqual(analysis.real_section_of(2), 2)

    def test_query_embedded_once_and_with_prefix(self) -> None:
        client = FakeEmbeddingClient(prefixes=(GEMMA_DOC, GEMMA_QUERY))
        settings = make_settings(embedding={"model": "embeddinggemma-2:270m"})
        analysis = prepare_analysis(self.TEXT, settings, client=client)
        calls = client.call_count
        self.assertTrue(all(t.startswith(GEMMA_DOC) for t in client.texts_sent()))
        first = analysis.query_vector("cats")
        self.assertEqual(client.call_count, calls + 1)
        self.assertEqual(client.calls[-1][1], [GEMMA_QUERY + "cats"])
        self.assertEqual(analysis.query_vector("cats"), first)
        self.assertEqual(client.call_count, calls + 1)
        analysis.query_vector("dogs")
        self.assertEqual(client.call_count, calls + 2)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in first)), 1.0)

    def test_lazy_values_are_computed_once_across_threads(self) -> None:
        client = FakeEmbeddingClient()
        analysis = prepare_analysis(self.TEXT, make_settings(), client=client)
        data = {f.name: getattr(analysis, f.name) for f in dataclasses.fields(analysis) if f.name != "_cache"}
        warnings = list(analysis.warnings)
        calls = client.call_count
        barrier = threading.Barrier(8)

        def use() -> None:
            barrier.wait()
            analysis.query_vector("cats")
            analysis.text_themes()
            analysis.layout()

        threads = [threading.Thread(target=use) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(client.call_count, calls + 2)  # one query, one batch of passages
        self.assertIs(analysis.layout(), analysis.layout())
        # the data fields never change after the analysis
        for name, value in data.items():
            self.assertIs(getattr(analysis, name), value, name)
        self.assertEqual(analysis.warnings, warnings)

    def test_properties_and_unknown_model_warning(self) -> None:
        analysis = analyze_text(self.TEXT, settings=make_settings(embedding={"model": "mystery"}))
        self.assertEqual((analysis.provider, analysis.model, analysis.spare_gpu), ("ollama", "mystery", True))
        self.assertTrue(any("No profile" in w for w in analysis.warnings))

    def test_language_handling(self) -> None:
        italian = "Il gatto è sul tavolo e la casa della nonna non è qui. Il cane dorme nella cuccia."
        self.assertEqual(analyze_text(italian).document.language, "it")
        self.assertEqual(analyze_text(italian, language="en").document.language, "en")
        with self.assertRaises(ParameterError):
            analyze_text(italian, language="fr")

    def test_input_format(self) -> None:
        self.assertEqual(detect_input_format("a/b.txt"), "text")
        self.assertEqual(detect_input_format("a/b.MD"), "markdown")
        self.assertEqual(detect_input_format(None), "markdown")
        self.assertFalse(analyze_text("# Not heading\n\nText.", input_format="text").document.has_headings)
        with self.assertRaises(ParameterError):
            analyze_text("x", input_format="rst")

    def test_empty_document(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                client = FakeEmbeddingClient()
                analysis = analyze_text("", client=client, implementation=name)
                self.assertEqual(analysis.blocks, [])
                self.assertEqual(client.call_count, 0)

    def test_registers_client_only_without_injected_client(self) -> None:
        settings = make_settings(embedding={"url": "http://h:1"})
        with mock.patch("unified_ai_client.configure_provider") as configure, \
                mock.patch("skim.embedding.UacEmbeddingClient.embed_batch",
                           side_effect=lambda texts, opts, spare_gpu: [[1.0, 0.0]] * len(texts)):
            prepare_analysis("One. Two.", settings)
        configure.assert_called_once_with("ollama", url="http://h:1")


class CacheSidecarTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.tmp = tempfile.TemporaryDirectory()
        self.doc = Path(self.tmp.name) / "doc.md"
        self.doc.write_text("Alpha one. Beta two. Gamma three.", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()
        logger.set_backend("console")

    def test_cache_is_used_and_invalidated(self) -> None:
        settings = make_settings(embedding={"cache_sidecar": True})
        text = self.doc.read_text(encoding="utf-8")
        first = FakeEmbeddingClient()
        prepare_analysis(text, settings, client=first, source_path=self.doc)
        sidecar = self.doc.with_name("doc.md.skim-embeddings.json")
        self.assertTrue(sidecar.is_file())
        second = FakeEmbeddingClient()
        prepare_analysis(text, settings, client=second, source_path=self.doc)
        self.assertEqual(second.call_count, 0)
        third = FakeEmbeddingClient()
        prepare_analysis(text + " Delta four.", settings, client=third, source_path=self.doc)
        self.assertEqual(third.call_count, 1)
        other_model = make_settings(embedding={"cache_sidecar": True, "model": "embeddinggemma"})
        fourth = FakeEmbeddingClient()
        prepare_analysis(text, other_model, client=fourth, source_path=self.doc)
        self.assertEqual(fourth.call_count, 1)
        self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8"))["model"], "embeddinggemma")

    def test_cache_off_by_default(self) -> None:
        prepare_analysis("One. Two.", SkimSettings(), client=FakeEmbeddingClient(), source_path=self.doc)
        self.assertFalse(self.doc.with_name("doc.md.skim-embeddings.json").exists())


class SyntheticSectionTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def _topic_text(self, topics: list[int], per_topic: int = 4) -> tuple[str, dict[str, list[float]]]:
        sentences: list[str] = []
        explicit: dict[str, list[float]] = {}
        for t in topics:
            for k in range(per_topic):
                sentence = f"Topic {t} sentence {k} here."
                sentences.append(sentence)
                explicit[sentence] = topic_vector(t, k)
        return " ".join(sentences), explicit

    def test_document_without_headings_gets_synthetic_sections(self) -> None:
        text, explicit = self._topic_text([0, 1, 2])
        for name in backends():
            with self.subTest(implementation=name):
                analysis = analyze_text(text, client=FakeEmbeddingClient(explicit=explicit), implementation=name)
                doc = analysis.document
                synthetic = [s for s in doc.sections if s.synthetic]
                self.assertEqual(len(synthetic), 3)
                self.assertTrue(all(s.title is None and s.parent_id == 0 for s in synthetic))
                self.assertEqual([b.unit_ids for b in analysis.blocks], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
                self.assertEqual(doc.sections[0].children, [s.id for s in synthetic])
                self.assertTrue(any("synthetic" in w for w in analysis.warnings))
                self.assertEqual(analysis.real_section_of(5), 0)

    def test_short_untitled_document_is_one_synthetic_section(self) -> None:
        analysis = analyze_text("Just one sentence. And another one.")
        synthetic = [s for s in analysis.document.sections if s.synthetic]
        self.assertEqual(len(synthetic), 1)
        self.assertEqual(analysis.blocks[0].section_id, synthetic[0].id)

    def test_oversized_section_is_split_at_paragraph_gaps(self) -> None:
        paragraphs = []
        explicit: dict[str, list[float]] = {}
        for p in range(4):
            sentences = []
            for k in range(3):
                sentence = f"Paragraph {p} line {k} text."
                sentences.append(sentence)
                explicit[sentence] = topic_vector(0, k + p)
            paragraphs.append(" ".join(sentences))
        text = "# Big\n\n" + "\n\n".join(paragraphs)
        settings = make_settings(segmentation={"max_section_tokens": 20, "min_section_units": 3})
        analysis = analyze_text(text, client=FakeEmbeddingClient(explicit=explicit), settings=settings)
        for block in analysis.blocks:
            paragraphs_in_block = {analysis.document.units[u].paragraph_id for u in block.unit_ids}
            first = analysis.document.units[block.unit_ids[0]]
            self.assertEqual(analysis.document.paragraphs[first.paragraph_id].unit_ids[0], first.id)
            self.assertGreaterEqual(len(block.unit_ids), 3)
            self.assertLessEqual(len(paragraphs_in_block), 4)
        self.assertGreater(len(analysis.blocks), 1)
        self.assertTrue(all(analysis.document.sections[b.section_id].synthetic for b in analysis.blocks))
        self.assertEqual(analysis.real_section_of(0), 1)

    def test_reference_section_is_never_split(self) -> None:
        entries = "\n\n".join(f"Author {i}. Title {i}. Journal {i}. Year {2000 + i}." for i in range(12))
        settings = make_settings(segmentation={"max_section_tokens": 20, "min_section_units": 3})
        analysis = analyze_text(f"# Doc\n\nBody.\n\n## References\n\n{entries}\n", settings=settings)
        self.assertFalse(any(s.synthetic for s in analysis.document.sections))
        self.assertFalse(any("References" in w for w in analysis.warnings))

    def test_small_sections_are_untouched(self) -> None:
        analysis = analyze_text("# A\n\nOne. Two.\n\n# B\n\nThree.")
        self.assertFalse(any(s.synthetic for s in analysis.document.sections))

    def test_unsplittable_oversized_section(self) -> None:
        settings = make_settings(segmentation={"max_section_tokens": 1, "min_section_units": 3})
        analysis = analyze_text("# A\n\nOne two three. Four five six.", settings=settings)
        self.assertFalse(any(s.synthetic for s in analysis.document.sections))

    def test_gap_depths(self) -> None:
        backend = PythonBackend()
        vectors = backend.normalize_rows([topic_vector(0), topic_vector(0, 1), topic_vector(1), topic_vector(1, 1)])
        depths = gap_depths([0, 1, 2, 3], vectors, backend)
        self.assertEqual(len(depths), 3)
        self.assertEqual(max(range(3), key=lambda k: depths[k]), 1)
        self.assertEqual(gap_depths([0], vectors, backend), [])


if __name__ == "__main__":
    unittest.main()
