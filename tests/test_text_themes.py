"""Topic vectors embedded from the text of each section, and their fallbacks."""
from __future__ import annotations

import math
import unittest

from skim import logger
from skim.errors import SkimError
from skim.models import SelectionParams
from skim.scoring import compute_scores

from fake_embedder import FakeEmbeddingClient
from support import analyze_text, backends, make_settings

TEXT = (
    "---\ntitle: x\n---\n\n"
    "# Cats\n\nCats purr softly. Cats sleep a lot.\n\n"
    "## Kittens\n\nKittens play.\n\n"
    "# Dogs\n\nDogs bark loudly. Dogs run fast. Dogs dig holes.\n"
)


def normalised(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(normalised(a), normalised(b)))


class TextThemesTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def _analysis(self, name: str, client: FakeEmbeddingClient | None = None, **settings):
        client = client or FakeEmbeddingClient()
        return analyze_text(TEXT, client=client, implementation=name,
                            settings=make_settings(name, **settings)), client

    def test_section_texts_and_document_mean(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis, client = self._analysis(name)
                before = client.call_count
                sections, document = analysis.text_themes()
                self.assertGreater(client.call_count, before)
                passages = client.texts_sent()[-3:]
                self.assertEqual(passages, ["Cats\n\nCats purr softly. Cats sleep a lot.", "Kittens\n\nKittens play.",
                                            "Dogs\n\nDogs bark loudly. Dogs run fast. Dogs dig holes."])
                self.assertEqual(len(sections), 3)
                for vector, passage in zip(sections.values(), passages):
                    self.assertAlmostEqual(cosine(vector, client.vector(passage)), 1.0, places=9)
                weights = [len(p) for p in passages]
                mean = [sum(w * v[k] for w, v in zip(weights, sections.values())) for k in range(len(document))]
                self.assertAlmostEqual(cosine(document, mean), 1.0, places=9)
                # front matter (drop) is outside every passage
                self.assertFalse(any("title" in p for p in passages))

    def test_embedded_once_and_used_by_the_scores(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis, client = self._analysis(name)
                calls = client.call_count
                text = compute_scores(analysis, SelectionParams(tau=1.0), None)
                after_first = client.call_count
                self.assertGreater(after_first, calls)
                compute_scores(analysis, SelectionParams(tau=1.0, theme_mode="section"), None)
                compute_scores(analysis, SelectionParams(tau=0.5), None)
                # policies do not change the passages: still no new embedding
                compute_scores(analysis, SelectionParams(tau=1.0, atomic_policies={"front_matter": "select"}), None)
                self.assertEqual(client.call_count, after_first)
                _sections, document = analysis.text_themes()
                unit = 4  # "Dogs bark loudly."
                expected = sum(a * b for a, b in zip(analysis.backend.row(analysis.vectors, unit), document))
                self.assertAlmostEqual(text.cosine[unit], expected, places=9)

    def test_section_and_mixed_modes(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis, _client = self._analysis(name)
                scores = compute_scores(analysis, SelectionParams(theme_mode="section"), None)
                sections, _document = analysis.text_themes()
                for unit in scores.universe:
                    vector = sections[analysis.real_section_of(unit)]
                    expected = sum(a * b for a, b in zip(analysis.backend.row(analysis.vectors, unit), vector))
                    self.assertAlmostEqual(scores.cosine[unit], expected, places=9)
                mixed = compute_scores(analysis, SelectionParams(theme_mode="mixed"), "dogs")
                self.assertEqual(mixed.theme_mode, "mixed")

    def test_long_section_is_split_whatever_the_policy(self) -> None:
        long_text = "# Long\n\n" + " ".join(f"Sentence number {k} about rivers." for k in range(60)) + "\n"
        client = FakeEmbeddingClient(max_chars=900)
        settings = make_settings("python", embedding={"oversize_policy": "error",
                                                      "models": {"fake": {"context_tokens": 300}}, "model": "fake"})
        analysis = analyze_text(long_text, client=client, settings=settings)
        scores = compute_scores(analysis, SelectionParams(tau=1.0), None)
        sections, document = analysis.text_themes()
        self.assertEqual(len(sections), 1)
        self.assertIsNotNone(document)

    def test_dimension_mismatch_is_an_error(self) -> None:
        analysis, client = self._analysis("python")
        client.dims = 7
        with self.assertRaises(SkimError):
            analysis.text_themes()

    def test_section_without_passage_takes_its_ancestor_or_the_document(self) -> None:
        text = (
            "# Cats\n\nCats purr softly. Cats sleep a lot.\n\n"
            "## References\n\n- Smith, Cats, 2020.\n\n"
            "# Dogs\n\nDogs bark loudly.\n\n"
            "# Bibliography\n\n- Jones, Dogs, 2021.\n"
        )
        for name in backends():
            with self.subTest(implementation=name):
                analysis = analyze_text(text, client=FakeEmbeddingClient(), implementation=name,
                                        settings=make_settings(name))
                params = SelectionParams(theme_mode="section", atomic_policies={"references": "select"})
                scores = compute_scores(analysis, params, None)
                sections, document = analysis.text_themes()
                units = analysis.document.units
                nested = next(u.id for u in units if "Smith" in u.embed_text)
                top = next(u.id for u in units if "Jones" in u.embed_text)
                cats = analysis.document.sections[analysis.real_section_of(nested)].parent_id
                self.assertNotIn(analysis.real_section_of(nested), sections)
                self.assertNotIn(analysis.real_section_of(top), sections)
                self.assertIn(cats, sections)
                row = analysis.backend.row
                self.assertAlmostEqual(scores.cosine[nested], cosine(row(analysis.vectors, nested), sections[cats]),
                                       places=9)
                self.assertAlmostEqual(scores.cosine[top], cosine(row(analysis.vectors, top), document), places=9)

    def test_document_without_content(self) -> None:
        analysis = analyze_text("---\ntitle: x\n---\n", client=FakeEmbeddingClient(), settings=make_settings("python"))
        self.assertEqual(analysis.text_themes(), ({}, None))
        policies = {"front_matter": "select"}
        for mode in ("document", "section"):
            with self.subTest(mode=mode):
                scores = compute_scores(analysis, SelectionParams(theme_mode=mode, tau=1.0, atomic_policies=policies),
                                        None)
                self.assertEqual(len(scores.cosine), len(analysis.document.units))
                self.assertTrue(all(c == 0.0 for c in scores.cosine))
                self.assertEqual([scores.weights[i] for i in scores.universe], [1.0] * len(scores.universe))
        mixed = compute_scores(analysis, SelectionParams(theme_mode="mixed", atomic_policies=policies), "titles")
        query = analysis.query_vector("titles")
        self.assertAlmostEqual(mixed.cosine[0], cosine(analysis.backend.row(analysis.vectors, 0), query), places=9)


if __name__ == "__main__":
    unittest.main()
