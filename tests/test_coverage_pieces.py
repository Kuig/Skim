"""Coverage pieces of large blocks: analysis structure and selection effects."""
from __future__ import annotations

import re
import unittest
from unittest import mock

from skim import logger, subunits
from skim.layout import Layout, choose_marker_style
from skim.models import BudgetSpec, SelectionParams
from skim.scoring import compute_scores
from skim.selection import coverage_fraction, full_order, residuals, select

from fake_embedder import FakeEmbeddingClient
from support import analyze_text, backends, make_settings, topic_vector

DIMS = 32
_TOPIC_RE = re.compile(r"\bt(\d+)\b")


class TopicClient(FakeEmbeddingClient):
    """Each text is the topic of its ``tN`` token; several tokens make the block topic 30."""

    def __init__(self) -> None:
        super().__init__(dims=DIMS)

    def vector(self, text: str) -> list[float]:
        topics = _TOPIC_RE.findall(text)
        if len(topics) > 1:
            return topic_vector(30, dims=DIMS)
        return topic_vector(int(topics[0]) if topics else 31, dims=DIMS)


def document(prose: int, rows: list[int], value: str = "v") -> str:
    sentences = " ".join(f"Fact t{k} holds here." for k in range(prose))
    table = "| key | value |\n|---|---|\n" + "".join(f"| t{r} | {value} |\n" for r in rows)
    return f"# Notes\n\n{sentences}\n\n{table}"


def settings(name: str, chunk: int):
    return make_settings(name, segmentation={"atomic_chunk_tokens": chunk})


def run(text: str, name: str, chunk: int, budget: BudgetSpec, params: SelectionParams | None = None):
    analysis = analyze_text(text, client=TopicClient(), implementation=name, settings=settings(name, chunk))
    params = params or SelectionParams(dependency_penalty=0.0, lexical_weight=0.0)
    scores = compute_scores(analysis, params, None)
    real = [analysis.real_section_of(i) for i in range(len(analysis.document.units))]
    layout = Layout(analysis.document, analysis.estimator, real, choose_marker_style(text))
    return analysis, scores, layout, select(analysis, scores, params, layout, budget)


class AnalysisStructureTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_clients_and_similarities(self) -> None:
        text = document(3, [0, 12, 13])
        results = []
        for name in backends():
            with self.subTest(implementation=name):
                client = TopicClient()
                analysis = analyze_text(text, client=client, implementation=name, settings=settings(name, 4))
                table = len(analysis.document.units) - 1
                self.assertEqual(analysis.document.units[table].kind, "table")
                self.assertEqual([p.unit_id for p in analysis.pieces], [table] * 3)
                block = analysis.blocks[0]
                self.assertEqual(block.unit_ids, [0, 1, 2, table])
                self.assertEqual(block.client_units, [0, 1, 2, table, table, table])
                self.assertEqual(block.client_pieces, [None, None, None, 0, 1, 2])
                sim = [[analysis.backend.block_value(block.similarity, c, j) for j in range(4)] for c in range(6)]
                for c in range(3, 6):
                    self.assertEqual(sim[c][3], 1.0)
                self.assertEqual(sim[0][3], 1.0)  # "t0" is said by the first row of the table
                self.assertEqual(sim[1][3], 0.0)
                self.assertEqual(sim[3][0], 1.0)  # the first row covers "t0" too
                self.assertEqual(sim[4][0], 0.0)
                # one request carries the units and the pieces
                self.assertEqual(client.call_count, 1)
                self.assertEqual(len(client.texts_sent()), len(analysis.document.units) + 3)
                results.append(sim)
        for other in results[1:]:
            for row_a, row_b in zip(results[0], other):
                for a, b in zip(row_a, row_b):
                    self.assertAlmostEqual(a, b, places=12)

    def test_disabled_or_absent_pieces_keep_the_square_block(self) -> None:
        text = document(3, [12, 13, 14])
        for name in backends():
            with self.subTest(implementation=name):
                off = analyze_text(text, client=TopicClient(), implementation=name, settings=settings(name, 0))
                on = analyze_text(text, client=TopicClient(), implementation=name, settings=settings(name, 4))
                self.assertEqual(off.pieces, [])
                self.assertIsNone(off.piece_vectors)
                self.assertEqual(off.blocks[0].client_units, off.blocks[0].unit_ids)
                self.assertEqual(off.blocks[0].client_pieces, [None] * 4)
                self.assertNotEqual(off.embedding_key, on.embedding_key)
                prose = "# Notes\n\nFact t1 holds here. Fact t2 holds here.\n"
                plain = analyze_text(prose, client=TopicClient(), implementation=name, settings=settings(name, 0))
                default = analyze_text(prose, client=TopicClient(), implementation=name, settings=settings(name, 40))
                self.assertEqual(plain.embedding_key, default.embedding_key)
                self.assertEqual(default.pieces, [])


class SelectionWithPiecesTest(unittest.TestCase):
    TEXT = document(12, list(range(12, 22)))

    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    @mock.patch.object(subunits, "MAX_PIECE_WEIGHT", 100.0)
    def test_large_uncovered_table_enters_only_with_pieces(self) -> None:
        budget = BudgetSpec(ratio=0.5)
        kept_on = []
        for name in backends():
            with self.subTest(implementation=name):
                analysis, _s, layout, without = run(self.TEXT, name, 0, budget)
                table = len(analysis.document.units) - 1
                self.assertFalse(without.kept[table])
                analysis, _s, layout, with_pieces = run(self.TEXT, name, 4, budget)
                self.assertTrue(with_pieces.kept[table])
                self.assertLessEqual(layout.estimator.from_chars(layout.rendered_length(with_pieces.kept)),
                                     with_pieces.budget_tokens)
                kept_on.append(with_pieces.kept)
        for other in kept_on[1:]:
            self.assertEqual(other, kept_on[0])

    def test_piece_weight_is_capped(self) -> None:
        self.assertEqual(subunits.piece_scale(2), 1.0)
        self.assertEqual(subunits.piece_scale(8), 0.25)
        self.assertEqual(subunits.piece_scale(0), 1.0)
        for name in backends():
            with self.subTest(implementation=name):
                # ten pieces weigh as two units, so the same table no longer takes the budget
                analysis, _s, _l, outcome = run(self.TEXT, name, 4, BudgetSpec(ratio=0.5))
                table = len(analysis.document.units) - 1
                block = analysis.blocks[analysis.block_of[table]]
                scales = [s for u, s in zip(block.client_units, block.client_scale) if u == table]
                self.assertEqual(len(scales), 10)
                self.assertAlmostEqual(sum(scales), subunits.MAX_PIECE_WEIGHT)
                self.assertTrue(all(s == 1.0 for u, s in zip(block.client_units, block.client_scale) if u != table))
                self.assertFalse(outcome.kept[table])
                # a table of two pieces keeps the full weight of both
                short, _s, _l, _o = run(document(12, [12, 13]), name, 4, BudgetSpec(ratio=0.5))
                last = len(short.document.units) - 1
                block = short.blocks[short.block_of[last]]
                self.assertEqual([s for u, s in zip(block.client_units, block.client_scale) if u == last], [1.0, 1.0])

    def test_table_said_by_the_prose_stays_out(self) -> None:
        # each row repeats a sentence and costs more than it, so the prose is taken first
        text = document(12, list(range(0, 10)), value="a longer value that costs more tokens")
        for name in backends():
            with self.subTest(implementation=name):
                analysis, _s, _l, outcome = run(text, name, 4, BudgetSpec(ratio=0.5))
                self.assertFalse(outcome.kept[len(analysis.document.units) - 1])

    def test_residual_and_representative_of_a_cut_table(self) -> None:
        text = document(12, [0] + list(range(12, 21)))
        for name in backends():
            with self.subTest(implementation=name):
                analysis, scores, layout, _o = run(text, name, 4, BudgetSpec(ratio=0.5))
                table = len(analysis.document.units) - 1
                kept = [False] * len(analysis.document.units)
                kept[0] = kept[5] = True
                residual, covered_by = residuals(analysis, kept)
                self.assertAlmostEqual(residual[table], 9 / 10)
                self.assertEqual(covered_by[table], 0)
                self.assertEqual(residual[0], 0.0)
                nothing, none_by = residuals(analysis, [False] * len(kept))
                self.assertEqual(nothing[table], 1.0)
                self.assertIsNone(none_by[table])
                # F counts the table once per piece, each piece at a fifth of its weight (cap 2 over
                # 10 pieces): 12 sentences + 2, "t0" and t5 covered, and the first row covered by "t0"
                self.assertAlmostEqual(coverage_fraction(analysis, scores, kept), 2.2 / 14, places=9)

    def test_coverage_fraction_matches_the_greedy(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis, scores, layout, _o = run(self.TEXT, name, 4, BudgetSpec(min_coverage=0.9))
                params = SelectionParams(dependency_penalty=0.0, lexical_weight=0.0)
                steps, _initial = full_order(analysis, scores, params, layout)
                kept = [False] * len(analysis.document.units)
                for step in steps:
                    kept[step.unit_id] = True
                    self.assertAlmostEqual(coverage_fraction(analysis, scores, kept), step.coverage, places=9)

    def test_min_coverage_needs_the_table(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis, _s, _l, without = run(self.TEXT, name, 0, BudgetSpec(min_coverage=0.9))
                table = len(analysis.document.units) - 1
                self.assertFalse(without.kept[table])
                _a, _s, _l, with_pieces = run(self.TEXT, name, 4, BudgetSpec(min_coverage=0.9))
                self.assertTrue(with_pieces.kept[table])
                self.assertGreaterEqual(with_pieces.coverage, 0.9)


if __name__ == "__main__":
    unittest.main()
