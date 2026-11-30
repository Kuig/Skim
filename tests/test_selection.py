from __future__ import annotations

import statistics
import unittest

from skim import logger, selection
from skim.errors import BudgetTooSmallError, ParameterError
from skim.models import BudgetSpec, SelectionParams
from skim.scoring import QUERY_FOCUS, TEXT_FOCUS, Focus, compute_scores, lexical_scores, unit_policy

from support import UNIFORM, analyze_text, backends, make_settings, run_selection, scores_for, topic_vector


def kept_texts(analysis, outcome) -> list[str]:
    return [analysis.document.unit_text(i) for i, k in enumerate(outcome.kept) if k]


def rendered_tokens(layout, outcome) -> int:
    return layout.estimator.from_chars(layout.rendered_length(outcome.kept))


class RedundancyTest(unittest.TestCase):
    """Three near-identical sentences and a distinct one, budget for two units."""

    TEXT = "# Topic\n\nCats are lovely pets. Cats are lovely pals. Cats are lovely mates. Dogs bark at night."
    EXPLICIT = {
        "Cats are lovely pets.": topic_vector(0, 1, spread=0.02),
        "Cats are lovely pals.": topic_vector(0, 2, spread=0.02),
        "Cats are lovely mates.": topic_vector(0, 3, spread=0.02),
        "Dogs bark at night.": topic_vector(1),
    }

    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_keeps_distinct_and_one_duplicate(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                analysis, _s, layout, _o = run_selection(self.TEXT, explicit=self.EXPLICIT, implementation=name)
                two = [False, False, False, True]
                two[0] = True
                budget = layout.estimator.from_chars(layout.rendered_length(two))
                three = [True, True, False, True]
                self.assertGreater(layout.estimator.from_chars(layout.rendered_length(three)), budget)
                analysis, _s, layout, outcome = run_selection(
                    self.TEXT, explicit=self.EXPLICIT, implementation=name,
                    budget=BudgetSpec(max_tokens=budget),
                )
                kept = kept_texts(analysis, outcome)
                self.assertEqual(len(kept), 2)
                self.assertIn("Dogs bark at night.", kept)
                self.assertEqual(sum(1 for k in kept if k.startswith("Cats")), 1)
                self.assertLessEqual(rendered_tokens(layout, outcome), budget)


class CeilingTest(unittest.TestCase):
    TEXT = "\n\n".join(
        [f"# Section {s}\n\n" + " ".join(f"Sentence {s}-{k} talks about item {k * s} in detail." for k in range(6))
         for s in range(1, 4)]
        + ["- list one here\n- list two here\n- list three here", "```\ncode block\n```"]
    )

    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_never_exceeds_ceiling(self) -> None:
        for name in backends():
            for ratio in (0.3, 0.45, 0.6, 0.8, 0.95):
                for lexical in (0.0, 0.5, 2.0):
                    with self.subTest(implementation=name, ratio=ratio, lexical=lexical):
                        params = SelectionParams(budget=BudgetSpec(ratio=ratio), lexical_weight=lexical)
                        _a, _s, layout, outcome = run_selection(self.TEXT, params=params, implementation=name)
                        self.assertIsNotNone(outcome.budget_tokens)
                        self.assertLessEqual(rendered_tokens(layout, outcome), outcome.budget_tokens)
                        self.assertEqual(outcome.budget_mode, "ratio")

    def test_max_tokens_and_within_budget(self) -> None:
        analysis, _s, layout, outcome = run_selection(self.TEXT, budget=BudgetSpec(max_tokens=10_000))
        self.assertTrue(outcome.unchanged)
        self.assertEqual(outcome.coverage, 1.0)
        self.assertTrue(all(r == 0 for r in outcome.residual))
        _a, _s, _l, outcome = run_selection(self.TEXT, budget=BudgetSpec(ratio=1.0))
        self.assertTrue(outcome.unchanged)

    def test_mandatory_parts_over_ceiling(self) -> None:
        with self.assertRaises(BudgetTooSmallError) as caught:
            run_selection(self.TEXT, budget=BudgetSpec(max_tokens=5))
        minimum = caught.exception.min_tokens
        self.assertGreater(minimum, 5)
        _a, _s, layout, outcome = run_selection(self.TEXT, budget=BudgetSpec(max_tokens=minimum))
        self.assertLessEqual(rendered_tokens(layout, outcome), minimum)

    def test_drop_blocks_are_cut_even_when_everything_fits(self) -> None:
        text = "---\ntitle: x\n---\n\nOne sentence. Two sentence."
        analysis, _s, _l, outcome = run_selection(text, budget=BudgetSpec(max_tokens=10_000))
        self.assertFalse(outcome.kept[0])
        self.assertFalse(outcome.unchanged)
        self.assertTrue(all(outcome.kept[1:]))

    def test_keep_blocks_always_kept(self) -> None:
        params = SelectionParams(atomic_policies={"code": "keep"})
        analysis, _s, layout, outcome = run_selection(self.TEXT, params=params, budget=BudgetSpec(ratio=0.3))
        code = [u.id for u in analysis.document.units if u.kind == "code"][0]
        self.assertTrue(outcome.kept[code])
        self.assertIsNone(outcome.rank[code])
        self.assertGreater(outcome.coverage_gain[code], 0)


class SingleUnitComparisonTest(unittest.TestCase):
    """Lin & Bilmes: a single valuable unit can beat the cost-scaled greedy."""

    def test_best_single_unit_wins(self) -> None:
        logger.set_backend("silent")
        try:
            long = [f"Long sentence number {k} " + "about the main subject " * 4 + "ends." for k in range(4)]
            text = "# T\n\n" + " ".join([long[0], long[1], "Hi.", long[2], long[3]])
            explicit = {s: topic_vector(0, k + 1, spread=0.01) for k, s in enumerate(long)}
            explicit["Hi."] = topic_vector(3)
            params = SelectionParams()
            analysis, _s, layout, _o = run_selection(text, params=params, explicit=explicit)
            only_first = [True, False, False, False, False]
            budget = layout.estimator.from_chars(layout.rendered_length(only_first))
            analysis, _s, layout, outcome = run_selection(
                text, params=params, explicit=explicit, budget=BudgetSpec(max_tokens=budget))
            kept = kept_texts(analysis, outcome)
            self.assertEqual(len(kept), 1)
            self.assertTrue(kept[0].startswith("Long sentence"))
            self.assertLess(outcome.rank[2], outcome.rank[0])
        finally:
            logger.set_backend("console")


    def test_lone_dependent_tail_is_not_the_best_single_unit(self) -> None:
        # "Beta." leans on "Alpha head." and alone covers the most, but without its head it is
        # worth only its lexical bonus, as in the greedy: under this ceiling nothing is kept.
        logger.set_backend("silent")
        self.addCleanup(logger.set_backend, "console")
        other = "Other sentence here with many more words so that it is long and costly."
        text = f"# T\n\n- Alpha head. Beta.\n\n{other}\n"
        explicit = {"Alpha head.": topic_vector(1), "Beta.": topic_vector(0), other: topic_vector(0)}
        analysis, scores, _l, outcome = run_selection(text, params=SelectionParams(lexical_weight=0.0),
                                                      explicit=explicit, budget=BudgetSpec(max_tokens=11),
                                                      focus=UNIFORM)
        self.assertEqual(scores.predecessor[1], 0)
        self.assertEqual(outcome.kept, [False, False, False])


class MinCoverageTest(unittest.TestCase):
    TEXT = CeilingTest.TEXT

    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_threshold_reached_and_monotone(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                previous_tokens = -1
                for threshold in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
                    params = SelectionParams(budget=BudgetSpec(min_coverage=threshold))
                    _a, _s, layout, outcome = run_selection(self.TEXT, params=params, implementation=name, query=None)
                    self.assertGreaterEqual(outcome.coverage, threshold - 1e-9)
                    tokens = rendered_tokens(layout, outcome)
                    self.assertGreaterEqual(tokens, previous_tokens)
                    previous_tokens = tokens
                self.assertTrue(outcome.unchanged)

    def test_default_budget_is_the_medium_length(self) -> None:
        analysis, _s, _l, outcome = run_selection(self.TEXT, budget=BudgetSpec())
        target = make_settings().length_targets(analysis.model)["medium"]
        self.assertEqual((outcome.budget_mode, outcome.budget_value), ("min_coverage", target))
        self.assertIsNone(outcome.budget_tokens)

    def test_unresolved_budget_is_refused(self) -> None:
        analysis, scores, layout, _o = run_selection(self.TEXT)
        with self.assertRaises(ParameterError):
            selection.select(analysis, scores, SelectionParams(budget=BudgetSpec(length="short")), layout)

    def test_empty_budget_selects_nothing(self) -> None:
        analysis, scores, layout, budgeted = run_selection(self.TEXT, budget=BudgetSpec(ratio=0.4))
        outcome = selection.select(analysis, scores, SelectionParams(), layout)
        n = len(analysis.document.units)
        self.assertEqual((outcome.budget_mode, outcome.budget_value, outcome.coverage), ("none", 0.0, 1.0))
        self.assertEqual((outcome.kept, outcome.residual), ([True] * n, [0.0] * n))
        # the scores of the full greedy order are the budgeted selection's
        self.assertEqual((outcome.rank, outcome.coverage_gain, outcome.combined),
                         (budgeted.rank, budgeted.coverage_gain, budgeted.combined))

    def test_full_order_ranks_every_candidate(self) -> None:
        analysis, scores, _l, outcome = run_selection(self.TEXT)
        candidates = [i for i, p in enumerate(scores.policy) if p == "select"]
        self.assertEqual(sorted(outcome.rank[i] for i in candidates), list(range(1, len(candidates) + 1)))
        self.assertEqual(len(outcome.steps), len(candidates))
        coverages = [step.coverage for step in outcome.steps]
        self.assertEqual(coverages, sorted(coverages))
        self.assertAlmostEqual(coverages[-1], 1.0)


class TauTest(unittest.TestCase):
    def test_lower_tau_raises_mean_adherence(self) -> None:
        logger.set_backend("silent")
        try:
            sentences, explicit = [], {}
            for topic in range(3):
                for k in range(4):
                    sentence = f"Sentence on topic {topic} variant {k}."
                    sentences.append(sentence)
                    explicit[sentence] = topic_vector(topic, k + 1, spread=0.3)
            explicit["topic zero"] = topic_vector(0)
            text = "# Mixed\n\n" + " ".join(sentences)
            for name in backends():
                with self.subTest(implementation=name):
                    means = []
                    for tau in (None, 2.0, 0.5, 0.1):
                        params = SelectionParams(budget=BudgetSpec(ratio=0.45))
                        analysis, scores, _l, outcome = run_selection(
                            text, params=params, query="topic zero", explicit=explicit, implementation=name,
                            focus=Focus("query", tau, "zscore"))
                        if tau is None:
                            self.assertEqual(set(scores.weights), {1.0})
                        kept = [i for i, k in enumerate(outcome.kept) if k]
                        means.append(statistics.fmean(scores.adherence[i] for i in kept))
                    for earlier, later in zip(means, means[1:]):
                        self.assertGreaterEqual(later + 1e-9, earlier)
                    self.assertGreater(means[-1], means[0])
        finally:
            logger.set_backend("console")


class LexicalBonusTest(unittest.TestCase):
    def setUp(self) -> None:
        logger.set_backend("silent")
        self.sentences, self.explicit = [], {}
        for k in range(5):
            sentence = f"Topic zero statement number {k}."
            self.sentences.append(sentence)
            self.explicit[sentence] = topic_vector(0, k + 1, spread=0.3)
        self.offtopic = "Budget 2024 was 1234567 EUR, 98765 USD and 4321 GBP in Q3."
        self.explicit[self.offtopic] = topic_vector(3)
        self.explicit["topic zero"] = topic_vector(0)
        self.text = "# Doc\n\n" + " ".join(self.sentences + [self.offtopic])

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_bonus_is_lexical_with_uniform_weights(self) -> None:
        _a, scores, _l, _o = run_selection(self.text, params=SelectionParams(lexical_weight=1.0),
                                           explicit=self.explicit, focus=UNIFORM)
        self.assertEqual(scores.bonus, scores.lexical)

    def test_off_topic_numbers_lose_their_bonus_under_tau(self) -> None:
        for name in backends():
            with self.subTest(implementation=name):
                params = SelectionParams(lexical_weight=2.0, budget=BudgetSpec(ratio=0.6))
                analysis, scores, _l, outcome = run_selection(self.text, params=params, query="topic zero",
                                                              explicit=self.explicit, implementation=name)
                off = next(u.id for u in analysis.document.units if "1234567" in analysis.document.unit_text(u.id))
                self.assertGreater(scores.lexical[off], 0.9)
                self.assertLess(scores.bonus[off], 1e-3)
                self.assertFalse(outcome.kept[off])


class DependencyTest(unittest.TestCase):
    FILLER_ONE = "Filler one is a long sentence with many words that make it costly to keep."
    FILLER_TWO = "Filler two is a long sentence with many words that make it costly to keep."
    TEXT = f"# D\n\n{FILLER_ONE} However, it went. Somehow, it went. {FILLER_TWO}"
    EXPLICIT = {
        FILLER_ONE: topic_vector(0),
        "However, it went.": topic_vector(1),
        "Somehow, it went.": topic_vector(1),
        FILLER_TWO: topic_vector(2),
    }

    def test_dependent_unit_waits_for_its_predecessor(self) -> None:
        logger.set_backend("silent")
        try:
            for name in backends():
                with self.subTest(implementation=name):
                    # the independent twin is taken first; the dependent one has no coverage gain
                    # while its predecessor is cut, so it comes only after it
                    analysis, scores, _l, outcome = run_selection(
                        self.TEXT, params=SelectionParams(lexical_weight=0.0), explicit=self.EXPLICIT,
                        implementation=name)
                    self.assertEqual(scores.predecessor[1], 0)
                    self.assertIsNone(scores.predecessor[2])
                    self.assertLess(outcome.rank[2], outcome.rank[1])
                    self.assertLess(outcome.rank[0], outcome.rank[1])
        finally:
            logger.set_backend("console")

    def test_only_the_lexical_bonus_counts_while_the_predecessor_is_cut(self) -> None:
        logger.set_backend("silent")
        try:
            for name in backends():
                with self.subTest(implementation=name):
                    analysis, scores, layout, _o = run_selection(
                        self.TEXT, params=SelectionParams(lexical_weight=0.0), explicit=self.EXPLICIT,
                        implementation=name)
                    greedy = selection._Greedy(analysis, scores, SelectionParams(lexical_weight=0.0), layout)
                    ratio, gain, _delta = greedy.ratio(1)
                    self.assertGreater(gain, 0)
                    self.assertEqual(ratio, 0.0)
                    params = SelectionParams(lexical_weight=1.0)
                    greedy = selection._Greedy(analysis, scores, params, layout)
                    ratio, _gain, delta = greedy.ratio(1)
                    cost = max(delta / layout.estimator.chars_per_token, selection.MIN_COST_TOKENS)
                    self.assertAlmostEqual(ratio, scores.bonus[1] / cost, places=12)
        finally:
            logger.set_backend("console")


class ListItemDependencyTest(unittest.TestCase):
    """A later sentence of a split item is not kept without the item's first sentence."""

    HEAD = "**Pane in pentola:** a long opening sentence with many words that cost a lot to keep here."
    TAIL = "The result is soft."
    TEXT = f"# R\n\n- {HEAD} {TAIL}\n- Other item stands alone.\n"
    EXPLICIT = {
        "Pane in pentola: a long opening sentence with many words that cost a lot to keep here.": topic_vector(0),
        TAIL: topic_vector(1),
        "Other item stands alone.": topic_vector(2),
    }

    def test_tail_needs_its_head(self) -> None:
        logger.set_backend("silent")
        try:
            for name in backends():
                with self.subTest(implementation=name):
                    # the cheap tail waits for its costly head
                    analysis, scores, _l, strict = run_selection(
                        self.TEXT, params=SelectionParams(), explicit=self.EXPLICIT, implementation=name,
                        focus=UNIFORM)
                    self.assertEqual(scores.predecessor[1], 0)
                    self.assertIsNone(scores.predecessor[2])
                    self.assertLess(strict.rank[0], strict.rank[1])
        finally:
            logger.set_backend("console")


class ResidualTest(unittest.TestCase):
    def test_residuals_and_representatives(self) -> None:
        logger.set_backend("silent")
        try:
            text = "# A\n\nCats purr. Cats nap.\n\n# B\n\nDogs bark. Dogs run."
            explicit = {"Cats purr.": topic_vector(0), "Cats nap.": topic_vector(0, 1, spread=0.5),
                        "Dogs bark.": topic_vector(1), "Dogs run.": topic_vector(1, 1)}
            for name in backends():
                with self.subTest(implementation=name):
                    analysis, _s, _l, outcome = run_selection(
                        text, explicit=explicit, implementation=name, budget=BudgetSpec(min_coverage=0.3))
                    for unit in range(4):
                        if outcome.kept[unit]:
                            self.assertEqual(outcome.residual[unit], 0.0)
                            self.assertIsNone(outcome.covered_by[unit])
                            continue
                        block = analysis.blocks[analysis.block_of[unit]]
                        kept_in_block = [u for u in block.unit_ids if outcome.kept[u]]
                        if not kept_in_block:
                            self.assertEqual(outcome.residual[unit], 1.0)
                            self.assertIsNone(outcome.covered_by[unit])
                        else:
                            best = max(kept_in_block, key=lambda u: analysis.similarity(unit, u))
                            self.assertEqual(outcome.covered_by[unit], best)
                            self.assertAlmostEqual(outcome.residual[unit], 1 - analysis.similarity(unit, best))
        finally:
            logger.set_backend("console")


class ScoringTest(unittest.TestCase):
    TEXT = "# A\n\nAlpha 42 here. Beta Gamma words. Plain text again.\n\n# B\n\nDelta epsilon. Zeta eta."

    def setUp(self) -> None:
        logger.set_backend("silent")

    def tearDown(self) -> None:
        logger.set_backend("console")

    def test_focus_follows_the_query(self) -> None:
        analysis = analyze_text(self.TEXT)
        for query, focus in ((None, TEXT_FOCUS), ("", TEXT_FOCUS), ("  ", TEXT_FOCUS), ("alpha", QUERY_FOCUS)):
            with self.subTest(query=query):
                scores = scores_for(analysis, SelectionParams(), query)  # a blank query is none, as in the API
                self.assertEqual(scores.focus, focus.theme)
        self.assertEqual((TEXT_FOCUS.theme, TEXT_FOCUS.tau, TEXT_FOCUS.normalization), ("section", 3.0, "zscore"))
        self.assertEqual((QUERY_FOCUS.theme, QUERY_FOCUS.tau, QUERY_FOCUS.normalization), ("query", 0.3, "rank"))

    def test_theme_vectors(self) -> None:
        analysis = analyze_text(self.TEXT)
        for mode, query in (("document", None), ("section", None), ("query", "alpha")):
            with self.subTest(mode=mode):
                scores = scores_for(analysis, SelectionParams(), query, Focus(mode, 3.0, "zscore"))
                self.assertEqual(scores.focus, mode)
                self.assertEqual(len(scores.adherence), 5)
                self.assertAlmostEqual(statistics.fmean(scores.adherence), 0.0, places=9)

    def test_uniform_weights_without_tau(self) -> None:
        scores = scores_for(analyze_text(self.TEXT), SelectionParams(), None, UNIFORM)
        self.assertEqual(scores.weights, [1.0] * 5)

    def test_dropped_material_does_not_move_the_weights(self) -> None:
        # Adherence is normalised over the coverage universe: a dropped reference section leaves
        # the weights and the selection of the content as they were.
        references = "\n\n# References\n\n" + "".join(
            f"- Author {i}. A bibliography title number {i} about zoology. Journal {i}, 19{i}0.\n" for i in range(1, 8))
        # (a coverage target: under a ceiling the references' own marker takes room)
        for query in (None, "alpha"):
            for budget in (BudgetSpec(min_coverage=0.8), BudgetSpec(min_coverage=0.95)):
                with self.subTest(query=query, budget=budget):
                    plain, scores, _l, outcome = run_selection(self.TEXT, query=query, budget=budget)
                    _a, with_refs, _l2, outcome_refs = run_selection(self.TEXT + references, query=query, budget=budget)
                    n = len(plain.document.units)
                    self.assertTrue(all(with_refs.dropped[n:]))
                    for a, b in zip(scores.weights, with_refs.weights[:n]):
                        self.assertAlmostEqual(a, b, places=9)
                    self.assertEqual(with_refs.weights[n:], [0.0] * (len(with_refs.weights) - n))
                    self.assertEqual(with_refs.adherence[n:], [0.0] * (len(with_refs.adherence) - n))
                    self.assertEqual(outcome.kept, outcome_refs.kept[:n])

    def test_rank_normalisation_and_flat_cosines(self) -> None:
        analysis = analyze_text(self.TEXT)
        rank = Focus("section", 3.0, "rank")
        scores = scores_for(analysis, SelectionParams(), None, rank)
        self.assertEqual(len(set(round(r, 9) for r in scores.adherence)), 5)
        same = analyze_text("# A\n\nSame words. Same words.")
        flat = scores_for(same, SelectionParams(), None, rank)
        self.assertEqual(flat.adherence, [0.0, 0.0])
        flat = compute_scores(same, SelectionParams(), None)
        self.assertEqual(flat.adherence, [0.0, 0.0])
        single = compute_scores(analyze_text("Only one."), SelectionParams(), None)
        self.assertEqual(single.adherence, [0.0])
        self.assertEqual(single.weights, [1.0])

    def test_weights_mean_one_and_drop_excluded(self) -> None:
        text = "---\nk: v\n---\n\n" + self.TEXT
        analysis = analyze_text(text)
        scores = compute_scores(analysis, SelectionParams(), "alpha")
        self.assertEqual(scores.policy[0], "drop")
        self.assertEqual(scores.weights[0], 0.0)
        self.assertAlmostEqual(statistics.fmean(scores.weights[1:]), 1.0)
        self.assertEqual(scores.universe, [1, 2, 3, 4, 5])

    def test_lexical(self) -> None:
        analysis = analyze_text(self.TEXT + "\n\n```\nx = 1\n```")
        lexical = lexical_scores(analysis)
        self.assertEqual(max(lexical), 1.0)
        self.assertEqual(lexical[-1], 0.0)
        self.assertGreater(lexical[0], lexical[4])
        self.assertEqual(lexical_scores(analyze_text("Single words.")), [0.0])

    def test_unit_policy(self) -> None:
        params = SelectionParams(atomic_policies={"code": "keep"})
        self.assertEqual(unit_policy("code", params), "keep")
        self.assertEqual(unit_policy("sentence", params), "select")
        self.assertEqual(unit_policy("table", SelectionParams(atomic_policies={})), "select")
        self.assertEqual(unit_policy("sentence", SelectionParams(), reference=True), "drop")
        self.assertEqual(unit_policy("code", params, reference=True), "drop")
        self.assertEqual(unit_policy("table", SelectionParams(atomic_policies={"references": "select"}), True), "select")

    def test_reference_section_is_outside_the_universe(self) -> None:
        text = "# Doc\n\nAlpha beta gamma. Delta epsilon zeta.\n\n## Bibliography\n\nAuthor A. Book one.\n"
        analysis, scores, _l, outcome = run_selection(text, budget=BudgetSpec(min_coverage=1.0))
        refs = [u.id for u in analysis.document.units if u.reference]
        self.assertTrue(refs)
        self.assertTrue(all(scores.policy[i] == "drop" and scores.weights[i] == 0 for i in refs))
        self.assertTrue(all(not outcome.kept[i] and outcome.residual[i] == 0 for i in refs))
        self.assertTrue(all(outcome.covered_by[i] is None for i in refs))
        self.assertEqual(outcome.coverage, 1.0)

    def test_all_drop_document(self) -> None:
        analysis, scores, _l, outcome = run_selection("---\nk: v\n---\n", budget=BudgetSpec(min_coverage=0.9))
        self.assertEqual(scores.weights, [0.0])
        self.assertEqual(outcome.coverage, 1.0)
        self.assertFalse(outcome.kept[0])

    def test_empty_document(self) -> None:
        for budget in (BudgetSpec(min_coverage=0.5), BudgetSpec(ratio=0.5), BudgetSpec(max_tokens=3)):
            with self.subTest(budget=budget):
                _a, _s, _l, outcome = run_selection("", budget=budget)
                self.assertEqual(outcome.kept, [])
                self.assertTrue(outcome.unchanged)
                self.assertEqual(outcome.coverage, 1.0)


if __name__ == "__main__":
    unittest.main()
