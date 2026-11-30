"""Greedy selection maximising weighted facility-location coverage.

Objective: ``F(S) = sum_i w(i) * max_{j in S, same block} sim(i, j)`` over the
coverage universe (every unit except ``drop`` blocks). ``keep`` blocks are in
``S`` from the start; ``drop`` blocks never are. The sum runs over the
**clients** of each block: every unit, except that a large table or code
block is represented by its coverage pieces, which share the block's weight
up to :data:`~skim.subunits.MAX_PIECE_WEIGHT` units' worth (see
:mod:`skim.analysis`). The candidates ``j`` are always whole units.

At each step the candidate with the highest ratio is taken::

    ratio(j) = (gain(j) * dependency(j) + lexical_weight * w(j) * lexical(j)) / cost(j)

``gain`` is the marginal increase of ``F``; the lexical bonus is scaled by the
topic weight ``w(j)``, so it only rewards units that matter for the topic;
``dependency`` is 0 for a dependent unit
whose predecessor is cut, else 1, so such a unit can only be taken for its
lexical bonus; ``cost`` is the change in
estimated tokens of the rendered text, markers included (adding a unit can
split a cut group in two, adding a marker, or remove one), floored at
:data:`MIN_COST_TOKENS`. Ratios are compared after rounding to
:data:`~skim.vector_ops.DECISION_DIGITS` decimals and ties go to the earliest
unit, so both vector backends make the same choices. Every ratio that a
choice changes is recomputed before the next one (those of the chosen unit's
block, of its old cut group and of its dependent successor), so the greedy is
exact although the penalty and the marker costs make the objective
non-submodular.

Budget modes:

* ``ratio`` / ``max_tokens``: a ceiling in estimated tokens. A candidate that
  would overflow it is discarded and the greedy goes on with the next one;
  units with no value are never added. The result is then compared with the
  best single unit that fits, valued as the greedy values it, and the better
  of the two is kept (Lin and Bilmes, 2010). The ceiling is never exceeded:
  lengths are tracked exactly, with marker ids counted at their largest
  possible width.
* ``min_coverage``: the greedy runs without a ceiling, recording coverage and
  length after every step; among the steps whose coverage ``F(S)/F(V)``
  reaches the threshold, the shortest is kept. So a higher threshold never
  yields a shorter text.
* no budget (an analysis): nothing is selected; every unit is reported as
  kept, with the scores of the full greedy order.

The **full greedy order** (no ceiling, every candidate taken) gives every
unit its rank, its coverage score (weighted gain when taken) and its combined
score (ratio when taken); ``keep`` blocks get the gain they bring when added
at the start, in document order. Residuals compare each unit with the kept
units of its block; a block with coverage pieces reports the mean residual of
its pieces, and as representative the kept unit that covers them best on
average.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from skim.analysis import AnalysisData
from skim.errors import BudgetTooSmallError, ParameterError
from skim.layout import Layout
from skim.models import SelectionParams
from skim.scoring import Scores
from skim.vector_ops import DECISION_DIGITS

__all__ = ["MIN_COST_TOKENS", "SelectionOutcome", "Pick", "select", "full_order", "residuals", "coverage_fraction"]

MIN_COST_TOKENS = 0.25


@dataclass
class Pick:
    """One step of a greedy run.

    Attributes:
        unit_id: Unit taken.
        gain: Weighted coverage gain of the step.
        ratio: Selection score of the step.
        coverage: ``F(S)/F(V)`` after the step.
        length: Upper bound of the rendered length (characters) after it.
    """

    unit_id: int
    gain: float
    ratio: float
    coverage: float
    length: int


@dataclass
class SelectionOutcome:
    """Result of a selection.

    Attributes:
        kept: Whether each unit is kept.
        rank: 1-based position in the full greedy order, ``None`` for
            ``keep`` and ``drop`` blocks.
        coverage_gain: Coverage score of every unit.
        combined: Combined score of every unit.
        residual: Residual of every unit.
        covered_by: Best kept representative of every cut unit.
        coverage: ``F(S)/F(V)`` reached.
        budget_mode: Budget mode applied.
        budget_value: Its value.
        budget_tokens: Token ceiling, for ``ratio`` and ``max_tokens``.
        unchanged: True when nothing is cut.
        steps: Full greedy order.
    """

    kept: list[bool]
    rank: list[int | None]
    coverage_gain: list[float]
    combined: list[float]
    residual: list[float]
    covered_by: list[int | None]
    coverage: float
    budget_mode: str
    budget_value: float
    budget_tokens: int | None
    unchanged: bool
    steps: list[Pick] = field(default_factory=list)


class _Greedy:
    """Mutable greedy state over one analysis and one set of scores."""

    def __init__(self, analysis: AnalysisData, scores: Scores, params: SelectionParams, layout: Layout) -> None:
        self.analysis = analysis
        self.scores = scores
        self.params = params
        self.layout = layout
        self.backend = analysis.backend
        n = len(analysis.document.units)
        self.n = n
        self.kept = scores.kept
        self.candidate = scores.candidate
        self.block_weights = [[scores.weights[u] * s for u, s in zip(b.client_units, b.client_scale)]
                              for b in analysis.blocks]
        self.cover = [[0.0] * len(b.client_units) for b in analysis.blocks]
        self.total_weight = sum(sum(weights) for weights in self.block_weights)
        self.value = 0.0
        self.initial_gain = [0.0] * n
        for unit in range(n):
            if self.kept[unit]:
                block = analysis.block_of[unit]
                gains = self.backend.gains(analysis.blocks[block].similarity, self.block_weights[block], self.cover[block])
                gain = gains[analysis.local_index[unit]]
                self.initial_gain[unit] = gain
                self.value += gain
                self.cover[block] = self.backend.cover_update(
                    analysis.blocks[block].similarity, self.cover[block], analysis.local_index[unit])
        self.gains = [
            self.backend.gains(b.similarity, self.block_weights[b.id], self.cover[b.id]) for b in analysis.blocks
        ]
        self.run_lo = [0] * n
        self.run_hi = [0] * n
        for first, last in layout.runs(self.kept):
            for unit in range(first, last + 1):
                self.run_lo[unit] = first
                self.run_hi[unit] = last
        self.length = layout.rendered_length(self.kept, exact=False)
        self.version = [0] * n

    @property
    def coverage(self) -> float:
        return 1.0 if self.total_weight <= 0 else min(1.0, self.value / self.total_weight)

    def gain(self, unit: int) -> float:
        return self.gains[self.analysis.block_of[unit]][self.analysis.local_index[unit]]

    def delta_length(self, unit: int) -> int:
        """Change of the rendered length if ``unit`` were added."""
        layout = self.layout
        first, last = self.run_lo[unit], self.run_hi[unit]
        old_length, old_end = layout.replacement_length(first, last)
        new_length = 0
        position = layout.starts[first]
        if unit > first:
            left_length, position = layout.replacement_length(first, unit - 1)
            new_length += left_length
        new_length += layout.ends[unit] - position
        position = layout.ends[unit]
        if unit < last:
            right_length, right_end = layout.replacement_length(unit + 1, last)
            new_length += layout.starts[unit + 1] - position + right_length
            position = right_end
        new_length += max(0, old_end - position)
        return new_length - old_length

    def ratio(self, unit: int) -> tuple[float, float, int]:
        """``(ratio, raw gain, delta length)`` of a candidate."""
        gain = self.gain(unit)
        effective = gain
        predecessor = self.scores.predecessor[unit]
        if predecessor is not None and not self.kept[predecessor]:
            effective = 0.0
        numerator = effective + self.params.lexical_weight * self.scores.bonus[unit]
        delta = self.delta_length(unit)
        cost = max(delta / self.layout.estimator.chars_per_token, MIN_COST_TOKENS)
        return numerator / cost, gain, delta

    def add(self, unit: int, gain: float, delta: int) -> set[int]:
        """Keep ``unit`` and return the units whose ratio changed."""
        analysis = self.analysis
        block = analysis.block_of[unit]
        self.kept[unit] = True
        self.value += gain
        self.length += delta
        similarity = analysis.blocks[block].similarity
        self.cover[block] = self.backend.cover_update(similarity, self.cover[block], analysis.local_index[unit])
        self.gains[block] = self.backend.gains(similarity, self.block_weights[block], self.cover[block])
        first, last = self.run_lo[unit], self.run_hi[unit]
        for member in range(first, unit):
            self.run_hi[member] = unit - 1
        for member in range(unit + 1, last + 1):
            self.run_lo[member] = unit + 1
        affected = set(analysis.blocks[block].unit_ids)
        affected.update(range(first, last + 1))
        affected.discard(unit)
        return {u for u in affected if self.candidate[u] and not self.kept[u]}

    def run(self, budget_chars: int | None, stop_at_zero: bool) -> list[Pick]:
        heap: list[tuple[float, int, int]] = []
        for unit in range(self.n):
            if self.candidate[unit] and not self.kept[unit]:
                heap.append(self._entry(unit))
        heapq.heapify(heap)
        discarded = [False] * self.n
        picks: list[Pick] = []
        while heap:
            _key, unit, version = heapq.heappop(heap)
            if version != self.version[unit] or self.kept[unit] or discarded[unit]:
                continue
            ratio, gain, delta = self.ratio(unit)
            if stop_at_zero and round(ratio, DECISION_DIGITS) <= 0:
                break
            if budget_chars is not None and self.length + delta > budget_chars:
                discarded[unit] = True
                continue
            for changed in self.add(unit, gain, delta):
                heapq.heappush(heap, self._entry(changed))
            picks.append(Pick(unit, gain, ratio, self.coverage, self.length))
        return picks

    def _entry(self, unit: int) -> tuple[float, int, int]:
        self.version[unit] += 1
        ratio, _gain, _delta = self.ratio(unit)
        return (-round(ratio, DECISION_DIGITS), unit, self.version[unit])


@dataclass
class _Start:
    """The greedy state before any candidate is taken: ``keep`` blocks only."""

    kept: list[bool]
    length: int
    coverage: float
    initial_gain: list[float]


def _full_run(
    analysis: AnalysisData, scores: Scores, params: SelectionParams, layout: Layout,
) -> tuple[list[Pick], _Start]:
    greedy = _Greedy(analysis, scores, params, layout)
    start = _Start(list(greedy.kept), greedy.length, greedy.coverage, list(greedy.initial_gain))
    return greedy.run(None, stop_at_zero=False), start


def full_order(analysis: AnalysisData, scores: Scores, params: SelectionParams, layout: Layout) -> tuple[list[Pick], list[float]]:
    """Run the greedy to the end without a ceiling.

    Returns:
        The steps in order, and the gain each ``keep`` block brings when
        added at the start (0 for every other unit).
    """
    steps, start = _full_run(analysis, scores, params, layout)
    return steps, start.initial_gain


def select(analysis: AnalysisData, scores: Scores, params: SelectionParams, layout: Layout) -> SelectionOutcome:
    """Choose the units to keep within ``params.budget``.

    With an empty budget nothing is selected: every unit is reported as kept
    (budget mode ``"none"``), with the scores of the full greedy order.

    Args:
        analysis: The document analysis.
        scores: Scores for ``params``.
        params: Selection parameters; the budget is empty or has
            ``ratio``, ``max_tokens`` or ``min_coverage`` set (a length preset
            is resolved by the caller, see
            :meth:`skim.settings.SkimSettings.resolve_budget`).
        layout: Geometry of the document.

    Returns:
        The selection and every per-unit score.

    Raises:
        ParameterError: The budget is still a length preset.
        BudgetTooSmallError: Headings, ``keep`` blocks and markers alone
            exceed the ceiling.
    """
    budget = params.budget
    mode = budget.mode
    if mode == "length":
        raise ParameterError("The selection needs a resolved budget: ratio, max_tokens or min_coverage.")
    n = len(analysis.document.units)
    steps, start = _full_run(analysis, scores, params, layout)
    rank, coverage_gain, combined = _greedy_scores(steps, start.initial_gain, n)
    if mode is None:
        return SelectionOutcome(
            kept=[True] * n, rank=rank, coverage_gain=coverage_gain, combined=combined,
            residual=[0.0] * n, covered_by=[None] * n, coverage=1.0, budget_mode="none", budget_value=0.0,
            budget_tokens=None, unchanged=True, steps=steps,
        )
    value = float(budget.value)
    budget_tokens: int | None = None
    if mode == "min_coverage":
        kept = _min_coverage_selection(start, steps, value)
    else:
        original_tokens = layout.estimator.count(analysis.document.text)
        budget_tokens = int(budget.max_tokens) if mode == "max_tokens" else math.floor(value * original_tokens + 1e-9)
        kept = _ceiling_selection(analysis, scores, params, layout, budget_tokens)
    residual, covered_by = residuals(analysis, kept, scores.dropped)
    return SelectionOutcome(
        kept=kept,
        rank=rank,
        coverage_gain=coverage_gain,
        combined=combined,
        residual=residual,
        covered_by=covered_by,
        coverage=coverage_fraction(analysis, scores, kept),
        budget_mode=mode,
        budget_value=value,
        budget_tokens=budget_tokens,
        unchanged=all(kept),
        steps=steps,
    )


def _greedy_scores(
    steps: list[Pick], initial_gain: list[float], n: int,
) -> tuple[list[int | None], list[float], list[float]]:
    """Rank, coverage gain and combined score of every unit in the full greedy order."""
    rank: list[int | None] = [None] * n
    coverage_gain = list(initial_gain)
    combined = [0.0] * n
    for position, step in enumerate(steps, start=1):
        rank[step.unit_id] = position
        coverage_gain[step.unit_id] = step.gain
        combined[step.unit_id] = step.ratio
    return rank, coverage_gain, combined


def _min_coverage_selection(start: _Start, steps: list[Pick], threshold: float) -> list[bool]:
    """The shortest prefix of the greedy order whose coverage reaches ``threshold``.

    Coverages are compared at :data:`~skim.vector_ops.DECISION_DIGITS`
    decimals, like every other comparison that decides the outcome.
    """
    target = round(threshold, DECISION_DIGITS)
    kept = list(start.kept)
    best_step = 0
    best_length = start.length
    reached = round(start.coverage, DECISION_DIGITS) >= target
    for position, step in enumerate(steps, start=1):
        if round(step.coverage, DECISION_DIGITS) < target:
            continue
        if not reached or step.length < best_length:
            best_step, best_length, reached = position, step.length, True
    if not reached:
        best_step = len(steps)
    for step in steps[:best_step]:
        kept[step.unit_id] = True
    return kept


def _ceiling_selection(
    analysis: AnalysisData,
    scores: Scores,
    params: SelectionParams,
    layout: Layout,
    budget_tokens: int,
) -> list[bool]:
    estimator = layout.estimator
    budget_chars = estimator.to_chars(budget_tokens)
    everything = [not dropped for dropped in scores.dropped]
    if estimator.count(analysis.document.text) <= budget_tokens and layout.rendered_length(everything) <= budget_chars:
        return everything
    greedy = _Greedy(analysis, scores, params, layout)
    minimum = layout.rendered_length(greedy.kept, exact=True)
    if minimum > budget_chars:
        raise BudgetTooSmallError(estimator.from_chars(minimum), budget_tokens)
    singles = []
    for unit in range(greedy.n):
        if greedy.candidate[unit] and not greedy.kept[unit]:
            delta = greedy.delta_length(unit)
            if greedy.length + delta <= budget_chars:
                # the same value the greedy gives it: a dependent unit whose predecessor is cut
                # brings only its lexical bonus
                predecessor = scores.predecessor[unit]
                gain = 0.0 if predecessor is not None and not greedy.kept[predecessor] else greedy.gain(unit)
                worth = gain + params.lexical_weight * scores.bonus[unit]
                singles.append((round(worth, DECISION_DIGITS), -unit))
    base_value = greedy.value
    picks = greedy.run(budget_chars, stop_at_zero=True)
    kept = greedy.kept
    greedy_worth = greedy.value + params.lexical_weight * sum(scores.bonus[p.unit_id] for p in picks)
    if singles:
        worth, negative_unit = max(singles)
        if worth + base_value > round(greedy_worth, DECISION_DIGITS) + 10 ** -DECISION_DIGITS:
            kept = scores.kept
            kept[-negative_unit] = True
    return kept


def residuals(
    analysis: AnalysisData,
    kept: list[bool],
    dropped: list[bool] | None = None,
) -> tuple[list[float], list[int | None]]:
    """Residual and best kept representative of every unit.

    A kept unit has residual 0 and no representative. A cut unit has residual
    ``1 - max sim`` over the kept units of its block, and that unit as its
    representative (the earliest on ties); with nothing kept in its block the
    residual is 1 and there is no representative. A unit represented by
    coverage pieces takes the mean over its pieces of ``1 - max sim``, and as
    representative the kept unit with the highest mean similarity to its
    pieces. A ``drop`` unit (flagged in ``dropped``) is outside the coverage
    universe: residual 0, no representative, since there is nothing the
    selection could recover.
    """
    n = len(analysis.document.units)
    residual = [0.0] * n
    covered_by: list[int | None] = [None] * n
    backend = analysis.backend
    for block in analysis.blocks:
        kept_local = [k for k, u in enumerate(block.unit_ids) if kept[u]]
        rows: dict[int, list[int]] = {}
        for row, unit in enumerate(block.client_units):
            rows.setdefault(unit, []).append(row)
        for unit, own_rows in rows.items():
            if kept[unit] or (dropped is not None and dropped[unit]):
                continue
            if not kept_local:
                residual[unit] = 1.0
                continue
            best_value = -1.0
            best_local = kept_local[0]
            for k in kept_local:
                value = sum(backend.block_value(block.similarity, row, k) for row in own_rows) / len(own_rows)
                rounded = round(value, DECISION_DIGITS)
                if rounded > best_value:
                    best_value, best_local = rounded, k
            covered_by[unit] = block.unit_ids[best_local]
            if len(own_rows) == 1:
                residual[unit] = 1.0 - backend.block_value(block.similarity, own_rows[0], best_local)
            else:
                losses = [1.0 - max(backend.block_value(block.similarity, row, k) for k in kept_local)
                          for row in own_rows]
                residual[unit] = sum(losses) / len(losses)
    return residual, covered_by


def coverage_fraction(analysis: AnalysisData, scores: Scores, kept: list[bool]) -> float:
    """``F(S)/F(V)`` for a selection, rounded to the decision precision; 1 when the universe has no weight.

    A unit represented by coverage pieces counts once per piece, scaled by the
    pieces' share of its weight, and its residual is the mean over its pieces,
    so ``F`` is the sum over clients.
    """
    clients = [0.0] * len(analysis.document.units)
    for block in analysis.blocks:
        for unit, scale in zip(block.client_units, block.client_scale):
            clients[unit] += scale
    total = sum(w * c for w, c in zip(scores.weights, clients))
    if total <= 0:
        return 1.0
    residual, _ = residuals(analysis, kept)
    value = sum(w * c * (1.0 - r) for w, c, r in zip(scores.weights, clients, residual))
    return round(min(1.0, value / total), DECISION_DIGITS)
