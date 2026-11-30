"""Per-unit scores: topic adherence, weights, lexical bonus, dependencies.

**Focus.** The presence of a query chooses the topic and how sharply the
weights follow it; it is not a parameter. Without a query (:data:`TEXT_FOCUS`)
each unit follows the text theme of its own (real, titled or root) section,
with ``tau`` 3 and ``zscore``: a mild preference for the sentences that carry
the section's subject. With a query (:data:`QUERY_FOCUS`) every unit follows
the query embedding, with ``tau`` 0.3 and ``rank``: the selection concentrates
on the passages about the query. Both were calibrated on several embedding
models and found the same on all of them.

**Topic vector.** Text themes are the embeddings of each section's text and
their length-weighted mean, the document theme (see
:meth:`AnalysisData.text_themes`): they follow what the text is about rather
than the average of its sentences, so thesis and definition sentences rank
higher and generic ones lower. A section without a passage of its own (only
reference material or front matter) takes the theme of its nearest ancestor
that has one, else the document's. A document without any passage has no
topic: every cosine is 0, so the weights are uniform.

**Adherence.** ``rel(i)`` is the raw cosine between the unit and its topic
vector, normalised over the coverage universe (every unit except ``drop``
ones) so that ``tau`` means the same thing whatever the model's similarity
range: ``zscore`` gives ``(x - mean) / std``; ``rank`` maps the rank of each
unit (ties averaged) to the standard normal quantile of ``(rank + 0.5) / n``.
A universe whose cosines are all equal gets 0 everywhere, and ``drop`` units
get 0: material that is cut anyway never shifts the weights of the rest.

**Weights.** ``w(i) = exp(rel(i) / tau)``, rescaled so that the weights of the
coverage universe average 1. ``drop`` blocks have weight 0: they are never
kept and do not count in ``F(V)``.

**Policies.** Reference material (units the parser flags as ``reference``)
follows the ``references`` policy, ``drop`` by default, whatever its kind;
other atomic blocks follow their kind's policy; prose is ``select``.

**Lexical bonus.** Prose units only (sentences and list items). For each word
of the unit's embedding text: 1 for a token holding a digit, 0.5 for a
capitalised word that is not the first word, else, for words of at least 4
letters, its inverse document frequency over the document's units divided by
``log(N)``. The sum is divided by the square root of the word count and the
result scaled so that the highest unit scores 1. The bonus added to a unit's
gain is ``lexical_weight * w(i) * lexical(i)``: scaled by the topic weight, so
it stays in the same unit as the gain of the unit covering only itself. An
off-topic unit gets almost no bonus, so names and numbers cannot override the
topic.

**Dependencies.** A unit flagged as dependent by the parser (one opening with
a connective, or a later sentence of a list item split into sentences) leans
on the unit right before it when that unit is in the same coverage block.
"""
from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass

from skim.analysis import AnalysisData
from skim.models import ATOMIC_KINDS, REFERENCES_POLICY_KEY, SelectionParams

__all__ = ["Focus", "TEXT_FOCUS", "QUERY_FOCUS", "Scores", "compute_scores", "unit_policy"]

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Focus:
    """How the topic weights are built.

    Attributes:
        theme: Topic vector: ``"section"`` (the unit's section theme),
            ``"document"`` (the document theme) or ``"query"``.
        tau: Temperature of the weights; ``None`` gives uniform weights.
        normalization: Adherence normalisation, ``"zscore"`` or ``"rank"``.
    """

    theme: str
    tau: float | None
    normalization: str


TEXT_FOCUS = Focus("section", 3.0, "zscore")
"""Focus of a call without a query."""

QUERY_FOCUS = Focus("query", 0.3, "rank")
"""Focus of a call with a query."""


@dataclass
class Scores:
    """Scores of every unit under one set of selection parameters.

    Attributes:
        focus: Topic vector in force (the :class:`Focus` theme).
        policy: ``keep``, ``drop`` or ``select`` per unit.
        cosine: Raw cosine between each unit and its topic vector.
        adherence: Normalised adherence (0 for ``drop``).
        weights: Topic weights (mean 1 over the universe, 0 for ``drop``).
        lexical: Lexical score in [0, 1].
        predecessor: Unit a dependent unit leans on, or ``None``.
        bonus: Lexical score scaled by the unit's topic weight, the quantity
            the selection multiplies by ``lexical_weight``.
    """

    focus: str
    policy: list[str]
    cosine: list[float]
    adherence: list[float]
    weights: list[float]
    lexical: list[float]
    predecessor: list[int | None]
    bonus: list[float]

    @property
    def kept(self) -> list[bool]:
        """Units kept whatever the budget (``keep`` policy)."""
        return [p == "keep" for p in self.policy]

    @property
    def candidate(self) -> list[bool]:
        """Units that compete for the budget (``select`` policy)."""
        return [p == "select" for p in self.policy]

    @property
    def dropped(self) -> list[bool]:
        """Units cut whatever the budget and outside the coverage universe (``drop`` policy)."""
        return [p == "drop" for p in self.policy]

    @property
    def universe(self) -> list[int]:
        """Units that take part in coverage (every unit except ``drop`` blocks)."""
        return [i for i, p in enumerate(self.policy) if p != "drop"]


def unit_policy(kind: str, params: SelectionParams, reference: bool = False) -> str:
    """Policy of a unit.

    Reference material follows the ``references`` policy whatever its kind
    (``drop`` when the key is absent); otherwise atomic kinds follow their own
    policy (``select`` when absent) and prose is ``select``.
    """
    if reference:
        return params.atomic_policies.get(REFERENCES_POLICY_KEY, "drop")
    if kind in ATOMIC_KINDS:
        return params.atomic_policies.get(kind, "select")
    return "select"


def compute_scores(analysis: AnalysisData, params: SelectionParams, query: str | None) -> Scores:
    """Compute every per-unit score for the given parameters.

    Args:
        analysis: The document analysis.
        params: Selection parameters (validated by the caller).
        query: The query, already stripped; ``None`` for no query.

    Returns:
        The scores.
    """
    doc = analysis.document
    n = len(doc.units)
    focus = QUERY_FOCUS if query else TEXT_FOCUS
    policy = [unit_policy(u.kind, params, u.reference) for u in doc.units]
    universe = [i for i, p in enumerate(policy) if p != "drop"]
    cosine = _topic_cosines(analysis, query, focus.theme)
    adherence = [0.0] * n
    for i, value in zip(universe, _normalise([cosine[i] for i in universe], focus.normalization)):
        adherence[i] = value
    weights = _weights(adherence, universe, focus.tau, n)
    predecessor: list[int | None] = [None] * n
    for unit in doc.units:
        if unit.dependent and unit.id > 0 and analysis.block_of[unit.id - 1] == analysis.block_of[unit.id]:
            predecessor[unit.id] = unit.id - 1
    lexical = analysis.memo("scoring.lexical", lambda: lexical_scores(analysis))
    return Scores(
        focus=focus.theme,
        policy=policy,
        cosine=cosine,
        adherence=adherence,
        weights=weights,
        lexical=list(lexical),
        predecessor=predecessor,
        bonus=[w * x for w, x in zip(weights, lexical)],
    )


def _topic_cosines(analysis: AnalysisData, query: str | None, mode: str) -> list[float]:
    backend = analysis.backend
    vectors = analysis.vectors
    n = len(analysis.document.units)
    if n == 0:
        return []
    if mode == "query":
        return backend.cosines(vectors, list(range(n)), analysis.query_vector(query))
    section_themes, document_theme = analysis.text_themes()
    if mode == "document":
        groups = {0: list(range(n))}
        topics: dict[int, list[float] | None] = {0: document_theme}
    else:
        groups = {}
        for i in range(n):
            groups.setdefault(analysis.real_sections[i], []).append(i)
        topics = {section: _section_theme(analysis, section, section_themes, document_theme) for section in groups}
    result = [0.0] * n
    for key, members in groups.items():
        topic = topics[key]
        if topic is None:
            continue
        for i, value in zip(members, backend.cosines(vectors, members, topic)):
            result[i] = value
    return result


def _section_theme(
    analysis: AnalysisData,
    section_id: int,
    section_themes: dict[int, list[float]],
    document_theme: list[float] | None,
) -> list[float] | None:
    """Theme of a section, else of its nearest ancestor with one, else of the document."""
    sections = analysis.document.sections
    current: int | None = section_id
    while current is not None:
        if current in section_themes:
            return section_themes[current]
        current = sections[current].parent_id
    return document_theme


def _normalise(values: list[float], method: str) -> list[float]:
    if len(values) < 2:
        return [0.0 for _ in values]
    if method == "rank":
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        k = 0
        while k < len(order):
            j = k
            while j + 1 < len(order) and math.isclose(values[order[j + 1]], values[order[k]], abs_tol=1e-12):
                j += 1
            for m in range(k, j + 1):
                ranks[order[m]] = (k + j) / 2
            k = j + 1
        if max(ranks) == min(ranks):
            return [0.0 for _ in values]
        normal = statistics.NormalDist()
        return [normal.inv_cdf((r + 0.5) / len(values)) for r in ranks]
    mean = statistics.fmean(values)
    std = statistics.pstdev(values)
    if std < 1e-12:
        return [0.0 for _ in values]
    return [(v - mean) / std for v in values]


def _weights(adherence: list[float], universe: list[int], tau: float | None, n: int) -> list[float]:
    weights = [0.0] * n
    if not universe:
        return weights
    if tau is None:
        for i in universe:
            weights[i] = 1.0
        return weights
    top = max(adherence[i] for i in universe)
    raw = {i: math.exp((adherence[i] - top) / tau) for i in universe}
    mean = sum(raw.values()) / len(universe)
    for i, value in raw.items():
        weights[i] = value / mean
    return weights


def lexical_scores(analysis: AnalysisData) -> list[float]:
    """Lexical score of every unit in [0, 1] (0 for atomic blocks)."""
    units = analysis.document.units
    words = [_WORD_RE.findall(u.embed_text) for u in units]
    total = len(units)
    frequency: dict[str, int] = {}
    for unit_words in words:
        for word in {w.lower() for w in unit_words}:
            frequency[word] = frequency.get(word, 0) + 1
    log_n = math.log(total) if total > 1 else 0.0
    raw = [0.0] * total
    for unit, unit_words in zip(units, words):
        if unit.kind in ATOMIC_KINDS or not unit_words:
            continue
        score = 0.0
        for position, word in enumerate(unit_words):
            if any(ch.isdigit() for ch in word):
                score += 1.0
            elif position > 0 and word[0].isupper():
                score += 0.5
            elif len(word) >= 4 and log_n > 0:
                score += math.log(total / frequency[word.lower()]) / log_n
        raw[unit.id] = score / math.sqrt(len(unit_words))
    top = max(raw, default=0.0)
    if top <= 0:
        return raw
    return [value / top for value in raw]
