"""Per-unit scores: topic adherence, weights, lexical bonus, dependencies.

**Topic vector.** ``document``: the document's text theme; ``section``: the
text theme of the unit's own (real, titled or root) section; ``query``: the
query embedding; ``mixed``: ``norm(gamma * q + (1 - gamma) * t)`` with ``t``
the document or section theme. Text themes are the embeddings of each
section's text and their length-weighted mean (see
:meth:`AnalysisData.text_themes`): they follow what the text is about rather
than the average of its sentences, so thesis and definition sentences rank
higher and generic ones lower. A section without a passage of its own (only
reference material or front matter) takes the theme of its nearest ancestor
that has one, else the document's. A document without any passage has no
topic: every cosine is 0, so the weights are uniform (as without ``tau``),
and ``mixed`` uses the query alone.

**Adherence.** ``rel(i)`` is the raw cosine between the unit and its topic
vector, normalised over all units of the document so that ``tau`` means the
same thing whatever the model's similarity range: ``zscore`` gives
``(x - mean) / std``; ``rank`` maps the rank of each unit (ties averaged) to
the standard normal quantile of ``(rank + 0.5) / n``. A document whose
cosines are all equal gets 0 everywhere.

**Weights.** ``w(i) = exp(rel(i) / tau)``, rescaled so that the weights of the
coverage universe average 1; without ``tau`` every weight is 1 (pure
coverage). ``drop`` blocks have weight 0: they are never kept and do not count
in ``F(V)``.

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
it stays in the same unit as the gain of the unit covering only itself. Without
``tau`` every weight is 1; with ``tau`` an off-topic unit gets almost no bonus,
so names and numbers cannot override the topic.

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

__all__ = ["Scores", "compute_scores", "unit_policy"]

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass
class Scores:
    """Scores of every unit under one set of selection parameters.

    Attributes:
        theme_mode: Theme mode in force.
        policy: ``keep``, ``drop`` or ``select`` per unit.
        cosine: Raw cosine between each unit and its topic vector.
        relevance: Normalised adherence.
        weights: Topic weights (mean 1 over the universe, 0 for ``drop``).
        lexical: Lexical score in [0, 1].
        predecessor: Unit a dependent unit leans on, or ``None``.
        bonus: Lexical score scaled by the unit's topic weight, the quantity
            the selection multiplies by ``lexical_weight``.
    """

    theme_mode: str
    policy: list[str]
    cosine: list[float]
    relevance: list[float]
    weights: list[float]
    lexical: list[float]
    predecessor: list[int | None]
    bonus: list[float]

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
        query: The query, if any.

    Returns:
        The scores.
    """
    doc = analysis.document
    mode = params.effective_theme_mode(query)
    policy = [unit_policy(u.kind, params, u.reference) for u in doc.units]
    universe = [i for i, p in enumerate(policy) if p != "drop"]
    cosine = _topic_cosines(analysis, params, query, mode)
    relevance = _normalise(cosine, params.relevance_normalization)
    weights = _weights(relevance, universe, params.tau, len(doc.units))
    predecessor: list[int | None] = [None] * len(doc.units)
    for unit in doc.units:
        if unit.dependent and unit.id > 0 and analysis.block_of[unit.id - 1] == analysis.block_of[unit.id]:
            predecessor[unit.id] = unit.id - 1
    lexical = lexical_scores(analysis)
    return Scores(
        theme_mode=mode,
        policy=policy,
        cosine=cosine,
        relevance=relevance,
        weights=weights,
        lexical=lexical,
        predecessor=predecessor,
        bonus=[w * x for w, x in zip(weights, lexical)],
    )


def _topic_cosines(analysis: AnalysisData, params: SelectionParams, query: str | None, mode: str) -> list[float]:
    backend = analysis.backend
    vectors = analysis.vectors
    n = len(analysis.document.units)
    if n == 0:
        return []
    query_vector = analysis.query_vector(query) if mode in ("query", "mixed") and query else None
    if mode == "query":
        return backend.cosines(vectors, list(range(n)), query_vector)
    scope = "section" if mode == "section" else (params.mixed_centroid if mode == "mixed" else "document")
    section_themes, document_theme = analysis.text_themes()
    if scope == "document":
        groups = {0: list(range(n))}
        topics: dict[int, list[float] | None] = {0: document_theme}
    else:
        groups = {}
        for i in range(n):
            groups.setdefault(analysis.real_section_of(i), []).append(i)
        topics = {section: _section_theme(analysis, section, section_themes, document_theme) for section in groups}
    result = [0.0] * n
    for key, members in groups.items():
        topic = topics[key]
        if mode == "mixed":
            topic = query_vector if topic is None else backend.normalize(
                [params.gamma * q + (1 - params.gamma) * c for q, c in zip(query_vector, topic)]
            )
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


def _weights(relevance: list[float], universe: list[int], tau: float | None, n: int) -> list[float]:
    weights = [0.0] * n
    if not universe:
        return weights
    if tau is None:
        for i in universe:
            weights[i] = 1.0
        return weights
    top = max(relevance[i] for i in universe)
    raw = {i: math.exp((relevance[i] - top) / tau) for i in universe}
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
