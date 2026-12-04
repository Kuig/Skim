"""Library entry points: condense, analyze, expand.

Every interface (CLI, MCP, GUI) goes through these functions, so they all
produce the same results for the same input. The expensive analysis
(embeddings) can be passed in, or kept in an :class:`AnalysisCache`, so that
changing selection parameters never embeds the document again.

The functions log nothing while they select: the interfaces report what they
need from the result.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from skim.analysis import AnalysisData, prepare_analysis
from skim.embedding import EmbeddingClient
from skim.errors import ParameterError
from skim.layout import Layout
from skim.models import (
    AnalyzeResult,
    BudgetSpec,
    CutGroup,
    Report,
    SectionRecord,
    SelectionParams,
    SkimResult,
    UnitRecord,
)
from skim.rendering import build_groups, render
from skim.scoring import Scores, compute_scores
from skim.selection import SelectionOutcome, select
from skim.settings import SkimSettings
from skim.store import ResultStore, StoredResult

__all__ = [
    "AnalysisCache",
    "load_source",
    "build_params",
    "condense",
    "analyze",
    "expand",
    "render_partial",
    "default_store",
]

_STORE: ResultStore | None = None
_STORE_LOCK = threading.Lock()


def default_store() -> ResultStore:
    """The process-wide result store used when no store is passed.

    It is created on first use from the ``state`` section of ``config.json``
    (or the defaults) and kept for the life of the process.
    """
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = ResultStore.from_settings(SkimSettings.load())
        return _STORE


class AnalysisCache:
    """Bounded cache of analyses keyed by text, format, language and embedding settings.

    Safe to share between threads: a document asked for by two calls at once
    is analysed once, the second call waiting for the first.

    Args:
        max_entries: Analyses kept; the oldest go first.
    """

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[str, AnalysisData] = OrderedDict()
        self._lock = threading.Lock()
        self._pending: dict[str, threading.Lock] = {}

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_or_create(
        self,
        text: str,
        settings: SkimSettings,
        *,
        input_format: str | None = None,
        language: str | None = None,
        source_path: str | Path | None = None,
        client: EmbeddingClient | None = None,
    ) -> AnalysisData:
        """Return the cached analysis of ``text`` or compute it."""
        key = hashlib.sha256(json.dumps(
            [text, input_format, language, str(source_path) if source_path else None, settings.implementation,
             asdict(settings.embedding), asdict(settings.segmentation),
             {k: asdict(v) for k, v in settings.languages.items()}],
            ensure_ascii=False, sort_keys=True, default=str,
        ).encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._lookup(key)
            if cached is not None:
                return cached
            key_lock = self._pending.setdefault(key, threading.Lock())
        with key_lock:
            with self._lock:
                cached = self._lookup(key)
            if cached is not None:
                return cached
            try:
                analysis = prepare_analysis(text, settings, input_format=input_format, language=language,
                                            source_path=source_path, client=client)
            finally:
                with self._lock:
                    self._pending.pop(key, None)
            with self._lock:
                self._entries[key] = analysis
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
            return analysis

    def _lookup(self, key: str) -> AnalysisData | None:
        analysis = self._entries.get(key)
        if analysis is not None:
            self._entries.move_to_end(key)
        return analysis


def load_source(text: str | None = None, path: str | Path | None = None) -> tuple[str, Path | None]:
    """Return the document text from exactly one of ``text`` and ``path``.

    A file is read as UTF-8 exactly as it is: line endings are not translated,
    so offsets in results point into the file's own text.

    Raises:
        ParameterError: Both or neither are given, or the file does not exist
            or cannot be read as UTF-8 text.
    """
    if (text is None) == (path is None):
        raise ParameterError("Give exactly one of text and path.")
    if path is None:
        return text, None  # type: ignore[return-value]
    file_path = Path(path)
    if not file_path.is_file():
        raise ParameterError(f"Input file not found: {file_path}")
    try:
        with open(file_path, encoding="utf-8", newline="") as handle:
            return handle.read(), file_path
    except UnicodeDecodeError as exc:
        raise ParameterError(f"Input file {file_path} is not UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise ParameterError(f"Input file {file_path} cannot be read: {exc}") from exc


def build_params(
    settings: SkimSettings | None = None,
    *,
    length: str | None = None,
    ratio: float | None = None,
    max_tokens: int | None = None,
    min_coverage: float | None = None,
    lexical_weight: float | None = None,
    atomic_policies: dict[str, str] | None = None,
) -> SelectionParams:
    """Selection parameters: the settings' defaults with the given values on top.

    The defaults are the settings' ``selection`` section, the same for every
    model and call. The budget is the one given here (a ``length`` preset or
    a value), or empty: :func:`condense` then applies the settings' budget,
    and :func:`analyze` makes no selection. ``atomic_policies`` entries are
    merged over the defaults. ``None`` leaves a value at its default.

    Args:
        settings: Settings; defaults to ``config.json`` or built-in defaults,
            like :func:`condense`.
    """
    params = (settings or SkimSettings.load()).selection_defaults()
    params.budget = BudgetSpec(length=length, ratio=ratio, max_tokens=max_tokens, min_coverage=min_coverage)
    if lexical_weight is not None:
        params.lexical_weight = lexical_weight
    if atomic_policies:
        params.atomic_policies.update(atomic_policies)
    return params


def _clean_query(query: str | None) -> str | None:
    """The query without surrounding whitespace; ``None`` when there is none."""
    return (query or "").strip() or None


@dataclass
class _Run:
    """One call's resolved inputs, shared by :func:`condense` and :func:`analyze`."""

    analysis: AnalysisData
    params: SelectionParams
    preset: str | None
    query: str | None
    scores: Scores
    layout: Layout


def _prepare(
    text: str | None,
    path: str | Path | None,
    query: str | None,
    params: SelectionParams | None,
    settings: SkimSettings | None,
    language: str | None,
    input_format: str | None,
    analysis: AnalysisData | None,
    cache: AnalysisCache | None,
    client: EmbeddingClient | None,
    *,
    budget_required: bool,
) -> _Run:
    """Validate, analyse (or reuse the analysis), resolve the budget and score.

    With ``budget_required`` an empty budget becomes the settings' one (else
    the default length); without it an empty budget stays empty.
    """
    settings = settings or SkimSettings.load()
    base = params or build_params(settings)
    base.validate()
    query = _clean_query(query)
    if analysis is not None:
        given = {"text": text, "path": path, "language": language, "input_format": input_format,
                 "cache": cache, "client": client}
        extra = [name for name, value in given.items() if value is not None]
        if extra:
            raise ParameterError(f"A ready analysis already fixes the document: do not also give {', '.join(extra)}.")
    else:
        analysis = _analysis_for(text, path, settings, cache, input_format, language, client)
    preset: str | None = None
    budget = BudgetSpec()
    if budget_required or base.budget.mode is not None:
        requested = settings.requested_budget(base.budget)
        preset = requested.length
        budget = settings.resolve_budget(requested, analysis.model, query is not None)
    effective = replace(base, budget=budget, atomic_policies=dict(base.atomic_policies))
    scores = compute_scores(analysis, effective, query)
    return _Run(analysis, effective, preset, query, scores, analysis.layout())


def _analysis_for(
    text: str | None,
    path: str | Path | None,
    settings: SkimSettings,
    cache: AnalysisCache | None,
    input_format: str | None,
    language: str | None,
    client: EmbeddingClient | None,
) -> AnalysisData:
    source, source_path = load_source(text, path)
    if cache is not None:
        return cache.get_or_create(source, settings, input_format=input_format, language=language,
                                   source_path=source_path, client=client)
    return prepare_analysis(source, settings, input_format=input_format, language=language,
                            source_path=source_path, client=client)


def condense(
    text: str | None = None,
    *,
    path: str | Path | None = None,
    query: str | None = None,
    params: SelectionParams | None = None,
    settings: SkimSettings | None = None,
    language: str | None = None,
    input_format: str | None = None,
    analysis: AnalysisData | None = None,
    cache: AnalysisCache | None = None,
    store: ResultStore | None = None,
    client: EmbeddingClient | None = None,
) -> SkimResult:
    """Condense a document by selecting units of the original.

    Args:
        text: The document text. Give exactly one of ``text``, ``path`` and
            ``analysis``.
        path: File holding the document; ``.txt`` is read as plain text.
        query: Optional query. With a query the selection concentrates on the
            passages about it, and a length preset becomes a ceiling. A blank
            query counts as none.
        params: Selection parameters; defaults to the settings' ones. An empty
            budget means the settings' budget, else the ``medium`` length.
        settings: Settings; defaults to ``config.json`` or built-in defaults.
        language: Language code; detected when ``None``.
        input_format: ``"markdown"`` or ``"text"``; inferred when ``None``.
        analysis: A ready analysis of the document, reused without embedding.
            It fixes the document, so ``text``, ``path``, ``language``,
            ``input_format``, ``cache`` and ``client`` must not be given with it.
        cache: Analysis cache to look up or fill.
        store: Where to keep the result for ``expand``; defaults to the
            process-wide store (:func:`default_store`).
        client: Embedding client; defaults to UnifiedAiClient.

    Returns:
        The condensed text with markers and the structured result.

    Raises:
        ParameterError: Invalid or contradictory parameters, or an input
            file that cannot be read.
        BudgetTooSmallError: The ceiling is below what headings, kept blocks
            and markers need; the error carries the minimum.
        EmbeddingProviderError: The embedding provider failed.
    """
    run = _prepare(text, path, query, params, settings, language, input_format, analysis, cache, client,
                   budget_required=True)
    original = run.analysis.document.text
    outcome = select(run.analysis, run.scores, run.params, run.layout)
    groups = build_groups(run.layout, outcome.kept, outcome.residual)
    rendered = render(original, groups)
    result = SkimResult(
        result_id=_result_id(run, groups),
        text=rendered,
        units=_unit_records(run, outcome, groups),
        groups=groups,
        sections=_section_records(run.analysis),
        report=_report(run, outcome, len(rendered), has_selection=True),
        original=original,
    )
    source = str(run.analysis.source_path) if run.analysis.source_path else None
    (store if store is not None else default_store()).put(StoredResult(result.result_id, original, groups, source))
    return result


def analyze(
    text: str | None = None,
    *,
    path: str | Path | None = None,
    query: str | None = None,
    params: SelectionParams | None = None,
    settings: SkimSettings | None = None,
    language: str | None = None,
    input_format: str | None = None,
    analysis: AnalysisData | None = None,
    cache: AnalysisCache | None = None,
    client: EmbeddingClient | None = None,
) -> AnalyzeResult:
    """Score every unit without producing a condensed text.

    With an empty budget in ``params`` (the default) every unit is reported
    as kept; the scores (coverage gain, adherence, combined, rank) come from
    the full greedy order. With a budget the records also carry the
    hypothetical selection, its groups and residuals, identical to what
    :func:`condense` would produce.

    Args:
        text: The document text. Give exactly one of ``text``, ``path`` and
            ``analysis``.
        path: File holding the document.
        query: Optional query; a blank one counts as none.
        params: Selection parameters; their budget, if any, is the
            hypothetical selection's.
        settings: Settings.
        language: Language code; detected when ``None``.
        input_format: ``"markdown"`` or ``"text"``.
        analysis: A ready analysis; it excludes the same arguments as in
            :func:`condense`.
        cache: Analysis cache.
        client: Embedding client.

    Returns:
        Scores of every unit, and the hypothetical selection if a budget was
        given.

    Raises:
        ParameterError: Invalid or contradictory parameters, or an input
            file that cannot be read.
        BudgetTooSmallError: The budget's ceiling cannot be met.
        EmbeddingProviderError: The embedding provider failed.
    """
    run = _prepare(text, path, query, params, settings, language, input_format, analysis, cache, client,
                   budget_required=False)
    outcome = select(run.analysis, run.scores, run.params, run.layout)
    has_selection = outcome.budget_mode != "none"
    groups = build_groups(run.layout, outcome.kept, outcome.residual) if has_selection else []
    return AnalyzeResult(
        units=_unit_records(run, outcome, groups),
        groups=groups,
        sections=_section_records(run.analysis),
        report=_report(run, outcome, run.layout.rendered_length(outcome.kept), has_selection),
        has_selection=has_selection,
    )


def expand(
    result_id: str,
    group_ids: Iterable[int],
    *,
    store: ResultStore | None = None,
    path: str | Path | None = None,
) -> dict[int, str]:
    """Original text of cut groups of a result.

    Args:
        result_id: Identifier returned by :func:`condense`.
        group_ids: Groups to expand.
        store: Result store; defaults to the process-wide one.
        path: Input document, to find a result saved next to it.

    Returns:
        Group id to original text.

    Raises:
        UnknownResultError: Unknown or expired result, or unknown group.
    """
    return (store if store is not None else default_store()).expand(result_id, group_ids, path)


def render_partial(
    result_id: str,
    expanded: Iterable[int],
    *,
    store: ResultStore | None = None,
    path: str | Path | None = None,
    plain: bool = False,
) -> str:
    """A result's text with some groups expanded and the other markers unchanged.

    With the :class:`~skim.models.SkimResult` at hand, its own
    :meth:`~skim.models.SkimResult.render` does the same without a store.

    Args:
        result_id: Identifier returned by :func:`condense`.
        expanded: Groups to show as original text.
        store: Result store; defaults to the process-wide one.
        path: Input document, to find a result saved next to it.
        plain: Show a plain ``[...]`` instead of each numbered marker.

    Raises:
        UnknownResultError: Unknown or expired result, or unknown group.
    """
    return (store if store is not None else default_store()).render_partial(result_id, expanded, path, plain)


# ── Assembly ───────────────────────────────────────────────────────────────────


def _result_id(run: _Run, groups: list[CutGroup]) -> str:
    """Identifier of a result: the same input, settings and parameters give the same id.

    Besides the embedded texts and the parameters it covers what the
    selection produced (the language and every group's place and marker), so
    two results that differ in anything ``expand`` would return never share
    an id.
    """
    analysis = run.analysis
    payload = json.dumps([
        analysis.embedding_key, asdict(run.params), run.query or "", analysis.backend.name,
        analysis.document.language, [[g.start, g.end, g.marker] for g in groups],
    ], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _unit_records(run: _Run, outcome: SelectionOutcome, groups: list[CutGroup]) -> list[UnitRecord]:
    doc = run.analysis.document
    scores = run.scores
    group_of: dict[int, int] = {u: g.id for g in groups for u in g.unit_ids}
    return [
        UnitRecord(
            id=unit.id,
            kind=unit.kind,
            start=unit.start,
            end=unit.end,
            section_id=unit.section_id,
            section_path=doc.section_path(unit.section_id),
            synthetic_section=doc.sections[unit.section_id].synthetic,
            tokens=unit.tokens,
            kept=outcome.kept[unit.id],
            group_id=group_of.get(unit.id),
            weight=scores.weights[unit.id],
            adherence=scores.adherence[unit.id],
            coverage_gain=outcome.coverage_gain[unit.id],
            combined=outcome.combined[unit.id],
            rank=outcome.rank[unit.id],
            residual=outcome.residual[unit.id],
            covered_by=outcome.covered_by[unit.id],
            dependent=scores.predecessor[unit.id] is not None,
        )
        for unit in doc.units
    ]


def _section_records(analysis: AnalysisData) -> list[SectionRecord]:
    return [SectionRecord(id=s.id, title=s.title, level=s.level, parent_id=s.parent_id, synthetic=s.synthetic)
            for s in analysis.document.sections]


def _report(run: _Run, outcome: SelectionOutcome, rendered_length: int, has_selection: bool) -> Report:
    analysis = run.analysis
    layout = run.layout
    estimator = analysis.estimator
    original_tokens = estimator.count(analysis.document.text)
    result_tokens = estimator.from_chars(rendered_length)
    warnings = list(analysis.warnings)
    if layout.style_name != "square":
        warnings.append(f"The original contains '[…#'; markers use {layout.open}…#N · …{layout.close} instead.")
    if not analysis.document.units:
        warnings.append("The document has no selectable units; it is returned unchanged.")
    elif has_selection and outcome.unchanged:
        warnings.append("The original already fits the budget and is returned unchanged.")
    return Report(
        original_tokens=original_tokens,
        result_tokens=result_tokens,
        ratio=round(result_tokens / original_tokens, 4) if original_tokens else 1.0,
        coverage=outcome.coverage,
        budget_mode=outcome.budget_mode,
        budget_value=outcome.budget_value,
        budget_tokens=outcome.budget_tokens,
        budget_length=run.preset,
        unchanged=outcome.unchanged,
        query=run.query,
        focus=run.scores.focus,
        params=run.params,
        provider=analysis.provider,
        model=analysis.model,
        spare_gpu=analysis.spare_gpu,
        implementation=analysis.backend.name,
        language=analysis.document.language,
        input_format=analysis.document.input_format,
        marker_style=layout.style_name,
        token_estimate=estimator.describe(),
        warnings=warnings,
    )
