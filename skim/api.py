"""Library entry points: condense, analyze, expand.

Every interface (CLI, MCP, GUI) goes through these functions, so they all
produce the same results for the same input. The expensive analysis
(embeddings) can be passed in, or kept in an :class:`AnalysisCache`, so that
changing selection parameters never embeds the document again.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, replace
from pathlib import Path

from skim.analysis import AnalysisData, prepare_analysis
from skim.embedding import EmbeddingClient
from skim.errors import ParameterError
from skim.layout import Layout, choose_marker_style
from skim.logger import log_metric, log_success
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
from skim.selection import SelectionOutcome, full_order, select
from skim.settings import SkimSettings
from skim.store import ResultStore, StoredResult

__all__ = [
    "DEFAULT_BUDGET",
    "AnalysisCache",
    "load_source",
    "build_params",
    "condense",
    "analyze",
    "expand",
    "render_partial",
    "default_store",
]

DEFAULT_BUDGET = BudgetSpec(min_coverage=0.9)
"""Budget used when neither the call nor the settings name one."""

_STORE: ResultStore | None = None


def default_store(settings: SkimSettings | None = None) -> ResultStore:
    """The process-wide result store used when no store is passed."""
    global _STORE
    if _STORE is None:
        _STORE = ResultStore((settings or SkimSettings()).state.max_results)
    return _STORE


class AnalysisCache:
    """Bounded cache of analyses keyed by text, format, language and embedding settings.

    Args:
        max_entries: Analyses kept; the oldest go first.
    """

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[str, AnalysisData] = OrderedDict()

    def __len__(self) -> int:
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
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        analysis = prepare_analysis(
            text, settings, input_format=input_format, language=language, source_path=source_path, client=client
        )
        self._entries[key] = analysis
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return analysis


def load_source(text: str | None = None, path: str | Path | None = None) -> tuple[str, Path | None]:
    """Return the document text from exactly one of ``text`` and ``path``.

    Raises:
        ParameterError: Both or neither are given.
        FileNotFoundError: ``path`` does not exist.
    """
    if (text is None) == (path is None):
        raise ParameterError("Give exactly one of text and path.")
    if path is not None:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Input file not found: {file_path}")
        return file_path.read_text(encoding="utf-8"), file_path
    return text, None  # type: ignore[return-value]


def _has_query(query: str | None) -> bool:
    return bool(query and query.strip())


def build_params(
    settings: SkimSettings | None = None,
    *,
    query: str | None = None,
    theme_mode: str | None = None,
    mixed_centroid: str | None = None,
    gamma: float | None = None,
    theme_source: str | None = None,
    tau: float | None = None,
    ratio: float | None = None,
    max_tokens: int | None = None,
    min_coverage: float | None = None,
    cost_exponent: float | None = None,
    dependency_penalty: float | None = None,
    lexical_weight: float | None = None,
    relevance_normalization: str | None = None,
    atomic_policies: dict[str, str] | None = None,
) -> SelectionParams:
    """Selection parameters: the settings' defaults with the given values on top.

    The defaults are :meth:`SkimSettings.selection_defaults`: the built-in
    values, then the embedding model's profile, then the keys of the settings
    file's ``selection`` section, and for a call with a ``query`` the
    ``query_selection`` layers of the profile and of the file. The query only
    chooses the defaults; it is not stored in the parameters. A budget value
    given here replaces the default budget entirely, so only one budget mode
    is ever in force.
    ``atomic_policies`` entries are merged over the defaults. ``None`` leaves a
    value at its default; to remove a default ``tau``, set it to ``None`` in the
    settings.
    """
    base = (settings or SkimSettings()).selection_defaults(query=_has_query(query))
    params = replace(base, budget=replace(base.budget), atomic_policies=dict(base.atomic_policies))
    for name, value in (("theme_mode", theme_mode), ("mixed_centroid", mixed_centroid), ("gamma", gamma),
                        ("theme_source", theme_source), ("tau", tau), ("cost_exponent", cost_exponent),
                        ("dependency_penalty", dependency_penalty), ("lexical_weight", lexical_weight),
                        ("relevance_normalization", relevance_normalization)):
        if value is not None:
            setattr(params, name, value)
    if any(v is not None for v in (ratio, max_tokens, min_coverage)):
        params.budget = BudgetSpec(ratio=ratio, max_tokens=max_tokens, min_coverage=min_coverage)
    if atomic_policies:
        params.atomic_policies.update(atomic_policies)
    return params


def _effective(params: SelectionParams, settings: SkimSettings, query: str | None) -> SelectionParams:
    params.validate(query)
    if params.budget.mode is None:
        defaults = settings.selection_defaults(query=_has_query(query)).budget
        fallback = defaults if defaults.mode else DEFAULT_BUDGET
        params = replace(params, budget=replace(fallback))
    return params


def _analysis_for(
    text: str | None,
    path: str | Path | None,
    settings: SkimSettings,
    analysis: AnalysisData | None,
    cache: AnalysisCache | None,
    input_format: str | None,
    language: str | None,
    client: EmbeddingClient | None,
) -> AnalysisData:
    if analysis is not None:
        return analysis
    source, source_path = load_source(text, path)
    if cache is not None:
        return cache.get_or_create(source, settings, input_format=input_format, language=language,
                                   source_path=source_path, client=client)
    return prepare_analysis(source, settings, input_format=input_format, language=language,
                            source_path=source_path, client=client)


def _layout(analysis: AnalysisData) -> Layout:
    doc = analysis.document
    real = [analysis.real_section_of(i) for i in range(len(doc.units))]
    return Layout(doc, analysis.estimator, real, choose_marker_style(doc.text))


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
        text: The document text (or give ``path``, or ``analysis``).
        path: File holding the document; ``.txt`` is read as plain text.
        query: Optional query to orient the topic.
        params: Selection parameters; defaults to the settings' ones.
        settings: Settings; defaults to ``config.json`` or built-in defaults.
        language: Language code; detected when ``None``.
        input_format: ``"markdown"`` or ``"text"``; inferred when ``None``.
        analysis: A ready analysis of the document, reused without embedding.
        cache: Analysis cache to look up or fill.
        store: Where to keep the result for ``expand``; defaults to the
            process-wide store.
        client: Embedding client; defaults to UnifiedAiClient.

    Returns:
        The condensed text with markers and the structured result.

    Raises:
        ParameterError: Invalid or contradictory parameters.
        BudgetTooSmallError: The ceiling is below what headings, kept blocks
            and markers need; the error carries the minimum.
    """
    settings = settings or SkimSettings.load()
    params = _effective(params or build_params(settings, query=query), settings, query)
    analysis = _analysis_for(text, path, settings, analysis, cache, input_format, language, client)
    scores = compute_scores(analysis, params, query)
    layout = _layout(analysis)
    outcome = select(analysis, scores, params, layout, params.budget)
    groups = build_groups(layout, outcome.kept, outcome.residual)
    rendered = render(analysis.document.text, groups)
    report = _report(analysis, scores, outcome, layout, params, query, rendered, has_selection=True)
    result = SkimResult(
        result_id=_result_id(analysis, params, query),
        text=rendered,
        units=_unit_records(analysis, scores, outcome, groups),
        groups=groups,
        sections=_section_records(analysis),
        report=report,
    )
    target = store if store is not None else default_store(settings)
    source = str(analysis.source_path) if analysis.source_path else None
    target.put(StoredResult(result.result_id, analysis.document.text, groups, source), sidecar=settings.state.sidecar)
    log_metric(f"{report.original_tokens} -> {report.result_tokens} estimated tokens "
               f"(ratio {report.ratio:.2f}, coverage {report.coverage:.2f})")
    log_success(f"Condensed into result {result.result_id} with {len(groups)} cut groups")
    return result


def analyze(
    text: str | None = None,
    *,
    path: str | Path | None = None,
    query: str | None = None,
    params: SelectionParams | None = None,
    budget: BudgetSpec | None = None,
    settings: SkimSettings | None = None,
    language: str | None = None,
    input_format: str | None = None,
    analysis: AnalysisData | None = None,
    cache: AnalysisCache | None = None,
    client: EmbeddingClient | None = None,
) -> AnalyzeResult:
    """Score every unit without producing a condensed text.

    Without ``budget`` every unit is reported as kept; the scores (coverage,
    adherence, combined, rank) come from the full greedy order. With a budget
    the records also carry the hypothetical selection, its groups and
    residuals, identical to what :func:`condense` would produce.

    Args:
        text: The document text (or give ``path``, or ``analysis``).
        path: File holding the document.
        query: Optional query.
        params: Selection parameters; their budget is ignored, ``budget``
            decides.
        budget: Budget of the hypothetical selection, or ``None``.
        settings: Settings.
        language: Language code; detected when ``None``.
        input_format: ``"markdown"`` or ``"text"``.
        analysis: A ready analysis.
        cache: Analysis cache.
        client: Embedding client.

    Returns:
        Scores of every unit, and the hypothetical selection if a budget was
        given.
    """
    settings = settings or SkimSettings.load()
    base = params or build_params(settings, query=query)
    if budget is not None and budget.mode is not None:
        base = replace(base, budget=budget)
    params = _effective(base, settings, query)
    analysis = _analysis_for(text, path, settings, analysis, cache, input_format, language, client)
    scores = compute_scores(analysis, params, query)
    layout = _layout(analysis)
    has_selection = budget is not None and budget.mode is not None
    if has_selection:
        outcome = select(analysis, scores, params, layout, params.budget)
        groups = build_groups(layout, outcome.kept, outcome.residual)
        rendered_length = len(render(analysis.document.text, groups))
    else:
        outcome = _no_selection(analysis, scores, params, layout)
        groups = []
        rendered_length = len(analysis.document.text)
    report = _report(analysis, scores, outcome, layout, params, query, None, has_selection, rendered_length)
    return AnalyzeResult(
        units=_unit_records(analysis, scores, outcome, groups),
        groups=groups,
        sections=_section_records(analysis),
        report=report,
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
) -> str:
    """A result's text with some groups expanded and the other markers unchanged.

    Raises:
        UnknownResultError: Unknown or expired result, or unknown group.
    """
    return (store if store is not None else default_store()).render_partial(result_id, expanded, path)


# ── Assembly ───────────────────────────────────────────────────────────────────


def _no_selection(analysis: AnalysisData, scores: Scores, params: SelectionParams, layout: Layout) -> SelectionOutcome:
    n = len(analysis.document.units)
    steps, initial_gain = full_order(analysis, scores, params, layout)
    rank: list[int | None] = [None] * n
    coverage_gain = list(initial_gain)
    combined = [0.0] * n
    for position, step in enumerate(steps, start=1):
        rank[step.unit_id] = position
        coverage_gain[step.unit_id] = step.gain
        combined[step.unit_id] = step.ratio
    return SelectionOutcome(
        kept=[True] * n, rank=rank, coverage_gain=coverage_gain, combined=combined,
        residual=[0.0] * n, covered_by=[None] * n, coverage=1.0, budget_mode="none", budget_value=0.0,
        budget_tokens=None, unchanged=True, steps=steps,
    )


def _result_id(analysis: AnalysisData, params: SelectionParams, query: str | None) -> str:
    payload = json.dumps([analysis.embedding_key, asdict(params), (query or "").strip(),
                          analysis.backend.name], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _unit_records(analysis: AnalysisData, scores: Scores, outcome: SelectionOutcome, groups: list[CutGroup]) -> list[UnitRecord]:
    doc = analysis.document
    group_of: dict[int, int] = {u: g.id for g in groups for u in g.unit_ids}
    records = []
    for unit in doc.units:
        records.append(UnitRecord(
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
            relevance=scores.relevance[unit.id],
            coverage=outcome.coverage_gain[unit.id],
            combined=outcome.combined[unit.id],
            rank=outcome.rank[unit.id],
            residual=outcome.residual[unit.id],
            covered_by=outcome.covered_by[unit.id],
            dependent=scores.predecessor[unit.id] is not None,
        ))
    return records


def _section_records(analysis: AnalysisData) -> list[SectionRecord]:
    return [SectionRecord(id=s.id, title=s.title, level=s.level, parent_id=s.parent_id, synthetic=s.synthetic)
            for s in analysis.document.sections]


def _report(
    analysis: AnalysisData,
    scores: Scores,
    outcome: SelectionOutcome,
    layout: Layout,
    params: SelectionParams,
    query: str | None,
    rendered: str | None,
    has_selection: bool,
    rendered_length: int | None = None,
) -> Report:
    estimator = analysis.estimator
    original_tokens = estimator.count(analysis.document.text)
    length = len(rendered) if rendered is not None else (rendered_length or 0)
    result_tokens = estimator.from_chars(length)
    warnings = list(analysis.warnings)
    if layout.style_name != "square":
        warnings.append(f"The original contains '[…#'; markers use {layout.open}…#N · …{layout.close} instead.")
    if has_selection and outcome.unchanged:
        warnings.append("The original already fits the budget and is returned unchanged.")
    if not analysis.document.units:
        warnings.append("The document has no selectable units; it is returned unchanged.")
    return Report(
        original_tokens=original_tokens,
        result_tokens=result_tokens,
        ratio=round(result_tokens / original_tokens, 4) if original_tokens else 1.0,
        coverage=outcome.coverage,
        budget_mode=outcome.budget_mode,
        budget_value=outcome.budget_value,
        budget_tokens=outcome.budget_tokens,
        unchanged=outcome.unchanged,
        query=query.strip() if query else None,
        theme_mode=scores.theme_mode,
        params=params,
        provider=analysis.provider,
        model=analysis.model,
        device=analysis.device,
        implementation=analysis.backend.name,
        language=analysis.document.language,
        input_format=analysis.document.input_format,
        marker_style=layout.style_name,
        token_estimate=estimator.describe(),
        warnings=warnings,
    )

