"""Public data types of Skim.

Three families live here:

* the **parsed document** (:class:`ParsedDocument` with its :class:`Section`,
  :class:`Paragraph`, :class:`Unit` and :class:`Span` entries), which covers
  every character of the original text;
* the **parameters** of a selection (:class:`BudgetSpec`, :class:`SelectionParams`);
* the **results** (:class:`SkimResult`, :class:`AnalyzeResult` and their records),
  which are plain dataclasses serialisable to JSON.

All offsets are character offsets into the original string, half-open
(``start`` inclusive, ``end`` exclusive).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from skim.errors import ParameterError

__all__ = [
    "UNIT_KINDS",
    "ATOMIC_KINDS",
    "ATOMIC_POLICIES",
    "REFERENCES_POLICY_KEY",
    "POLICY_KEYS",
    "THEME_MODES",
    "CENTROID_SCOPES",
    "THEME_SOURCES",
    "RELEVANCE_NORMALIZATIONS",
    "CUT_LEVELS",
    "SPAN_KINDS",
    "PARAGRAPH_KINDS",
    "Span",
    "Section",
    "Paragraph",
    "Unit",
    "ParsedDocument",
    "BudgetSpec",
    "SelectionParams",
    "UnitRecord",
    "SectionRecord",
    "CutGroup",
    "Report",
    "SkimResult",
    "AnalyzeResult",
]

ATOMIC_KINDS: tuple[str, ...] = ("code", "table", "math", "html", "image", "front_matter")
"""Unit kinds that are indivisible blocks: kept or cut whole, never split."""

UNIT_KINDS: tuple[str, ...] = ("sentence", "list_item") + ATOMIC_KINDS
"""Every kind of selectable unit."""

ATOMIC_POLICIES: tuple[str, ...] = ("keep", "drop", "select")
"""``keep``: always kept; ``drop``: always cut; ``select``: competes like any unit."""

REFERENCES_POLICY_KEY = "references"
"""Policy key of reference material (bibliographies, link lists), whatever the unit kind."""

POLICY_KEYS: tuple[str, ...] = ATOMIC_KINDS + (REFERENCES_POLICY_KEY,)
"""Keys accepted in :attr:`SelectionParams.atomic_policies`."""

THEME_MODES: tuple[str, ...] = ("document", "section", "query", "mixed")
CENTROID_SCOPES: tuple[str, ...] = ("document", "section")
THEME_SOURCES: tuple[str, ...] = ("centroid", "text")
RELEVANCE_NORMALIZATIONS: tuple[str, ...] = ("zscore", "rank")
CUT_LEVELS: tuple[str, ...] = ("inline", "paragraph", "section", "block")
SPAN_KINDS: tuple[str, ...] = ("heading", "unit", "glue")
PARAGRAPH_KINDS: tuple[str, ...] = ("prose", "list", "atomic")


# ── Parsed document ────────────────────────────────────────────────────────────


@dataclass
class Span:
    """One piece of the tiling of the original text.

    Consecutive spans cover the original exactly, with no gap and no overlap.

    Attributes:
        kind: ``"heading"``, ``"unit"`` or ``"glue"`` (structure between units:
            blank lines, list bullets, quote prefixes, separating spaces).
        start: Offset of the first character.
        end: Offset one past the last character.
        ref: Section id for a heading, unit id for a unit, ``None`` for glue.
    """

    kind: str
    start: int
    end: int
    ref: int | None = None


@dataclass
class Section:
    """A node of the section tree.

    Attributes:
        id: Unique identifier; ``0`` is the document root.
        title: Heading text, or ``None`` for the root and synthetic sections.
        level: Heading level (1 to 6); ``0`` for the root. A synthetic section
            has the level of the section it was carved from.
        parent_id: Identifier of the parent section, ``None`` for the root.
        synthetic: True when the section was created by semantic segmentation
            rather than by a heading. Synthetic sections leave no trace in the
            rendered text.
        heading_start: Offset of the heading, ``None`` without heading.
        heading_end: Offset one past the heading text (a setext heading
            includes its underline; the final newline is excluded).
        children: Identifiers of the child sections, in document order.
        reference: True for a reference section (bibliography, external
            links...) or a subsection of one.
    """

    id: int
    title: str | None
    level: int
    parent_id: int | None = None
    synthetic: bool = False
    heading_start: int | None = None
    heading_end: int | None = None
    children: list[int] = field(default_factory=list)
    reference: bool = False


@dataclass
class Paragraph:
    """A block of the document that contains units.

    Attributes:
        id: Unique identifier, in document order.
        kind: ``"prose"`` (sentences), ``"list"`` (list items) or ``"atomic"``
            (a single atomic unit).
        section_id: Section the paragraph belongs to.
        start: Offset of the first character of the block.
        end: Offset one past the last character of the block.
        unit_ids: Units of the paragraph, in document order.
    """

    id: int
    kind: str
    section_id: int
    start: int
    end: int
    unit_ids: list[int] = field(default_factory=list)


@dataclass
class Unit:
    """A selectable piece of text.

    Attributes:
        id: Unique identifier, in document order starting from 0.
        kind: One of :data:`UNIT_KINDS`.
        start: Offset of the first character in the original.
        end: Offset one past the last character.
        section_id: Section the unit belongs to (possibly synthetic).
        paragraph_id: Paragraph the unit belongs to.
        embed_text: Text sent to the embedding model, stripped of markup. It is
            never used for output.
        tokens: Estimated token count of the original slice.
        dependent: True when the unit opens with a connective or an anaphoric
            pronoun and so leans on the unit before it.
        reference: True for reference material: a unit of a reference section
            or of a LaTeX bibliography block. It follows the ``references``
            policy, whatever its kind.
    """

    id: int
    kind: str
    start: int
    end: int
    section_id: int
    paragraph_id: int
    embed_text: str
    tokens: int
    dependent: bool = False
    reference: bool = False

    @property
    def atomic(self) -> bool:
        """Whether the unit is an indivisible block."""
        return self.kind in ATOMIC_KINDS


@dataclass
class ParsedDocument:
    """The original text with its structure, covering every character.

    Attributes:
        text: The original text, unchanged.
        input_format: ``"markdown"`` or ``"text"``.
        language: Language code used for segmentation (``"it"``, ``"en"``).
        sections: Section tree, indexed by section id.
        paragraphs: Paragraphs in document order, indexed by paragraph id.
        units: Units in document order, indexed by unit id.
        spans: Tiling of ``text``; concatenating the slices gives ``text`` back.
        warnings: Notes produced while parsing.
    """

    text: str
    input_format: str
    language: str
    sections: list[Section]
    paragraphs: list[Paragraph]
    units: list[Unit]
    spans: list[Span]
    warnings: list[str] = field(default_factory=list)

    def unit_text(self, unit_id: int) -> str:
        """Return the original slice of a unit."""
        unit = self.units[unit_id]
        return self.text[unit.start:unit.end]

    def section_path(self, section_id: int) -> list[int]:
        """Return the section ids from the outermost section down to ``section_id``.

        The root (id 0) is not included.
        """
        path: list[int] = []
        current: int | None = section_id
        while current is not None and current != 0:
            path.append(current)
            current = self.sections[current].parent_id
        path.reverse()
        return path

    @property
    def has_headings(self) -> bool:
        """Whether the document has at least one real heading."""
        return any(s.title is not None for s in self.sections)


# ── Parameters ─────────────────────────────────────────────────────────────────


@dataclass
class BudgetSpec:
    """How much text to keep. At most one field may be set.

    Attributes:
        ratio: Ceiling as a fraction of the original estimated tokens, in (0, 1].
        max_tokens: Ceiling in estimated tokens.
        min_coverage: Stop as soon as the weighted coverage reaches this
            fraction, in (0, 1].
    """

    ratio: float | None = None
    max_tokens: int | None = None
    min_coverage: float | None = None

    @property
    def mode(self) -> str | None:
        """Name of the field that is set, or ``None`` when none is."""
        for name in ("ratio", "max_tokens", "min_coverage"):
            if getattr(self, name) is not None:
                return name
        return None

    @property
    def value(self) -> float | None:
        """Value of the field that is set, or ``None`` when none is."""
        mode = self.mode
        return None if mode is None else getattr(self, mode)

    def validate(self) -> None:
        """Check that at most one mode is set and that its value is in range.

        Raises:
            ParameterError: Several modes are set, or the value is out of range.
        """
        set_modes = [n for n in ("ratio", "max_tokens", "min_coverage") if getattr(self, n) is not None]
        if len(set_modes) > 1:
            raise ParameterError(
                f"Budget modes are mutually exclusive, got {', '.join(set_modes)}."
            )
        if self.ratio is not None and not 0 < self.ratio <= 1:
            raise ParameterError(f"ratio must be in (0, 1], got {self.ratio}.")
        if self.min_coverage is not None and not 0 < self.min_coverage <= 1:
            raise ParameterError(f"min_coverage must be in (0, 1], got {self.min_coverage}.")
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens <= 0
        ):
            raise ParameterError(f"max_tokens must be a positive integer, got {self.max_tokens!r}.")


def _default_budget() -> BudgetSpec:
    return BudgetSpec(min_coverage=0.9)


def _default_atomic_policies() -> dict[str, str]:
    return {
        "code": "select",
        "table": "select",
        "math": "select",
        "html": "select",
        "image": "keep",
        "front_matter": "drop",
        REFERENCES_POLICY_KEY: "drop",
    }


@dataclass
class SelectionParams:
    """Parameters of the selection phase; changing them needs no new embeddings.

    Attributes:
        theme_mode: Topic vector: ``"document"``, ``"section"``, ``"query"`` or
            ``"mixed"``. ``None`` means ``"query"`` when a query is given and
            ``"document"`` otherwise.
        mixed_centroid: Centroid blended with the query in ``"mixed"`` mode:
            ``"document"`` or ``"section"``.
        gamma: Weight of the query in ``"mixed"`` mode, in [0, 1].
        theme_source: How the document and section topic vectors are made:
            ``"text"`` (default), the embedding of each section's text, with
            the document's as the length-weighted mean of its sections';
            ``"centroid"``, the mean of the unit vectors. ``"text"`` costs one
            embedding pass over the text the first time it is used.
        tau: Temperature of the topic weights; ``None`` gives uniform weights
            (pure coverage). Smaller values concentrate on the topic.
        budget: Budget mode and value.
        cost_exponent: Exponent ``r`` of the cost in the gain/cost ratio.
        dependency_penalty: Penalty ``p`` in [0, 1] applied to a dependent unit
            whose predecessor is cut; 0 disables it.
        lexical_weight: Weight of the lexical bonus (rare terms, numbers, proper
            nouns); 0 disables it.
        relevance_normalization: ``"zscore"`` or ``"rank"``.
        atomic_policies: Policy per atomic kind, plus ``references`` for
            reference material (see :data:`ATOMIC_POLICIES` and
            :data:`POLICY_KEYS`).
    """

    theme_mode: str | None = None
    mixed_centroid: str = "document"
    gamma: float = 0.5
    theme_source: str = "text"
    tau: float | None = None
    budget: BudgetSpec = field(default_factory=_default_budget)
    cost_exponent: float = 1.0
    dependency_penalty: float = 0.3
    lexical_weight: float = 0.0
    relevance_normalization: str = "zscore"
    atomic_policies: dict[str, str] = field(default_factory=_default_atomic_policies)

    def effective_theme_mode(self, query: str | None) -> str:
        """Return the theme mode in force for the given query.

        Raises:
            ParameterError: ``"query"`` or ``"mixed"`` without a query.
        """
        has_query = bool(query and query.strip())
        mode = self.theme_mode or ("query" if has_query else "document")
        if mode in ("query", "mixed") and not has_query:
            raise ParameterError(f"Theme mode '{mode}' requires a query.")
        return mode

    def validate(self, query: str | None = None) -> None:
        """Check every parameter.

        Args:
            query: The query that will accompany these parameters, if any.

        Raises:
            ParameterError: A value is out of range or inconsistent.
        """
        if self.theme_mode is not None and self.theme_mode not in THEME_MODES:
            raise ParameterError(f"Unknown theme_mode '{self.theme_mode}', expected one of {THEME_MODES}.")
        self.effective_theme_mode(query)
        if self.mixed_centroid not in CENTROID_SCOPES:
            raise ParameterError(f"mixed_centroid must be one of {CENTROID_SCOPES}, got '{self.mixed_centroid}'.")
        if self.theme_source not in THEME_SOURCES:
            raise ParameterError(f"theme_source must be one of {THEME_SOURCES}, got '{self.theme_source}'.")
        if not 0 <= self.gamma <= 1:
            raise ParameterError(f"gamma must be in [0, 1], got {self.gamma}.")
        if self.tau is not None and self.tau <= 0:
            raise ParameterError(f"tau must be positive or absent, got {self.tau}.")
        if self.cost_exponent < 0:
            raise ParameterError(f"cost_exponent must be >= 0, got {self.cost_exponent}.")
        if not 0 <= self.dependency_penalty <= 1:
            raise ParameterError(f"dependency_penalty must be in [0, 1], got {self.dependency_penalty}.")
        if self.lexical_weight < 0:
            raise ParameterError(f"lexical_weight must be >= 0, got {self.lexical_weight}.")
        if self.relevance_normalization not in RELEVANCE_NORMALIZATIONS:
            raise ParameterError(
                f"relevance_normalization must be one of {RELEVANCE_NORMALIZATIONS}, "
                f"got '{self.relevance_normalization}'."
            )
        for kind, policy in self.atomic_policies.items():
            if kind not in POLICY_KEYS:
                raise ParameterError(f"Unknown policy key '{kind}', expected one of {POLICY_KEYS}.")
            if policy not in ATOMIC_POLICIES:
                raise ParameterError(f"Unknown policy '{policy}' for '{kind}', expected one of {ATOMIC_POLICIES}.")
        self.budget.validate()


# ── Results ────────────────────────────────────────────────────────────────────


@dataclass
class UnitRecord:
    """Scores and outcome of one unit.

    Attributes:
        id: Unit identifier.
        kind: Unit kind.
        start: Offset of the first character in the original.
        end: Offset one past the last character.
        section_id: Section of the unit.
        section_path: Section ids from the outermost down to ``section_id``.
        synthetic_section: Whether ``section_id`` is a synthetic section.
        tokens: Estimated tokens of the unit.
        kept: Whether the unit is in the output.
        group_id: Cut group of a cut unit, ``None`` for a kept unit.
        weight: Topic weight, normalised to mean 1 over the document.
        relevance: Normalised topic adherence.
        coverage: Weighted marginal gain when picked in the full greedy order.
        combined: Selection score when picked in the full greedy order.
        rank: Position in the full greedy order, ``None`` if never pickable.
        residual: ``1 - max similarity`` to the kept units of its coverage
            block; 0 for kept units, 1 when nothing in the block is kept.
        covered_by: Kept unit that represents this one best, or ``None``.
        dependent: Whether the unit leans on its predecessor.
    """

    id: int
    kind: str
    start: int
    end: int
    section_id: int
    section_path: list[int]
    synthetic_section: bool
    tokens: int
    kept: bool
    group_id: int | None
    weight: float
    relevance: float
    coverage: float
    combined: float
    rank: int | None
    residual: float
    covered_by: int | None
    dependent: bool


@dataclass
class SectionRecord:
    """A section as exposed in results.

    Attributes:
        id: Section identifier.
        title: Heading text, ``None`` for the root and synthetic sections.
        level: Heading level, 0 for the root.
        parent_id: Parent section, ``None`` for the root.
        synthetic: Whether the section comes from semantic segmentation.
    """

    id: int
    title: str | None
    level: int
    parent_id: int | None
    synthetic: bool


@dataclass
class CutGroup:
    """A run of consecutive cut units, replaced by one marker.

    Attributes:
        id: Group identifier, unique within a result.
        unit_ids: Cut units of the group, in document order.
        level: ``"inline"``, ``"paragraph"``, ``"section"`` or ``"block"``.
        start: Offset of the first character of the hidden slice.
        end: Offset one past the hidden slice.
        tokens: Estimated tokens of the hidden slice.
        residual_max: Largest residual of the group's units.
        residual_mean: Mean residual of the group's units.
        marker: The marker text as rendered.
        tail: Original text written right after the marker to keep a
            paragraph break the group would otherwise swallow; usually empty.
            The rendered replacement of the group is ``marker + tail``.
    """

    id: int
    unit_ids: list[int]
    level: str
    start: int
    end: int
    tokens: int
    residual_max: float
    residual_mean: float
    marker: str
    tail: str = ""


@dataclass
class Report:
    """Summary of a run. Token figures are estimates, not tokenizer counts.

    Attributes:
        original_tokens: Estimated tokens of the original.
        result_tokens: Estimated tokens of the rendered text.
        ratio: ``result_tokens / original_tokens``.
        coverage: Weighted coverage ``F(S) / F(V)`` reached.
        budget_mode: ``"ratio"``, ``"max_tokens"`` or ``"min_coverage"``.
        budget_value: Value of the budget mode.
        budget_tokens: Token ceiling, for ``ratio`` and ``max_tokens``.
        unchanged: True when the original already fits and is returned as is.
        query: The query, if any.
        theme_mode: Theme mode in force.
        params: Effective selection parameters, defaults included.
        provider: Embedding provider.
        model: Embedding model.
        device: ``"cpu"`` or ``"gpu"``.
        implementation: ``"python"`` or ``"numpy"``.
        language: Language used for segmentation.
        input_format: ``"markdown"`` or ``"text"``.
        marker_style: Marker brackets used, ``"square"`` or ``"double"``.
        token_estimate: How tokens were estimated.
        warnings: Notes worth the caller's attention.
    """

    original_tokens: int
    result_tokens: int
    ratio: float
    coverage: float
    budget_mode: str
    budget_value: float
    budget_tokens: int | None
    unchanged: bool
    query: str | None
    theme_mode: str
    params: SelectionParams
    provider: str
    model: str
    device: str
    implementation: str
    language: str
    input_format: str
    marker_style: str
    token_estimate: str
    warnings: list[str] = field(default_factory=list)


def _to_json(obj: Any, indent: int | None) -> str:
    return json.dumps(asdict(obj), ensure_ascii=False, indent=indent)


@dataclass
class SkimResult:
    """Outcome of a condensation.

    Attributes:
        result_id: Identifier to pass to ``expand``.
        text: The rendered text, with cut markers.
        units: One record per unit.
        groups: One record per cut group.
        sections: The section tree, synthetic sections included.
        report: Run summary.
    """

    result_id: str
    text: str
    units: list[UnitRecord]
    groups: list[CutGroup]
    sections: list[SectionRecord]
    report: Report

    def to_dict(self) -> dict[str, Any]:
        """Return the result as nested JSON-compatible dicts."""
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        """Return the result serialised as JSON."""
        return _to_json(self, indent)


@dataclass
class AnalyzeResult:
    """Scores of every unit, without rendering a condensed text.

    Attributes:
        units: One record per unit. Without a budget every unit is kept and
            every residual is 0; with a budget the records reflect the
            hypothetical selection.
        groups: Hypothetical cut groups, empty without a budget.
        sections: The section tree, synthetic sections included.
        report: Run summary.
        has_selection: Whether a budget was given and a selection made.
    """

    units: list[UnitRecord]
    groups: list[CutGroup]
    sections: list[SectionRecord]
    report: Report
    has_selection: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the result as nested JSON-compatible dicts."""
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        """Return the result serialised as JSON."""
        return _to_json(self, indent)
