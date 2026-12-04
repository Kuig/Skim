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
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from skim.errors import ParameterError, UnknownResultError

__all__ = [
    "UNIT_KINDS",
    "ATOMIC_KINDS",
    "ATOMIC_POLICIES",
    "REFERENCES_POLICY_KEY",
    "POLICY_KEYS",
    "LENGTHS",
    "DEFAULT_LENGTH",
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

LENGTHS: tuple[str, ...] = ("short", "medium", "long")
"""Length presets of :attr:`BudgetSpec.length`."""

DEFAULT_LENGTH = "medium"
"""Length preset used when neither the call nor the settings give a budget."""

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
        reference: True for reference material: a unit of a reference
            section, of a LaTeX bibliography block or of a link list
            (navigation, navbox, tag line). It follows the ``references``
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
        length: A length preset, ``"short"``, ``"medium"`` or ``"long"``. It
            is resolved before the selection by
            :meth:`skim.settings.SkimSettings.resolve_budget`: into the
            embedding model's coverage target without a query, into a ratio
            with one.
        ratio: Ceiling as a fraction of the original estimated tokens, in (0, 1].
        max_tokens: Ceiling in estimated tokens.
        min_coverage: Stop as soon as the weighted coverage reaches this
            fraction, in (0, 1].
    """

    length: str | None = None
    ratio: float | None = None
    max_tokens: int | None = None
    min_coverage: float | None = None

    @property
    def mode(self) -> str | None:
        """Name of the field that is set, or ``None`` when none is."""
        for name in _BUDGET_MODES:
            if getattr(self, name) is not None:
                return name
        return None

    @property
    def value(self) -> float | None:
        """Numeric value of the field that is set; ``None`` when none is or for a length preset."""
        mode = self.mode
        return None if mode in (None, "length") else getattr(self, mode)

    def validate(self) -> None:
        """Check that at most one mode is set and that its value is in range.

        Raises:
            ParameterError: Several modes are set, or the value is out of range.
        """
        set_modes = [n for n in _BUDGET_MODES if getattr(self, n) is not None]
        if len(set_modes) > 1:
            raise ParameterError(
                f"Budget modes are mutually exclusive, got {', '.join(set_modes)}."
            )
        if self.length is not None and self.length not in LENGTHS:
            raise ParameterError(f"Unknown length '{self.length}', expected one of {LENGTHS}.")
        if self.ratio is not None and not 0 < self.ratio <= 1:
            raise ParameterError(f"ratio must be in (0, 1], got {self.ratio}.")
        if self.min_coverage is not None and not 0 < self.min_coverage <= 1:
            raise ParameterError(f"min_coverage must be in (0, 1], got {self.min_coverage}.")
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens <= 0
        ):
            raise ParameterError(f"max_tokens must be a positive integer, got {self.max_tokens!r}.")


_BUDGET_MODES: tuple[str, ...] = ("length", "ratio", "max_tokens", "min_coverage")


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

    The topic the selection follows is not a parameter: the presence of a
    query chooses it (see :mod:`skim.scoring`).

    Attributes:
        budget: Budget mode and value. Empty means "no budget given": a
            condensation then uses the settings' budget (else
            :data:`DEFAULT_LENGTH`), and an analysis makes no selection.
        lexical_weight: Weight of the lexical bonus (rare terms, numbers, proper
            nouns); 0 disables it.
        atomic_policies: Policy per atomic kind, plus ``references`` for
            reference material (see :data:`ATOMIC_POLICIES` and
            :data:`POLICY_KEYS`).
    """

    budget: BudgetSpec = field(default_factory=BudgetSpec)
    lexical_weight: float = 0.5
    atomic_policies: dict[str, str] = field(default_factory=_default_atomic_policies)

    def validate(self) -> None:
        """Check every parameter.

        Raises:
            ParameterError: A value is out of range or inconsistent.
        """
        if not math.isfinite(self.lexical_weight) or self.lexical_weight < 0:
            raise ParameterError(f"lexical_weight must be a finite number >= 0, got {self.lexical_weight}.")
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
        weight: Topic weight, normalised to mean 1 over the coverage universe
            (0 for ``drop`` units).
        adherence: Normalised adherence to the topic (the unit's section, or
            the query); 0 for ``drop`` units.
        coverage_gain: Weighted marginal coverage gain when picked in the full
            greedy order.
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
    adherence: float
    coverage_gain: float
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
        budget_mode: ``"ratio"``, ``"max_tokens"`` or ``"min_coverage"``;
            ``"none"`` for an analysis without a budget.
        budget_value: Value of the budget mode (0 for ``"none"``).
        budget_tokens: Token ceiling, for ``ratio`` and ``max_tokens``.
        budget_length: Length preset the budget came from, or ``None``.
        unchanged: True when the original already fits and is returned as is.
        query: The query, if any.
        focus: Topic followed: ``"section"`` without a query, ``"query"``
            with one.
        params: Effective selection parameters, defaults included, with the
            budget resolved (empty for an analysis without a budget).
        provider: Embedding provider.
        model: Embedding model.
        spare_gpu: Whether the embedding requests asked to spare the GPU
            (Ollama); ``None`` for other providers.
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
    budget_length: str | None
    unchanged: bool
    query: str | None
    focus: str
    params: SelectionParams
    provider: str
    model: str
    spare_gpu: bool | None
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
        original: The original text. It lets the result render and expand
            itself; it is left out of :meth:`to_dict` and :meth:`to_json`.
    """

    result_id: str
    text: str
    units: list[UnitRecord]
    groups: list[CutGroup]
    sections: list[SectionRecord]
    report: Report
    original: str = field(default="", repr=False)

    def render(self, expanded: Iterable[int] = (), plain: bool = False) -> str:
        """The condensed text with some groups expanded and the other markers in place.

        Args:
            expanded: Groups to show as original text.
            plain: Show a plain ``[...]`` instead of each numbered marker.

        Raises:
            UnknownResultError: An unknown group id.
        """
        from skim.rendering import render  # rendering depends on this module through layout

        wanted = set(expanded)
        self._check_groups(wanted)
        return render(self.original, self.groups, wanted, plain)

    def expand(self, group_ids: Iterable[int]) -> dict[int, str]:
        """Original text of some cut groups, in the order requested.

        Raises:
            UnknownResultError: An unknown group id.
        """
        ids = list(group_ids)
        self._check_groups(ids)
        by_id = {g.id: g for g in self.groups}
        return {gid: self.original[by_id[gid].start:by_id[gid].end] for gid in ids}

    def _check_groups(self, ids: Iterable[int]) -> None:
        known = {g.id for g in self.groups}
        missing = [gid for gid in ids if gid not in known]
        if missing:
            names = ", ".join(str(g) for g in sorted(known)) or "none"
            raise UnknownResultError(f"Result {self.result_id} has no cut group #{missing[0]} (groups: {names}).")

    def to_dict(self) -> dict[str, Any]:
        """Return the result as nested JSON-compatible dicts, without the original text."""
        data = asdict(self)
        del data["original"]
        return data

    def to_json(self, indent: int | None = 2) -> str:
        """Return the result serialised as JSON, without the original text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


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
