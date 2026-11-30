"""What the document pane shows, computed from a result without Streamlit.

The pane is a list of segments (plain text, headings, units, markers) built
from the original text, its spans and a :class:`~skim.models.SkimResult`. The
GUI never selects anything itself: kept units, cut groups and scores all come
from the result.

Heatmap values, all in [0, 1]:

* ``coverage``: the unit's coverage score divided by the largest one;
* ``relevance``: normalised adherence, rescaled between its minimum and
  maximum;
* ``combined``: position in the greedy order (first taken = 1, last = 0),
  because the raw ratios span several orders of magnitude; ``keep`` and
  ``drop`` blocks are neutral;
* ``residual``: the residual of cut units (kept units are neutral); with the
  weighted option, ``weight * residual`` divided by its largest value, so only
  losses that matter for the chosen topic stand out. In the condensed view the
  markers take the largest (weighted) residual of their group.

The saved output is the condensed text as shown, with the groups the user
expanded in place, and numbered or plain ``[...]`` markers.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skim.models import CutGroup, Span, SkimResult, UnitRecord
from skim.rendering import render

__all__ = ["HEATMAP_MODES", "HEAT_COLORS", "heat_values", "group_heat", "build_segments", "UnitDetails", "unit_details",
           "output_text", "output_name"]

HEATMAP_MODES: tuple[str, ...] = ("coverage", "relevance", "combined", "residual")

HEAT_COLORS: dict[str, str] = {
    "coverage": "66, 133, 244",
    "relevance": "52, 168, 83",
    "combined": "156, 39, 176",
    "residual": "234, 67, 53",
}


def heat_values(units: list[UnitRecord], mode: str, weighted_residual: bool = False) -> list[float | None]:
    """Heat of every unit for a heatmap mode; ``None`` means neutral.

    Raises:
        ValueError: Unknown mode.
    """
    if mode == "coverage":
        top = max((u.coverage for u in units), default=0.0)
        return [u.coverage / top if top > 0 else 0.0 for u in units]
    if mode == "relevance":
        low = min((u.relevance for u in units), default=0.0)
        high = max((u.relevance for u in units), default=0.0)
        span = high - low
        return [(u.relevance - low) / span if span > 0 else 0.0 for u in units]
    if mode == "combined":
        ranks = [u.rank for u in units if u.rank is not None]
        last = max(ranks, default=1)
        return [None if u.rank is None else (1.0 if last == 1 else 1 - (u.rank - 1) / (last - 1)) for u in units]
    if mode == "residual":
        if not weighted_residual:
            return [None if u.kept else u.residual for u in units]
        raw = [None if u.kept else u.weight * u.residual for u in units]
        top = max((v for v in raw if v is not None), default=0.0)
        return [None if v is None else (v / top if top > 0 else 0.0) for v in raw]
    raise ValueError(f"Unknown heatmap mode '{mode}', expected one of {HEATMAP_MODES}.")


def group_heat(groups: list[CutGroup], units: list[UnitRecord], weighted_residual: bool = False) -> dict[int, float]:
    """Residual heat of each cut group, for markers in the condensed view."""
    if not weighted_residual:
        return {g.id: g.residual_max for g in groups}
    raw = {g.id: max(units[u].weight * units[u].residual for u in g.unit_ids) for g in groups}
    top = max(raw.values(), default=0.0)
    return {gid: (value / top if top > 0 else 0.0) for gid, value in raw.items()}


def build_segments(
    text: str,
    spans: list[Span],
    result: SkimResult,
    *,
    heatmap: str | None,
    condensed: bool,
    expanded: Collection[int] = (),
    selected: Collection[int] = (),
    weighted_residual: bool = False,
) -> list[dict[str, Any]]:
    """Segments of the document pane.

    Args:
        text: The original text.
        spans: Its tiling (headings, units, glue).
        result: The condensation result.
        heatmap: Heatmap mode, or ``None`` for no heatmap.
        condensed: Show markers in place of cut groups (except ``expanded``).
        expanded: Groups shown as original text in the condensed view.
        selected: Selected unit ids.
        weighted_residual: Weight residuals by topic weight.

    Returns:
        Dicts with ``kind`` (``text``, ``heading``, ``unit``, ``marker``,
        ``collapse``), ``text``, ``id`` (unit or group), ``heat`` (or
        ``None``), ``cut`` and ``selected``.
    """
    units = result.units
    heats = heat_values(units, heatmap, weighted_residual) if heatmap else [None] * len(units)
    marker_heat = group_heat(result.groups, units, weighted_residual) if heatmap == "residual" else {}
    collapsed = [g for g in result.groups if condensed and g.id not in expanded]
    opened = {g.start: g for g in result.groups if condensed and g.id in expanded}
    selected_set = set(selected)
    segments: list[dict[str, Any]] = []
    group_index = 0
    position = 0
    for span in spans:
        if span.end <= position:
            continue
        while group_index < len(collapsed) and collapsed[group_index].end <= span.start:
            group_index += 1
        if group_index < len(collapsed) and collapsed[group_index].start <= span.start < collapsed[group_index].end:
            group = collapsed[group_index]
            segments.append(_segment("marker", group.marker, group.id, marker_heat.get(group.id)))
            if group.tail:
                segments.append(_segment("text", group.tail))
            position = group.end
            group_index += 1
            continue
        if span.start in opened:
            group = opened[span.start]
            segments.append(_segment("collapse", f"⊟#{group.id} ", group.id))
        piece = text[max(span.start, position):span.end]
        position = span.end
        if span.kind == "unit" and span.ref is not None:
            unit = units[span.ref]
            segments.append(_segment("unit", piece, unit.id, heats[unit.id], cut=not unit.kept,
                                     selected=unit.id in selected_set))
        elif span.kind == "heading":
            segments.append(_segment("heading", piece))
        else:
            segments.append(_segment("text", piece))
    return segments


def _segment(kind: str, text: str, ident: int | None = None, heat: float | None = None,
             cut: bool = False, selected: bool = False) -> dict[str, Any]:
    return {"kind": kind, "text": text, "id": ident, "heat": heat, "cut": cut, "selected": selected}


@dataclass
class UnitDetails:
    """What the selection panel shows about one unit.

    Attributes:
        record: The unit's record.
        text: Its original text.
        covered_by: Text of its best kept representative, if cut and covered.
        covered_similarity: Similarity to that representative.
    """

    record: UnitRecord
    text: str
    covered_by: str | None
    covered_similarity: float | None


def unit_details(text: str, result: SkimResult, unit_id: int) -> UnitDetails:
    """Details of a unit for the selection panel."""
    record = result.units[unit_id]
    covering = record.covered_by
    if covering is None:
        return UnitDetails(record, text[record.start:record.end], None, None)
    other = result.units[covering]
    return UnitDetails(record, text[record.start:record.end], text[other.start:other.end], 1.0 - record.residual)


def output_text(text: str, result: SkimResult, expanded: Collection[int], plain: bool) -> str:
    """The condensed text to save: the expanded groups open, the others as numbered or plain markers."""
    return render(text, result.groups, set(expanded), plain=plain)


def output_name(source: str | Path | None, input_format: str) -> str:
    """File name offered for the saved output: ``<stem>.skim.md``, or ``.txt`` for plain text."""
    stem = Path(source).stem if source else "document"
    return f"{stem}.skim.{'txt' if input_format == 'text' else 'md'}"
