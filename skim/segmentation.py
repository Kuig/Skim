"""Synthetic sections from similarity valleys between consecutive units.

Two situations call for synthetic sections:

* the document has no headings at all: its units are always grouped into one
  or more synthetic sections;
* a section's own units (its direct content, before any subsection) exceed
  ``segmentation.max_section_tokens``: they are split until every piece fits,
  where possible. Reference sections (bibliographies, link lists) are never
  split: their content is cut by default and needs no topical structure.

The method follows TextTiling. For each gap between consecutive units, the
similarity across the gap is the cosine between the mean vector of the
:data:`WINDOW` units before it and of the :data:`WINDOW` units after it. The
depth of a gap is how far that similarity drops below the nearest peaks on
both sides. In a document without headings, every gap deeper than the mean
depth plus one standard deviation becomes a boundary. Then any piece that is
still too long is split at its deepest gap. Gaps between paragraphs are
preferred: within a piece, a gap inside a paragraph is used only when the
piece has no usable paragraph gap. No piece is ever shorter than
``segmentation.min_section_units`` units.

Synthetic sections have no title and leave no trace in the rendered text;
they only bound the coverage (a unit can be represented only by units of its
own leaf section) and appear, flagged, in the structured results.
"""
from __future__ import annotations

import bisect
import itertools
import statistics
from dataclasses import replace
from typing import Any

from skim.models import ParsedDocument, Section, Unit
from skim.settings import SegmentationSettings
from skim.vector_ops import DECISION_DIGITS, VectorBackend

__all__ = ["WINDOW", "add_synthetic_sections", "gap_depths"]

WINDOW = 2


def add_synthetic_sections(
    doc: ParsedDocument,
    vectors: Any,
    backend: VectorBackend,
    settings: SegmentationSettings,
) -> tuple[ParsedDocument, list[str]]:
    """Return a copy of ``doc`` with synthetic sections where they are needed.

    Args:
        doc: The parsed document.
        vectors: Normalised unit vectors (backend matrix).
        backend: Vector backend.
        settings: Segmentation settings.

    Returns:
        The new document (units reassigned to their synthetic sections) and
        the warnings describing what was created.
    """
    sections = [replace(s, children=list(s.children)) for s in doc.sections]
    units = [replace(u) for u in doc.units]
    warnings: list[str] = []
    no_headings = not doc.has_headings
    direct: dict[int, list[int]] = {}
    for unit in units:
        direct.setdefault(unit.section_id, []).append(unit.id)
    for section_id, ids in sorted(direct.items()):
        tokens = sum(units[i].tokens for i in ids)
        always = no_headings and section_id == 0
        if not always and (tokens <= settings.max_section_tokens or sections[section_id].reference):
            continue
        pieces = _segment(ids, units, vectors, backend, settings, valleys=always)
        if len(pieces) == 1 and not always:
            continue
        parent = sections[section_id]
        new_ids: list[int] = []
        for piece in pieces:
            synthetic = Section(id=len(sections), title=None, level=parent.level, parent_id=section_id, synthetic=True)
            sections.append(synthetic)
            new_ids.append(synthetic.id)
            for unit_id in piece:
                units[unit_id].section_id = synthetic.id
        parent.children = new_ids + parent.children
        if len(pieces) > 1:
            where = "the document (no headings)" if always else f"section '{parent.title or 'preamble'}'"
            warnings.append(f"Split {where} into {len(pieces)} synthetic sections by semantic similarity.")
    paragraphs = [replace(p, unit_ids=list(p.unit_ids)) for p in doc.paragraphs]
    for paragraph in paragraphs:
        if paragraph.unit_ids:
            paragraph.section_id = units[paragraph.unit_ids[0]].section_id
    new_doc = replace(doc, sections=sections, units=units, paragraphs=paragraphs, warnings=doc.warnings + warnings)
    return new_doc, warnings


def gap_depths(ids: list[int], vectors: Any, backend: VectorBackend) -> list[float]:
    """Depth of every gap between consecutive units of ``ids``.

    Args:
        ids: Unit ids in document order.
        vectors: Normalised unit vectors.
        backend: Vector backend.

    Returns:
        ``len(ids) - 1`` depths; entry ``k`` is the gap before ``ids[k + 1]``.
    """
    if len(ids) < 2:
        return []
    similarities: list[float] = []
    for k in range(1, len(ids)):
        left = backend.centroid(vectors, ids[max(0, k - WINDOW):k])
        right = backend.centroid(vectors, ids[k:k + WINDOW])
        similarities.append(round(sum(a * b for a, b in zip(left, right)), DECISION_DIGITS))
    depths: list[float] = []
    for k, value in enumerate(similarities):
        left_peak = value
        for j in range(k - 1, -1, -1):
            if similarities[j] < left_peak:
                break
            left_peak = similarities[j]
        right_peak = value
        for j in range(k + 1, len(similarities)):
            if similarities[j] < right_peak:
                break
            right_peak = similarities[j]
        depths.append(round((left_peak - value) + (right_peak - value), DECISION_DIGITS))
    return depths


def _segment(
    ids: list[int],
    units: list[Unit],
    vectors: Any,
    backend: VectorBackend,
    settings: SegmentationSettings,
    valleys: bool,
) -> list[list[int]]:
    depths = gap_depths(ids, vectors, backend)
    paragraph_gap = [units[ids[k]].paragraph_id != units[ids[k + 1]].paragraph_id for k in range(len(ids) - 1)]
    cuts = _Cuts(len(ids), settings.min_section_units)

    if valleys and len(depths) >= 2:
        threshold = statistics.fmean(depths) + statistics.pstdev(depths)
        strong = [k for k, d in enumerate(depths) if d > threshold and d > 0]
        for k in sorted(strong, key=lambda k: (-depths[k], not paragraph_gap[k], k)):
            if cuts.allowed(k):
                cuts.add(k)

    prefix = list(itertools.accumulate((units[i].tokens for i in ids), initial=0))
    while True:
        oversized = [(a, b) for a, b in cuts.pieces() if prefix[b] - prefix[a] > settings.max_section_tokens]
        progress = False
        for a, b in oversized:
            candidates = [k for k in range(a, b - 1) if cuts.allowed(k)]
            preferred = [k for k in candidates if paragraph_gap[k]] or candidates
            if not preferred:
                continue
            cuts.add(min(preferred, key=lambda k: (-depths[k], k)))
            progress = True
        if not progress:
            break
    return [ids[a:b] for a, b in cuts.pieces()]


class _Cuts:
    """Gaps chosen as boundaries in a run of ``size`` units; gap ``k`` falls before unit ``k + 1``.

    Every piece between boundaries keeps at least ``min_units`` units: a gap
    is allowed only when both pieces it would create are long enough. Since
    every boundary was allowed when added, only the piece the new gap splits
    needs checking.
    """

    def __init__(self, size: int, min_units: int) -> None:
        self.size = size
        self.min_units = min_units
        self._sorted: list[int] = []

    def allowed(self, k: int) -> bool:
        position = bisect.bisect_left(self._sorted, k)
        if position < len(self._sorted) and self._sorted[position] == k:
            return True
        start = self._sorted[position - 1] + 1 if position > 0 else 0
        end = self._sorted[position] + 1 if position < len(self._sorted) else self.size
        return k + 1 - start >= self.min_units and end - (k + 1) >= self.min_units

    def add(self, k: int) -> None:
        bisect.insort(self._sorted, k)

    def pieces(self) -> list[tuple[int, int]]:
        edges = [0] + [k + 1 for k in self._sorted] + [self.size]
        return [(edges[n], edges[n + 1]) for n in range(len(edges) - 1)]
