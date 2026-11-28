"""Cut groups, markers and the exact size of a rendering.

A **cut group** is a maximal run of consecutive cut units with no heading
between them. Its hidden slice runs from the first unit's start to the last
unit's end, glue in between included, and is replaced by a marker::

    […#12 · 3 sentences · ~85 tok]
    […#4 · table · ~120 tok]
    […#5 · section · 6 sentences · ~190 tok]

The marker words are always English. The size is a count per unit kind (or
the kind alone for a single atomic block, prefixed by ``section`` when the
group is the whole content of a titled section) and the estimated tokens of
the hidden slice.

Levels: ``section`` (all the direct content of a titled section), ``block``
(one atomic unit), ``paragraph`` (whole paragraphs, so the marker sits on its
own line between the surrounding blank lines), ``inline`` (anything else).

When a group starts in one paragraph and ends in the middle of a later one,
the paragraph break would be swallowed. The marker is then followed by a copy
of the original text that opens that later paragraph (its blank line, list
bullet or quote prefix), and the hidden slice extends over the space before
the next kept unit. Rendered text therefore stays made of original text plus
markers.

Markers use square brackets unless the original already contains ``[…#``; then
``⟦…#``/``⟧`` is used, then ``⟪…#``/``⟫``. The style chosen is reported, so a
marker can never be mistaken for original text. Plain ellipses such as
``[...]`` or ``[…]`` never collide, since a marker always has ``#`` right after
the ellipsis.

The functions here compute the rendered length of any selection without
building the text, which lets the selection keep the token ceiling exactly.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

from skim.models import ATOMIC_KINDS, UNIT_KINDS, ParsedDocument
from skim.tokens import TokenEstimator

__all__ = ["MARKER_STYLES", "choose_marker_style", "Layout", "GroupShape"]

MARKER_STYLES: tuple[tuple[str, str, str], ...] = (
    ("square", "[", "]"),
    ("double", "⟦", "⟧"),
    ("angle", "⟪", "⟫"),
)

_KIND_NAMES: dict[str, tuple[str, str]] = {
    "sentence": ("sentence", "sentences"),
    "list_item": ("list item", "list items"),
    "code": ("code block", "code blocks"),
    "table": ("table", "tables"),
    "math": ("formula", "formulas"),
    "html": ("HTML block", "HTML blocks"),
    "image": ("image", "images"),
    "front_matter": ("front matter", "front matter blocks"),
}


def choose_marker_style(text: str) -> tuple[str, str, str]:
    """Pick the first marker style whose opening sequence is absent from ``text``.

    Returns:
        ``(name, opening bracket, closing bracket)``.
    """
    for style in MARKER_STYLES:
        if f"{style[1]}…#" not in text:
            return style
    return MARKER_STYLES[-1]


@dataclass(frozen=True)
class GroupShape:
    """Geometry of one cut group.

    Attributes:
        first: First unit id.
        last: Last unit id.
        level: ``section``, ``block``, ``paragraph`` or ``inline``.
        start: Offset where the hidden slice starts.
        end: Offset one past the hidden slice.
        tail: Original text repeated after the marker to keep a paragraph
            break (empty in most cases).
        tokens: Estimated tokens of the hidden slice.
        size_label: The size part of the marker (``3 sentences``).
    """

    first: int
    last: int
    level: str
    start: int
    end: int
    tail: str
    tokens: int
    size_label: str


class Layout:
    """Precomputed geometry of a document for cut groups and their markers.

    Args:
        doc: The parsed document (synthetic sections included).
        estimator: Token estimator.
        real_section: Real (non-synthetic) section of every unit.
        style: Marker style from :func:`choose_marker_style`.
    """

    def __init__(
        self,
        doc: ParsedDocument,
        estimator: TokenEstimator,
        real_section: list[int],
        style: tuple[str, str, str],
    ) -> None:
        self.doc = doc
        self.estimator = estimator
        self.style_name, self.open, self.close = style
        units = doc.units
        self.n = len(units)
        self.starts = [u.start for u in units]
        self.ends = [u.end for u in units]
        self.paragraph = [u.paragraph_id for u in units]
        self.atomic = [u.kind in ATOMIC_KINDS for u in units]
        self.kind_index = [UNIT_KINDS.index(u.kind) for u in units]
        heading_starts = sorted(s.heading_start for s in doc.sections if s.heading_start is not None)
        self.gap = [self.starts[k + 1] - self.ends[k] for k in range(self.n - 1)]
        self.joinable = [not _any_between(heading_starts, self.ends[k], self.starts[k + 1]) for k in range(self.n - 1)]
        self.para_first: dict[int, int] = {}
        self.para_last: dict[int, int] = {}
        self.list_paragraph = {p.id: p.kind == "list" for p in doc.paragraphs}
        for unit in units:
            self.para_first.setdefault(unit.paragraph_id, unit.id)
            self.para_last[unit.paragraph_id] = unit.id
        self.real_section = real_section
        self.section_first: dict[int, int] = {}
        self.section_last: dict[int, int] = {}
        for unit in units:
            section = real_section[unit.id]
            self.section_first.setdefault(section, unit.id)
            self.section_last[section] = unit.id
        self.kind_prefix: list[list[int]] = [[0] * len(UNIT_KINDS)]
        for unit in units:
            row = list(self.kind_prefix[-1])
            row[UNIT_KINDS.index(unit.kind)] += 1
            self.kind_prefix.append(row)
        self.id_digits = max(1, len(str(max(1, self.n))))

    # ── Geometry ────────────────────────────────────────────────────────────

    def extends(self, first: int, last: int) -> bool:
        """Whether a group ends inside a later paragraph than it starts in."""
        if self.paragraph[first] == self.paragraph[last]:
            return False
        return last != self.para_last[self.paragraph[last]]

    def shape(self, first: int, last: int) -> GroupShape:
        """Geometry of the group made of units ``first..last``."""
        start = self.starts[first]
        end = self.ends[last]
        tail = ""
        if self.extends(first, last):
            end += self.gap[last]
            opener = self._opener(last + 1)
            tail = self.doc.text[self.ends[opener - 1]:self.starts[opener]]
        return GroupShape(
            first=first,
            last=last,
            level=self.level(first, last),
            start=start,
            end=end,
            tail=tail,
            tokens=self.estimator.from_chars(end - start),
            size_label=self.size_label(first, last),
        )

    def _opener(self, unit: int) -> int:
        """The unit whose leading glue the marker tail repeats before ``unit``.

        In prose it is the first unit of the paragraph (the tail restores the
        paragraph break). A whole list is one paragraph, so there it is the
        first unit of the item holding ``unit``: the tail repeats that item's
        own bullet or number, not the first item's.
        """
        paragraph = self.paragraph[unit]
        first = self.para_first[paragraph]
        if not self.list_paragraph[paragraph]:
            return first
        while unit > first and "\n" not in self.doc.text[self.ends[unit - 1]:self.starts[unit]]:
            unit -= 1
        return unit

    def level(self, first: int, last: int) -> str:
        """Level of the group ``first..last``."""
        section = self.real_section[first]
        if (
            section == self.real_section[last]
            and self.doc.sections[section].title is not None
            and self.section_first[section] == first
            and self.section_last[section] == last
        ):
            return "section"
        if first == last and self.atomic[first]:
            return "block"
        if (self.para_first[self.paragraph[first]] == first
                and self.para_last[self.paragraph[last]] == last):
            return "paragraph"
        return "inline"

    def size_label(self, first: int, last: int) -> str:
        """Size part of the marker, without the token estimate."""
        counts = [b - a for a, b in zip(self.kind_prefix[first], self.kind_prefix[last + 1])]
        level = self.level(first, last)
        if first == last and self.atomic[first]:
            kind_label = _KIND_NAMES[self.doc.units[first].kind][0]
        else:
            parts = []
            for index, count in enumerate(counts):
                if count:
                    singular, plural = _KIND_NAMES[UNIT_KINDS[index]]
                    parts.append(f"{count} {singular if count == 1 else plural}")
            kind_label = ", ".join(parts)
        return f"section · {kind_label}" if level == "section" else kind_label

    def marker(self, group_id: int | str, shape: GroupShape) -> str:
        """Marker text of a group."""
        return f"{self.open}…#{group_id} · {shape.size_label} · ~{shape.tokens} tok{self.close}"

    def replacement_length(self, first: int, last: int) -> tuple[int, int]:
        """Upper bound of the rendered length of a group, and where its slice ends.

        The group id is counted with the largest number of digits any id of
        this document can have, so the bound never underestimates.

        Returns:
            ``(characters of marker plus tail, end offset of the hidden slice)``.
        """
        shape = self.shape(first, last)
        return len(self.marker("9" * self.id_digits, shape)) + len(shape.tail), shape.end

    # ── Selections ──────────────────────────────────────────────────────────

    def runs(self, kept: list[bool]) -> list[tuple[int, int]]:
        """Cut groups of a selection, as ``(first, last)`` unit ids in order."""
        groups: list[tuple[int, int]] = []
        k = 0
        while k < self.n:
            if kept[k]:
                k += 1
                continue
            first = k
            while k + 1 < self.n and not kept[k + 1] and self.joinable[k]:
                k += 1
            groups.append((first, k))
            k += 1
        return groups

    def rendered_length(self, kept: list[bool], exact: bool = True) -> int:
        """Characters of the rendered text of a selection.

        Args:
            kept: Whether each unit is kept.
            exact: Use the real group ids (1, 2, ...) rather than the
                upper bound used during selection.
        """
        total = len(self.doc.text)
        for number, (first, last) in enumerate(self.runs(kept), start=1):
            shape = self.shape(first, last)
            group_id = number if exact else "9" * self.id_digits
            total += len(self.marker(group_id, shape)) + len(shape.tail) - (shape.end - shape.start)
        return total


def _any_between(sorted_values: list[int], low: int, high: int) -> bool:
    index = bisect_left(sorted_values, low)
    return index < len(sorted_values) and sorted_values[index] < high
