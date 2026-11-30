"""Rendering a selection as text, fully or with some groups expanded.

The rendered text is the original with the hidden slice of each cut group
replaced by ``marker + tail`` (see :mod:`skim.layout`). Expanding a group puts
its original slice back, so expanding every group gives the original text
back exactly, character for character. Rendering needs nothing but the
original text and the cut groups, which is why the CLI, the MCP server and
the GUI never select anything themselves.

With plain markers each closed group shows :data:`PLAIN_MARKER` instead of
its numbered marker: a reader still sees where text was cut, without the
group id and size an expansion needs. The layout is the same, since only the
marker text changes.
"""
from __future__ import annotations

from collections.abc import Collection

from skim.layout import Layout
from skim.models import CutGroup

__all__ = ["PLAIN_MARKER", "build_groups", "render", "group_text"]

PLAIN_MARKER = "[...]"
"""What a closed group shows when the markers are plain."""


def build_groups(layout: Layout, kept: list[bool], residual: list[float]) -> list[CutGroup]:
    """Cut groups of a selection, numbered from 1 in document order.

    Args:
        layout: Geometry of the document.
        kept: Whether each unit is kept.
        residual: Residual of each unit.

    Returns:
        The groups with their markers.
    """
    groups: list[CutGroup] = []
    for number, (first, last) in enumerate(layout.runs(kept), start=1):
        shape = layout.shape(first, last)
        ids = list(range(first, last + 1))
        values = [residual[i] for i in ids]
        groups.append(CutGroup(
            id=number,
            unit_ids=ids,
            level=shape.level,
            start=shape.start,
            end=shape.end,
            tokens=shape.tokens,
            residual_max=max(values),
            residual_mean=sum(values) / len(values),
            marker=layout.marker(number, shape),
            tail=shape.tail,
        ))
    return groups


def render(text: str, groups: list[CutGroup], expanded: Collection[int] = (), plain: bool = False) -> str:
    """Render the text with markers, keeping the groups in ``expanded`` open.

    Args:
        text: The original text.
        groups: Cut groups in document order.
        expanded: Ids of the groups to show as original text.
        plain: Show :data:`PLAIN_MARKER` instead of each numbered marker.

    Returns:
        The rendered text.
    """
    pieces: list[str] = []
    position = 0
    for group in groups:
        pieces.append(text[position:group.start])
        if group.id in expanded:
            pieces.append(text[group.start:group.end])
        else:
            pieces.append((PLAIN_MARKER if plain else group.marker) + group.tail)
        position = group.end
    pieces.append(text[position:])
    return "".join(pieces)


def group_text(text: str, group: CutGroup) -> str:
    """Original text hidden by a group."""
    return text[group.start:group.end]
