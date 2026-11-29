"""Coverage pieces of large tables and code blocks.

A table or a code block is kept or cut whole, but as something to be covered
it is represented by pieces of about :data:`PIECE_TOKENS` each, so that a large
block weighs in the coverage as much as the text it holds, and a block whose
rows or lines are already said by the prose around it weighs little.

* **Tables**: body rows (the delimiter row is skipped) are grouped in
  document order, each group as large as possible within :data:`PIECE_TOKENS`;
  a row longer than that is a group of its own. Every piece starts with the
  header row, so each row is read with its column names.
* **Code**: the lines without the fences are grouped the same way. Blank
  lines never form a piece.

Each piece is cleaned by :func:`~skim.markdown_parser.build_embed_text`, like
the block itself. A block that fits in one piece, and every other kind, gets
no pieces: it stays one unit of coverage.

**Weight cap.** All the pieces of a block weigh together at most
:data:`MAX_PIECE_WEIGHT` units' worth: with ``k`` pieces each gets
``min(1, MAX_PIECE_WEIGHT / k)`` of the block's weight. A short valuable
table keeps the weight of the text it holds, and a long code block (a CLI
reference, a listing) no longer outweighs the prose of its section.
"""
from __future__ import annotations

import re

from skim.markdown_parser import build_embed_text
from skim.tokens import TokenEstimator

__all__ = ["MAX_PIECE_WEIGHT", "PIECE_KINDS", "PIECE_TOKENS", "coverage_pieces", "piece_scale"]

PIECE_KINDS = ("table", "code")
PIECE_TOKENS = 40
"""Size of a coverage piece in estimated tokens; a block longer than this gets pieces (0 disables them)."""
MAX_PIECE_WEIGHT = 2.0
"""Largest total weight of a block's pieces, in units' worth."""

_QUOTE_PREFIX_RE = re.compile(r"^[ \t]*(?:>[ \t]?)+")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE_DELIM_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")


def piece_scale(count: int) -> float:
    """Share of its block's weight that each of ``count`` pieces carries."""
    return min(1.0, MAX_PIECE_WEIGHT / count) if count > 0 else 1.0


def coverage_pieces(kind: str, raw: str, estimator: TokenEstimator) -> list[str]:
    """Split a table or a code block into coverage pieces of about :data:`PIECE_TOKENS`.

    Args:
        kind: Unit kind.
        raw: The unit's slice of the original text.
        estimator: Token estimator of the document.

    Returns:
        The embedding texts of the pieces, or ``[]`` when the block stays one
        unit of coverage (other kinds, pieces disabled, or a single piece).
    """
    target_tokens = PIECE_TOKENS
    if target_tokens <= 0 or kind not in PIECE_KINDS:
        return []
    lines = [_QUOTE_PREFIX_RE.sub("", line) for line in raw.splitlines()]
    if kind == "table":
        if len(lines) < 2:
            return []
        header = lines[0]
        body = [line for line in lines[1:] if line.strip() and not _TABLE_DELIM_RE.match(line)]
        groups = _group(body, estimator, target_tokens)
        texts = [build_embed_text("table", "\n".join([header, *group])) for group in groups]
    else:
        if lines and _FENCE_RE.match(lines[0]):
            lines = lines[1:]
            if lines and _FENCE_RE.match(lines[-1]) and not lines[-1].strip().strip("`~"):
                lines = lines[:-1]
        groups = _group(lines, estimator, target_tokens)
        texts = [build_embed_text("code", "\n".join(group)) for group in groups]
    return texts if len(texts) > 1 else []


def _group(lines: list[str], estimator: TokenEstimator, target_tokens: int) -> list[list[str]]:
    """Consecutive lines in groups of about ``target_tokens``; blank-only groups are dropped."""
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for line in lines:
        tokens = estimator.count(line.strip())
        if current and size + tokens > target_tokens:
            groups.append(current)
            current, size = [], 0
        current.append(line)
        size += tokens
    if current:
        groups.append(current)
    return [group for group in groups if any(line.strip() for line in group)]
