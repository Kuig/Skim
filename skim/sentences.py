"""Rule-based sentence splitter (standard library only).

A sentence ends at ``.``, ``!``, ``?`` or ``…`` (possibly repeated and followed
by closing quotes or brackets) when whitespace follows and the next word starts
with an upper-case letter, a digit, or an opening quote or bracket. A period
does not end a sentence after a configured abbreviation, after a single
upper-case initial (``J. R. Smith``), or inside a number or a URL, since those
contain no whitespace. ``etc.`` and ``ecc.`` end a sentence when the next word
is capitalised.

No sentence ends inside an enclosure: parentheses, square brackets,
directional quotes (``“…”``, ``«…»``) and straight double quotes when the
region holds an even number of them. A quotation of several sentences is
therefore one unit. An enclosure longer than :data:`MAX_ENCLOSED_CHARS`, or an
opener that is never closed, does not prevent splitting.

Known failure cases, all of which merge two sentences or split one in two:

* a sentence that starts with a lower-case word (``iPhone sales rose.``) is
  merged with the previous one;
* an abbreviation missing from the list, followed by a capitalised name
  (``Gen. Motors``), splits the sentence;
* an initial at the end of a sentence (``... by Malcolm X. Then``) is not a
  split point;
* ``etc.`` followed by a proper noun splits the sentence;
* a line break without final punctuation (a title-like line inside a
  paragraph) is not a split point;
* an enclosure that wraps independent sentences (a long parenthetical aside
  under the length limit) keeps them together; single quotes are not tracked,
  since ``’`` doubles as an apostrophe.
"""
from __future__ import annotations

import re

from skim.language import LanguageResources
from skim.markdown_text import trim

__all__ = ["MAX_ENCLOSED_CHARS", "split_sentences"]

MAX_ENCLOSED_CHARS = 600
"""Longest enclosure, in characters, that keeps its sentences together."""

_TERMINATOR_RE = re.compile(r"(?:[.!?]+|…+)[\"'”’»)\]]*(?=\s|$)")
_OPENERS = "\"'“‘«([¿¡"
_TOKEN_BEFORE_RE = re.compile(r"(\S+)$")
_PAIRS = {"(": ")", "[": "]", "“": "”", "«": "»"}
_CLOSERS = frozenset(_PAIRS.values())


def split_sentences(text: str, start: int, end: int, resources: LanguageResources) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into sentences.

    Args:
        text: The text; offsets refer to it.
        start: First offset of the region.
        end: Offset one past the region.
        resources: Abbreviations of the language.

    Returns:
        ``(start, end)`` offsets of each sentence, trimmed of surrounding
        whitespace, in order. A region holding no letter or digit yields no
        sentence.
    """
    region = text[start:end]
    cuts = _boundaries(region, resources) + [len(region)]
    pieces = list(zip([0, *cuts[:-1]], cuts))
    sentences = _merge_fragments(region, pieces)
    return [(start + s, start + e) for s, e in sentences]


def _boundaries(region: str, resources: LanguageResources) -> list[int]:
    """Offsets where a sentence ends: after a terminator, outside enclosures, before a sentence start."""
    enclosures = _enclosures(region)
    boundaries: list[int] = []
    for match in _TERMINATOR_RE.finditer(region):
        cut = match.end()
        nxt = _next_word_start(region, cut)
        if nxt is None or not _starts_sentence(region, nxt):
            continue
        if any(open_pos < cut <= close_pos for open_pos, close_pos in enclosures):
            continue
        if match.group(0).startswith(".") and not _period_ends_sentence(region, match.start(), nxt, resources):
            continue
        boundaries.append(cut)
    return boundaries


def _merge_fragments(region: str, pieces: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Trim the pieces and join those without a letter or digit to a neighbour.

    A piece without a letter or digit joins the sentence before it; a leading
    one joins the sentence after it. A region with no letter or digit at all
    gives no sentence.
    """
    sentences: list[tuple[int, int]] = []
    for piece_start, piece_end in pieces:
        trimmed = trim(region, piece_start, piece_end)
        if trimmed is None:
            continue
        s, e = trimmed
        if not _has_word(region[s:e]) and sentences:
            sentences[-1] = (sentences[-1][0], e)
            continue
        sentences.append((s, e))
    if sentences and not _has_word(region[sentences[0][0]:sentences[0][1]]):
        if len(sentences) > 1:
            sentences[1] = (sentences[0][0], sentences[1][1])
            sentences.pop(0)
        elif not _has_word(region):
            return []
    return sentences


def _has_word(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _enclosures(region: str) -> list[tuple[int, int]]:
    """``(opener, closer)`` positions of the balanced enclosures no longer than the limit."""
    found: list[tuple[int, int]] = []
    stack: list[tuple[str, int]] = []
    for pos, ch in enumerate(region):
        if ch in _PAIRS:
            stack.append((_PAIRS[ch], pos))
        elif ch in _CLOSERS:
            for depth in range(len(stack) - 1, -1, -1):
                if stack[depth][0] == ch:
                    opener = stack[depth][1]
                    del stack[depth:]
                    if pos - opener <= MAX_ENCLOSED_CHARS:
                        found.append((opener, pos))
                    break
    quotes = [pos for pos, ch in enumerate(region) if ch == '"']
    if quotes and len(quotes) % 2 == 0:
        for opener, closer in zip(quotes[::2], quotes[1::2]):
            if closer - opener <= MAX_ENCLOSED_CHARS:
                found.append((opener, closer))
    return found


def _next_word_start(region: str, pos: int) -> int | None:
    while pos < len(region) and region[pos].isspace():
        pos += 1
    return pos if pos < len(region) else None


def _starts_sentence(region: str, pos: int) -> bool:
    ch = region[pos]
    if ch in _OPENERS:
        follow = pos + 1
        while follow < len(region) and region[follow] in _OPENERS:
            follow += 1
        return follow < len(region) and (region[follow].isupper() or region[follow].isdigit())
    return ch.isupper() or ch.isdigit()


def _period_ends_sentence(region: str, period: int, nxt: int, resources: LanguageResources) -> bool:
    match = _TOKEN_BEFORE_RE.search(region, 0, period)
    if match is None:
        return True
    token = match.group(1).lstrip(_OPENERS).lower()
    if not token:
        return True
    if token in resources.abbreviations:
        return token in resources.terminal_abbreviations and region[nxt].isupper()
    raw = match.group(1).lstrip(_OPENERS)
    if len(raw) == 1 and raw.isalpha() and raw.isupper():
        return False
    return True
