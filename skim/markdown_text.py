"""Text-level Markdown helpers shared by the parser and the coverage pieces.

The block scanner (:mod:`skim.markdown_parser`) decides where blocks are; this
module decides what their text means: the text each unit is embedded from,
heading normalisation, link-list detection, and the line handling of fences
and table rows that the parser and :mod:`skim.subunits` must apply the same
way.

**Embedding text.** :func:`build_embed_text` strips markup so that the model
sees content. Prose units lose inline Markdown (links keep their text, images
their alt text, emphasis and code marks are dropped, HTML tags and a leading
GFM alert marker such as ``[!NOTE]`` removed). Atomic blocks are embedded from
their own content: code without its fences, tables without pipes and
delimiter rows, math without its delimiters, HTML without tags, images from
their alt text and title (falling back to the file name), front matter
without its delimiters. An empty result becomes the kind name, so every unit
has something to embed.

**Link lists.** A list, a table or a prose paragraph with at least
:data:`MIN_LINKS` links whose anchors make up at least :data:`LINK_SHARE` of
its visible letters and digits is a link list (site navigation, navboxes,
"related posts", tag lines).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

__all__ = [
    "FENCE_RE", "FENCE_CLOSE_RE", "TABLE_DELIM_RE", "LINK_SHARE", "MIN_LINKS",
    "build_embed_text", "is_indented", "is_link_list", "link_profile", "normalise_heading", "strip_fences",
    "table_rows", "trim",
]

FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
"""A line that opens (or closes) a fenced code block; groups: indent, fence, info string."""
FENCE_CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
"""A line made only of a fence: a closing fence."""
TABLE_DELIM_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
"""The delimiter row of a GFM pipe table."""

MIN_LINKS = 3
"""Fewest links that make a block a link list."""
LINK_SHARE = 0.7
"""Smallest share of a link list's visible letters and digits that are link anchors."""

_ALERT_RE = re.compile(r"^\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*", re.IGNORECASE)
_ESCAPE_RE = re.compile(r"\\([^\w\s])")
_NUMBERING_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?|(?:[ivxlcdm]+|[a-z])[.)])\s+")
_INLINE_IMAGE_RE = re.compile(r"!\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])")
_FOOTNOTE_REF_RE = re.compile(r"\[\^[^\]]+\]")
_HTML_TAG_RE = re.compile(r"<[^>\n]+>")
_EMPHASIS_RE = re.compile(r"(\*{1,3}|~~|(?<!\w)_{1,3}|_{1,3}(?!\w))")
_BACKTICK_RE = re.compile(r"`+")
_WS_RE = re.compile(r"\s+")
_LINK_ANCHOR_RE = re.compile(r"(?<![\\!])\[((?:\\.|[^\]\\])*)\](?:\([^)]*\)|\[[^\]]*\])")
_BARE_URL_RE = re.compile(r"<(https?://[^>\s]+)>|(https?://[^\s<>()\[\]]+)")
_LETTER_RE = re.compile(r"[^\W_]")
_IMAGE_ALT_RE = re.compile(r"!\[([^\]]*)\]")
_IMAGE_ATTR_RE = re.compile(r"""(?:alt|title)\s*=\s*["']([^"']*)["']""")
_IMAGE_TITLE_RE = re.compile(r"""\(\S+\s+["']([^"']+)["']\)""")
_IMAGE_FILE_RE = re.compile(r"([\w.-]+\.(?:png|jpe?g|gif|svg|webp|bmp|tiff?))", re.IGNORECASE)


# ── Lines ──────────────────────────────────────────────────────────────────────


def trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """``text[start:end]`` without surrounding whitespace, as offsets; ``None`` when nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def is_indented(line: str) -> bool:
    """Whether a line is indented as code: four spaces or a tab."""
    return line.startswith("    ") or line.startswith("\t")


def strip_fences(lines: list[str]) -> list[str]:
    """The lines of a code block without its opening fence and its closing fence, when present."""
    if lines and FENCE_RE.match(lines[0]):
        lines = lines[1:]
        if lines and FENCE_CLOSE_RE.match(lines[-1]):
            lines = lines[:-1]
    return lines


def table_rows(lines: list[str]) -> list[str]:
    """The rows of a pipe table without the delimiter row and blank lines; the header comes first."""
    return [line for line in lines if line.strip() and not TABLE_DELIM_RE.match(line)]


# ── Embedding text ─────────────────────────────────────────────────────────────


def _prose_text(raw: str) -> str:
    return _strip_inline(raw)


def _code_text(raw: str) -> str:
    return "\n".join(strip_fences(raw.splitlines()))


def _table_text(raw: str) -> str:
    rows = table_rows(raw.splitlines())
    return _strip_inline(" ".join(" ".join(cell.strip() for cell in row.strip().strip("|").split("|")) for row in rows))


def _math_text(raw: str) -> str:
    return raw.strip().removeprefix("$$").removesuffix("$$").removeprefix("\\[").removesuffix("\\]")


def _html_text(raw: str) -> str:
    text = _HTML_TAG_RE.sub(" ", raw)
    return text if text.strip() else raw


def _image_text(raw: str) -> str:
    alts = _IMAGE_ALT_RE.findall(raw) + _IMAGE_ATTR_RE.findall(raw)
    titles = _IMAGE_TITLE_RE.findall(raw)
    text = " ".join(a for a in alts + titles if a.strip())
    return text if text.strip() else " ".join(_IMAGE_FILE_RE.findall(raw))


def _front_matter_text(raw: str) -> str:
    lines = raw.splitlines()
    return "\n".join(lines[1:-1]) if len(lines) >= 2 else raw


_EMBED_TEXT: dict[str, Callable[[str], str]] = {
    "sentence": _prose_text,
    "list_item": _prose_text,
    "code": _code_text,
    "table": _table_text,
    "math": _math_text,
    "html": _html_text,
    "image": _image_text,
    "front_matter": _front_matter_text,
}


def build_embed_text(kind: str, raw: str) -> str:
    """Return the text to embed for a unit, stripped of markup (see the module docstring).

    Args:
        kind: Unit kind.
        raw: The unit's slice of the text (prose units: with list bullets and
            quote prefixes already blanked out).

    Returns:
        A single-line text, never empty.
    """
    text = _EMBED_TEXT.get(kind, str)(raw)
    collapsed = _WS_RE.sub(" ", text).strip()
    return collapsed or kind.replace("_", " ")


def _strip_inline(text: str) -> str:
    text = _ALERT_RE.sub("", text, count=1)
    text = _INLINE_IMAGE_RE.sub(r"\1", text)
    text = _INLINE_LINK_RE.sub(r"\1", text)
    text = _FOOTNOTE_REF_RE.sub("", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _BACKTICK_RE.sub("", text)
    text = _EMPHASIS_RE.sub("", text)
    return text


# ── Headings and links ─────────────────────────────────────────────────────────


def normalise_heading(title: str) -> str:
    """A heading title reduced for comparison with reference titles.

    Inline markup, backslash escapes, accents, letter case, a leading section
    number (``7.``, ``2.1``, ``IV.``, ``A)``) and a final colon are ignored, and
    whitespace is collapsed: ``## 7. **REFERENCES**:`` gives ``references``.
    """
    text = _ESCAPE_RE.sub(r"\1", _strip_inline(title))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _WS_RE.sub(" ", text).strip().casefold()
    text = _NUMBERING_RE.sub("", text, count=1)
    return text.rstrip(":").strip()


def link_profile(text: str) -> tuple[int, float]:
    """Count the links of a block and the share of its visible text they make up.

    Links are inline and reference-style links (``[text](url)``,
    ``[text][ref]``, an empty anchor included), autolinks (``<https://…>``) and
    bare ``http(s)://`` URLs. Images are not links and their alt text is not
    visible text; an escaped bracket (``\\[1\\]``) never opens a link. The share
    counts letters and digits only, so markup and punctuation do not weigh.

    Returns:
        The number of links and the anchors' share of the visible letters and
        digits (0 for a block with no visible text).
    """
    links = 0
    anchors = 0

    def anchor(match: re.Match[str]) -> str:
        nonlocal links, anchors
        links += 1
        visible = next((group for group in match.groups() if group), "")
        anchors += _letter_count(visible)
        return f" {visible} "

    text = _INLINE_IMAGE_RE.sub(" ", text)
    text = _LINK_ANCHOR_RE.sub(anchor, text)
    text = _BARE_URL_RE.sub(anchor, text)
    text = _HTML_TAG_RE.sub(" ", text)
    total = _letter_count(text)
    return links, (anchors / total if total else 0.0)


def is_link_list(text: str) -> bool:
    """Whether a block is mostly links: navigation, link lists, tag lines.

    True with at least :data:`MIN_LINKS` links that make up at least
    :data:`LINK_SHARE` of the visible text (see :func:`link_profile`).
    """
    links, share = link_profile(text)
    return links >= MIN_LINKS and share >= LINK_SHARE


def _letter_count(text: str) -> int:
    return len(_LETTER_RE.findall(text))
