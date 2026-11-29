"""Block-level Markdown parser that tiles the original text.

The parser recognises the blocks that matter for selection and never rewrites
anything: every character of the input ends up in exactly one span (heading,
unit or glue), so concatenating the spans gives the input back.

Recognised blocks (a CommonMark/GFM subset):

* front matter (``---`` or ``+++`` delimited, at the very start): atomic;
* ATX headings (``#`` to ``######``) and setext headings (``===``/``---``);
* fenced code (backticks or tildes, any indentation) and indented code
  (four spaces, outside lists): atomic;
* display math (``$$ ... $$`` or ``\\[ ... \\]``): atomic. ``\\[`` opens math
  only alone on its line or when the line ends with ``\\]``, so escaped
  brackets (``\\[1\\] A. Author, …``) stay prose; a block whose closer does not
  come before a blank line or a heading is not math;
* footnote definitions (``[^1]: …`` with indented continuation lines): prose;
* GFM pipe tables (header row plus delimiter row): atomic;
* HTML blocks (block-level tags, comments): atomic, ``image`` for ``<img>``,
  ``<picture>``, ``<figure>`` and ``<svg>``;
* paragraphs made only of images: atomic ``image``;
* bullet and ordered lists, nested at any depth: each item is split into
  sentences, or kept as one unit with ``split_list_items=False``; the
  sentences after the first of an item are flagged dependent, so they are not
  kept without the item's opening (often its label);
* blockquotes: their paragraphs are split into sentences like prose; lists and
  headings inside a quote are not recognised and read as prose;
* thematic breaks and link reference definitions: glue;
* every other run of non-blank lines: a prose paragraph split into sentences.

In ``"text"`` format only blank-line separated paragraphs are recognised.

**Reference material.** A section whose heading, normalised (case, accents,
leading numbering, inline markup and a final colon ignored), is a known
reference title in any supported language (:data:`REFERENCE_HEADINGS`:
"References", "Bibliografia", "External links", "Weblinks"...) is a
reference section, and so are its subsections. Its units, and the prose of a
LaTeX ``thebibliography`` environment or of a paragraph made only of
bibliography commands (``\\printbibliography``...), are flagged
``reference``; the selection gives them the ``references`` policy.

**Link lists** are reference material too: a list, a table or a prose
paragraph with at least :data:`MIN_LINKS` links whose anchors make up at least
:data:`LINK_SHARE` of its visible letters and digits (site navigation,
navboxes, "related posts", tag lines). Lists of plain terms and lists of links
with a description are not link lists. Quotes, footnotes and HTML blocks are
not tested.

Units are found on a working copy of the text in which list bullets and quote
prefixes are blanked out with spaces of the same length, so offsets in the
working copy and in the original coincide.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from skim.language import LanguageResources
from skim.models import Paragraph, ParsedDocument, Section, Span, Unit
from skim.sentences import split_sentences
from skim.tokens import TokenEstimator

__all__ = [
    "parse_document", "build_embed_text", "normalise_heading", "is_link_list", "link_profile",
    "INPUT_FORMATS", "REFERENCE_HEADINGS", "LINK_SHARE", "MIN_LINKS",
]

INPUT_FORMATS: tuple[str, ...] = ("markdown", "text")

REFERENCE_HEADINGS: tuple[str, ...] = (
    # English
    "References", "Reference list", "Bibliography", "Works cited", "Literature cited", "Cited literature",
    "Citations", "Sources", "Notes and references", "References and notes", "See also", "External links",
    "Further reading",
    # Italian
    "Bibliografia", "Riferimenti", "Riferimenti bibliografici", "Fonti", "Note e riferimenti", "Sitografia",
    "Vedi anche", "Voci correlate", "Collegamenti esterni", "Altri progetti", "Ulteriori letture",
    "Letture consigliate",
    # French
    "Références", "Bibliographie", "Notes et références", "Voir aussi", "Liens externes", "Pour approfondir",
    # German
    "Literatur", "Literaturverzeichnis", "Quellen", "Einzelnachweise", "Siehe auch", "Weblinks",
    # Spanish
    "Referencias", "Bibliografía", "Fuentes", "Véase también", "Enlaces externos", "Lecturas adicionales",
    # Portuguese
    "Referências", "Fontes", "Ver também", "Ligações externas", "Leitura adicional",
)
"""Built-in titles of reference sections, matched in every language after :func:`normalise_heading`."""

_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+$")
_ATX_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_HR_RE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_BULLET_RE = re.compile(r"^(\s*)([-*+]|\d{1,9}[.)])([ \t]+|$)")
_QUOTE_RE = re.compile(r"^ {0,3}>")
_QUOTE_PREFIX_RE = re.compile(r"^(?: {0,3}>[ \t]?)+")
_TABLE_DELIM_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_REF_DEF_RE = re.compile(r"^ {0,3}\[(?!\^)[^\]]+\]:\s*\S+")
_HTML_TAGS = (
    "address|article|aside|blockquote|body|caption|center|col|colgroup|dd|details|dialog|div|dl|dt|"
    "fieldset|figcaption|figure|footer|form|h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu|"
    "nav|ol|p|param|pre|script|section|source|style|summary|table|tbody|td|tfoot|th|thead|title|tr|ul|"
    "video|audio|picture|img|svg|canvas|object|embed|noscript|template"
)
_HTML_START_RE = re.compile(
    rf"^ {{0,3}}(?:<!--|<\?|<![A-Za-z]|<!\[CDATA\[|</?(?:{_HTML_TAGS})(?=[\s/>]|$))", re.IGNORECASE
)
_HTML_LONE_TAG_RE = re.compile(r"^ {0,3}</?[A-Za-z][\w-]*(?:\s[^>]*)?/?>\s*$")
_HTML_IMAGE_RE = re.compile(r"^\s*<(?:img|picture|figure|svg)\b", re.IGNORECASE)
_IMAGE_ONLY_RE = re.compile(
    r"^\s*(?:(?:\[\s*)?!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])(?:\s*\]\([^)]*\))?\s*)+$"
)
_FOOTNOTE_DEF_RE = re.compile(r"^ {0,3}\[\^[^\]]+\]:")
_BIB_BEGIN_RE = re.compile(r"^\s*\\{1,2}begin\{thebibliography\}")
_BIB_END_RE = re.compile(r"\\{1,2}end\{thebibliography\}")
_BIB_COMMAND_RE = re.compile(
    r"^\s*\\{1,2}(?:printbibliography|bibliography|addbibresource|bibliographystyle|nocite)\b[^\n]*$"
)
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

MIN_LINKS = 3
"""Fewest links that make a block a link list."""
LINK_SHARE = 0.7
"""Smallest share of a link list's visible letters and digits that are link anchors."""


@dataclass
class _Line:
    start: int
    end: int
    text: str

    @property
    def blank(self) -> bool:
        return not self.text.strip()


@dataclass
class _Block:
    kind: str
    start: int
    end: int
    atomic_kind: str = ""
    level: int = 0
    title: str = ""
    items: list[tuple[int, int]] = field(default_factory=list)
    parts: list[tuple[int, int]] = field(default_factory=list)


def parse_document(
    text: str,
    resources: LanguageResources,
    estimator: TokenEstimator,
    *,
    input_format: str = "markdown",
    split_list_items: bool = True,
    reference_headings: Iterable[str] | None = None,
) -> ParsedDocument:
    """Parse a document into sections, paragraphs and units.

    Args:
        text: The original text.
        resources: Language resources (abbreviations, connectives).
        estimator: Token estimator for unit sizes.
        input_format: ``"markdown"`` or ``"text"``.
        split_list_items: Split each list item into sentences; ``False``
            keeps every item as one unit.
        reference_headings: Titles of reference sections; ``None`` uses
            :data:`REFERENCE_HEADINGS`.

    Returns:
        The parsed document; its spans tile ``text`` exactly.

    Raises:
        ValueError: ``input_format`` is unknown.
    """
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"Unknown input format '{input_format}', expected one of {INPUT_FORMATS}.")
    lines = [_Line(m.start(), m.start() + len(m.group(0).rstrip("\r\n")), m.group(0).rstrip("\r\n"))
             for m in _LINE_RE.finditer(text) if m.group(0)]
    scanner = _MarkdownScanner(text, lines) if input_format == "markdown" else _PlainScanner(text, lines)
    blocks = scanner.scan()
    titles = REFERENCE_HEADINGS if reference_headings is None else reference_headings
    builder = _DocumentBuilder(
        text, scanner.work, resources, estimator, split_list_items,
        frozenset(normalise_heading(t) for t in titles), scanner.reference_regions,
    )
    for block in blocks:
        builder.add(block)
    return builder.finish(input_format)


# ── Scanning ───────────────────────────────────────────────────────────────────


class _PlainScanner:
    """Blank-line separated paragraphs, nothing else."""

    def __init__(self, text: str, lines: list[_Line]) -> None:
        self.text = text
        self.lines = lines
        self.work = text
        self.reference_regions: list[tuple[int, int]] = []

    def scan(self) -> list[_Block]:
        blocks: list[_Block] = []
        i = 0
        while i < len(self.lines):
            if self.lines[i].blank:
                i += 1
                continue
            j = i
            while j + 1 < len(self.lines) and not self.lines[j + 1].blank:
                j += 1
            blocks.append(_Block("prose", self.lines[i].start, self.lines[j].end))
            i = j + 1
        return blocks


class _MarkdownScanner:
    """Line-oriented block scanner for the Markdown subset described above."""

    def __init__(self, text: str, lines: list[_Line]) -> None:
        self.text = text
        self.lines = lines
        self._work = list(text)
        self.blocks: list[_Block] = []
        self.reference_regions: list[tuple[int, int]] = []
        self._in_bibliography = False

    @property
    def work(self) -> str:
        return "".join(self._work)

    def _mask(self, start: int, end: int) -> None:
        for pos in range(start, end):
            if self._work[pos] not in "\r\n":
                self._work[pos] = " "

    def scan(self) -> list[_Block]:
        i = self._front_matter()
        while i < len(self.lines):
            line = self.lines[i]
            if line.blank:
                i += 1
                continue
            i = self._block_at(i)
        return self.blocks

    def _front_matter(self) -> int:
        if not self.lines or self.lines[0].start != 0:
            return 0
        opener = self.lines[0].text.strip()
        if opener not in ("---", "+++"):
            return 0
        closers = ("---", "...") if opener == "---" else ("+++",)
        for j in range(1, len(self.lines)):
            if self.lines[j].text.strip() in closers:
                self._atomic("front_matter", 0, j)
                return j + 1
        return 0

    def _atomic(self, kind: str, first: int, last: int) -> None:
        self.blocks.append(_Block("atomic", self.lines[first].start, self.lines[last].end, atomic_kind=kind))

    def _block_at(self, i: int) -> int:
        line = self.lines[i]
        for handler in (self._fence, self._math, self._atx, self._hr, self._html, self._table,
                        self._quote, self._footnote, self._list, self._indented_code):
            nxt = handler(i)
            if nxt is not None:
                return nxt
        return self._paragraph(i) if not line.blank else i + 1

    def _fence(self, i: int) -> int | None:
        match = _FENCE_RE.match(self.lines[i].text)
        if not match or (match.group(2)[0] == "`" and "`" in match.group(3)):
            return None
        fence = match.group(2)
        closer = re.compile(rf"^\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$")
        last = len(self.lines) - 1
        for j in range(i + 1, len(self.lines)):
            if closer.match(self.lines[j].text):
                last = j
                break
        self._atomic("code", i, last)
        return last + 1

    def _math(self, i: int) -> int | None:
        kind = _math_opening(self.lines[i].text)
        if kind is None:
            return None
        if kind == "single":
            self._atomic("math", i, i)
            return i + 1
        for j in range(i + 1, len(self.lines)):
            line = self.lines[j]
            if line.blank or _ATX_RE.match(line.text):
                return None
            if kind in line.text:
                self._atomic("math", i, j)
                return j + 1
        return None

    def _atx(self, i: int) -> int | None:
        match = _ATX_RE.match(self.lines[i].text)
        if not match:
            return None
        line = self.lines[i]
        title = (match.group(2) or "").strip()
        self.blocks.append(_Block("heading", line.start, line.end, level=len(match.group(1)), title=title))
        return i + 1

    def _hr(self, i: int) -> int | None:
        return i + 1 if _HR_RE.match(self.lines[i].text) else None

    def _html(self, i: int) -> int | None:
        text = self.lines[i].text
        if not (_HTML_START_RE.match(text) or _HTML_LONE_TAG_RE.match(text)):
            return None
        kind = "image" if _HTML_IMAGE_RE.match(text) else "html"
        lowered = text.lower()
        end_marker: str | None = None
        if lowered.lstrip().startswith("<!--"):
            end_marker = "-->"
        else:
            for tag in ("script", "style", "pre"):
                if lowered.lstrip().startswith(f"<{tag}"):
                    end_marker = f"</{tag}>"
        last = i
        if end_marker is not None:
            last = len(self.lines) - 1
            for j in range(i, len(self.lines)):
                segment = self.lines[j].text.lower()
                if j == i:
                    segment = segment[segment.find("<") + 4:]
                if end_marker in segment:
                    last = j
                    break
        else:
            while last + 1 < len(self.lines) and not self.lines[last + 1].blank:
                last += 1
        self._atomic(kind, i, last)
        return last + 1

    def _table(self, i: int) -> int | None:
        if i + 1 >= len(self.lines) or "|" not in self.lines[i].text:
            return None
        delim = self.lines[i + 1].text
        if "-" not in delim or "|" not in delim or not _TABLE_DELIM_RE.match(delim):
            return None
        last = i + 1
        while last + 1 < len(self.lines) and not self.lines[last + 1].blank and "|" in self.lines[last + 1].text:
            last += 1
        self._atomic("table", i, last)
        return last + 1

    def _starts_block(self, i: int) -> bool:
        text = self.lines[i].text
        return bool(
            _FENCE_RE.match(text) or _ATX_RE.match(text) or _HR_RE.match(text) or _QUOTE_RE.match(text)
            or _BULLET_RE.match(text) or _HTML_START_RE.match(text) or _math_opening(text) is not None
            or _FOOTNOTE_DEF_RE.match(text)
        )

    def _quote(self, i: int) -> int | None:
        if not _QUOTE_RE.match(self.lines[i].text):
            return None
        last = i
        while last + 1 < len(self.lines):
            nxt = self.lines[last + 1]
            if nxt.blank:
                break
            if not _QUOTE_RE.match(nxt.text) and self._starts_block(last + 1):
                break
            last += 1
        parts: list[tuple[int, int]] = []
        current: list[_Line] = []
        for line in self.lines[i:last + 1]:
            prefix = _QUOTE_PREFIX_RE.match(line.text)
            if prefix:
                self._mask(line.start, line.start + prefix.end())
            content = line.text[prefix.end():] if prefix else line.text
            if content.strip():
                current.append(line)
            elif current:
                parts.append((current[0].start, current[-1].end))
                current = []
        if current:
            parts.append((current[0].start, current[-1].end))
        self.blocks.append(_Block("quote", self.lines[i].start, self.lines[last].end, parts=parts))
        return last + 1

    def _footnote(self, i: int) -> int | None:
        if not _FOOTNOTE_DEF_RE.match(self.lines[i].text):
            return None
        last = i
        j = i + 1
        while j < len(self.lines):
            line = self.lines[j]
            if line.blank:
                k = j
                while k < len(self.lines) and self.lines[k].blank:
                    k += 1
                if k < len(self.lines) and _indented(self.lines[k].text):
                    j = k
                    continue
                break
            if not _indented(line.text) and self._starts_block(j):
                break
            last = j
            j += 1
        parts: list[tuple[int, int]] = []
        current: list[_Line] = []
        for line in self.lines[i:last + 1]:
            if not line.blank:
                current.append(line)
            elif current:
                parts.append((current[0].start, current[-1].end))
                current = []
        if current:
            parts.append((current[0].start, current[-1].end))
        self.blocks.append(_Block("footnote", self.lines[i].start, self.lines[last].end, parts=parts))
        return last + 1

    def _list(self, i: int) -> int | None:
        if not _BULLET_RE.match(self.lines[i].text):
            return None
        items: list[tuple[int, int]] = []
        item_start: int | None = None
        item_last: _Line | None = None
        content_col = 0
        j = i
        while j < len(self.lines):
            line = self.lines[j]
            bullet = _BULLET_RE.match(line.text)
            if line.blank:
                k = j
                while k < len(self.lines) and self.lines[k].blank:
                    k += 1
                if k >= len(self.lines):
                    break
                nxt = self.lines[k]
                indent = len(nxt.text) - len(nxt.text.lstrip())
                if _BULLET_RE.match(nxt.text) and not _FENCE_RE.match(nxt.text):
                    j = k
                    continue
                if indent >= max(2, content_col) and not _FENCE_RE.match(nxt.text):
                    j = k
                    item_last = nxt
                    j += 1
                    continue
                break
            if _FENCE_RE.match(line.text):
                break
            if bullet:
                if item_start is not None and item_last is not None:
                    items.append((item_start, item_last.end))
                marker_end = line.start + bullet.end()
                self._mask(line.start + len(bullet.group(1)), line.start + bullet.end(2))
                content_col = bullet.end()
                item_start = marker_end
                item_last = line
                j += 1
                continue
            if j > i and self._starts_block(j):
                break
            item_last = line
            j += 1
        if item_start is not None and item_last is not None:
            items.append((item_start, item_last.end))
        last_line = j - 1
        while last_line > i and self.lines[last_line].blank:
            last_line -= 1
        self.blocks.append(_Block("list", self.lines[i].start, self.lines[last_line].end, items=items))
        return j

    def _indented_code(self, i: int) -> int | None:
        text = self.lines[i].text
        if not (text.startswith("    ") or text.startswith("\t")):
            return None
        last = i
        j = i + 1
        while j < len(self.lines):
            line = self.lines[j]
            if not line.blank and not (line.text.startswith("    ") or line.text.startswith("\t")):
                break
            if not line.blank:
                last = j
            j += 1
        self._atomic("code", i, last)
        return last + 1

    def _paragraph(self, i: int) -> int:
        last = i
        while last + 1 < len(self.lines):
            nxt = self.lines[last + 1]
            if nxt.blank:
                break
            setext = _SETEXT_RE.match(nxt.text)
            if setext:
                title = " ".join(line.text.strip() for line in self.lines[i:last + 1])
                level = 1 if setext.group(1)[0] == "=" else 2
                self.blocks.append(_Block("heading", self.lines[i].start, nxt.end, level=level, title=title))
                return last + 2
            if self._starts_block(last + 1):
                break
            last += 1
        start, end = self.lines[i].start, self.lines[last].end
        segment = self.text[start:end]
        if all(_REF_DEF_RE.match(line.text) for line in self.lines[i:last + 1]):
            return last + 1
        self._mark_bibliography(i, last, start, end)
        if _IMAGE_ONLY_RE.match(segment):
            self._atomic("image", i, last)
        else:
            self.blocks.append(_Block("prose", start, end))
        return last + 1

    def _mark_bibliography(self, first: int, last: int, start: int, end: int) -> None:
        """Record a paragraph of a LaTeX bibliography as reference material."""
        texts = [line.text for line in self.lines[first:last + 1]]
        opens = any(_BIB_BEGIN_RE.match(t) for t in texts)
        if self._in_bibliography or opens or all(_BIB_COMMAND_RE.match(t) for t in texts):
            self.reference_regions.append((start, end))
        if opens:
            self._in_bibliography = True
        if self._in_bibliography and any(_BIB_END_RE.search(t) for t in texts):
            self._in_bibliography = False


# ── Building the document ──────────────────────────────────────────────────────


class _DocumentBuilder:
    def __init__(
        self,
        text: str,
        work: str,
        resources: LanguageResources,
        estimator: TokenEstimator,
        split_list_items: bool,
        reference_titles: frozenset[str] = frozenset(),
        reference_regions: list[tuple[int, int]] | None = None,
    ) -> None:
        self.text = text
        self.work = work
        self.resources = resources
        self.estimator = estimator
        self.split_list_items = split_list_items
        self.reference_titles = reference_titles
        self.reference_regions = reference_regions or []
        self.sections: list[Section] = [Section(id=0, title=None, level=0)]
        self.stack: list[int] = [0]
        self.paragraphs: list[Paragraph] = []
        self.units: list[Unit] = []
        self.heading_spans: list[Span] = []

    @property
    def current_section(self) -> int:
        return self.stack[-1]

    def add(self, block: _Block) -> None:
        if block.kind in ("list", "prose") or (block.kind == "atomic" and block.atomic_kind == "table"):
            if is_link_list(self.text[block.start:block.end]):
                self.reference_regions.append((block.start, block.end))
        if block.kind == "heading":
            self._heading(block)
        elif block.kind == "atomic":
            paragraph = self._new_paragraph("atomic", block.start, block.end)
            self._add_unit(paragraph, block.atomic_kind, block.start, block.end)
        elif block.kind == "prose":
            self._prose(block.start, block.end)
        elif block.kind in ("quote", "footnote"):
            for start, end in block.parts:
                self._prose(start, end)
        elif block.kind == "list":
            self._list(block)

    def _heading(self, block: _Block) -> None:
        while self.sections[self.stack[-1]].level >= block.level:
            self.stack.pop()
        parent = self.stack[-1]
        section = Section(
            id=len(self.sections),
            title=block.title,
            level=block.level,
            parent_id=parent,
            heading_start=block.start,
            heading_end=block.end,
            reference=self.sections[parent].reference or normalise_heading(block.title) in self.reference_titles,
        )
        self.sections.append(section)
        self.sections[parent].children.append(section.id)
        self.stack.append(section.id)
        self.heading_spans.append(Span("heading", block.start, block.end, section.id))

    def _new_paragraph(self, kind: str, start: int, end: int) -> Paragraph:
        paragraph = Paragraph(id=len(self.paragraphs), kind=kind, section_id=self.current_section, start=start, end=end)
        self.paragraphs.append(paragraph)
        return paragraph

    def _prose(self, start: int, end: int) -> None:
        sentences = split_sentences(self.work, start, end, self.resources)
        if not sentences:
            return
        paragraph = self._new_paragraph("prose", start, end)
        for s, e in sentences:
            self._add_unit(paragraph, "sentence", s, e)

    def _list(self, block: _Block) -> None:
        paragraph: Paragraph | None = None
        for item_start, item_end in block.items:
            trimmed = _trim(self.work, item_start, item_end)
            if trimmed is None:
                continue
            start, end = trimmed
            if paragraph is None:
                paragraph = self._new_paragraph("list", block.start, block.end)
            pieces = split_sentences(self.work, start, end, self.resources) if self.split_list_items else []
            if len(pieces) > 1:
                # the later sentences of an item lean on its first one (often a label such as "**Step:** ...")
                for position, (s, e) in enumerate(pieces):
                    self._add_unit(paragraph, "sentence", s, e, dependent=position > 0)
            else:
                self._add_unit(paragraph, "list_item", start, end)

    def _add_unit(self, paragraph: Paragraph, kind: str, start: int, end: int, dependent: bool = False) -> None:
        raw = self.work[start:end] if kind in ("sentence", "list_item") else self.text[start:end]
        embed = build_embed_text(kind, raw)
        unit = Unit(
            id=len(self.units),
            kind=kind,
            start=start,
            end=end,
            section_id=paragraph.section_id,
            paragraph_id=paragraph.id,
            embed_text=embed,
            tokens=self.estimator.from_chars(end - start),
            dependent=dependent or (kind in ("sentence", "list_item") and _is_dependent(embed, self.resources)),
            reference=self.sections[paragraph.section_id].reference
            or any(r_start <= start < r_end for r_start, r_end in self.reference_regions),
        )
        self.units.append(unit)
        paragraph.unit_ids.append(unit.id)

    def finish(self, input_format: str) -> ParsedDocument:
        spans = sorted(
            self.heading_spans + [Span("unit", u.start, u.end, u.id) for u in self.units],
            key=lambda span: span.start,
        )
        tiled: list[Span] = []
        pos = 0
        for span in spans:
            if span.start > pos:
                tiled.append(Span("glue", pos, span.start))
            tiled.append(span)
            pos = span.end
        if pos < len(self.text):
            tiled.append(Span("glue", pos, len(self.text)))
        return ParsedDocument(
            text=self.text,
            input_format=input_format,
            language=self.resources.code,
            sections=self.sections,
            paragraphs=self.paragraphs,
            units=self.units,
            spans=tiled,
        )


def _math_opening(line: str) -> str | None:
    """How a line opens display math: ``"single"``, the closer to look for, or ``None``.

    ``$$`` opens math at the start of a line (``$$ ... $$`` on one line is a
    whole block). ``\\[`` opens math only alone on its line, or as a one-line
    block that ends with ``\\]`` and holds no other ``\\]``: a line such as
    ``\\[1\\] A. Author, …`` is escaped brackets, not math.
    """
    stripped = line.strip()
    if stripped.startswith("$$"):
        return "single" if stripped.count("$$") >= 2 and len(stripped) > 4 else "$$"
    if stripped == "\\[":
        return "\\]"
    if stripped.startswith("\\[") and stripped.endswith("\\]") and len(stripped) > 4 and "\\]" not in stripped[2:-2]:
        return "single"
    return None


def _indented(line: str) -> bool:
    return line.startswith("    ") or line.startswith("\t")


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


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _is_dependent(embed_text: str, resources: LanguageResources) -> bool:
    lowered = embed_text.lstrip("\"'“‘«(¿¡ ").lower()
    for connective in resources.connectives:
        if lowered.startswith(connective):
            rest = lowered[len(connective):]
            if not rest or not (rest[0].isalnum() or rest[0] in "'’"):
                return True
    return False


def build_embed_text(kind: str, raw: str) -> str:
    """Return the text to embed for a unit, stripped of markup.

    Prose units lose inline Markdown (links keep their text, images their alt
    text, emphasis and code marks are dropped, HTML tags and a leading GFM
    alert marker such as ``[!NOTE]`` removed). Atomic
    blocks are embedded from their own content: code without its fences,
    tables without pipes and delimiter rows, math without its delimiters,
    HTML without tags, images from their alt text and title (falling back to
    the file name), front matter without its delimiters. An empty result
    becomes the kind name, so every unit has something to embed.

    Args:
        kind: Unit kind.
        raw: The unit's slice of the text (prose units: with list bullets and
            quote prefixes already blanked out).

    Returns:
        A single-line text.
    """
    if kind in ("sentence", "list_item"):
        text = _strip_inline(raw)
    elif kind == "code":
        lines = raw.splitlines()
        if lines and _FENCE_RE.match(lines[0]):
            lines = lines[1:]
            if lines and re.match(r"^\s*(`{3,}|~{3,})\s*$", lines[-1]):
                lines = lines[:-1]
        text = "\n".join(lines)
    elif kind == "table":
        rows = [row for row in raw.splitlines() if not _TABLE_DELIM_RE.match(row)]
        text = " ".join(" ".join(cell.strip() for cell in row.strip().strip("|").split("|")) for row in rows)
        text = _strip_inline(text)
    elif kind == "math":
        text = raw.strip().removeprefix("$$").removesuffix("$$").removeprefix("\\[").removesuffix("\\]")
    elif kind == "html":
        text = _HTML_TAG_RE.sub(" ", raw)
        if not text.strip():
            text = raw
    elif kind == "image":
        alts = re.findall(r"!\[([^\]]*)\]", raw) + re.findall(r"""(?:alt|title)\s*=\s*["']([^"']*)["']""", raw)
        titles = re.findall(r"""\(\S+\s+["']([^"']+)["']\)""", raw)
        text = " ".join(a for a in alts + titles if a.strip())
        if not text.strip():
            names = re.findall(r"([\w.-]+\.(?:png|jpe?g|gif|svg|webp|bmp|tiff?))", raw, re.IGNORECASE)
            text = " ".join(names)
    elif kind == "front_matter":
        lines = raw.splitlines()
        text = "\n".join(lines[1:-1]) if len(lines) >= 2 else raw
    else:
        text = raw
    collapsed = _WS_RE.sub(" ", text).strip()
    return collapsed or kind.replace("_", " ")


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


def _strip_inline(text: str) -> str:
    text = _ALERT_RE.sub("", text, count=1)
    text = _INLINE_IMAGE_RE.sub(r"\1", text)
    text = _INLINE_LINK_RE.sub(r"\1", text)
    text = _FOOTNOTE_REF_RE.sub("", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _BACKTICK_RE.sub("", text)
    text = _EMPHASIS_RE.sub("", text)
    return text
