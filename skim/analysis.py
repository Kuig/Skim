"""The expensive phase: parsing, embeddings, synthetic sections, similarities.

:func:`prepare_analysis` does every step that needs the embedding model and
returns an :class:`AnalysisData` that the selection phase reuses as is.
Changing any selection parameter (budget, lexical weight, policies) reuses
the same analysis without new embeddings; a new query costs exactly one
embedding, and a query already seen costs none. The
text themes (the document and section topics) are embedded the first time
they are used, one passage per section, and reused afterwards.

Coverage blocks: a unit can only be represented by units of its own leaf
section (real or synthetic), so similarities are computed block by block, one
matrix per leaf section. This keeps the cost manageable without numpy.

Rows and columns of a block have different roles. Columns are the
**candidates**, the units of the section that can be kept. Rows are the
**clients**, what has to be represented: every unit, except that a large
table or code block is represented by its coverage pieces (see
:mod:`skim.subunits`), one row each. Without pieces in a section the matrix is
the square similarity of its units. With pieces:

* a piece against its own block is 1 (keeping the block shows it);
* any client against a block with pieces takes the best of the block vector
  and of the block's pieces, so a sentence about one row is covered by the
  table;
* everything else is the clipped cosine of the two vectors.

**Sharing.** An analysis is read by several threads at once (the MCP server,
GUI sessions). Its data fields never change after :func:`prepare_analysis`;
what is computed later (query vectors, text themes, the layout, the lexical
scores) lives in a private cache behind a lock, so each value is computed once
even when two calls ask for it together.
"""
from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from skim.embedding import Embedder, EmbeddingCacheFile, EmbeddingClient, cache_path_for
from skim.errors import ParameterError, SkimError
from skim.language import LanguageResources, detect_language, resolve_language
from skim.layout import Layout, choose_marker_style
from skim.logger import log_info, log_save
from skim.markdown_parser import INPUT_FORMATS, parse_document
from skim.models import ParsedDocument
from skim.segmentation import add_synthetic_sections
from skim.settings import SkimSettings
from skim.subunits import coverage_pieces, piece_scale
from skim.tokens import TokenEstimator
from skim.vector_ops import VectorBackend, get_backend, weighted_direction

_T = TypeVar("_T")

__all__ = ["CoverageBlock", "CoveragePiece", "AnalysisData", "prepare_analysis", "detect_input_format"]


@dataclass
class CoveragePiece:
    """A piece of a large table or code block, used only as a coverage client.

    Attributes:
        unit_id: The block it belongs to.
        text: Its embedding text.
    """

    unit_id: int
    text: str


@dataclass
class CoverageBlock:
    """Units of one leaf section with their similarities.

    Attributes:
        id: Block index.
        section_id: The leaf section (possibly synthetic).
        unit_ids: Units of the block (the candidates, columns), in document order.
        similarity: Clipped similarities, one row per client and one column
            per candidate (backend matrix).
        client_units: Unit each client row stands for.
        client_pieces: Piece index (into ``AnalysisData.pieces``) of each
            client row, ``None`` for a row that is the unit itself.
        client_scale: Share of its unit's weight that each client row
            carries: 1 for a unit, less for the pieces of a block with more
            than :data:`~skim.subunits.MAX_PIECE_WEIGHT` of them.
    """

    id: int
    section_id: int
    unit_ids: list[int]
    similarity: Any
    client_units: list[int] = field(default_factory=list)
    client_pieces: list[int | None] = field(default_factory=list)
    client_scale: list[float] = field(default_factory=list)


class _LazyCache:
    """Values derived from an analysis on first use, computed once under a lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._values: dict[Hashable, Any] = {}

    def get(self, key: Hashable, compute: Callable[[], _T]) -> _T:
        with self._lock:
            if key not in self._values:
                self._values[key] = compute()
            return self._values[key]


@dataclass
class AnalysisData:
    """Everything the selection phase needs, computed once per document.

    Attributes:
        document: Parsed document, synthetic sections included.
        vectors: Normalised unit vectors (backend matrix).
        blocks: Coverage blocks.
        block_of: Block index of every unit.
        local_index: Position of every unit inside its block (its column).
        backend: Vector backend in use.
        estimator: Token estimator of the document language.
        resources: Language resources.
        embedder: Embedder, kept to embed queries later.
        embedding_key: Hash identifying text, model and prefixes.
        warnings: Notes produced while analysing.
        source_path: Path of the input document, if it came from a file.
        pieces: Coverage pieces of large tables and code blocks.
        piece_vectors: Their normalised vectors (backend matrix), ``None``
            without pieces.
        real_sections: The nearest non-synthetic section of every unit.
    """

    document: ParsedDocument
    vectors: Any
    blocks: list[CoverageBlock]
    block_of: list[int]
    local_index: list[int]
    backend: VectorBackend
    estimator: TokenEstimator
    resources: LanguageResources
    embedder: Embedder
    embedding_key: str
    warnings: list[str] = field(default_factory=list)
    source_path: Path | None = None
    pieces: list[CoveragePiece] = field(default_factory=list)
    piece_vectors: Any = None
    real_sections: list[int] = field(default_factory=list)
    _cache: _LazyCache = field(default_factory=_LazyCache, repr=False, compare=False)

    @property
    def provider(self) -> str:
        """Embedding provider."""
        return self.embedder.settings.provider

    @property
    def model(self) -> str:
        """Embedding model."""
        return self.embedder.settings.model

    @property
    def spare_gpu(self) -> bool | None:
        """Whether embedding requests spare the GPU, ``None`` for providers other than Ollama."""
        return self.embedder.spare_gpu if self.provider == "ollama" else None

    def memo(self, key: Hashable, compute: Callable[[], _T]) -> _T:
        """A value derived from this analysis, computed by ``compute`` on first use and kept.

        Args:
            key: Name of the value; callers outside this module use their
                module name as a prefix.
            compute: Computes the value; it must depend only on the analysis.
        """
        return self._cache.get(key, compute)

    def query_vector(self, query: str) -> list[float]:
        """Return the normalised vector of a query, embedding it at most once."""
        return self.memo(("query", query),
                         lambda: self.backend.normalize(self.embedder.embed_query(query, self.estimator)))

    def layout(self) -> Layout:
        """Geometry of the document for rendering and cost (see :mod:`skim.layout`), built once."""
        return self.memo("layout", lambda: Layout(self.document, self.estimator, self.real_sections,
                                                  choose_marker_style(self.document.text)))

    def text_themes(self) -> tuple[dict[int, list[float]], list[float] | None]:
        """Topic vectors embedded from the text: the document and section themes.

        Each real section with content gets the normalised embedding of its
        own text: its title and its direct content (synthetic sections
        included, subsections excluded). Reference material and front matter
        are never content, whatever the policies say, so the passages do not
        depend on the selection parameters and are embedded once per
        analysis. The document vector is the mean of the section vectors
        weighted by the length of their texts.

        Returns:
            The vector of every section with content, and the document vector
            (``None`` when the document has no content).

        Raises:
            SkimError: The passage vectors and the unit vectors differ in size.
        """
        return self.memo("text_themes", self._embed_text_themes)

    def _embed_text_themes(self) -> tuple[dict[int, list[float]], list[float] | None]:
        doc = self.document
        members: dict[int, list[int]] = {}
        for unit in doc.units:
            if not unit.reference and unit.kind != "front_matter":
                members.setdefault(self.real_sections[unit.id], []).append(unit.id)
        texts = {section: self._section_text(section, ids) for section, ids in members.items()}
        if not texts:
            return {}, None
        unique = list(dict.fromkeys(texts.values()))
        raws = self.embedder.embed_passages(unique, self.estimator)
        dims = len(self.backend.row(self.vectors, 0))
        if any(len(raw) != dims for raw in raws):
            raise SkimError(f"Passage vectors do not have the {dims} dimensions of the unit vectors.")
        vectors = {text: self.backend.normalize(raw) for text, raw in zip(unique, raws)}
        sections = {section: vectors[text] for section, text in texts.items()}
        document = weighted_direction([sections[s] for s in sections], [len(texts[s]) for s in sections])
        return sections, document

    def _section_text(self, section_id: int, ids: list[int]) -> str:
        doc = self.document
        first, last = doc.units[ids[0]].start, doc.units[ids[-1]].end
        keep = set(ids)
        title = doc.sections[section_id].title
        parts = [title + "\n\n"] if title else []
        for span in doc.spans:
            if span.end <= first or span.start >= last or span.kind == "heading":
                continue
            if span.kind == "unit" and span.ref not in keep:
                continue
            parts.append(doc.text[max(span.start, first):min(span.end, last)])
        return "".join(parts).strip()

    def similarity(self, a: int, b: int) -> float:
        """Clipped cosine similarity between any two units, as used for coverage."""
        return min(1.0, max(0.0, self.backend.pair_cosine(self.vectors, a, b))) if a != b else 1.0

    def real_section_of(self, unit_id: int) -> int:
        """The nearest non-synthetic section containing a unit."""
        return self.real_sections[unit_id]


def _real_sections(doc: ParsedDocument) -> list[int]:
    """The nearest non-synthetic section of every unit."""
    result = []
    for unit in doc.units:
        section = doc.sections[unit.section_id]
        while section.synthetic and section.parent_id is not None:
            section = doc.sections[section.parent_id]
        result.append(section.id)
    return result


def detect_input_format(path: str | Path | None) -> str:
    """Input format implied by a file name: ``"text"`` for ``.txt``, else ``"markdown"``."""
    if path is not None and Path(path).suffix.lower() == ".txt":
        return "text"
    return "markdown"


def prepare_analysis(
    text: str,
    settings: SkimSettings,
    *,
    input_format: str | None = None,
    language: str | None = None,
    source_path: str | Path | None = None,
    client: EmbeddingClient | None = None,
) -> AnalysisData:
    """Parse and embed a document.

    Args:
        text: The document.
        settings: Settings in force.
        input_format: ``"markdown"`` or ``"text"``; ``None`` infers it from
            ``source_path`` (``.txt`` is text, anything else Markdown).
        language: Language code; ``None`` detects it.
        source_path: File the text came from, used for the embedding cache.
        client: Embedding client; defaults to UnifiedAiClient.

    Returns:
        The analysis.

    Raises:
        ParameterError: Unknown language or input format.
        EmbeddingContextError: A unit cannot be embedded within the context.
    """
    fmt = input_format or detect_input_format(source_path)
    if fmt not in INPUT_FORMATS:
        raise ParameterError(f"Unknown input format '{fmt}', expected one of {INPUT_FORMATS}.")
    resources = _language(text, language, settings)
    estimator = TokenEstimator(resources.token_chars)
    backend = get_backend(settings.implementation)
    doc = parse_document(
        text, resources, estimator, input_format=fmt,
        split_list_items=settings.segmentation.split_list_items,
        reference_headings=settings.segmentation.reference_headings,
    )
    embedder = Embedder(settings.embedding, client)
    warnings = [note for note in (embedder.profile_warning(),) if note]
    pieces = [
        CoveragePiece(unit.id, piece)
        for unit in doc.units
        for piece in coverage_pieces(unit.kind, text[unit.start:unit.end], estimator)
    ]
    texts = [u.embed_text for u in doc.units] + [p.text for p in pieces]
    labels = [u.id for u in doc.units] + [p.unit_id for p in pieces]
    key = embedder.cache_key(texts)
    raw_vectors, embed_warnings = _embed(texts, labels, embedder, estimator, key, settings, source_path)
    warnings.extend(embed_warnings)
    n = len(doc.units)
    vectors = backend.normalize_rows(raw_vectors[:n])
    piece_vectors = backend.normalize_rows(raw_vectors[n:]) if pieces else None
    doc, segment_warnings = add_synthetic_sections(doc, vectors, backend, settings.segmentation)
    warnings.extend(segment_warnings)
    blocks, block_of, local_index = _blocks(doc, vectors, backend, pieces, piece_vectors)
    return AnalysisData(
        document=doc,
        vectors=vectors,
        blocks=blocks,
        block_of=block_of,
        local_index=local_index,
        backend=backend,
        estimator=estimator,
        resources=resources,
        embedder=embedder,
        embedding_key=hashlib.sha256((key + "\0" + text).encode("utf-8")).hexdigest(),
        warnings=warnings,
        source_path=Path(source_path) if source_path is not None else None,
        pieces=pieces,
        piece_vectors=piece_vectors,
        real_sections=_real_sections(doc),
    )


def _language(text: str, language: str | None, settings: SkimSettings) -> LanguageResources:
    """Resources of the given language, or of the detected one.

    Raises:
        ParameterError: The language has no entry in the settings.
    """
    if language is None:
        code = detect_language(text, settings.segmentation.default_language, settings.languages)
    elif language in settings.languages:
        code = language
    else:
        raise ParameterError(
            f"Language '{language}' has no entry in the settings (known: {', '.join(sorted(settings.languages))})."
        )
    return resolve_language(code, settings.languages)


def _embed(
    texts: list[str],
    labels: list[int],
    embedder: Embedder,
    estimator: TokenEstimator,
    key: str,
    settings: SkimSettings,
    source_path: str | Path | None,
) -> tuple[list[list[float]], list[str]]:
    if not texts:
        return [], []
    cache_file = cache_path_for(source_path) if settings.embedding.cache_sidecar and source_path else None
    if cache_file is not None:
        cached = EmbeddingCacheFile.load(cache_file)
        if cached is not None and cached.key == key and len(cached.vectors) == len(texts):
            log_info(f"Embeddings read from {cache_file}")
            return cached.vectors, list(cached.warnings)
    outcome = embedder.embed_units(texts, estimator, labels)
    if cache_file is not None:
        EmbeddingCacheFile(
            key=key, model=settings.embedding.model, vectors=outcome.vectors,
            warnings=outcome.warnings, split_positions=outcome.split_positions,
        ).save(cache_file)
        log_save(f"Embeddings cached in {cache_file}")
    return outcome.vectors, outcome.warnings


def _blocks(
    doc: ParsedDocument,
    vectors: Any,
    backend: VectorBackend,
    pieces: list[CoveragePiece],
    piece_vectors: Any,
) -> tuple[list[CoverageBlock], list[int], list[int]]:
    pieces_of: dict[int, list[int]] = {}
    for index, piece in enumerate(pieces):
        pieces_of.setdefault(piece.unit_id, []).append(index)
    by_section: dict[int, list[int]] = {}
    order: list[int] = []
    for unit in doc.units:
        if unit.section_id not in by_section:
            by_section[unit.section_id] = []
            order.append(unit.section_id)
        by_section[unit.section_id].append(unit.id)
    blocks: list[CoverageBlock] = []
    block_of = [0] * len(doc.units)
    local_index = [0] * len(doc.units)
    for section_id in order:
        ids = by_section[section_id]
        client_units: list[int] = []
        client_pieces: list[int | None] = []
        client_scale: list[float] = []
        for unit_id in ids:
            own = pieces_of.get(unit_id)
            client_units.extend([unit_id] * len(own) if own else [unit_id])
            client_pieces.extend(own if own else [None])
            client_scale.extend([piece_scale(len(own))] * len(own) if own else [1.0])
        if any(unit_id in pieces_of for unit_id in ids):
            position = {unit_id: k for k, unit_id in enumerate(ids)}
            clients = [(position[u], p) for u, p in zip(client_units, client_pieces)]
            local_pieces = {position[u]: pieces_of[u] for u in ids if u in pieces_of}
            similarity = backend.coverage_block(vectors, ids, piece_vectors, clients, local_pieces)
        else:
            similarity = backend.similarity_block(vectors, ids)
        block = CoverageBlock(id=len(blocks), section_id=section_id, unit_ids=ids, similarity=similarity,
                              client_units=client_units, client_pieces=client_pieces, client_scale=client_scale)
        for position, unit_id in enumerate(ids):
            block_of[unit_id] = block.id
            local_index[unit_id] = position
        blocks.append(block)
    return blocks, block_of, local_index
