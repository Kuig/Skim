"""The expensive phase: parsing, embeddings, synthetic sections, similarities.

:func:`prepare_analysis` does every step that needs the embedding model and
returns an :class:`AnalysisData` that the selection phase reuses as is.
Changing any selection parameter (theme mode, ``tau``, ``gamma``, budget,
policies, penalties) reuses the same analysis without new embeddings; a new
query costs exactly one embedding, and a query already seen costs none. The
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
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skim.embedding import Embedder, EmbeddingCacheFile, EmbeddingClient, cache_path_for
from skim.errors import ParameterError, SkimError
from skim.language import LanguageResources, detect_language, resolve_language
from skim.logger import log_info, log_save
from skim.markdown_parser import INPUT_FORMATS, parse_document
from skim.models import ParsedDocument
from skim.segmentation import add_synthetic_sections
from skim.settings import SkimSettings, apply_to_client
from skim.subunits import coverage_pieces, piece_scale
from skim.tokens import TokenEstimator
from skim.vector_ops import VectorBackend, get_backend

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
    _query_vectors: dict[str, list[float]] = field(default_factory=dict, repr=False)
    _text_themes: tuple[dict[int, list[float]], list[float] | None] | None = field(default=None, repr=False)

    @property
    def provider(self) -> str:
        """Embedding provider."""
        return self.embedder.settings.provider

    @property
    def model(self) -> str:
        """Embedding model."""
        return self.embedder.settings.model

    @property
    def device(self) -> str:
        """Embedding device, ``"n/a"`` for providers other than Ollama."""
        return self.embedder.device

    def query_vector(self, query: str) -> list[float]:
        """Return the normalised vector of a query, embedding it at most once."""
        key = query.strip()
        if key not in self._query_vectors:
            raw = self.embedder.embed_query(key, self.estimator)
            self._query_vectors[key] = self.backend.normalize(raw)
        return self._query_vectors[key]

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
        if self._text_themes is not None:
            return self._text_themes
        doc = self.document
        members: dict[int, list[int]] = {}
        for unit in doc.units:
            if not unit.reference and unit.kind != "front_matter":
                members.setdefault(self.real_section_of(unit.id), []).append(unit.id)
        texts = {section: self._section_text(section, ids) for section, ids in members.items()}
        sections: dict[int, list[float]] = {}
        if texts:
            unique = list(dict.fromkeys(texts.values()))
            raws = self.embedder.embed_passages(unique, self.estimator)
            dims = len(self.backend.row(self.vectors, 0))
            if any(len(raw) != dims for raw in raws):
                raise SkimError(f"Passage vectors do not have the {dims} dimensions of the unit vectors.")
            vectors = {text: self.backend.normalize(raw) for text, raw in zip(unique, raws)}
            sections = {section: vectors[text] for section, text in texts.items()}
        if not sections:
            self._text_themes = ({}, None)
            return self._text_themes
        dims = len(next(iter(sections.values())))
        total = [0.0] * dims
        for section, vector in sections.items():
            weight = len(texts[section])
            for k in range(dims):
                total[k] += weight * vector[k]
        self._text_themes = (sections, self.backend.normalize(total))
        return self._text_themes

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
        section = self.document.sections[self.document.units[unit_id].section_id]
        while section.synthetic and section.parent_id is not None:
            section = self.document.sections[section.parent_id]
        return section.id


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
    if language is None:
        code = detect_language(text, settings.segmentation.default_language, settings.languages)
    elif language in settings.languages:
        code = language
    else:
        raise ParameterError(
            f"Language '{language}' has no entry in the settings (known: {', '.join(sorted(settings.languages))})."
        )
    resources = resolve_language(code, settings.languages)
    estimator = TokenEstimator(resources.token_chars)
    backend = get_backend(settings.implementation)
    doc = parse_document(
        text, resources, estimator, input_format=fmt,
        split_list_items=settings.segmentation.split_list_items,
        reference_headings=settings.segmentation.reference_headings,
    )
    if client is None:
        apply_to_client(settings.embedding)
    embedder = Embedder(settings.embedding, client)
    warnings: list[str] = []
    profile_warning = embedder.profile_warning()
    if profile_warning:
        warnings.append(profile_warning)
    pieces = [
        CoveragePiece(unit.id, piece)
        for unit in doc.units
        for piece in coverage_pieces(unit.kind, text[unit.start:unit.end], estimator,
                                     settings.segmentation.atomic_chunk_tokens)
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
    digest = hashlib.sha256((key + "\0" + text).encode("utf-8")).hexdigest()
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
        embedding_key=digest,
        warnings=warnings,
        source_path=Path(source_path) if source_path is not None else None,
        pieces=pieces,
        piece_vectors=piece_vectors,
    )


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
