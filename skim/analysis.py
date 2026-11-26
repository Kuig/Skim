"""The expensive phase: parsing, embeddings, synthetic sections, similarities.

:func:`prepare_analysis` does every step that needs the embedding model and
returns an :class:`AnalysisData` that the selection phase reuses as is.
Changing any selection parameter (theme mode, ``tau``, ``gamma``, budget,
policies, penalties) reuses the same analysis without new embeddings; a new
query costs exactly one embedding, and a query already seen costs none.

Coverage blocks: a unit can only be represented by units of its own leaf
section (real or synthetic), so similarities are computed block by block, one
square matrix per leaf section. This keeps the cost manageable without numpy.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skim.embedding import Embedder, EmbeddingCacheFile, EmbeddingClient, cache_path_for
from skim.errors import ParameterError
from skim.language import LanguageResources, detect_language, resolve_language
from skim.logger import log_info, log_save
from skim.markdown_parser import INPUT_FORMATS, parse_document
from skim.models import ParsedDocument
from skim.segmentation import add_synthetic_sections
from skim.settings import SkimSettings, apply_to_client
from skim.tokens import TokenEstimator
from skim.vector_ops import VectorBackend, get_backend

__all__ = ["CoverageBlock", "AnalysisData", "prepare_analysis", "detect_input_format"]


@dataclass
class CoverageBlock:
    """Units of one leaf section with their pairwise similarities.

    Attributes:
        id: Block index.
        section_id: The leaf section (possibly synthetic).
        unit_ids: Units of the block, in document order.
        similarity: Clipped cosine similarities among them (backend matrix).
    """

    id: int
    section_id: int
    unit_ids: list[int]
    similarity: Any


@dataclass
class AnalysisData:
    """Everything the selection phase needs, computed once per document.

    Attributes:
        document: Parsed document, synthetic sections included.
        vectors: Normalised unit vectors (backend matrix).
        blocks: Coverage blocks.
        block_of: Block index of every unit.
        local_index: Position of every unit inside its block.
        backend: Vector backend in use.
        estimator: Token estimator of the document language.
        resources: Language resources.
        embedder: Embedder, kept to embed queries later.
        embedding_key: Hash identifying text, model and prefixes.
        warnings: Notes produced while analysing.
        source_path: Path of the input document, if it came from a file.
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
    _query_vectors: dict[str, list[float]] = field(default_factory=dict, repr=False)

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
        list_item_split_tokens=settings.segmentation.list_item_split_tokens,
    )
    if client is None:
        apply_to_client(settings.embedding)
    embedder = Embedder(settings.embedding, client)
    warnings: list[str] = []
    if not embedder.profile_found:
        warnings.append(
            f"No profile for embedding model '{settings.embedding.model}': no prefixes, "
            f"context assumed {embedder.profile.context_tokens} tokens."
        )
    texts = [u.embed_text for u in doc.units]
    key = embedder.cache_key(texts)
    raw_vectors, embed_warnings = _embed(texts, embedder, estimator, key, settings, source_path)
    warnings.extend(embed_warnings)
    vectors = backend.normalize_rows(raw_vectors)
    doc, segment_warnings = add_synthetic_sections(doc, vectors, backend, settings.segmentation)
    warnings.extend(segment_warnings)
    blocks, block_of, local_index = _blocks(doc, vectors, backend)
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
    )


def _embed(
    texts: list[str],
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
    outcome = embedder.embed_units(texts, estimator)
    if cache_file is not None:
        EmbeddingCacheFile(
            key=key, model=settings.embedding.model, vectors=outcome.vectors,
            warnings=outcome.warnings, split_positions=outcome.split_positions,
        ).save(cache_file)
        log_save(f"Embeddings cached in {cache_file}")
    return outcome.vectors, outcome.warnings


def _blocks(doc: ParsedDocument, vectors: Any, backend: VectorBackend) -> tuple[list[CoverageBlock], list[int], list[int]]:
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
        block = CoverageBlock(id=len(blocks), section_id=section_id, unit_ids=ids,
                              similarity=backend.similarity_block(vectors, ids))
        for position, unit_id in enumerate(ids):
            block_of[unit_id] = block.id
            local_index[unit_id] = position
        blocks.append(block)
    return blocks, block_of, local_index
