"""Embedding requests: prefixes, batching, context overflow, sidecar cache.

All vectors come from UnifiedAiClient (``get_embeddings()`` for units, one call
per batch, and ``get_embedding()`` for the query). The texts sent carry the
model's document or query prefix, written here because the client adds none.

For Ollama every request carries ``truncate: False``, the configured
``keep_alive``, the model context as ``context_size`` (sent as ``num_ctx``)
and as ``num_batch`` (Ollama embeds each input in one batch, so an input
longer than ``num_batch`` is refused whatever ``num_ctx`` says) and, on the
``cpu`` device, ``num_gpu: 0``. These travel with each call and are
never registered provider-wide, so a chat model used by the same process keeps
its own options. Other providers receive no model options.

Over-long inputs are never truncated silently. Units whose estimated size
exceeds ``isolate_ratio`` of the context are sent alone. When a batch fails
with ``ContextLengthError`` (which names every input of the failed request,
since Ollama does not say which one was too long), each of those inputs is
retried alone to find the culprits; batches that already succeeded are never
sent again. A culprit is then either reported (``oversize_policy: error``) or
embedded in pieces (``split``): the text is cut at whitespace into chunks of
about half the context, a chunk that still overflows is halved again, and the
unit's vector is the mean of the normalised chunk vectors weighted by chunk
length. The split affects the embedding only; the unit stays whole in the
text.

A model without a profile in the settings gets no prefixes and the context the
provider reports for it (Ollama reads it from the model file), capped at
``max_reported_context``, or a conservative default when the provider cannot
say.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from unified_ai_client import ContextLengthError

from skim.errors import EmbeddingContextError, ParameterError, SkimError
from skim.logger import log_ai, log_warning
from skim.settings import EmbeddingSettings, ModelProfile
from skim.tokens import TokenEstimator

__all__ = [
    "EmbeddingClient",
    "UacEmbeddingClient",
    "Embedder",
    "EmbeddingOutcome",
    "EmbeddingCacheFile",
    "cache_path_for",
]

_MAX_SPLIT_DEPTH = 8
_MIN_CHUNK_CHARS = 16


class EmbeddingClient(Protocol):
    """The calls Skim needs from a provider; implemented over UnifiedAiClient."""

    def embed_batch(self, texts: list[str], extra_options: dict[str, Any]) -> list[list[float]]:
        """Embed several texts in one request, returning vectors in order."""
        ...

    def embed_one(self, text: str, extra_options: dict[str, Any]) -> list[float]:
        """Embed one text."""
        ...

    def context_length(self) -> tuple[int | None, str]:
        """The model's context in tokens as the provider reports it.

        Returns:
            (tokens, "") when known, else (None, the reason).
        """
        ...


class UacEmbeddingClient:
    """Embedding client backed by UnifiedAiClient.

    Args:
        provider: Provider name.
        model: Embedding model name.
    """

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    def embed_batch(self, texts: list[str], extra_options: dict[str, Any]) -> list[list[float]]:
        """Embed ``texts`` with one ``get_embeddings()`` call."""
        from unified_ai_client import get_embeddings

        return get_embeddings(self.provider, self.model, texts, extra_options=extra_options or None)

    def embed_one(self, text: str, extra_options: dict[str, Any]) -> list[float]:
        """Embed ``text`` with ``get_embedding()``."""
        from unified_ai_client import get_embedding

        return get_embedding(self.provider, self.model, text, extra_options=extra_options or None)

    def context_length(self) -> tuple[int | None, str]:
        """Look the model up with ``list_models()``; a bare name also matches its ``:latest`` tag."""
        from unified_ai_client import list_models

        try:
            models = list_models(self.provider)
        except Exception as exc:  # any failure only means the context stays unknown
            return None, f"the models of '{self.provider}' could not be listed: {exc or type(exc).__name__}"
        names = {self.model, f"{self.model}:latest"}
        for info in models:
            if info.id in names:
                if info.context_length:
                    return info.context_length, ""
                return None, f"'{self.provider}' does not report its context"
        return None, f"'{self.provider}' does not list it"


@dataclass
class EmbeddingOutcome:
    """Vectors for a list of texts.

    Attributes:
        vectors: One raw (not normalised) vector per input text, in order.
        warnings: Notes about inputs that had to be split.
        split_positions: Positions of the inputs embedded in pieces.
        from_cache: Whether the vectors were read from the sidecar cache.
    """

    vectors: list[list[float]]
    warnings: list[str] = field(default_factory=list)
    split_positions: list[int] = field(default_factory=list)
    from_cache: bool = False


class Embedder:
    """Turns unit texts and queries into vectors.

    Args:
        settings: Embedding settings.
        client: The client to call; defaults to UnifiedAiClient.
    """

    def __init__(self, settings: EmbeddingSettings, client: EmbeddingClient | None = None) -> None:
        self.settings = settings
        self.profile: ModelProfile
        self.profile, self.profile_found = settings.profile()
        self.client: EmbeddingClient = client or UacEmbeddingClient(settings.provider, settings.model)
        self.reported_context: int | None = None
        self.context_note = ""
        if not self.profile_found:
            self.reported_context, self.context_note = self.client.context_length()
            if self.reported_context:
                context = min(self.reported_context, settings.max_reported_context)
                self.profile = replace(self.profile, context_tokens=context)

    def profile_warning(self) -> str | None:
        """Report line for a model without a profile, ``None`` when it has one."""
        if self.profile_found:
            return None
        name = self.settings.model
        if self.reported_context:
            context = self.profile.context_tokens
            source = f"as reported by '{self.settings.provider}'"
            if self.reported_context > context:
                source = (f"'{self.settings.provider}' reports {self.reported_context}, capped by "
                          "embedding.max_reported_context")
            return f"No profile for embedding model '{name}': no prefixes, context of {context} tokens ({source})."
        return (f"No profile for embedding model '{name}': no prefixes, context assumed "
                f"{self.profile.context_tokens} tokens ({self.context_note}).")

    @property
    def device(self) -> str:
        """Device in force: the configured one for Ollama, ``"n/a"`` otherwise."""
        return self.settings.device if self.settings.provider == "ollama" else "n/a"

    def request_options(self) -> dict[str, Any]:
        """Return the ``extra_options`` sent with every embedding request.

        Ollama embeds each input in a single batch, so ``num_batch`` is raised
        to the context: with its default of 2048 any longer input is refused,
        whatever ``num_ctx`` says.
        """
        if self.settings.provider != "ollama":
            return {}
        options: dict[str, Any] = {
            "truncate": False,
            "keep_alive": self.settings.keep_alive,
            "context_size": self.profile.context_tokens,
            "num_batch": self.profile.context_tokens,
        }
        if self.settings.device == "cpu":
            options["num_gpu"] = 0
        if self.settings.num_thread is not None:
            options["num_thread"] = self.settings.num_thread
        return options

    def cache_key(self, texts: Sequence[str]) -> str:
        """Key that changes with the texts, the provider, the model or the prefixes."""
        payload = json.dumps(
            [self.settings.provider, self.settings.model, self.profile.document_prefix,
             self.profile.context_tokens, self.settings.oversize_policy, list(texts)],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def embed_units(
        self,
        texts: Sequence[str],
        estimator: TokenEstimator,
        ids: Sequence[int] | None = None,
    ) -> EmbeddingOutcome:
        """Embed unit texts with the document prefix.

        Args:
            texts: Text of each unit, without prefix.
            estimator: Token estimator used to compare sizes with the context.
            ids: Unit identifiers used in messages; defaults to positions.

        Returns:
            One vector per text, in order.

        Raises:
            EmbeddingContextError: A unit overflows the context and the policy
                is ``error``, or a piece cannot be made small enough.
        """
        labels = list(ids) if ids is not None else list(range(len(texts)))
        prefix = self.profile.document_prefix
        prefixed = [prefix + text for text in texts]
        vectors: list[list[float] | None] = [None] * len(texts)
        options = self.request_options()
        limit = self.settings.isolate_ratio * self.profile.context_tokens
        isolated = [i for i, text in enumerate(prefixed) if estimator.count(text) > limit]
        isolated_set = set(isolated)
        regular = [i for i in range(len(texts)) if i not in isolated_set]
        size = self.settings.batch_size
        batches = [regular[k:k + size] for k in range(0, len(regular), size)] + [[i] for i in isolated]
        if texts:
            log_ai(f"Embedding {len(texts)} units with {self.settings.model} in {len(batches)} requests")
        oversize: list[int] = []
        for batch in batches:
            oversize.extend(self._send_batch(batch, prefixed, vectors, options))
        outcome = EmbeddingOutcome(vectors=[])
        if oversize:
            oversize.sort()
            if self.settings.oversize_policy == "error":
                raise EmbeddingContextError([labels[i] for i in oversize], self.profile.context_tokens)
            for i in oversize:
                vector, pieces = self._embed_split(
                    texts[i], prefix, estimator, lambda t: self._single(t, options), labels[i]
                )
                vectors[i] = vector
                message = (
                    f"Unit {labels[i]} exceeds the embedding context of {self.profile.context_tokens} "
                    f"tokens; it was embedded in {pieces} pieces and averaged (the text is not cut)."
                )
                outcome.warnings.append(message)
                outcome.split_positions.append(i)
                log_warning(message)
        outcome.vectors = [_checked(v) for v in vectors]
        _check_dimensions(outcome.vectors)
        return outcome

    def embed_query(self, query: str, estimator: TokenEstimator) -> list[float]:
        """Embed a query with the query prefix.

        Args:
            query: The query text.
            estimator: Token estimator used if the query must be split.

        Returns:
            The raw query vector.
        """
        options = self.request_options()
        prefix = self.profile.query_prefix
        log_ai(f"Embedding the query with {self.settings.model}")
        try:
            return _checked(self.client.embed_one(prefix + query, options))
        except ContextLengthError:
            if self.settings.oversize_policy == "error":
                raise _query_too_long(self.profile.context_tokens) from None
        vector, _pieces = self._embed_split(
            query, prefix, estimator, lambda t: _checked(self.client.embed_one(t, options)), "query"
        )
        return vector

    def embed_passages(self, texts: Sequence[str], estimator: TokenEstimator) -> list[list[float]]:
        """Embed long texts (whole sections) with the document prefix.

        Unlike units, a passage longer than the context is always embedded in
        pieces and averaged, whatever ``oversize_policy`` says, and without a
        warning: a passage is only a topic vector, never shown or kept.

        Args:
            texts: Passage texts, without prefix.
            estimator: Token estimator used to compare sizes with the context.

        Returns:
            One raw vector per text, in order.
        """
        prefix = self.profile.document_prefix
        prefixed = [prefix + text for text in texts]
        vectors: list[list[float] | None] = [None] * len(texts)
        options = self.request_options()
        limit = self.settings.isolate_ratio * self.profile.context_tokens
        long_ones = [i for i, text in enumerate(prefixed) if estimator.count(text) > limit]
        regular = [i for i in range(len(texts)) if i not in set(long_ones)]
        size = self.settings.batch_size
        if texts:
            log_ai(f"Embedding {len(texts)} passages with {self.settings.model}")
        oversize: list[int] = list(long_ones)
        for start in range(0, len(regular), size):
            oversize.extend(self._send_batch(regular[start:start + size], prefixed, vectors, options))
        for i in sorted(oversize):
            vectors[i], _pieces = self._embed_split(
                texts[i], prefix, estimator, lambda t: self._single(t, options), f"passage {i}"
            )
        result = [_checked(v) for v in vectors]
        _check_dimensions(result)
        return result

    def _single(self, text: str, options: dict[str, Any]) -> list[float]:
        result = self.client.embed_batch([text], options)
        if len(result) != 1:
            raise SkimError(f"The embedding client returned {len(result)} vectors for 1 text.")
        return _checked(result[0])

    def _send_batch(
        self,
        batch: list[int],
        prefixed: list[str],
        vectors: list[list[float] | None],
        options: dict[str, Any],
    ) -> list[int]:
        texts = [prefixed[i] for i in batch]
        try:
            result = self.client.embed_batch(texts, options)
        except ContextLengthError as exc:
            suspects = [batch[k] for k in exc.indices if 0 <= k < len(batch)] or list(batch)
            culprits: list[int] = []
            for i in suspects:
                try:
                    vectors[i] = self._single(prefixed[i], options)
                except ContextLengthError:
                    culprits.append(i)
            return culprits
        if len(result) != len(batch):
            raise SkimError(f"The embedding client returned {len(result)} vectors for {len(batch)} texts.")
        for i, vector in zip(batch, result):
            vectors[i] = _checked(vector)
        return []

    def _embed_split(
        self,
        text: str,
        prefix: str,
        estimator: TokenEstimator,
        embed: Callable[[str], list[float]],
        label: object,
    ) -> tuple[list[float], int]:
        target_tokens = max(1, self.profile.context_tokens // 2)
        target_chars = max(_MIN_CHUNK_CHARS, estimator.to_chars(target_tokens) - len(prefix))
        pieces: list[tuple[list[float], int]] = []
        for chunk in _chunk_text(text, target_chars):
            pieces.extend(self._embed_piece(chunk, prefix, embed, label, 0))
        dims = len(pieces[0][0])
        total = [0.0] * dims
        for vector, weight in pieces:
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            for k in range(dims):
                total[k] += weight * vector[k] / norm
        norm = math.sqrt(sum(x * x for x in total)) or 1.0
        return [x / norm for x in total], len(pieces)

    def _embed_piece(
        self,
        chunk: str,
        prefix: str,
        embed: Callable[[str], list[float]],
        label: object,
        depth: int,
    ) -> list[tuple[list[float], int]]:
        try:
            return [(embed(prefix + chunk), len(chunk))]
        except ContextLengthError:
            if depth >= _MAX_SPLIT_DEPTH or len(chunk) < 2 * _MIN_CHUNK_CHARS:
                if isinstance(label, int):
                    raise EmbeddingContextError([label], self.profile.context_tokens) from None
                raise _query_too_long(self.profile.context_tokens) from None
        left, right = _halve(chunk)
        return (self._embed_piece(left, prefix, embed, label, depth + 1)
                + self._embed_piece(right, prefix, embed, label, depth + 1))


def _query_too_long(context_tokens: int) -> ParameterError:
    return ParameterError(f"The query exceeds the embedding context of {context_tokens} tokens; shorten it.")


def _checked(vector: list[float] | None) -> list[float]:
    if not vector:
        raise SkimError("The embedding client returned an empty vector.")
    return [float(x) for x in vector]


def _check_dimensions(vectors: list[list[float]]) -> None:
    dims = {len(v) for v in vectors}
    if len(dims) > 1:
        raise SkimError(f"The embedding client returned vectors of different sizes: {sorted(dims)}.")


def _chunk_text(text: str, target_chars: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + target_chars)
        if end < len(text):
            cut = text.rfind(" ", start + target_chars // 2, end)
            if cut > start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks or [text]


def _halve(chunk: str) -> tuple[str, str]:
    middle = len(chunk) // 2
    cut = chunk.rfind(" ", 0, middle + 1)
    if cut <= 0:
        cut = middle
    return chunk[:cut].strip() or chunk[:middle], chunk[cut:].strip() or chunk[middle:]


# ── Sidecar cache ──────────────────────────────────────────────────────────────


def cache_path_for(document: str | Path) -> Path:
    """Return the sidecar cache path of a document: ``<name>.skim-embeddings.json``."""
    path = Path(document)
    return path.with_name(path.name + ".skim-embeddings.json")


@dataclass
class EmbeddingCacheFile:
    """Embeddings of one document, stored next to it.

    Attributes:
        key: Cache key from :meth:`Embedder.cache_key`; a different key means
            the file is stale.
        model: Model that produced the vectors, for humans reading the file.
        vectors: One vector per unit.
        warnings: Warnings produced when the vectors were computed.
        split_positions: Units embedded in pieces.
    """

    key: str = ""
    model: str = ""
    vectors: list[list[float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    split_positions: list[int] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> EmbeddingCacheFile | None:
        """Load a cache file; ``None`` when it is missing or unreadable.

        Args:
            path: Path of the cache file.

        Returns:
            The cache contents, or ``None``.
        """
        path = Path(path)
        if not path.is_file():
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            log_warning(f"Ignoring unreadable embedding cache {path}: {exc}")
            return None
        if not isinstance(data, dict):
            log_warning(f"Ignoring malformed embedding cache {path}")
            return None
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        unknown = sorted(set(data) - set(known))
        if unknown:
            log_warning(f"Ignoring unknown keys in {path}: {', '.join(unknown)}")
        return cls(**known)

    def save(self, path: str | Path) -> None:
        """Write the cache file.

        Args:
            path: Path of the cache file.
        """
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, ensure_ascii=False)
