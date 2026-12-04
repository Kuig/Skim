"""Embedding requests: prefixes, batching, context overflow, sidecar cache.

All vectors come from UnifiedAiClient (``get_embeddings()`` for units, one call
per batch, and ``get_embedding()`` for the query). The texts sent carry the
model's document or query prefix, written here because the client adds none.

For Ollama every request carries ``truncate: False``, the configured
``keep_alive`` and the model context as ``context_size`` (sent as ``num_ctx``)
and as ``num_batch`` (Ollama embeds each input in one batch, so an input
longer than ``num_batch`` is refused whatever ``num_ctx`` says). These travel
with each call and are never registered provider-wide, so a chat model used by
the same process keeps its own options. With ``spare_gpu`` each call also asks
the client to leave the GPU to the models already on it: an instance this
process loaded is reused with the options above; one another process loaded
is used as it is (its own context and batch size win, and a smaller one only
means more inputs are split); and a model that is not loaded goes to the CPU
while another model holds GPU memory. Other providers receive neither model options nor
``spare_gpu``.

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
say (see :meth:`~skim.settings.EmbeddingSettings.effective_profile`).

Any failure of the provider other than a context overflow (server down,
unknown model, timeout) is raised as
:class:`~skim.errors.EmbeddingProviderError`, so callers catch one family.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

from unified_ai_client import ContextLengthError

from skim.errors import EmbeddingContextError, EmbeddingProviderError, ParameterError, SkimError
from skim.logger import log_ai, log_warning
from skim.serialization import known_fields, sidecar_path
from skim.settings import EmbeddingSettings, ModelProfile
from skim.tokens import TokenEstimator
from skim.vector_ops import weighted_direction

__all__ = [
    "EmbeddingClient",
    "UacEmbeddingClient",
    "Embedder",
    "EmbeddingOutcome",
    "EmbeddingCacheFile",
    "apply_to_client",
    "cache_path_for",
    "listed_name",
]

_T = TypeVar("_T")

_MAX_SPLIT_DEPTH = 8
_MIN_CHUNK_CHARS = 16


class EmbeddingClient(Protocol):
    """The calls Skim needs from a provider; implemented over UnifiedAiClient."""

    def embed_batch(
        self, texts: list[str], extra_options: dict[str, Any], *, spare_gpu: bool = False,
    ) -> list[list[float]]:
        """Embed several texts in one request, returning vectors in order."""
        ...

    def embed_one(self, text: str, extra_options: dict[str, Any], *, spare_gpu: bool = False) -> list[float]:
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

    def embed_batch(
        self, texts: list[str], extra_options: dict[str, Any], *, spare_gpu: bool = False,
    ) -> list[list[float]]:
        """Embed ``texts`` with one ``get_embeddings()`` call."""
        from unified_ai_client import get_embeddings

        return get_embeddings(self.provider, self.model, texts, extra_options=extra_options or None,
                              spare_gpu=spare_gpu)

    def embed_one(self, text: str, extra_options: dict[str, Any], *, spare_gpu: bool = False) -> list[float]:
        """Embed ``text`` with ``get_embedding()``."""
        from unified_ai_client import get_embedding

        return get_embedding(self.provider, self.model, text, extra_options=extra_options or None,
                             spare_gpu=spare_gpu)

    def context_length(self) -> tuple[int | None, str]:
        """Look the model up with ``list_models()`` (see :func:`listed_name`)."""
        from unified_ai_client import list_models

        try:
            models = list_models(self.provider)
        except Exception as exc:  # any failure only means the context stays unknown
            return None, f"the models of '{self.provider}' could not be listed: {exc or type(exc).__name__}"
        contexts = {info.id: info.context_length for info in models}
        name = listed_name(contexts, self.model)
        if name is None:
            return None, f"'{self.provider}' does not list it"
        if contexts[name]:
            return contexts[name], ""
        return None, f"'{self.provider}' does not report its context"


def listed_name(available: Iterable[str], model: str) -> str | None:
    """The name under which a provider lists a model: the name itself, else ``<name>:latest``; ``None`` if absent."""
    names = set(available)
    for candidate in (model, f"{model}:latest"):
        if candidate in names:
            return candidate
    return None


_applied: tuple[Any, ...] | None = None


def apply_to_client(settings: EmbeddingSettings) -> None:
    """Register the provider endpoint and timeout with UnifiedAiClient.

    Only ``url`` and ``timeout`` are registered, and only when set: they are
    provider-wide, and leaving them unset keeps whatever the host process
    registered. Model options (``keep_alive``, ``num_ctx``, ``spare_gpu``) are
    never registered, because the client would also apply them to chat models;
    they travel with each embedding request instead. Registration happens at most
    once per distinct value.

    Args:
        settings: The embedding settings in force.
    """
    global _applied
    current = (settings.provider, settings.url, settings.timeout)
    if current == _applied:
        return
    options: dict[str, Any] = {}
    if settings.url is not None:
        options["url"] = settings.url
    if settings.timeout is not None:
        options["timeout"] = settings.timeout
    if options:
        from unified_ai_client import configure_provider

        configure_provider(settings.provider, **options)
    _applied = current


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
        client: The client to call; defaults to UnifiedAiClient, with the
            settings' endpoint and timeout registered (:func:`apply_to_client`).
    """

    def __init__(self, settings: EmbeddingSettings, client: EmbeddingClient | None = None) -> None:
        self.settings = settings
        if client is None:
            apply_to_client(settings)
            client = UacEmbeddingClient(settings.provider, settings.model)
        self.client: EmbeddingClient = client
        _profile, found = settings.profile()
        reported, reason = (None, "") if found else self.client.context_length()
        self.reported_context: int | None = reported
        self.profile: ModelProfile
        self.profile, self._profile_note = settings.effective_profile(None, reported, reason)

    @property
    def profile_found(self) -> bool:
        """Whether the model has a profile in the settings."""
        return self._profile_note is None

    def profile_warning(self) -> str | None:
        """Report line for a model without a profile, ``None`` when it has one."""
        return self._profile_note

    @property
    def spare_gpu(self) -> bool:
        """Whether requests ask to spare the GPU: the setting for Ollama, never for other providers."""
        return self.settings.provider == "ollama" and self.settings.spare_gpu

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
        context = self.profile.context_tokens
        vectors, oversize = self._embed_all(texts, estimator, "units", isolate_long=True)
        if oversize and self.settings.oversize_policy == "error":
            raise EmbeddingContextError([labels[i] for i in oversize], context)
        outcome = EmbeddingOutcome(vectors=[])
        for i in oversize:
            label = labels[i]
            vectors[i], pieces = self._embed_split(
                texts[i], self.profile.document_prefix, estimator, self._single,
                lambda label=label: EmbeddingContextError([label], context),
            )
            message = (f"Unit {label} exceeds the embedding context of {context} tokens; it was embedded "
                       f"in {pieces} pieces and averaged (the text is not cut).")
            outcome.warnings.append(message)
            outcome.split_positions.append(i)
            log_warning(message)
        outcome.vectors = _complete(vectors)
        return outcome

    def embed_query(self, query: str, estimator: TokenEstimator) -> list[float]:
        """Embed a query with the query prefix.

        Args:
            query: The query text.
            estimator: Token estimator used if the query must be split.

        Returns:
            The raw query vector.
        """
        prefix = self.profile.query_prefix
        log_ai(f"Embedding the query with {self.settings.model}")
        try:
            return self._one(prefix + query)
        except ContextLengthError:
            if self.settings.oversize_policy == "error":
                raise _query_too_long(self.profile.context_tokens) from None
        vector, _pieces = self._embed_split(
            query, prefix, estimator, self._one, lambda: _query_too_long(self.profile.context_tokens)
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
        context = self.profile.context_tokens
        vectors, oversize = self._embed_all(texts, estimator, "passages", isolate_long=False)
        for i in oversize:
            vectors[i], _pieces = self._embed_split(
                texts[i], self.profile.document_prefix, estimator, self._single,
                lambda: SkimError(f"A section text cannot be embedded within the embedding context of {context} "
                                  "tokens, even in small pieces."),
            )
        return _complete(vectors)

    def _embed_all(
        self, texts: Sequence[str], estimator: TokenEstimator, noun: str, *, isolate_long: bool,
    ) -> tuple[list[list[float] | None], list[int]]:
        """Embed texts with the document prefix in batches of ``batch_size``.

        Texts longer than ``isolate_ratio`` of the context are sent alone when
        ``isolate_long``, or left out for the caller to split otherwise.

        Returns:
            The vectors (``None`` where a text did not fit), and the positions
            of the texts that did not fit, in order.
        """
        prefixed = [self.profile.document_prefix + text for text in texts]
        vectors: list[list[float] | None] = [None] * len(texts)
        options = self.request_options()
        limit = self.settings.isolate_ratio * self.profile.context_tokens
        long_ones = [i for i, text in enumerate(prefixed) if estimator.count(text) > limit]
        long_set = set(long_ones)
        regular = [i for i in range(len(texts)) if i not in long_set]
        size = self.settings.batch_size
        batches = [regular[k:k + size] for k in range(0, len(regular), size)]
        oversize: list[int] = []
        if isolate_long:
            batches += [[i] for i in long_ones]
        else:
            oversize.extend(long_ones)
        if texts:
            log_ai(f"Embedding {len(texts)} {noun} with {self.settings.model} in {len(batches)} requests")
        for batch in batches:
            oversize.extend(self._send_batch(batch, prefixed, vectors, options))
        return vectors, sorted(oversize)

    def _request(self, call: Callable[[], _T]) -> _T:
        """Run one client call; failures other than a context overflow become :class:`EmbeddingProviderError`."""
        try:
            return call()
        except (SkimError, ContextLengthError):
            raise
        except Exception as exc:
            raise EmbeddingProviderError(self.settings.provider, self.settings.model, exc) from exc

    def _one(self, text: str) -> list[float]:
        options = self.request_options()
        return _checked(self._request(lambda: self.client.embed_one(text, options, spare_gpu=self.spare_gpu)))

    def _single(self, text: str) -> list[float]:
        options = self.request_options()
        result = self._request(lambda: self.client.embed_batch([text], options, spare_gpu=self.spare_gpu))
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
            result = self._request(lambda: self.client.embed_batch(texts, options, spare_gpu=self.spare_gpu))
        except ContextLengthError as exc:
            suspects = [batch[k] for k in exc.indices if 0 <= k < len(batch)] or list(batch)
            culprits: list[int] = []
            for i in suspects:
                try:
                    vectors[i] = self._single(prefixed[i])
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
        too_long: Callable[[], SkimError],
    ) -> tuple[list[float], int]:
        """Embed ``text`` in chunks of about half the context; the length-weighted mean direction.

        ``too_long`` builds the error raised when a chunk still overflows
        after halving it as far as allowed.
        """
        target_tokens = max(1, self.profile.context_tokens // 2)
        target_chars = max(_MIN_CHUNK_CHARS, estimator.to_chars(target_tokens) - len(prefix))
        pieces: list[tuple[list[float], int]] = []
        for chunk in _chunk_text(text, target_chars):
            pieces.extend(self._embed_piece(chunk, prefix, embed, too_long, 0))
        vector = weighted_direction([v for v, _ in pieces], [w for _, w in pieces], normalize_each=True)
        return vector, len(pieces)

    def _embed_piece(
        self,
        chunk: str,
        prefix: str,
        embed: Callable[[str], list[float]],
        too_long: Callable[[], SkimError],
        depth: int,
    ) -> list[tuple[list[float], int]]:
        try:
            return [(embed(prefix + chunk), len(chunk))]
        except ContextLengthError:
            if depth >= _MAX_SPLIT_DEPTH or len(chunk) < 2 * _MIN_CHUNK_CHARS:
                raise too_long() from None
        left, right = _halve(chunk)
        return (self._embed_piece(left, prefix, embed, too_long, depth + 1)
                + self._embed_piece(right, prefix, embed, too_long, depth + 1))


def _query_too_long(context_tokens: int) -> ParameterError:
    return ParameterError(f"The query exceeds the embedding context of {context_tokens} tokens; shorten it.")


def _checked(vector: list[float] | None) -> list[float]:
    if not vector:
        raise SkimError("The embedding client returned an empty vector.")
    return [float(x) for x in vector]


def _complete(vectors: list[list[float] | None]) -> list[list[float]]:
    """The vectors, all present and of one size."""
    result = [_checked(v) for v in vectors]
    dims = {len(v) for v in result}
    if len(dims) > 1:
        raise SkimError(f"The embedding client returned vectors of different sizes: {sorted(dims)}.")
    return result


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
    return sidecar_path(document, "embeddings")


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
        return cls(**known_fields(cls, data, str(path)))

    def save(self, path: str | Path) -> None:
        """Write the cache file.

        Args:
            path: Path of the cache file.
        """
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, ensure_ascii=False)
