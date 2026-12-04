"""Deterministic embedding client for tests: no network, no model.

A text's vector is the sum of one pseudo-random vector per word (derived from
a hash of the word), so texts that share words have a high cosine similarity
and identical texts have identical vectors. Explicit vectors can be assigned
to given texts. Known prefixes are stripped before computing the vector, and
every call is recorded with its texts and options. A character limit simulates
the model context: an over-long input makes the call fail with the client's
``ContextLengthError``, naming every input of the request like the real one.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from unified_ai_client import ContextLengthError

DIMENSIONS = 64
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def word_vector(word: str, dims: int = DIMENSIONS) -> list[float]:
    """Pseudo-random vector of a word, stable across runs."""
    digest = b""
    counter = 0
    while len(digest) < dims:
        digest += hashlib.sha256(f"{word}:{counter}".encode()).digest()
        counter += 1
    return [(byte - 127.5) / 127.5 for byte in digest[:dims]]


class FakeEmbeddingClient:
    """Embedding client recording every call.

    Args:
        explicit: Vectors for given texts (matched after prefix removal).
        max_chars: Inputs longer than this (prefix included) overflow.
        prefixes: Prefixes to strip before computing a vector.
        dims: Vector size.
        context: Context reported by ``context_length()``; ``None`` reports
            it as unknown.
    """

    def __init__(
        self,
        explicit: dict[str, list[float]] | None = None,
        max_chars: int | None = None,
        prefixes: tuple[str, ...] = (),
        dims: int = DIMENSIONS,
        context: int | None = None,
    ) -> None:
        self.explicit = dict(explicit or {})
        self.max_chars = max_chars
        self.prefixes = tuple(sorted(prefixes, key=len, reverse=True))
        # texts without an explicit vector get vectors of the same size as the explicit ones
        self.dims = len(next(iter(self.explicit.values()))) if self.explicit and dims == DIMENSIONS else dims
        self.context = context
        self.calls: list[tuple[str, list[str], dict[str, Any]]] = []
        self.spare_gpu_flags: list[bool] = []  # the spare_gpu argument of each call, in order

    def context_length(self) -> tuple[int | None, str]:
        """The configured context, or unknown."""
        return (self.context, "") if self.context else (None, "the fake does not report it")

    @property
    def call_count(self) -> int:
        """Number of calls received."""
        return len(self.calls)

    def texts_sent(self) -> list[str]:
        """Every text received, in call order."""
        return [text for _kind, texts, _opts in self.calls for text in texts]

    def vector(self, text: str) -> list[float]:
        """The vector this client returns for ``text`` (prefix included)."""
        for prefix in self.prefixes:
            if prefix and text.startswith(prefix):
                text = text[len(prefix):]
                break
        if text in self.explicit:
            return list(self.explicit[text])
        total = [0.0] * self.dims
        for word in _WORD_RE.findall(text.lower()):
            for k, value in enumerate(word_vector(word, self.dims)):
                total[k] += value
        if not any(total):
            total[0] = 1.0
        return total

    def _overflow(self, texts: list[str]) -> bool:
        return self.max_chars is not None and any(len(t) > self.max_chars for t in texts)

    def embed_batch(
        self, texts: list[str], extra_options: dict[str, Any], *, spare_gpu: bool = False,
    ) -> list[list[float]]:
        """Embed several texts, failing like Ollama when one is too long."""
        self.calls.append(("batch", list(texts), dict(extra_options)))
        self.spare_gpu_flags.append(spare_gpu)
        if self._overflow(texts):
            raise ContextLengthError(
                "http://fake/api/embed", 400, "the input length exceeds the context length",
                indices=tuple(range(len(texts))),
            )
        return [self.vector(t) for t in texts]

    def embed_one(self, text: str, extra_options: dict[str, Any], *, spare_gpu: bool = False) -> list[float]:
        """Embed one text."""
        self.calls.append(("one", [text], dict(extra_options)))
        self.spare_gpu_flags.append(spare_gpu)
        if self._overflow([text]):
            raise ContextLengthError(
                "http://fake/api/embed", 400, "the input length exceeds the context length", indices=(0,)
            )
        return self.vector(text)
