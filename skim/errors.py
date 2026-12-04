"""Typed exceptions raised by the Skim core.

Every exception derives from :class:`SkimError`, so a caller can catch the whole
family at once. The entry points (CLI, MCP, GUI) turn them into readable
messages; the core never swallows them.
"""
from __future__ import annotations

__all__ = [
    "SkimError",
    "ConfigurationError",
    "BackendUnavailableError",
    "ParameterError",
    "BudgetTooSmallError",
    "EmbeddingContextError",
    "EmbeddingProviderError",
    "UnknownResultError",
]


class SkimError(Exception):
    """Base class of every error raised by Skim."""


class ConfigurationError(SkimError, ValueError):
    """A settings value is invalid (unknown policy, negative batch size, ...)."""


class BackendUnavailableError(ConfigurationError):
    """The requested vector implementation cannot be used.

    Raised when ``implementation`` is ``"numpy"`` but numpy is not installed.
    """


class ParameterError(SkimError, ValueError):
    """A call received invalid or contradictory parameters.

    Examples: more than one budget mode, ``query`` theme mode without a query,
    a ratio outside ``(0, 1]``.
    """


class BudgetTooSmallError(SkimError):
    """The mandatory parts of the output alone exceed the token ceiling.

    Headings, ``keep`` atomic blocks and the minimal cut markers can never be
    removed, so no selection fits under the requested ceiling.

    Attributes:
        min_tokens: The smallest estimated token count any result can reach;
            retrying with a ceiling at least this large succeeds.
        budget_tokens: The ceiling that was requested.
    """

    def __init__(self, min_tokens: int, budget_tokens: int) -> None:
        self.min_tokens = min_tokens
        self.budget_tokens = budget_tokens
        super().__init__(
            f"The budget of {budget_tokens} estimated tokens is below the minimum "
            f"reachable size of {min_tokens} tokens (headings, kept blocks and cut "
            f"markers). Retry with max_tokens >= {min_tokens} or a larger ratio."
        )


class EmbeddingContextError(SkimError):
    """Units are longer than the embedding model's context and splitting is off.

    Attributes:
        unit_ids: Identifiers of the units that did not fit.
    """

    def __init__(self, unit_ids: list[int], context_tokens: int) -> None:
        self.unit_ids = list(unit_ids)
        self.context_tokens = context_tokens
        ids = ", ".join(str(i) for i in self.unit_ids)
        super().__init__(
            f"Units {ids} exceed the embedding context of {context_tokens} tokens. "
            "Set embedding.oversize_policy to 'split' to embed them in pieces."
        )


class EmbeddingProviderError(SkimError):
    """The embedding provider failed: server unreachable, unknown model, timeout...

    Attributes:
        provider: Provider name.
        model: Embedding model.
        cause: The provider's own exception.
    """

    def __init__(self, provider: str, model: str, cause: BaseException) -> None:
        self.provider = provider
        self.model = model
        self.cause = cause
        detail = str(cause) or type(cause).__name__
        super().__init__(f"The embedding provider '{provider}' failed with model '{model}': {detail}")


class UnknownResultError(SkimError):
    """A result or cut-group identifier is unknown or has expired.

    The message tells the caller how to get the text again: run the condensation
    again, which returns a fresh result identifier.
    """
