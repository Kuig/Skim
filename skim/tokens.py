"""Approximate token estimate.

Skim never runs a tokenizer: a token count is the number of characters
divided by a per-language average (``languages.<code>.token_chars``), rounded
up. Every token figure in a result (units, groups, budget, report) comes from
this one estimator, so the figures are consistent with each other even though
each of them is only an approximation of what a real tokenizer would count.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["TokenEstimator"]


@dataclass(frozen=True)
class TokenEstimator:
    """Characters-per-token estimator.

    Attributes:
        chars_per_token: Average characters per token, positive.
    """

    chars_per_token: float

    def count(self, text: str) -> int:
        """Estimate the tokens of a text."""
        return self.from_chars(len(text))

    def from_chars(self, chars: int) -> int:
        """Estimate the tokens of a text of ``chars`` characters."""
        if chars <= 0:
            return 0
        return math.ceil(chars / self.chars_per_token - 1e-9)

    def to_chars(self, tokens: int) -> int:
        """Largest character count whose estimate does not exceed ``tokens``."""
        if tokens <= 0:
            return 0
        return math.floor(tokens * self.chars_per_token + 1e-9)

    def describe(self) -> str:
        """Human-readable description of the estimate, for reports."""
        return f"approximate: characters / {self.chars_per_token:g}, rounded up"
