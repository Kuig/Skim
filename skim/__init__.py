"""Skim: extractive text condensation driven by embeddings.

Skim keeps a subset of the original sentences, list items and blocks, chosen
to cover the document (or a query) as well as possible, and replaces each run
of cut units with a marker that can be expanded back to the original text.
"""
from __future__ import annotations

import io
import sys

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
if sys.stderr and sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

from skim.errors import (
    BackendUnavailableError,
    BudgetTooSmallError,
    ConfigurationError,
    EmbeddingContextError,
    ParameterError,
    SkimError,
    UnknownResultError,
)
from skim.models import (
    AnalyzeResult,
    BudgetSpec,
    CutGroup,
    ParsedDocument,
    Report,
    SectionRecord,
    SelectionParams,
    SkimResult,
    UnitRecord,
)
from skim.settings import SkimSettings

__all__ = [
    "SkimSettings",
    "SelectionParams",
    "BudgetSpec",
    "SkimResult",
    "AnalyzeResult",
    "UnitRecord",
    "CutGroup",
    "SectionRecord",
    "Report",
    "ParsedDocument",
    "SkimError",
    "ConfigurationError",
    "BackendUnavailableError",
    "ParameterError",
    "BudgetTooSmallError",
    "EmbeddingContextError",
    "UnknownResultError",
]
