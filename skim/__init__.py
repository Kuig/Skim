"""Skim: extractive text condensation driven by embeddings.

Skim keeps a subset of the original sentences, list items and blocks, chosen
to cover the document (or a query) as well as possible, and replaces each run
of cut units with a marker that can be expanded back to the original text.
"""
from __future__ import annotations

import sys

# UTF-8 console: the same stream objects are reconfigured in place, so nothing the host process
# already wrote is lost and references to sys.stdout taken earlier stay valid.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8", errors="replace")

from skim.analysis import AnalysisData, prepare_analysis
from skim.api import AnalysisCache, analyze, build_params, condense, expand, render_partial
from skim.errors import (
    BackendUnavailableError,
    BudgetTooSmallError,
    ConfigurationError,
    EmbeddingContextError,
    EmbeddingProviderError,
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
from skim.store import ResultStore

__all__ = [
    "condense",
    "analyze",
    "expand",
    "render_partial",
    "prepare_analysis",
    "build_params",
    "AnalysisCache",
    "AnalysisData",
    "ResultStore",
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
    "EmbeddingProviderError",
    "UnknownResultError",
]
