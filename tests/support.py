"""Shared helpers for the test suite."""
from __future__ import annotations

import contextlib
from unittest import mock

from skim.language import resolve_language
from skim.markdown_parser import parse_document
from skim.models import ParsedDocument
from skim.settings import SkimSettings
from skim.scoring import Focus
from skim.tokens import TokenEstimator

UNIFORM = Focus("document", None, "zscore")
"""A focus with uniform weights: pure coverage, for tests of the selection mechanics."""


def parse(text: str, language: str = "en", input_format: str = "markdown", split_list_items: bool = True) -> ParsedDocument:
    """Parse ``text`` with the default resources of ``language``."""
    settings = SkimSettings()
    resources = resolve_language(language, settings.languages)
    estimator = TokenEstimator(resources.token_chars)
    return parse_document(
        text, resources, estimator, input_format=input_format, split_list_items=split_list_items
    )


def unit_texts(doc: ParsedDocument) -> list[str]:
    """Original slices of every unit, in order."""
    return [doc.unit_text(u.id) for u in doc.units]


def assert_tiling(case: object, doc: ParsedDocument) -> None:
    """Assert that the spans of ``doc`` cover its text exactly, in order."""
    pos = 0
    for span in doc.spans:
        case.assertEqual(span.start, pos, f"gap or overlap at {pos}: {span}")
        case.assertGreater(span.end, span.start)
        pos = span.end
    case.assertEqual(pos, len(doc.text))
    case.assertEqual("".join(doc.text[s.start:s.end] for s in doc.spans), doc.text)


def backends() -> list[str]:
    """Implementations to run every backend-sensitive test with."""
    from skim.vector_ops import numpy_available

    return ["python", "numpy"] if numpy_available() else ["python"]


def make_settings(implementation: str = "python", **sections: dict) -> SkimSettings:
    """Default settings with some sections overridden, e.g. ``segmentation={...}``."""
    data: dict = {"implementation": implementation}
    data.update(sections)
    return SkimSettings.from_dict(data)


def analyze_text(text: str, client: object | None = None, implementation: str = "python", **kwargs: object):
    """Run ``prepare_analysis`` with a fake client (created when not given)."""
    from fake_embedder import FakeEmbeddingClient
    from skim.analysis import prepare_analysis

    settings = kwargs.pop("settings", None) or make_settings(implementation)
    return prepare_analysis(text, settings, client=client or FakeEmbeddingClient(), **kwargs)


def topic_vector(topic: int, variant: int = 0, dims: int = 8, spread: float = 0.05) -> list[float]:
    """A vector close to axis ``topic``; ``variant`` adds a small distinct offset."""
    vector = [0.0] * dims
    vector[topic] = 1.0
    if variant:
        vector[(topic + variant) % dims] += spread * variant
    return vector


def with_focus(focus=None, query: str | None = None):
    """Context that makes the scores use ``focus`` for a call with or without ``query``.

    ``None`` keeps the built-in focus. Tests of the selection mechanics use
    :data:`UNIFORM` (every weight 1) so that their expectations do not depend
    on the topic weights.
    """
    from skim import scoring

    if focus is None:
        return contextlib.nullcontext()
    name = "QUERY_FOCUS" if query and query.strip() else "TEXT_FOCUS"
    return mock.patch.object(scoring, name, focus)


def scores_for(analysis, params, query: str | None = None, focus=None):
    """``compute_scores`` under ``focus`` (see :func:`with_focus`)."""
    from skim.scoring import compute_scores

    with with_focus(focus, query):
        return compute_scores(analysis, params, query)


def run_selection(text: str, params=None, query: str | None = None, explicit: dict | None = None,
                  implementation: str = "python", settings=None, budget=None, client=None, focus=None):
    """Analyse ``text`` and run the selection; returns ``(analysis, scores, layout, outcome)``.

    A length budget is resolved as :func:`skim.api.condense` does; ``focus``
    replaces the built-in focus of the call (see :func:`with_focus`).
    """
    from fake_embedder import FakeEmbeddingClient
    from skim.layout import Layout, choose_marker_style
    from skim.models import SelectionParams
    from skim.selection import select

    params = params or SelectionParams()
    settings = settings or make_settings(implementation)
    analysis = analyze_text(text, client=client or FakeEmbeddingClient(explicit=explicit),
                            implementation=implementation, settings=settings)
    params.validate()
    scores = scores_for(analysis, params, query, focus)
    real = [analysis.real_section_of(i) for i in range(len(analysis.document.units))]
    layout = Layout(analysis.document, analysis.estimator, real, choose_marker_style(text))
    resolved = settings.resolve_budget(budget or params.budget, analysis.model, bool(query and query.strip()))
    outcome = select(analysis, scores, params, layout, resolved)
    return analysis, scores, layout, outcome
