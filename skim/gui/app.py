"""Skim GUI: explore a document, its scores and the condensation.

Run with ``skim gui [document] [--config path]``. Computing the embeddings is
the only expensive step and starts only from the "Analyse" button; every other
control re-runs the selection on the same analysis without new embeddings
(a new query costs one embedding).
"""
from __future__ import annotations

import argparse
import sys

import streamlit as st

from skim import logger
from skim.analysis import AnalysisData, prepare_analysis
from skim.api import condense, load_source
from skim.errors import BudgetTooSmallError, SkimError
from skim.gui.document_view import document_view
from skim.gui.file_dialog import pick_document
from skim.gui.parameter_help import HELP, TAU_OFF_NOTE, policy_help
from skim.gui.view_model import HEAT_COLORS, HEATMAP_MODES, build_segments, unit_details
from skim.models import ATOMIC_KINDS, ATOMIC_POLICIES, BudgetSpec, SelectionParams, SkimResult
from skim.settings import SkimSettings
from skim.store import ResultStore

logger.set_backend("streamlit")
try:
    from unified_ai_client import silence_sdks

    silence_sdks()
except ImportError:
    pass

TAU_CHOICES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
VIEW_KEY = "document_view"


def _cli_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input")
    parser.add_argument("--config")
    known, _unknown = parser.parse_known_args(sys.argv[1:])
    return known


@st.cache_resource(max_entries=4)
def _load_settings(config: str | None) -> SkimSettings:
    return SkimSettings.load(config)


def _init_state(arguments: argparse.Namespace) -> None:
    st.session_state.setdefault("source_path", arguments.input or "")
    st.session_state.setdefault("analysis", None)
    st.session_state.setdefault("analysis_error", None)
    st.session_state.setdefault("applied_query", "")
    st.session_state.setdefault("expanded", [])
    st.session_state.setdefault("selected", [])
    st.session_state.setdefault("store", ResultStore())
    st.session_state.setdefault("result_key", None)
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("result_error", None)


def _browse() -> None:
    chosen = pick_document()
    if chosen:
        st.session_state["source_path"] = chosen


def _analyse(settings: SkimSettings) -> None:
    upload = st.session_state.get("upload")
    try:
        if upload is not None:
            text, path = upload.getvalue().decode("utf-8"), None
            fmt = "text" if upload.name.lower().endswith(".txt") else "markdown"
        else:
            text, path = load_source(path=st.session_state["source_path"].strip())
            fmt = None
        with st.spinner("Computing embeddings..."):
            analysis = prepare_analysis(text, settings, input_format=fmt, source_path=path)
    except (SkimError, OSError, UnicodeDecodeError) as exc:
        st.session_state["analysis_error"] = f"{type(exc).__name__}: {exc}"
        return
    st.session_state.update(analysis=analysis, analysis_error=None, expanded=[], selected=[],
                            result_key=None, result=None, result_error=None)


def _on_unit_click() -> None:
    state = st.session_state.get(VIEW_KEY)
    unit = getattr(state, "unit_click", None) if state is not None else None
    if unit is None:
        return
    selected = [u for u in st.session_state["selected"] if u != unit]
    if len(selected) == len(st.session_state["selected"]):
        selected = (selected + [unit])[-2:]
    st.session_state["selected"] = selected


def _on_marker_click() -> None:
    state = st.session_state.get(VIEW_KEY)
    group = getattr(state, "marker_click", None) if state is not None else None
    if group is None:
        return
    expanded = list(st.session_state["expanded"])
    if group in expanded:
        expanded.remove(group)
    else:
        expanded.append(group)
    st.session_state["expanded"] = expanded


def _sidebar(settings: SkimSettings) -> SelectionParams:
    with st.sidebar:
        st.header("Document")
        row = st.columns([4, 1], vertical_alignment="bottom")
        row[0].text_input("Path", key="source_path", help=HELP["source_path"])
        row[1].button("Browse", icon=":material/folder_open:", key="browse", help="Choose a file", on_click=_browse)
        st.file_uploader("Or upload a file", type=["md", "markdown", "txt"], key="upload",
                         help=HELP["upload"])
        st.button("Analyse", type="primary", key="analyse", on_click=_analyse, args=(settings,), width="stretch",
                  help=HELP["analyse"])
        st.caption(f"Model: {settings.embedding.model} on {settings.embedding.device}")

        st.header("Selection")
        defaults = settings.selection
        theme = st.segmented_control("Theme", ["auto", "document", "section", "query", "mixed"],
                                     default=defaults.theme_mode or "auto", key="theme_mode",
                                     help=HELP["theme_mode"])
        with st.form("query_form", border=False):
            query = st.text_input("Query", key="query_input", help=HELP["query_input"])
            if st.form_submit_button("Apply query", help=HELP["apply_query"]):
                st.session_state["applied_query"] = query
        gamma, centroid = defaults.gamma, defaults.mixed_centroid
        if theme == "mixed":
            gamma = st.slider("Query weight (γ)", 0.0, 1.0, defaults.gamma, 0.05, key="gamma",
                              help=HELP["gamma"])
            centroid = st.segmented_control("Blended centroid", ["document", "section"],
                                            default=defaults.mixed_centroid, key="mixed_centroid",
                                            help=HELP["mixed_centroid"])
        tau = None
        if st.toggle("Topic weighting (τ)", value=defaults.tau is not None, key="use_tau",
                     help=HELP["use_tau"]):
            start = defaults.tau if defaults.tau in TAU_CHOICES else 0.5
            tau = st.select_slider("τ (smaller = more focused)", TAU_CHOICES, value=start, key="tau",
                                   help=HELP["tau"])
        if tau is None and (st.session_state["applied_query"].strip() or theme in ("section", "query", "mixed")):
            st.caption(TAU_OFF_NOTE)
        budget = _budget_controls(defaults.budget)
        with st.expander("More parameters"):
            cost = st.slider("Cost exponent (r)", 0.0, 3.0, defaults.cost_exponent, 0.1, key="cost_exponent",
                             help=HELP["cost_exponent"])
            penalty = st.slider("Dependency penalty (p)", 0.0, 1.0, defaults.dependency_penalty, 0.05,
                                key="dependency_penalty", help=HELP["dependency_penalty"])
            lexical = st.slider("Lexical weight", 0.0, 2.0, defaults.lexical_weight, 0.1, key="lexical_weight",
                                help=HELP["lexical_weight"])
            normalization = st.segmented_control("Adherence normalisation", ["zscore", "rank"],
                                                 default=defaults.relevance_normalization, key="normalization",
                                                 help=HELP["normalization"])
            policies = {kind: st.selectbox(f"Policy: {kind.replace('_', ' ')}", ATOMIC_POLICIES,
                                           index=ATOMIC_POLICIES.index(defaults.atomic_policies.get(kind, "select")),
                                           key=f"policy_{kind}", help=policy_help(kind))
                        for kind in ATOMIC_KINDS}
    return SelectionParams(
        theme_mode=None if theme in (None, "auto") else theme,
        mixed_centroid=centroid or "document",
        gamma=gamma,
        tau=tau,
        budget=budget,
        cost_exponent=cost,
        dependency_penalty=penalty,
        lexical_weight=lexical,
        relevance_normalization=normalization or "zscore",
        atomic_policies=policies,
    )


def _budget_controls(default: BudgetSpec) -> BudgetSpec:
    mode = st.segmented_control("Budget", ["min_coverage", "ratio", "max_tokens"],
                                default=default.mode or "min_coverage", key="budget_mode",
                                help=HELP["budget_mode"]) or "min_coverage"
    if mode == "max_tokens":
        value = st.number_input("Max tokens", min_value=1, value=int(default.max_tokens or 1000), step=50,
                                key="budget_tokens", help=HELP["budget_tokens"])
        return BudgetSpec(max_tokens=int(value))
    start = float(default.value) if default.mode == mode and default.value else (0.9 if mode == "min_coverage" else 0.5)
    value = st.slider("Coverage target" if mode == "min_coverage" else "Ratio", 0.05, 1.0, start, 0.05,
                      key=f"budget_{mode}", help=HELP[f"budget_{mode}"])
    return BudgetSpec(**{mode: float(value)})


def _result(analysis: AnalysisData, params: SelectionParams, settings: SkimSettings) -> None:
    query = st.session_state["applied_query"].strip() or None
    key = (id(analysis), repr(params), query)
    if st.session_state["result_key"] == key:
        return
    logger.set_backend("silent")
    try:
        result = condense(params=params, query=query, settings=settings, analysis=analysis,
                          store=st.session_state["store"])
        st.session_state.update(result=result, result_error=None)
    except BudgetTooSmallError as exc:
        st.session_state.update(result=None, result_error=f"{exc}")
    except SkimError as exc:
        st.session_state.update(result=None, result_error=f"{type(exc).__name__}: {exc}")
    finally:
        logger.set_backend("streamlit")
    st.session_state.update(result_key=key, expanded=[])


def _report(result: SkimResult) -> None:
    report = result.report
    with st.container(border=True):
        cols = st.columns(5)
        cols[0].metric("Original", f"~{report.original_tokens} tok")
        cols[1].metric("Result", f"~{report.result_tokens} tok")
        cols[2].metric("Ratio", f"{report.ratio:.2f}")
        cols[3].metric("Coverage", f"{report.coverage:.2f}")
        cols[4].metric("Cut groups", len(result.groups))
        budget = f"{report.budget_mode} = {report.budget_value:g}"
        if report.budget_tokens is not None:
            budget += f" (ceiling {report.budget_tokens} tok)"
        st.caption(
            f"Budget {budget} · theme {report.theme_mode} · {report.model} on {report.device} · "
            f"{report.implementation} · language {report.language} · tokens {report.token_estimate}"
        )
        for warning in report.warnings:
            st.warning(warning, icon=":material/info:")


def _selection_panel(analysis: AnalysisData, result: SkimResult) -> None:
    text = analysis.document.text
    st.subheader("Selected units")
    selected = st.session_state["selected"]
    if not selected:
        st.caption("Click a unit in the document to inspect it; click a second one to compare them.")
        return
    for unit_id in selected:
        details = unit_details(text, result, unit_id)
        record = details.record
        with st.container(border=True):
            status = "kept" if record.kept else f"cut (group #{record.group_id})"
            st.markdown(f"**#{record.id}** · {record.kind.replace('_', ' ')} · {status}")
            st.text(details.text)
            st.caption(f"coverage {record.coverage:.3f} · adherence {record.relevance:.2f} · "
                       f"combined {record.combined:.3f} · rank {record.rank} · weight {record.weight:.2f}")
            if not record.kept:
                if details.covered_by is None:
                    st.caption("Nothing kept in its section represents it (residual 1).")
                else:
                    st.caption(f"Best covered by #{record.covered_by} (similarity {details.covered_similarity:.2f}):")
                    st.text(details.covered_by)
    if len(selected) == 2:
        st.metric("Similarity of the two units", f"{analysis.similarity(selected[0], selected[1]):.3f}")
    st.button("Clear selection", key="clear_selection", on_click=lambda: st.session_state.update(selected=[]))


st.set_page_config(page_title="Skim", layout="wide")
arguments = _cli_arguments()
_init_state(arguments)
settings = _load_settings(arguments.config)

st.title("Skim")
params = _sidebar(settings)

analysis = st.session_state["analysis"]
if st.session_state["analysis_error"]:
    st.error(st.session_state["analysis_error"])
if analysis is None:
    st.info("Choose a document in the sidebar and press Analyse.")
    st.stop()

_result(analysis, params, settings)
result = st.session_state["result"]
if result is None:
    st.error(st.session_state["result_error"] or "No result.")
    st.stop()

_report(result)

controls = st.columns([1, 2, 1, 1, 1], vertical_alignment="bottom")
heatmap_on = controls[0].toggle("Heatmap", value=True, key="heatmap_on", help=HELP["heatmap_on"])
mode = controls[1].segmented_control("Heatmap mode", HEATMAP_MODES, default="coverage", key="heatmap_mode",
                                    help=HELP["heatmap_mode"]) or "coverage"
weighted = controls[2].toggle("Weighted residual", key="weighted_residual", disabled=mode != "residual",
                              help=HELP["weighted_residual"])
condensed = controls[3].toggle("Condensed view", value=False, key="condensed", help=HELP["condensed"])
controls[4].button("Collapse all", key="collapse_all", disabled=not st.session_state["expanded"],
                   help=HELP["collapse_all"],
                   on_click=lambda: st.session_state.update(expanded=[]))

left, right = st.columns([3, 1])
with left:
    segments = build_segments(
        analysis.document.text, analysis.document.spans, result,
        heatmap=mode if heatmap_on else None, condensed=condensed,
        expanded=st.session_state["expanded"], selected=st.session_state["selected"],
        weighted_residual=weighted,
    )
    document_view(segments, HEAT_COLORS[mode], key=VIEW_KEY,
                  on_unit_click=_on_unit_click, on_marker_click=_on_marker_click)
    if heatmap_on:
        st.caption({
            "coverage": "Darker: larger contribution to the weighted coverage when picked.",
            "relevance": "Darker: closer to the topic (document, section or query).",
            "combined": "Darker: picked earlier by the selection.",
            "residual": "Darker: cut text that the kept text represents poorly. Kept text is neutral.",
        }[mode])
with right:
    _selection_panel(analysis, result)
