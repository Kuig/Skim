"""Skim GUI: explore a document, its scores and the condensation.

Run with ``skim gui [document] [--config path]``. Computing the embeddings is
the only expensive step and starts only from the "Analyse" button; every other
control re-runs the selection on the same analysis without new embeddings
(a new query costs one embedding).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import streamlit as st

from skim import logger
from skim.analysis import AnalysisData, prepare_analysis
from skim.api import condense, load_source
from skim.embedding import apply_to_client, listed_name
from skim.errors import BudgetTooSmallError, SkimError
from skim.gui.document_view import document_view
from skim.gui.file_dialog import pick_document
from skim.gui.parameter_help import HELP, policy_help
from skim.gui.view_model import (
    HEAT_COLORS,
    HEATMAP_MODES,
    budget_start,
    build_segments,
    heatmap_caption,
    on_grid,
    output_name,
    resolved_caption,
    unit_details,
)
from skim.models import ATOMIC_POLICIES, LENGTHS, POLICY_KEYS, BudgetSpec, SelectionParams, SkimResult
from skim.settings import CONFIG_FILENAME, SkimSettings, resolve_config_path
from skim.store import ResultStore

logger.set_backend("streamlit")
try:
    from unified_ai_client import silence_sdks

    silence_sdks()
except ImportError:
    pass

# This file is a Streamlit script: a bare string at module level is shown on the page,
# so constants are documented with comments.
CUSTOM = "custom"
# Coverage target slider (min, max, step). The calibrated targets lie in 0.775-0.955 and use
# half hundredths; on the most compressed model a hundredth moves the length by 4-6 points.
COVERAGE_RANGE = (0.65, 0.99, 0.005)
# Ratio slider (min, max, step); the length presets with a query are 0.2, 0.3 and 0.4.
RATIO_RANGE = (0.05, 1.0, 0.05)
TOKENS_STEP = 100
# Lexical weight slider (min, max, step): the range the calibration explored.
LEXICAL_RANGE = (0.0, 1.0, 0.05)
VIEW_KEY = "document_view"

# Session state set by the app itself (widget keys are named where their widget is drawn).
SOURCE_PATH = "source_path"  # the document path, also the Path widget's key
ANALYSIS = "analysis"  # the current AnalysisData, or None
ANALYSIS_ERROR = "analysis_error"
ANALYSE_REQUESTED = "analyse_requested"
APPLIED_QUERY = "applied_query"  # the query in force, as typed
EXPANDED = "expanded"  # ids of the cut groups opened in the condensed view
SELECTED = "selected"  # ids of the units shown in the side panel (at most two)
STORE = "store"
RESULT = "result"  # the current SkimResult, or None
RESULT_ERROR = "result_error"
RESULT_KEY = "result_key"  # what the current result was computed from
LAST_LENGTH = "last_length"  # the last length preset chosen, where "custom" starts from

# Denser layout than Streamlit's defaults: a lower top bar (the page content must start below it,
# or the bar covers it), less padding around the page and the sidebar, tighter sidebar widgets,
# smaller report metrics.
_COMPACT_CSS = """
<style>
[data-testid="stHeader"] { height: 2.5rem; min-height: 2.5rem; }
[data-testid="stMainBlockContainer"] { padding-top: 3rem; padding-bottom: 1.5rem; }
[data-testid="stSidebarHeader"] { padding-top: 0.5rem; padding-bottom: 0; height: auto; min-height: 2rem; }
[data-testid="stSidebarUserContent"] { padding-top: 0; padding-bottom: 1rem; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 0.5rem; }
[data-testid="stMetricValue"] { font-size: 1.3rem; }
[data-testid="stMetricLabel"] p { font-size: 0.8rem; }
</style>
"""


def _cli_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input")
    parser.add_argument("--config")
    known, _unknown = parser.parse_known_args(sys.argv[1:])
    return known


@st.cache_resource(max_entries=4)
def _load_settings(config: str | None) -> SkimSettings:
    return SkimSettings.load(config)


def _settings(config: str | None) -> SkimSettings:
    """The settings file's contents; the defaults, with an error box, when it cannot be read."""
    try:
        return _load_settings(config)
    except (SkimError, OSError) as exc:
        st.error(f"{type(exc).__name__}: {exc} The built-in defaults are used.")
        return SkimSettings()


def _init_state(arguments: argparse.Namespace, settings: SkimSettings) -> None:
    st.session_state.setdefault(SOURCE_PATH, arguments.input or "")
    st.session_state.setdefault(ANALYSIS, None)
    st.session_state.setdefault(ANALYSIS_ERROR, None)
    st.session_state.setdefault(APPLIED_QUERY, "")
    st.session_state.setdefault(EXPANDED, [])
    st.session_state.setdefault(SELECTED, [])
    # results are kept for the session only: exploring parameters never writes next to the document
    st.session_state.setdefault(STORE, ResultStore(settings.state.max_results, sidecar=False))
    st.session_state.setdefault(RESULT_KEY, None)
    st.session_state.setdefault(RESULT, None)
    st.session_state.setdefault(RESULT_ERROR, None)


def _browse() -> None:
    chosen = pick_document()
    if chosen:
        st.session_state[SOURCE_PATH] = chosen


def _config_target(config: str | None) -> Path:
    """The settings file the GUI reads, which "Save settings" overwrites."""
    return resolve_config_path(config) or Path.cwd() / CONFIG_FILENAME


@st.cache_data(show_spinner="Listing the embedding models...")
def _available_models(provider: str) -> tuple[dict[str, int | None], str]:
    """Models of a provider that may embed, and the error if they could not be listed.

    A model whose embedding capability is unknown is kept; only the models the
    provider reports as unable to embed are left out.

    Returns:
        ({model id: reported context or None}, "") on success, ({}, error
        message) on failure; ids are sorted.
    """
    from unified_ai_client import list_models

    try:
        models = list_models(provider)
    except Exception as exc:
        return {}, str(exc) or type(exc).__name__
    return {m.id: m.context_length for m in sorted(models, key=lambda m: m.id) if m.embeddings is not False}, ""


def _model_picker(settings: SkimSettings) -> tuple[str, int | None]:
    """Render the embedding model menu; return the chosen model and its reported context.

    Falls back to a text input when the provider cannot list its models, and
    keeps a configured model that is not installed selectable, with a note.
    """
    provider = settings.embedding.provider
    st.session_state.setdefault("embedding_model", settings.embedding.model)
    apply_to_client(settings.embedding)
    models, error = _available_models(provider)
    current = st.session_state["embedding_model"]
    row = st.columns([4, 1], vertical_alignment="bottom")
    if models:
        options = list(models) if current in models else [current, *models]
        row[0].selectbox("Embedding model", options, key="embedding_model", help=HELP["embedding_model"])
    else:
        row[0].text_input("Embedding model", key="embedding_model", help=HELP["embedding_model"])
    row[1].button("Refresh", icon=":material/refresh:", key="refresh_models", help=HELP["refresh_models"],
                  on_click=_available_models.clear)
    if not models:
        st.caption(f"The models of '{provider}' could not be listed ({error.rstrip('.') or 'none offered'}). "
                   "Type the model name.")
    elif current not in models:
        st.caption(f"'{current}' is not offered by '{provider}' now.")
    model = _current_model(settings)
    listed = listed_name(models, model)
    return model, models[listed] if listed else None


def _apply_query() -> None:
    """Apply the typed query; an empty one removes it."""
    st.session_state[APPLIED_QUERY] = st.session_state.get("query_input", "") or ""


def _current_model(settings: SkimSettings) -> str:
    return (st.session_state.get("embedding_model") or "").strip() or settings.embedding.model


def _profile_caption(settings: SkimSettings, model: str, spare_gpu: bool, reported: int | None) -> str:
    profile, note = settings.embedding.effective_profile(model, reported)
    placement = "Sparing the GPU" if spare_gpu else "GPU as the server decides"
    if note is not None:
        return f"{placement}. {note} See embedding.models in the settings."
    prefixes = "model prefixes" if profile.document_prefix or profile.query_prefix else "no prefixes"
    return f"{placement} · context {profile.context_tokens} tok · {prefixes}"


def _analysis_settings(settings: SkimSettings) -> SkimSettings:
    """The settings with the analysis options chosen in the sidebar."""
    model = _current_model(settings)
    spare_gpu = bool(st.session_state.get("spare_gpu", settings.embedding.spare_gpu))
    split = bool(st.session_state.get("split_list_items", settings.segmentation.split_list_items))
    return dataclasses.replace(
        settings,
        embedding=dataclasses.replace(settings.embedding, model=model, spare_gpu=spare_gpu),
        segmentation=dataclasses.replace(settings.segmentation, split_list_items=split),
    )


def _save_settings(settings: SkimSettings, params: SelectionParams, target: Path) -> None:
    """Write the analysis options and ``params`` as the ``selection`` section of the settings file."""
    try:
        dataclasses.replace(_analysis_settings(settings), selection=params).save(target)
    except (SkimError, OSError) as exc:
        st.error(f"{type(exc).__name__}: {exc}")
        return
    _load_settings.clear()


def _request_analysis() -> None:
    # The analysis runs in the script body, not in this callback: Streamlit shows what a callback
    # writes at the top of the page, and the analysis log belongs below the result.
    st.session_state[ANALYSE_REQUESTED] = True


def _analyse(settings: SkimSettings) -> None:
    settings = _analysis_settings(settings)
    try:
        text, path = load_source(path=st.session_state[SOURCE_PATH].strip())
    except SkimError as exc:
        st.session_state[ANALYSIS_ERROR] = f"{type(exc).__name__}: {exc}"
        return
    # The embedding logs its steps into the box; the section topics, needed by any selection
    # without a query, are embedded here too rather than on the first selection.
    with st.status("Analysing the document...", expanded=True) as status:
        try:
            analysis = prepare_analysis(text, settings, source_path=path)
            analysis.text_themes()
        except Exception as exc:  # the provider's own failures included: the page shows them, never a traceback
            status.update(label="Analysis failed", state="error")
            st.session_state[ANALYSIS_ERROR] = f"{type(exc).__name__}: {exc}"
            return
        doc = analysis.document
        status.update(label=f"Analysed: {len(doc.units)} units, {len(doc.sections)} sections", state="complete",
                      expanded=False)
    st.session_state.update({ANALYSIS: analysis, ANALYSIS_ERROR: None, EXPANDED: [], SELECTED: [],
                             RESULT_KEY: None, RESULT: None, RESULT_ERROR: None})


def _on_unit_click() -> None:
    state = st.session_state.get(VIEW_KEY)
    unit = getattr(state, "unit_click", None) if state is not None else None
    if unit is None:
        return
    selected = [u for u in st.session_state[SELECTED] if u != unit]
    if len(selected) == len(st.session_state[SELECTED]):
        selected = (selected + [unit])[-2:]
    st.session_state[SELECTED] = selected


def _on_marker_click() -> None:
    state = st.session_state.get(VIEW_KEY)
    group = getattr(state, "marker_click", None) if state is not None else None
    if group is None:
        return
    expanded = list(st.session_state[EXPANDED])
    if group in expanded:
        expanded.remove(group)
    else:
        expanded.append(group)
    st.session_state[EXPANDED] = expanded


def _sidebar(settings: SkimSettings, config_target: Path) -> SelectionParams:
    with st.sidebar:
        st.header("Skim", anchor=False)
        st.subheader("Document")
        row = st.columns([4, 1], vertical_alignment="bottom")
        row[0].text_input("Path", key=SOURCE_PATH, help=HELP["source_path"])
        row[1].button("Browse", icon=":material/folder_open:", key="browse", help="Choose a file", on_click=_browse)
        st.checkbox("Split list items", value=settings.segmentation.split_list_items, key="split_list_items",
                    help=HELP["split_list_items"])
        model, reported = _model_picker(settings)
        spare_gpu = st.checkbox("Spare GPU", value=settings.embedding.spare_gpu, key="spare_gpu",
                                help=HELP["spare_gpu"])
        st.caption(_profile_caption(settings, model, spare_gpu, reported))
        st.button("Analyse", type="primary", key="analyse", on_click=_request_analysis, width="stretch",
                  help=HELP["analyse"])

        st.subheader("Selection")
        defaults = settings.selection_defaults()
        with st.form("query_form", border=False):
            st.text_input("Query", key="query_input", help=HELP["query_input"])
            st.form_submit_button("Apply query", help=HELP["apply_query"], on_click=_apply_query)
        has_query = bool(st.session_state[APPLIED_QUERY].strip())
        # a preset means what it means for the analysed model; before any analysis, for the chosen one
        analysis = st.session_state[ANALYSIS]
        selection_model = analysis.model if analysis is not None else model
        budget = _length_controls(settings, settings.requested_budget(defaults.budget), selection_model, has_query)
        with st.expander("More parameters"):
            low, high, step = LEXICAL_RANGE
            lexical = st.slider("Lexical weight", low, high, on_grid(defaults.lexical_weight, low, high, step), step,
                                key="lexical_weight", help=HELP["lexical_weight"])
            policies = {kind: st.selectbox(f"Policy: {kind.replace('_', ' ')}", ATOMIC_POLICIES,
                                           index=ATOMIC_POLICIES.index(defaults.atomic_policies.get(kind, "select")),
                                           key=f"policy_{kind}", help=policy_help(kind))
                        for kind in POLICY_KEYS}
        params = SelectionParams(budget=budget, lexical_weight=lexical, atomic_policies=policies)
        st.divider()
        if st.button("Save settings", icon=":material/save:", key="save_settings", width="stretch",
                     help=HELP["save_settings"].format(path=config_target)):
            _save_settings(settings, params, config_target)
    return params


def _length_controls(settings: SkimSettings, default: BudgetSpec, model: str, has_query: bool) -> BudgetSpec:
    """The length preset, or the custom budget controls; shows what the choice resolves to."""
    length = st.segmented_control("Length", [*LENGTHS, CUSTOM], default=default.length or CUSTOM, key="length",
                                  help=HELP["length"]) or (default.length or CUSTOM)
    if length != CUSTOM:
        st.session_state[LAST_LENGTH] = length
        st.caption(resolved_caption(settings.resolve_budget(BudgetSpec(length=length), model, has_query), has_query))
        return BudgetSpec(length=length)
    # A custom budget starts from what the last preset meant for this model and call.
    start = BudgetSpec(length=st.session_state[LAST_LENGTH]) if LAST_LENGTH in st.session_state else default
    budget = _budget_controls(settings.resolve_budget(start, model, has_query))
    if has_query and budget.mode == "min_coverage":
        st.caption(HELP["coverage_with_query"])
    return budget


def _budget_controls(default: BudgetSpec) -> BudgetSpec:
    """The budget mode and its value, starting as :func:`~skim.gui.view_model.budget_start` says."""
    mode = st.segmented_control("Budget", ["min_coverage", "ratio", "max_tokens"],
                                default=default.mode, key="budget_mode",
                                help=HELP["budget_mode"]) or "min_coverage"
    current = st.session_state.get(RESULT)
    start = budget_start(default, mode, current.report if current is not None else None)
    if mode == "max_tokens":
        value = st.number_input("Max tokens", min_value=1, value=int(start), step=TOKENS_STEP,
                                key="budget_tokens", help=HELP["budget_tokens"])
        return BudgetSpec(max_tokens=int(value))
    (low, high, step), label = (COVERAGE_RANGE, "Coverage target") if mode == "min_coverage" else (RATIO_RANGE, "Ratio")
    value = st.slider(label, low, high, on_grid(start, low, high, step), step, key=f"budget_{mode}",
                      help=HELP[f"budget_{mode}"])
    return BudgetSpec(**{mode: round(float(value), 3)})


def _result(analysis: AnalysisData, params: SelectionParams, settings: SkimSettings) -> None:
    query = st.session_state[APPLIED_QUERY]
    key = (id(analysis), repr(params), query.strip())
    if st.session_state[RESULT_KEY] == key:
        return
    # the log line of a new query's embedding lands in a placeholder emptied once the selection is done
    transient = st.empty()
    try:
        with transient.container(), st.spinner("Selecting...", show_time=True):
            result = condense(params=params, query=query, settings=settings, analysis=analysis,
                              store=st.session_state[STORE])
        st.session_state.update({RESULT: result, RESULT_ERROR: None})
    except BudgetTooSmallError as exc:
        st.session_state.update({RESULT: None, RESULT_ERROR: f"{exc}"})
    except Exception as exc:  # a new query is embedded here: the provider may fail too
        st.session_state.update({RESULT: None, RESULT_ERROR: f"{type(exc).__name__}: {exc}"})
    finally:
        transient.empty()
    # set in every case, so a failure is shown once instead of retried on every rerun
    st.session_state.update({RESULT_KEY: key, EXPANDED: []})


_BUDGET_LABELS = {"min_coverage": "Min coverage", "ratio": "Max ratio", "max_tokens": "Max tokens"}


def _report(result: SkimResult) -> None:
    report = result.report
    cols = st.columns(7)
    cols[0].metric("Original", f"~{report.original_tokens} tok")
    cols[1].metric("Result", f"~{report.result_tokens} tok")
    cols[2].metric("Ratio", f"{report.ratio:.2f}")
    cols[3].metric("Coverage", f"{report.coverage:.2f}")
    cols[4].metric(_BUDGET_LABELS[report.budget_mode], f"{report.budget_value:g}")
    cols[5].metric("Cut groups", len(result.groups))
    cols[6].metric("Language", report.language)
    for warning in report.warnings:
        st.warning(warning, icon=":material/info:")


def _save_output(analysis: AnalysisData, result: SkimResult) -> None:
    """Download the condensed text as shown, expanded groups included, with or without markers."""
    st.subheader("Output")
    detailed = st.checkbox("Detailed markers", value=True, key="output_detailed", help=HELP["output_detailed"])
    text = result.render(st.session_state[EXPANDED], plain=not detailed)
    name = output_name(analysis.source_path, analysis.document.input_format)
    st.download_button("Save output", text, file_name=name, mime="text/plain",
                       icon=":material/download:", key="save_output", width="stretch", help=HELP["save_output"])


def _selection_panel(analysis: AnalysisData, result: SkimResult) -> None:
    text = analysis.document.text
    st.subheader("Selected units")
    selected = st.session_state[SELECTED]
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
            st.caption(f"coverage gain {record.coverage_gain:.3f} · adherence {record.adherence:.2f} · "
                       f"combined {record.combined:.3f} · rank {record.rank} · weight {record.weight:.2f}")
            if not record.kept:
                if details.covered_by is None:
                    st.caption("Nothing kept in its section represents it (residual 1).")
                else:
                    st.caption(f"Best covered by #{record.covered_by} (similarity {details.covered_similarity:.2f}):")
                    st.text(details.covered_by)
    if len(selected) == 2:
        st.metric("Similarity of the two units", f"{analysis.similarity(selected[0], selected[1]):.3f}")
    st.button("Clear selection", key="clear_selection", on_click=lambda: st.session_state.update({SELECTED: []}))


def _main_area(params: SelectionParams, settings: SkimSettings) -> None:
    """Report, view controls, document pane and the side panel of the current analysis."""
    analysis = st.session_state[ANALYSIS]
    if st.session_state[ANALYSIS_ERROR]:
        st.error(st.session_state[ANALYSIS_ERROR])
    if analysis is None:
        st.info("Choose a document in the sidebar and press Analyse.")
        return
    _result(analysis, params, settings)
    result = st.session_state[RESULT]
    if result is None:
        st.error(st.session_state[RESULT_ERROR] or "No result.")
        return
    _report(result)

    controls = st.columns([1.1, 1, 3, 1.4, 1.3, 1], vertical_alignment="center")
    heatmap_on = controls[0].toggle("Heatmap", value=True, key="heatmap_on", help=HELP["heatmap_on"])
    controls[1].markdown("Heatmap mode", help=HELP["heatmap_mode"])
    mode = controls[2].segmented_control("Heatmap mode", HEATMAP_MODES, default="coverage", key="heatmap_mode",
                                         help=HELP["heatmap_mode"], label_visibility="collapsed") or "coverage"
    weighted = controls[3].toggle("Weighted residual", key="weighted_residual", disabled=mode != "residual",
                                  help=HELP["weighted_residual"])
    condensed = controls[4].toggle("Condensed view", value=False, key="condensed", help=HELP["condensed"])
    controls[5].button("Collapse all", key="collapse_all", disabled=not st.session_state[EXPANDED],
                       help=HELP["collapse_all"], on_click=lambda: st.session_state.update({EXPANDED: []}))

    left, right = st.columns([3, 1])
    with left:
        segments = build_segments(
            analysis.document.text, analysis.document.spans, result,
            heatmap=mode if heatmap_on else None, condensed=condensed,
            expanded=st.session_state[EXPANDED], selected=st.session_state[SELECTED],
            weighted_residual=weighted,
        )
        document_view(segments, HEAT_COLORS[mode], key=VIEW_KEY,
                      on_unit_click=_on_unit_click, on_marker_click=_on_marker_click)
        if heatmap_on:
            st.caption(heatmap_caption(mode))
    with right:
        _selection_panel(analysis, result)
        _save_output(analysis, result)


st.set_page_config(page_title="Skim", layout="wide")
st.html(_COMPACT_CSS)
arguments = _cli_arguments()
settings = _settings(arguments.config)
_init_state(arguments, settings)

params = _sidebar(settings, _config_target(arguments.config))
body = st.container()
log_area = st.container()
if st.session_state.pop(ANALYSE_REQUESTED, False):
    with log_area:
        _analyse(settings)
with body:
    _main_area(params, settings)
