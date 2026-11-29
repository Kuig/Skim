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
from skim.errors import BudgetTooSmallError, SkimError
from skim.gui.document_view import document_view
from skim.gui.file_dialog import pick_document
from skim.gui.parameter_help import HELP, TAU_OFF_NOTE, policy_help
from skim.gui.view_model import HEAT_COLORS, HEATMAP_MODES, build_segments, unit_details
from skim.models import ATOMIC_POLICIES, POLICY_KEYS, BudgetSpec, SelectionParams, SkimResult
from skim.settings import CONFIG_FILENAME, DEVICES, ModelProfile, SkimSettings, apply_to_client, resolve_config_path
from skim.store import ResultStore

logger.set_backend("streamlit")
try:
    from unified_ai_client import silence_sdks

    silence_sdks()
except ImportError:
    pass

TAU_CHOICES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
COVERAGE_RANGE = (0.70, 0.99, 0.01, 0.9)
"""Coverage target slider: (min, max, step, value when nothing else applies); calibrated targets lie in 0.85-0.95."""
RATIO_RANGE = (0.05, 1.0, 0.05, 0.5)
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


def _config_target(config: str | None) -> Path:
    """The settings file the GUI reads, which "Save settings" overwrites."""
    return resolve_config_path(config) or Path.cwd() / CONFIG_FILENAME


@st.cache_data(show_spinner=False)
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
        row[0].selectbox("Embedding model", options, key="embedding_model", help=HELP["embedding_model"],
                         on_change=_on_model_change, args=(settings,))
    else:
        row[0].text_input("Embedding model", key="embedding_model", help=HELP["embedding_model"],
                          on_change=_on_model_change, args=(settings,))
    row[1].button("Refresh", icon=":material/refresh:", key="refresh_models", help=HELP["refresh_models"],
                  on_click=_available_models.clear)
    if not models:
        st.caption(f"The models of '{provider}' could not be listed ({error.rstrip('.') or 'none offered'}). "
                   "Type the model name.")
    elif current not in models:
        st.caption(f"'{current}' is not offered by '{provider}' now.")
    model = (st.session_state["embedding_model"] or "").strip() or settings.embedding.model
    return model, models.get(model) or models.get(f"{model}:latest")


def _selection_widget_keys() -> list[str]:
    """Session keys of every selection control, reset when model defaults are loaded."""
    return ["theme_mode", "gamma", "mixed_centroid", "theme_source", "use_tau", "tau", "budget_mode", "budget_min_coverage",
            "budget_ratio", "budget_tokens", "cost_exponent", "dependency_penalty", "lexical_weight",
            "normalization", *(f"policy_{kind}" for kind in POLICY_KEYS)]


def _on_model_change(settings: SkimSettings) -> None:
    """With "Load model defaults" ticked, reset the selection controls to the new model's defaults."""
    if not st.session_state.get("load_model_defaults", True):
        return
    model = (st.session_state.get("embedding_model") or "").strip() or settings.embedding.model
    st.session_state["selection_defaults"] = settings.selection_defaults(model, include_file=False)
    st.session_state["query_selection_defaults"] = settings.selection_defaults(model, include_file=False, query=True)
    for key in _selection_widget_keys():
        st.session_state.pop(key, None)


def _apply_query() -> None:
    """Apply the typed query; with "Load model defaults" ticked, adding or removing it resets the controls.

    Calls with and without a query have their own defaults, so the controls
    switch to the other set when the query appears or disappears.
    """
    before = bool(st.session_state.get("applied_query", "").strip())
    query = st.session_state.get("query_input", "") or ""
    st.session_state["applied_query"] = query
    if before != bool(query.strip()) and st.session_state.get("load_model_defaults", True):
        for key in _selection_widget_keys():
            st.session_state.pop(key, None)


def _current_defaults(settings: SkimSettings) -> SelectionParams:
    """The default selection for the current state: with or without the applied query."""
    st.session_state.setdefault("selection_defaults", settings.selection_defaults())
    st.session_state.setdefault("query_selection_defaults", settings.selection_defaults(query=True))
    has_query = bool(st.session_state.get("applied_query", "").strip())
    return st.session_state["query_selection_defaults" if has_query else "selection_defaults"]


def _profile_caption(settings: SkimSettings, model: str, device: str, reported: int | None) -> str:
    profile, known = settings.embedding.profile(model)
    if not known:
        cap = settings.embedding.max_reported_context
        if not reported:
            context = f"a {profile.context_tokens}-token context"
        elif reported > cap:
            context = f"a {cap}-token context ('{settings.embedding.provider}' reports {reported}, capped)"
        else:
            context = f"the {reported}-token context reported by '{settings.embedding.provider}'"
        return (f"Embedding on {device}. No profile for '{model}': no prefixes and {context} "
                "(see embedding.models in the settings).")
    prefixes = "model prefixes" if profile.document_prefix or profile.query_prefix else "no prefixes"
    return f"Embedding on {device} · context {profile.context_tokens} tok · {prefixes}"


def _analysis_settings(settings: SkimSettings) -> SkimSettings:
    """The settings with the analysis options chosen in the sidebar."""
    model = (st.session_state.get("embedding_model") or "").strip() or settings.embedding.model
    device = st.session_state.get("device") or settings.embedding.device
    split = bool(st.session_state.get("split_list_items", settings.segmentation.split_list_items))
    return dataclasses.replace(
        settings,
        embedding=dataclasses.replace(settings.embedding, model=model, device=device),
        segmentation=dataclasses.replace(settings.segmentation, split_list_items=split),
    )


def _save_settings(settings: SkimSettings, params: SelectionParams, target: Path) -> None:
    """Write the analysis options and ``params``: as ``query_selection`` with a query applied, else as ``selection``."""
    every_key = frozenset(f.name for f in dataclasses.fields(SelectionParams))
    base = _analysis_settings(settings)
    if st.session_state.get("applied_query", "").strip():
        updated = dataclasses.replace(base, query_selection=dataclasses.asdict(params))
    else:
        updated = dataclasses.replace(base, selection=params, explicit_selection=every_key)
    try:
        updated.save(target)
    except (SkimError, OSError) as exc:
        st.error(f"{type(exc).__name__}: {exc}")
        return
    _load_settings.clear()


def _save_model_defaults(settings: SkimSettings, params: SelectionParams, target: Path, model: str,
                         reported: int | None) -> None:
    """Write ``params`` as the defaults of ``model``'s profile, leaving the rest of the file as loaded.

    With a query applied they become the profile's ``query_selection``, else its ``selection``.
    """
    embedding = settings.embedding
    key = embedding.profile_key(model) or model.split(":", 1)[0]
    if key in embedding.models:
        profile = embedding.models[key]
    else:
        context = min(reported, embedding.max_reported_context) if reported else ModelProfile().context_tokens
        profile = ModelProfile(context_tokens=context)
    models = dict(embedding.models)
    layer = "query_selection" if st.session_state.get("applied_query", "").strip() else "selection"
    models[key] = dataclasses.replace(profile, **{layer: dataclasses.asdict(params)})
    try:
        dataclasses.replace(settings, embedding=dataclasses.replace(embedding, models=models)).save(target)
    except (SkimError, OSError) as exc:
        st.error(f"{type(exc).__name__}: {exc}")
        return
    _load_settings.clear()


def _analyse(settings: SkimSettings) -> None:
    settings = _analysis_settings(settings)
    try:
        text, path = load_source(path=st.session_state["source_path"].strip())
        with st.spinner("Computing embeddings..."):
            analysis = prepare_analysis(text, settings, source_path=path)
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


def _sidebar(settings: SkimSettings, config_target: Path) -> SelectionParams:
    with st.sidebar:
        st.header("Document")
        row = st.columns([4, 1], vertical_alignment="bottom")
        row[0].text_input("Path", key="source_path", help=HELP["source_path"])
        row[1].button("Browse", icon=":material/folder_open:", key="browse", help="Choose a file", on_click=_browse)
        st.checkbox("Split list items", value=settings.segmentation.split_list_items, key="split_list_items",
                    help=HELP["split_list_items"])
        model, reported = _model_picker(settings)
        st.checkbox("Load model defaults", value=True, key="load_model_defaults", help=HELP["load_model_defaults"])
        device = st.segmented_control("Device", DEVICES, default=settings.embedding.device, key="device",
                                      help=HELP["device"]) or settings.embedding.device
        st.caption(_profile_caption(settings, model, device, reported))
        st.button("Analyse", type="primary", key="analyse", on_click=_analyse, args=(settings,), width="stretch",
                  help=HELP["analyse"])

        st.header("Selection")
        defaults = _current_defaults(settings)
        theme = st.segmented_control("Theme", ["auto", "document", "section", "query", "mixed"],
                                     default=defaults.theme_mode or "auto", key="theme_mode",
                                     help=HELP["theme_mode"])
        with st.form("query_form", border=False):
            st.text_input("Query", key="query_input", help=HELP["query_input"])
            st.form_submit_button("Apply query", help=HELP["apply_query"], on_click=_apply_query)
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
            source = st.segmented_control("Theme source", ["text", "centroid"],
                                          default=defaults.theme_source, key="theme_source",
                                          help=HELP["theme_source"])
            normalization = st.segmented_control("Adherence normalisation", ["zscore", "rank"],
                                                 default=defaults.relevance_normalization, key="normalization",
                                                 help=HELP["normalization"])
            policies = {kind: st.selectbox(f"Policy: {kind.replace('_', ' ')}", ATOMIC_POLICIES,
                                           index=ATOMIC_POLICIES.index(defaults.atomic_policies.get(kind, "select")),
                                           key=f"policy_{kind}", help=policy_help(kind))
                        for kind in POLICY_KEYS}
        params = SelectionParams(
            theme_mode=None if theme in (None, "auto") else theme,
            mixed_centroid=centroid or "document",
            gamma=gamma,
            theme_source=source or "text",
            tau=tau,
            budget=budget,
            cost_exponent=cost,
            dependency_penalty=penalty,
            lexical_weight=lexical,
            relevance_normalization=normalization or "zscore",
            atomic_policies=policies,
        )
        st.divider()
        if st.button("Save settings", icon=":material/save:", key="save_settings", width="stretch",
                     help=HELP["save_settings"].format(path=config_target)):
            _save_settings(settings, params, config_target)
        if st.button("Save as model defaults", icon=":material/tune:", key="save_model_defaults", width="stretch",
                     help=HELP["save_model_defaults"].format(path=config_target)):
            _save_model_defaults(settings, params, config_target, model, reported)
    return params


def _budget_controls(default: BudgetSpec) -> BudgetSpec:
    mode = st.segmented_control("Budget", ["min_coverage", "ratio", "max_tokens"],
                                default=default.mode or "min_coverage", key="budget_mode",
                                help=HELP["budget_mode"]) or "min_coverage"
    if mode == "max_tokens":
        value = st.number_input("Max tokens", min_value=1, value=int(default.max_tokens or 1000), step=50,
                                key="budget_tokens", help=HELP["budget_tokens"])
        return BudgetSpec(max_tokens=int(value))
    if mode == "min_coverage":
        low, high, step, fallback = COVERAGE_RANGE
        label = "Coverage target"
    else:
        low, high, step, fallback = RATIO_RANGE
        label = "Ratio"
    start = float(default.value) if default.mode == mode and default.value else fallback
    start = min(high, max(low, round(start / step) * step))
    value = st.slider(label, low, high, round(start, 2), step, key=f"budget_{mode}", help=HELP[f"budget_{mode}"])
    return BudgetSpec(**{mode: round(float(value), 2)})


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
params = _sidebar(settings, _config_target(arguments.config))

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
