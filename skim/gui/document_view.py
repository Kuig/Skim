"""The document pane: one bidirectional Streamlit component.

It draws the segments of :func:`skim.gui.view_model.build_segments`, colours
units and markers with the heatmap, and reports two events to Python: a click
on a unit (``unit_click``, the unit id) and a click on a marker or on the
collapse handle of an expanded group (``marker_click``, the group id). Text is
inserted with ``textContent`` only, so a document can never inject markup.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

__all__ = ["document_view"]

_HTML = """
<div id="skim-doc" class="skim-doc"></div>
"""

_CSS = """
.skim-doc {
  font-family: var(--st-font, sans-serif);
  color: var(--st-text-color);
  white-space: pre-wrap;
  line-height: 1.6;
  max-height: 75vh;
  overflow-y: auto;
  padding: 0.5rem 0.75rem;
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.3));
  border-radius: var(--st-base-radius, 0.5rem);
}
.skim-doc .unit { cursor: pointer; border-radius: 3px; }
.skim-doc .unit.cut { opacity: 0.45; }
.skim-doc .unit.selected { outline: 2px solid var(--st-primary-color); }
.skim-doc .heading { font-weight: 700; }
.skim-doc .marker, .skim-doc .collapse {
  cursor: pointer;
  border-radius: 3px;
  padding: 0 0.2rem;
  color: var(--st-primary-color);
  border: 1px dashed var(--st-primary-color);
}
.skim-doc .collapse { font-size: 0.8em; }
"""

_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const root = parentElement.querySelector("#skim-doc")
  if (!root) return
  const color = data.color || "128, 128, 128"
  const nodes = []
  for (const seg of data.segments || []) {
    const el = document.createElement("span")
    el.textContent = seg.text
    let cls = seg.kind
    if (seg.cut) cls += " cut"
    if (seg.selected) cls += " selected"
    el.className = cls
    if (seg.heat !== null && seg.heat !== undefined) {
      el.style.backgroundColor = `rgba(${color}, ${0.08 + 0.62 * seg.heat})`
    }
    if (seg.kind === "unit") el.dataset.unit = String(seg.id)
    if (seg.kind === "marker" || seg.kind === "collapse") el.dataset.group = String(seg.id)
    if (seg.title) el.title = seg.title
    nodes.push(el)
  }
  root.replaceChildren(...nodes)
  root.onclick = (event) => {
    const target = event.target.closest("[data-unit], [data-group]")
    if (!target) return
    if (target.dataset.group !== undefined) {
      setTriggerValue("marker_click", Number(target.dataset.group))
    } else {
      setTriggerValue("unit_click", Number(target.dataset.unit))
    }
  }
}
"""

_COMPONENT = st.components.v2.component("skim_document_view", html=_HTML, css=_CSS, js=_JS)


def document_view(
    segments: list[dict[str, Any]],
    color: str,
    *,
    key: str,
    on_unit_click: Callable[[], None],
    on_marker_click: Callable[[], None],
) -> Any:
    """Mount the document pane.

    Args:
        segments: Segments from ``build_segments``.
        color: ``"r, g, b"`` of the heatmap.
        key: Widget key; the events are read from ``st.session_state[key]``.
        on_unit_click: Called before the rerun when a unit is clicked.
        on_marker_click: Called before the rerun when a marker is clicked.

    Returns:
        The component result.
    """
    return _COMPONENT(
        key=key,
        data={"segments": segments, "color": color},
        on_unit_click_change=on_unit_click,
        on_marker_click_change=on_marker_click,
    )
