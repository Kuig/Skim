"""Tooltips of the GUI controls: what each parameter does to the selection.

Every text is Markdown, shown by Streamlit behind the "?" icon of its control.
The keys are the widget keys used in ``app.py``.
"""
from __future__ import annotations

from skim.models import LENGTHS, REFERENCES_POLICY_KEY
from skim.settings import QUERY_LENGTH_RATIOS, TYPICAL_LENGTH_SHARES

__all__ = ["HELP", "policy_help"]


def _shares(values: dict[str, float]) -> str:
    """``"40, 55 and 70%"`` for the presets' fractions."""
    numbers = [str(round(values[name] * 100)) for name in LENGTHS]
    return f"{', '.join(numbers[:-1])} and {numbers[-1]}%"


HELP: dict[str, str] = {
    # Document
    "source_path": "Path of a `.md`, `.markdown` or `.txt` file (`.txt` is read as plain text).",
    "split_list_items": (
        "**On**: a list item of several sentences is split into them, so part of an item can be cut; "
        "its later sentences lean on the first, so they are kept only after it. "
        "**Off**: every item is one unit, kept or cut whole. Applies at the next **Analyse**, since it "
        "changes the units to embed."
    ),
    "embedding_model": (
        "The model that turns each unit into a vector, among those the provider offers (models known "
        "not to embed are left out). Applies at the next **Analyse**. Its profile in the settings gives "
        "the prefixes and context size; the line below says which profile is used."
    ),
    "refresh_models": "Asks the provider again for its models, for example after `ollama pull`.",
    "spare_gpu": (
        "Leaves the GPU to the models already on it, such as the chat model calling Skim. If the "
        "embedding model is already loaded it is used where it is; otherwise it loads on the CPU while "
        "another model holds GPU memory, and normally when none does. Unticked, Ollama decides, which "
        "may evict another model. Applies at the next **Analyse**; other providers ignore it."
    ),
    "analyse": (
        "Parses the document and computes the embeddings of every unit. This is the only slow step: "
        "every other control re-runs the selection instantly on the same analysis."
    ),
    # Selection
    "query_input": (
        "Text describing what matters, used once you press **Apply query** (a new query costs one "
        "embedding). Without a query each unit is weighed by how close it is to its own section's "
        "topic, gently; with one, by how close it is to the query, sharply, so the result concentrates "
        "on the passages about it."
    ),
    "apply_query": "Uses the query typed above; an empty query removes it.",
    "length": (
        "How much to keep.\n\n"
        f"- **short**, **medium**, **long**: about {_shares(TYPICAL_LENGTH_SHARES)} of a typical document "
        f"without a query, and {_shares(QUERY_LENGTH_RATIOS)} with one. Without a query the exact length "
        "adapts to the document: the "
        "preset is a coverage target calibrated for the embedding model, so a repetitive text "
        "shrinks more than a dense one. The line below shows what the preset means for this model.\n"
        "- **custom**: set the budget yourself."
    ),
    "coverage_with_query": (
        "With a query the weights concentrate on a few units, so a coverage target is reached with very "
        "little text: prefer a length preset or a ceiling."
    ),
    # Budget
    "budget_mode": (
        "How long the result may be.\n\n"
        "- **min_coverage**: the shortest text whose weighted coverage reaches the target. A "
        "repetitive document shrinks a lot, a dense one little.\n"
        "- **ratio**: a ceiling as a fraction of the original's estimated tokens.\n"
        "- **max_tokens**: a ceiling in estimated tokens.\n\n"
        "Ceilings count kept text, headings and markers. Switching mode starts from the length of the "
        "current result."
    ),
    "budget_min_coverage": (
        "How well the kept text must represent the document: each unit counts by its similarity to "
        "the closest kept unit of its section, times its weight. Higher keeps more; a higher target "
        "never gives a shorter text. Near 1 almost everything is kept. The same target gives different "
        "lengths on different embedding models: the length presets show the calibrated targets of the "
        "chosen model."
    ),
    "budget_ratio": (
        "Ceiling on the result as a fraction of the original's estimated tokens. Each marker costs "
        "about 8 tokens, so a low ratio may be impossible on a short document: the error states the "
        "smallest size reachable."
    ),
    "budget_tokens": (
        "Ceiling on the result in estimated tokens (characters divided by a per-language factor, not "
        "a tokenizer count). Headings, kept blocks and markers count too."
    ),
    # More parameters
    "lexical_weight": (
        "Bonus for units with rare terms, numbers and capitalised names, details that embeddings tend "
        "to overlook. 0 is off; the default 0.5 helps keep figures and names; 1 favours them more. "
        "The bonus is scaled by the topic weight, so off-topic figures gain little."
    ),
    "save_settings": (
        "Writes the selection parameters, the embedding model, GPU sparing and list splitting to "
        "`{path}`, so the GUI, the CLI and the MCP server start with them. The query itself is not "
        "saved. Every other setting in the file is kept, but the whole file is rewritten in the layout "
        "of `config.json.example`."
    ),
    # Document view
    "heatmap_on": "Colours each unit by the score chosen in the heatmap mode.",
    "heatmap_mode": (
        "- **coverage**: how much the unit adds to the weighted coverage when picked.\n"
        "- **adherence**: closeness to the topic (the unit's section, or the query).\n"
        "- **combined**: how early the selection picks it.\n"
        "- **residual**: how poorly the kept text represents a cut unit; kept text stays neutral."
    ),
    "weighted_residual": (
        "Multiplies the residual by the topic weight, so only losses that matter for the chosen topic "
        "stand out. Available in residual mode."
    ),
    "condensed": "Shows the result: each cut group becomes a marker; click a marker to expand it in place.",
    "collapse_all": "Folds every expanded marker back.",
    # Output
    "output_detailed": (
        "**On**: each cut group keeps its numbered marker with its size, as on screen. **Off**: each "
        "cut shows a plain `[...]`, for a reader who only needs to know that something was left out."
    ),
    "save_output": "Downloads the condensed text as shown, with the groups you expanded in place.",
}

_POLICY_HELP = (
    "How {kind} blocks are treated. Blocks are never split.\n\n"
    "- **select**: they compete with the other units.\n"
    "- **keep**: always kept, and counted in the budget.\n"
    "- **drop**: always cut, and left out of the coverage."
)


_REFERENCES_HELP = (
    "How reference material is treated: sections titled References, Bibliography, External links, "
    "See also and the like (in several languages, subsections included), LaTeX bibliography blocks, "
    "and lists, tables and paragraphs made of links (site navigation, navboxes, tag lines).\n\n"
    "- **drop** (default): always cut, behind one expandable marker, and left out of the coverage.\n"
    "- **select**: its units compete with the others.\n"
    "- **keep**: always kept, and counted in the budget."
)


def policy_help(kind: str) -> str:
    """Tooltip of the policy control of an atomic block kind such as ``code``, or of ``references``."""
    if kind == REFERENCES_POLICY_KEY:
        return _REFERENCES_HELP
    return _POLICY_HELP.format(kind=kind.replace("_", " "))
