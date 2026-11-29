"""Tooltips of the GUI controls: what each parameter does to the selection.

Every text is Markdown, shown by Streamlit behind the "?" icon of its control.
The keys are the widget keys used in ``app.py``.
"""
from __future__ import annotations

from skim.models import REFERENCES_POLICY_KEY

__all__ = ["HELP", "TAU_OFF_NOTE", "policy_help"]

HELP: dict[str, str] = {
    # Document
    "source_path": "Path of a `.md`, `.markdown` or `.txt` file (`.txt` is read as plain text).",
    "split_list_items": (
        "**On**: a list item of several sentences is split into them, so part of an item can be cut; "
        "its later sentences lean on the first (see the dependency penalty), so the item's opening goes first. "
        "**Off**: every item is one unit, kept or cut whole. Applies at the next **Analyse**, since it "
        "changes the units to embed."
    ),
    "embedding_model": (
        "The model that turns each unit into a vector, among those the provider offers (models known "
        "not to embed are left out). Applies at the next **Analyse**. Its profile in the settings gives "
        "the prefixes and context size; the line below says which profile is used."
    ),
    "refresh_models": "Asks the provider again for its models, for example after `ollama pull`.",
    "device": (
        "Where Ollama runs the embedding model. **cpu** keeps it off the GPU, leaving the GPU to other "
        "models; **gpu** lets Ollama decide, usually faster. Applies at the next **Analyse**; other "
        "providers ignore it."
    ),
    "analyse": (
        "Parses the document and computes the embeddings of every unit. This is the only slow step: "
        "every other control re-runs the selection instantly on the same analysis."
    ),
    # Topic
    "theme_mode": (
        "What the adherence of each unit is measured against.\n\n"
        "- **auto**: the query when one is applied, else the document.\n"
        "- **document**: the centroid of the whole document; on-topic means central to the document.\n"
        "- **section**: the centroid of the unit's own section; favours the sentences most typical "
        "of each section.\n"
        "- **query**: the applied query.\n"
        "- **mixed**: a blend of the query and a centroid (see the query weight).\n\n"
        "It changes which units are kept only with topic weighting (τ) on; otherwise it changes "
        "only the adherence heatmap."
    ),
    "query_input": (
        "Text describing what matters, used once you press **Apply query** (a new query costs one "
        "embedding). It is the topic in the auto and query themes and part of it in mixed. It changes "
        "which units are kept only with topic weighting (τ) on."
    ),
    "apply_query": (
        "Uses the query typed above; an empty query removes it. Calls with a query have their own "
        "defaults: with **Load model defaults** on, adding or removing the query resets the controls "
        "to that set."
    ),
    "gamma": "Share of the query in the mixed topic: 0 is the centroid alone, 1 the query alone.",
    "mixed_centroid": "Centroid blended with the query: the whole document's, or the unit's own section's.",
    "theme_source": (
        "How the document and section topics are made.\n\n"
        "**text** (default): the embedding of each section's own text, and their length-weighted mean "
        "for the document. It follows what the text is about, so thesis and definition sentences rank "
        "higher and generic ones lower. Every section is embedded once per analysis.\n\n"
        "**centroid**: the mean of the unit vectors; every sentence counts the same, and nothing more is "
        "embedded.\n\n"
        "It changes the selection only with topic weighting (τ) on and a document, section or mixed theme."
    ),
    "use_tau": (
        "**Off**: every unit weighs the same and the selection is pure coverage of the document, "
        "whatever the theme or query.\n\n"
        "**On**: units close to the topic weigh more, so losing them costs more and they are kept "
        "first. The selection stays diverse within the topic, because a unit similar to one "
        "already kept adds little."
    ),
    "tau": (
        "How sharply the weights favour on-topic units (weight = exp(adherence / τ)).\n\n"
        "- **1 or more**: a gentle preference, off-topic text still gets covered.\n"
        "- **about 0.3**: a strong preference.\n"
        "- **0.1 or less**: nearly topic-only, off-topic text is cut almost entirely."
    ),
    # Budget
    "budget_mode": (
        "How long the result may be.\n\n"
        "- **min_coverage**: the shortest text whose weighted coverage reaches the target. A "
        "repetitive document shrinks a lot, a dense one little.\n"
        "- **ratio**: a ceiling as a fraction of the original's estimated tokens.\n"
        "- **max_tokens**: a ceiling in estimated tokens.\n\n"
        "Ceilings count kept text, headings and markers."
    ),
    "budget_min_coverage": (
        "How well the kept text must represent the document: each unit counts by its similarity to "
        "the closest kept unit of its section, times its weight. Higher keeps more; a higher target "
        "never gives a shorter text. Near 1 almost everything is kept. The useful range depends on the "
        "embedding model: about 0.90-0.95 for embeddinggemma (calibrated 0.93), 0.85-0.92 for bge-m3 "
        "(calibrated 0.88)."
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
    "cost_exponent": (
        "How much length counts against a unit: each step keeps the unit with the best "
        "gain / cost^r.\n\n"
        "- **0**: length is ignored, long and rich units win.\n"
        "- **1**: value per token.\n"
        "- **2 or more**: short sentences are strongly preferred."
    ),
    "dependency_penalty": (
        "Discourages keeping a sentence that leans on the one before it (it opens with \"However\", "
        "\"This\", \"Inoltre\"..., or it is a later sentence of a split list item) while that one is cut, "
        "which would leave it dangling. 0 has no "
        "effect; 1 removes all its coverage gain until its predecessor is kept."
    ),
    "lexical_weight": (
        "Bonus for units with rare terms, numbers and capitalised names, details that embeddings tend "
        "to overlook. 0 is off; about 0.5 helps keep figures and names; high values let rare words "
        "outweigh coverage."
    ),
    "normalization": (
        "How adherence is rescaled before τ applies, so that a given τ behaves alike across "
        "documents and models.\n\n"
        "- **zscore**: distance from the mean in standard deviations; keeps how much more "
        "on-topic a unit is.\n"
        "- **rank**: the unit's position in the order, mapped to a bell curve; ignores the size of "
        "the gaps, so a few outliers cannot dominate.\n\n"
        "It matters only with topic weighting (τ) on."
    ),
    "save_settings": (
        "Writes the selection parameters, the embedding model, the device and list splitting to "
        "`{path}`, so the GUI, the CLI and the MCP server start with them. Selection parameters saved "
        "here win over every model's defaults. With a query applied they are saved as `query_selection`, "
        "the defaults for calls with a query; without one, as `selection`. The query itself is not saved. "
        "Every other setting in the file is kept, but the whole file is rewritten in the layout of "
        "`config.json.example`."
    ),
    "save_model_defaults": (
        "Writes the selection parameters as the defaults of the chosen embedding model, in "
        "`embedding.models.<profile>.selection` of `{path}`, or in its `query_selection` when a query "
        "is applied. Nothing else in the file changes; the file's own keys, if any, still win over them."
    ),
    "load_model_defaults": (
        "**On**: choosing another embedding model, or adding or removing the query, resets the "
        "selection controls to the matching defaults (the model's calibrated profile over the built-in "
        "values, with its query defaults when a query is applied). **Off**: the controls keep their "
        "current values."
    ),
    # Document view
    "heatmap_on": "Colours each unit by the score chosen in the heatmap mode.",
    "heatmap_mode": (
        "- **coverage**: how much the unit adds to the weighted coverage when picked.\n"
        "- **relevance**: adherence to the topic.\n"
        "- **combined**: how early the selection picks it.\n"
        "- **residual**: how poorly the kept text represents a cut unit; kept text stays neutral."
    ),
    "weighted_residual": (
        "Multiplies the residual by the topic weight, so only losses that matter for the chosen topic "
        "stand out. Available in residual mode."
    ),
    "condensed": "Shows the result: each cut group becomes a marker; click a marker to expand it in place.",
    "collapse_all": "Folds every expanded marker back.",
}

TAU_OFF_NOTE = (
    "Topic weighting is off: every unit weighs the same, so theme and query change only the "
    "adherence heatmap, not which units are kept."
)

_POLICY_HELP = (
    "How {kind} blocks are treated. Blocks are never split.\n\n"
    "- **select**: they compete with the other units.\n"
    "- **keep**: always kept, and counted in the budget.\n"
    "- **drop**: always cut, and left out of the coverage."
)


_REFERENCES_HELP = (
    "How reference material is treated: sections titled References, Bibliography, External links, "
    "See also and the like (in several languages, subsections included) and LaTeX bibliography blocks.\n\n"
    "- **drop** (default): always cut, behind one expandable marker, and left out of the coverage.\n"
    "- **select**: its units compete with the others.\n"
    "- **keep**: always kept, and counted in the budget."
)


def policy_help(kind: str) -> str:
    """Tooltip of the policy control of an atomic block kind such as ``code``, or of ``references``."""
    if kind == REFERENCES_POLICY_KEY:
        return _REFERENCES_HELP
    return _POLICY_HELP.format(kind=kind.replace("_", " "))
