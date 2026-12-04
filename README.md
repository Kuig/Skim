# Skim

## Overview

Skim condenses a Markdown or plain-text document by **selecting** parts of the original (sentences, list items, code blocks, tables, formulas) instead of rewriting them. No generative model is involved: the only model is an embedding model (bge-m3, EmbeddingGemma or similar) served by Ollama through [UnifiedAiClient](https://github.com/Kuig/UnifiedAiClient).

The kept units are chosen to cover the document as a whole, or a query, as well as possible (weighted facility-location coverage), so redundant passages go first. Every run of cut text is replaced by a marker that can be expanded back to the original:

```markdown
## Details

Embeddings map text to vectors. […#3 · 2 sentences · ~41 tok] Search engines rank documents by distance.

- First detail about vectors.
- […#4 · 2 list items · ~22 tok]

## Ending

[…#5 · section · 6 sentences · ~190 tok]
```

Front matter, reference sections (References, Bibliography, External links and their equivalents in several languages) and link lists (navigation, navboxes, tag lines) are cut by default behind a single marker and left out of the coverage. Set the `references` policy to `select` to let them compete.

Main users are LLMs, through the MCP tools (a cheap pre-filter before putting a document in a context window, or query-oriented condensation of search results); people explore documents and scores in the GUI.

**Declared limit.** Dense embeddings capture what a passage is about better than its exact content: numbers, negations and exceptions inside cut text can be lost. Skim guarantees semantic coverage and topical adherence, not informational fidelity. Cuts are reversible, and each cut group reports a *residual* (how poorly the kept text represents it) so the caller knows which markers to expand first.

| Interface | Command |
|---|---|
| CLI | `skim condense`, `skim analyze` |
| MCP server (stdio) | `skim mcp`: tools `skim_condense_text`, `skim_analyze_text`, `skim_expand_groups` |
| Python library | `from skim import condense, analyze, expand` |
| Streamlit GUI | `skim gui` |

## Installation

```bash
git clone https://github.com/Kuig/Skim.git
cd Skim
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements_prod.txt
```

For development next to a local UnifiedAiClient checkout, use `pip install -r requirements_dev.txt` instead. Optional extras: `numpy` (faster vector arithmetic; the pure-Python path gives the same selections) and `gui` (Streamlit): `pip install .[numpy,gui]`.

Pull an embedding model in Ollama:

```bash
ollama pull bge-m3
```

## Configuration

Settings live in `config.json` (current directory first, then the project root). The file is optional; copy `config.json.example` and keep only what you change:

```json
{
    "embedding": {
        "model": "embeddinggemma",
        "spare_gpu": true,
        "keep_alive": "1m"
    },
    "selection": {
        "atomic_policies": {"code": "keep"}
    }
}
```

By default embeddings **spare the GPU**, so a chat model already loaded in VRAM (the one calling Skim, say) is not evicted: an embedding model that is already loaded is used where it is, and one that is not loads on the CPU while another model holds GPU memory, normally otherwise. Set `"spare_gpu": false` to let Ollama decide. Model prefixes (EmbeddingGemma's task prompts, for instance) are applied automatically for known models, and so are the calibrated coverage targets behind the length presets of bge-m3 and EmbeddingGemma; other models use the mean of those targets. Every key is described in [docs/configuration.md](docs/configuration.md). No API key is needed for Ollama; other providers read their credentials through UnifiedAiClient.

## Usage

### CLI

```bash
skim condense report.md --length short --output report.short.md
skim condense notes.txt --query "budget decisions"
skim condense report.md --max-tokens 1500 --json > result.json
skim condense report.md --plain-markers > report.plain.md
skim analyze report.md --query "risks" > scores.json
```

`--length` is `short`, `medium` (the default) or `long`: about 40, 55 and 70% of a typical document, or 20, 30 and 40% with `--query`. Without a query the exact length adapts to the document, since each preset is a coverage target calibrated for the embedding model. With a query the selection concentrates on the passages about it. `--max-tokens` is a hard ceiling in estimated tokens (markers and headings included) instead of a preset. `--plain-markers` shows each cut as a plain `[...]`, without group id and size (not with `--json`, whose text keeps the numbered markers). The "advanced" flags set the budget directly (`--ratio`, a ceiling as a fraction of the original; `--min-coverage`, the shortest text reaching that weighted coverage) or the lexical bonus (`--lexical-weight`); at most one budget may be given. Other flags: `--policy KIND=POLICY`, `--language`, `--input-format`; `--set KEY=VALUE` overrides any setting (`--set embedding.batch_size=16`). The condensed text goes to standard output (log lines go to standard error) unless `--output` is given; it is written as UTF-8 with the input's own line endings, and `-` reads UTF-8 from standard input. `skim condense --help` lists everything.

The CLI has no `expand` command: each call is a separate process. Use `--structured-output result.json`, whose groups carry the offsets of the hidden text, or the MCP server or GUI, which keep results in memory.

### MCP

Register the server in the MCP client configuration:

```json
{
    "mcpServers": {
        "skim": {
            "command": "C:/path/to/Skim/.venv/Scripts/skim.exe",
            "args": ["mcp", "--config", "C:/path/to/Skim/config.json"]
        }
    }
}
```

- `skim_condense_text(text | path, query, length | max_tokens, atomic_policies, language, input_format, structured)` returns a header line with the `result_id`, then the condensed text (or the JSON result with `structured=True`).
- `skim_expand_groups(result_id, group_ids, render, path)` returns the hidden text of the given markers, or the whole text with them expanded.
- `skim_analyze_text(...)` returns per-unit scores and, with a budget, the hypothetical selection.

Clients choose the query, the length (or a token ceiling) and the block policies; model, GPU sparing, implementation and the other selection settings stay in the server's settings. The server caches analyses, so calling again with other parameters costs no new embeddings.

### Library

```python
from skim import SelectionParams, BudgetSpec, condense, expand

result = condense(path="report.md", query="security risks",
                  params=SelectionParams(budget=BudgetSpec(length="short")))
print(result.text)
worst = max(result.groups, key=lambda g: g.residual_max)
print(expand(result.result_id, [worst.id])[worst.id])
```

To try many parameter sets on one document, embed it once with `prepare_analysis()` (or an `AnalysisCache`) and pass `analysis=` to `condense()` / `analyze()`. A result renders and expands itself too: `result.render([worst.id])`, `result.render(plain=True)`, `result.expand([worst.id])`.

#### API Reference

- `condense(text=None, *, path=None, query=None, params=None, settings=None, language=None, input_format=None, analysis=None, cache=None, store=None, client=None) -> SkimResult`: condense a document; give exactly one of `text`, `path` and a ready `analysis` (with `analysis`, `language`, `input_format`, `cache` and `client` must not be given either). A file is read as UTF-8 exactly as it is, so offsets point into it.
  - `query`: optional; with a query the selection concentrates on it and a length preset becomes a ceiling. A blank query counts as none.
  - `params`: `SelectionParams` (`budget`, lexical weight, atomic policies); defaults come from the settings. An empty budget means the settings' budget, else `medium`.
  - `settings`: `SkimSettings`; defaults to `SkimSettings.load()`.
  - `store`: `ResultStore` keeping results for `expand`; defaults to a process-wide store built from the settings' `state` section.
- `SkimResult`: `text`, `units`, `groups`, `sections`, `report`, `result_id`; `render(expanded=(), plain=False)` and `expand(group_ids)` work from the original text it carries (left out of `to_json()`). Each unit record has `kept`, `group_id`, `weight`, `adherence` (to the topic), `coverage_gain` (when picked in the greedy order), `combined`, `rank`, `residual` and `covered_by`; the report has the figures, the budget applied and the `focus` (`section` or `query`).
- `analyze(text=None, *, path=None, query=None, params=None, ...) -> AnalyzeResult`: per-unit scores without condensing; when `params` has a budget, also the hypothetical selection (the settings' budget is not applied).
- `ResultStore(max_results=64, sidecar=False)` or `ResultStore.from_settings(settings)`: keeps results for `expand`, in memory and, with `sidecar=True`, next to the input document. Safe to share between threads, like `AnalysisCache`.
- `expand(result_id, group_ids, *, store=None, path=None) -> dict[int, str]`: original text of cut groups.
- `render_partial(result_id, expanded, *, store=None, path=None, plain=False) -> str`: the result with some groups expanded; `plain=True` shows a plain `[...]` instead of the other markers.
- `prepare_analysis(text, settings, *, input_format=None, language=None, source_path=None, client=None) -> AnalysisData`: the embedding phase alone, reusable across selections.
- `build_params(settings=None, *, length=None, ratio=None, max_tokens=None, min_coverage=None, lexical_weight=None, atomic_policies=None) -> SelectionParams`: defaults from the settings (`SkimSettings.load()` when none are given) with individual values replaced; the budget is the one given here, else empty.
- Errors: `ParameterError` (bad or contradictory parameters, an input file that is missing or not UTF-8), `BudgetTooSmallError` (ceiling below headings, kept blocks and markers; carries `min_tokens`), `EmbeddingContextError`, `EmbeddingProviderError` (the embedding provider failed: server down, unknown model, timeout), `UnknownResultError`, `ConfigurationError`; all subclass `SkimError`.

### GUI

```bash
skim gui report.md
```

The sidebar holds the document (path or file picker, list splitting, embedding model from those the provider offers, GPU sparing, "Analyse" button), the query, the length (a preset, whose meaning for the analysed model, or the chosen one before any analysis, is shown below it, or a custom budget), more parameters (lexical weight, block policies) and "Save settings", which writes everything but the query to the settings file in use. The main area shows the report, the document, the selected units and "Save output", which downloads the condensed text as shown, with numbered markers or plain `[...]`. The heatmap colours each unit by coverage, adherence, combined score or residual (optionally weighted by topic weight); the condensed view replaces cut groups with markers that expand on click. Click two units to see their similarity; click a cut unit to see which kept unit covers it. Only "Analyse" computes embeddings: every other control reruns the selection instantly. Results stay in the session; the GUI never saves them next to the document. A provider failure (Ollama not running, an unknown model) is shown in an error box. The "?" icon of each control explains what it does to the selection.

### Windows Context Menu Integration

To add **Open with Skim** to the Explorer right-click menu of `.md`, `.markdown` and `.txt` files:

1. Create the `.venv` and install the project (see [Installation](#installation)).
2. Run `Windows Integration/generate_registry_files.ps1` in PowerShell. It writes `register.reg` and `unregister.reg` next to itself, with the paths of this checkout.
3. Double-click `register.reg` and confirm. `unregister.reg` removes the entry.

Run the script again, then `register.reg`, after moving the project folder.

The entry opens the GUI with the file as its input. `Windows Integration/launch_gui.bat`, which the entry runs, also starts the GUI with a double-click, or with the document dropped on it. If the GUI cannot start, the console window stays open with the error.

## Architecture

The internal design (parsing into an exact tiling of the original, the embedding phase, the greedy selection, markers and reversibility) is described in [ARCHITECTURE.md](ARCHITECTURE.md).

Further documentation:

- [docs/configuration.md](docs/configuration.md): every setting and its default.
- [docs/selection.md](docs/selection.md): choosing a length, using a query, reading residuals, known limits.
