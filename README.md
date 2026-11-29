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
        "device": "cpu",
        "keep_alive": "1m"
    },
    "selection": {
        "atomic_policies": {"code": "keep"}
    }
}
```

By default embeddings run **on CPU** (`num_gpu: 0`), so a chat model already loaded in VRAM is not evicted; set `"device": "gpu"` to let Ollama decide. Model prefixes (EmbeddingGemma's task prompts, for instance) are applied automatically for known models. So are calibrated selection defaults (coverage target, dependency penalty, lexical weight) for bge-m3 and EmbeddingGemma. A key in `selection` overrides them for every model, so keep there only what you want to pin. Every key is described in [docs/configuration.md](docs/configuration.md). No API key is needed for Ollama; other providers read their credentials through UnifiedAiClient.

## Usage

### CLI

```bash
skim condense report.md --ratio 0.4 --output report.short.md
skim condense notes.txt --query "budget decisions" --tau 0.3 --min-coverage 0.8
skim condense report.md --max-tokens 1500 --json > result.json
skim analyze report.md --query "risks" > scores.json
```

Budget flags are mutually exclusive: `--ratio` and `--max-tokens` are hard ceilings in estimated tokens (markers and headings included), `--min-coverage` keeps the shortest text that reaches that weighted coverage. Without one, the default applies: the budget set in `config.json`, else the embedding model's calibrated target (`min_coverage` 0.87 for bge-m3, 0.84 for embeddinggemma, 0.93 for embeddinggemma-2; with a query, a 30% ceiling), else 0.9. Other flags: `--theme-mode`, `--gamma`, `--tau`, `--cost-exponent`, `--dependency-penalty`, `--lexical-weight`, `--policy KIND=POLICY`, `--language`, `--input-format`; `--set KEY=VALUE` overrides any setting (`--set embedding.batch_size=16`). The condensed text goes to standard output (log lines go to standard error) unless `--output` is given. `skim condense --help` lists everything.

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

- `skim_condense_text(text | path, query, ratio | max_tokens | min_coverage, theme_mode, gamma, tau, dependency_penalty, lexical_weight, atomic_policies, language, input_format, structured)` returns a header line with the `result_id`, then the condensed text (or the JSON result with `structured=True`).
- `skim_expand_groups(result_id, group_ids, render, path)` returns the hidden text of the given markers, or the whole text with them expanded.
- `skim_analyze_text(...)` returns per-unit scores and, with a budget, the hypothetical selection.

Only selection parameters are exposed to clients; model, device and implementation stay in the server's settings. The server caches analyses, so calling again with other parameters costs no new embeddings.

### Library

```python
from skim import SelectionParams, BudgetSpec, condense, expand

result = condense(path="report.md", query="security risks",
                  params=SelectionParams(tau=0.3, budget=BudgetSpec(ratio=0.4)))
print(result.text)
worst = max(result.groups, key=lambda g: g.residual_max)
print(expand(result.result_id, [worst.id])[worst.id])
```

To try many parameter sets on one document, embed it once with `prepare_analysis()` (or an `AnalysisCache`) and pass `analysis=` to `condense()` / `analyze()`.

#### API Reference

- `condense(text=None, *, path=None, query=None, params=None, settings=None, language=None, input_format=None, analysis=None, cache=None, store=None, client=None) -> SkimResult`: condense a document; give `text`, `path` or a ready `analysis`.
  - `params`: `SelectionParams` (theme mode, `gamma`, `tau`, `budget`, cost exponent, dependency penalty, lexical weight, normalisation, atomic policies); defaults come from the settings.
  - `settings`: `SkimSettings`; defaults to `SkimSettings.load()`.
  - `store`: `ResultStore` keeping results for `expand`; defaults to a process-wide store.
- `analyze(text=None, *, path=None, query=None, params=None, budget=None, ...) -> AnalyzeResult`: per-unit scores without condensing; with `budget`, also the hypothetical selection.
- `expand(result_id, group_ids, *, store=None, path=None) -> dict[int, str]`: original text of cut groups.
- `render_partial(result_id, expanded, *, store=None, path=None) -> str`: the result with some groups expanded.
- `prepare_analysis(text, settings, *, input_format=None, language=None, source_path=None, client=None) -> AnalysisData`: the embedding phase alone, reusable across selections.
- `build_params(settings=None, **overrides) -> SelectionParams`: defaults from the settings with individual values replaced.
- Errors: `ParameterError` (bad or contradictory parameters), `BudgetTooSmallError` (ceiling below headings, kept blocks and markers; carries `min_tokens`), `EmbeddingContextError`, `UnknownResultError`, `ConfigurationError`; all subclass `SkimError`.

### GUI

```bash
skim gui report.md
```

The sidebar holds the document (path or file picker, list splitting, embedding model from those the provider offers, CPU or GPU device, "Analyse" button), the selection parameters (with "Load model defaults", switching model resets them to that model's calibrated defaults), "Save settings", which writes everything but the query to the settings file in use, and "Save as model defaults", which stores the selection parameters in the chosen model's profile; the main area shows the report, the document and the selected units. The heatmap colours each unit by coverage, adherence, combined score or residual (optionally weighted by topic weight); the condensed view replaces cut groups with markers that expand on click. Click two units to see their similarity; click a cut unit to see which kept unit covers it. Only "Analyse" computes embeddings: every other control reruns the selection instantly. The "?" icon of each control explains what it does to the selection.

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
- [docs/selection.md](docs/selection.md): choosing a budget, tuning `tau`, reading residuals, known limits.
