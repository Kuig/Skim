# Configuration reference

Settings are read from `config.json`: the path given with `--config`, else `config.json` in the current directory, else at the project root. Every key is optional. Unknown keys are ignored with a warning; invalid values stop the program with a message. Dictionaries of named entries (`embedding.models`, `languages`, `selection.atomic_policies`) are merged over the built-in entries; `selection.budget` replaces the default as a whole. The CLI overrides any key with `--set dotted.key=value` (JSON values). MCP clients choose, per call, the query, the length or a token ceiling, and the block policies. The GUI's "Save settings" rewrites the file in use (or creates `config.json` in the current directory) with its selection parameters, embedding model, GPU sparing and list splitting, keeping every other value; the query itself is never saved, and keys Skim does not know are dropped.

## `embedding`

| Key | Default | Description |
|---|---|---|
| `provider` | `"ollama"` | UnifiedAiClient provider. |
| `model` | `"bge-m3"` | Embedding model. |
| `url` | `null` | Provider endpoint; `null` keeps the client's own setting. Registered once with the client. |
| `timeout` | `null` | Seconds per request; `null` keeps the client's own setting. |
| `spare_gpu` | `true` | Leave the GPU to the models already on it, such as the chat model calling Skim. An embedding model already loaded is used where it is, as it is; one that is not loads on the CPU while another model holds GPU memory, and normally when none does. `false` lets Ollama decide, which may evict another model. Ollama only. |
| `keep_alive` | `"1m"` | How long Ollama keeps the embedding model loaded after a request. |
| `num_thread` | `null` | CPU threads for the model; `null` lets Ollama decide. |
| `batch_size` | `32` | Units per embedding request. |
| `oversize_policy` | `"split"` | Unit longer than the model context: `split` embeds it in pieces and averages them (the text stays whole); `error` stops with the unit ids. |
| `isolate_ratio` | `0.8` | Units estimated above this fraction of the context are sent alone. |
| `cache_sidecar` | `false` | Keep embeddings in `<document>.skim-embeddings.json`, reused while text, model and prefixes are unchanged. |
| `max_reported_context` | `8192` | Largest context taken from the provider for a model without a profile. Providers often report the whole window of the architecture (`embeddinggemma-2:270m` reports 262144), and Ollama reserves memory for all of `num_ctx`, so a larger value is capped. |
| `models` | see below | Per-model profiles. |

For Ollama every request carries `truncate: false`, `keep_alive`, and the model context as `num_ctx` and as `num_batch`. Ollama embeds each input in one batch, so with its default `num_batch` of 2048 a longer input would be refused whatever `num_ctx` says. Other providers receive none of these options, and `spare_gpu` is never sent to them.

With `spare_gpu`, UnifiedAiClient reads Ollama's loaded models before every request. An instance the same Skim process loaded is reused with the options it was loaded with, so it stays where it was put for the whole analysis. An instance loaded by another program (another Skim process included) is reused without load options or `keep_alive`, keeping its own context and residency:

- a context smaller than the profile's only means that more units overflow and are embedded in pieces (`oversize_policy` applies);
- Ollama does not report the `num_batch` an instance was loaded with, and resolves a missing one to its default of 2048. An instance loaded with another value (by a second Skim process, say) is therefore reloaded with Ollama's defaults, on the GPU if there is room, and inputs over 2048 tokens are embedded in pieces, with the over-long unit warning. Set `spare_gpu` to `false` if this matters.

### `embedding.models.<name>`

| Key | Default | Description |
|---|---|---|
| `document_prefix` | `""` | Prepended to every unit before embedding. |
| `query_prefix` | `""` | Prepended to the query. |
| `context_tokens` | `2048` | Model context in tokens. |
| `length_targets` | `null` | Coverage target (`min_coverage`) of each length preset for a call without a query: `{"short": …, "medium": …, "long": …}`, each in (0, 1], increasing. `null` uses the mean of the built-in profiles' targets. |

A model name is matched exactly, then without its `:tag`, then by the longest profile name it starts with: `embeddinggemma-2:270m` uses `embeddinggemma-2`, `embeddinggemma:latest` uses `embeddinggemma`, and `bge-m3-custom:q8` uses `bge-m3`. Without a match there are no prefixes, and the context is the one the provider reports for the model (Ollama reads it from the model file), capped at `max_reported_context`; when the provider cannot say, 2048 tokens are assumed. The report says which case applied.

| Profile | Document prefix | Query prefix | Context |
|---|---|---|---|
| `bge-m3` | none | none | 8192 |
| `embeddinggemma` (EmbeddingGemma v1) | `title: none \| text: ` | `task: search result \| query: ` | 2048 |
| `embeddinggemma-2` (every EmbeddingGemma 2 size) | `title: none \| text: ` | `task: search result \| query: ` | 2048 |

The length presets aim at about 40, 55 and 70% of a typical document. A coverage target gives a different length on each model, because their similarity ranges differ, so each profile has its own:

| Profile | `short` | `medium` | `long` |
|---|---|---|---|
| `bge-m3` | 0.815 | 0.87 | 0.925 |
| `embeddinggemma` | 0.775 | 0.84 | 0.91 |
| `embeddinggemma-2` | 0.89 | 0.93 | 0.955 |
| any other model (the mean) | 0.825 | 0.88 | 0.93 |

A model without a profile has no prefixes; add a profile with its prefixes, and with `length_targets` measured for it, to use it at its best. With a query the presets are ceilings of 20, 30 and 40% of the original for every model.

## `implementation`

`"auto"` (default) uses numpy when installed and pure Python otherwise; `"python"` and `"numpy"` force one, and `"numpy"` without numpy is an error. Both give the same selections; scores agree within 1e-9.

## `segmentation`

| Key | Default | Description |
|---|---|---|
| `default_language` | `"en"` | Language when detection is inconclusive; must have an entry in `languages`. |
| `max_section_tokens` | `1200` | A section's own content above this size is split into synthetic sections. |
| `min_section_units` | `3` | Smallest synthetic section, in units. |
| `split_list_items` | `true` | Split each list item into sentences, like a paragraph; the sentences after the first lean on it, like a sentence opening with a connective: they are not kept while the first one is cut. `false` keeps every item as one unit. |
| `reference_headings` | `null` | Heading titles that mark a reference section (its subsections included). `null` uses the built-in list, matched in every language: References, Bibliography, Works cited, Sources, See also, External links, Further reading and their Italian, French, German, Spanish and Portuguese equivalents (Bibliografia, Riferimenti, Fonti, Collegamenti esterni, Einzelnachweise, Weblinks...). A list replaces it. Titles are compared ignoring case, accents, a leading section number (`7.`, `IV.`), inline markup and a final colon; "Notes" is not in the list. |

## `languages.<code>`

| Key | Default | Description |
|---|---|---|
| `token_chars` | `4.4` (`en`), `3.9` (`it`); `4.0` for a language added without it | Characters per estimated token. The built-in values were measured on Markdown with the tokenizers of bge-m3, embeddinggemma and an LLM (qwen3.5), and set slightly below the average so the estimate stays a little above the real count: dense code and tables tokenise up to 20% denser. |
| `abbreviations` | built-in | Words whose final period does not end a sentence, lower case, without the period. Replaces the built-in list. |
| `connectives` | built-in | Opening words or phrases that make a unit dependent on the previous one. Replaces the built-in list. |

Built-in lists exist for `en` and `it`; another language code uses the English lists unless it provides its own.

## `selection`

Defaults of the selection parameters, the same for every embedding model and for calls with or without a query. Each can also be passed per call (CLI flags, `SelectionParams`; MCP clients pass the length, a token ceiling and the policies).

The topic the selection follows is not a setting: the presence of a query chooses it. Without a query each unit is weighed by its closeness to the topic of its own section (the embedding of the section's text), gently; with a query, by its closeness to the query, sharply, so the result concentrates on the passages about it. Reference material and front matter are never part of the section topics, whatever the policies; a section with nothing else takes its nearest ancestor's topic, else the document's. The section passages are embedded once per analysis (about 15% more embedding time).

| Key | Default | Description |
|---|---|---|
| `budget` | `{"length": "medium"}` | One of `length` (`short`, `medium`, `long`; see the presets above), `ratio` (0 to 1], `max_tokens`, `min_coverage` (0 to 1]. The budget of a condensation that gives none; an analysis (`analyze`) selects only when its call gives a budget. With a query, `min_coverage` is reached with very little text, because the weights concentrate on a few units: prefer a length or a ceiling. |
| `lexical_weight` | `0.5` | Weight of the bonus for rare terms, numbers and capitalised words. The bonus is scaled by the unit's topic weight, so it only rewards on-topic units. A unit is dependent when it opens with a connective of its language, or when it is a later sentence of a list item split into sentences. A dependent unit whose predecessor is cut gets no coverage gain, only its lexical bonus, so it is kept after its predecessor or not at all. |
| `atomic_policies` | see below | `keep`, `drop` or `select` per atomic block kind, and for `references`. |

Default policies: `code`, `table`, `math` and `html` are `select`; `image` is `keep`; `front_matter` and `references` are `drop`.

`references` applies to reference material whatever its kind: every unit of a reference section (see `segmentation.reference_headings`), the content of a LaTeX `thebibliography` environment, and paragraphs made only of bibliography commands (`\printbibliography`, `\addbibresource{…}`...), and link lists: a list, table or paragraph with at least 3 links whose anchors make up at least 70% of its visible letters and digits (site navigation, navboxes, tag lines). With `drop` it is cut behind one marker that can be expanded, and stays out of the coverage: it has weight 0, is not part of the document and section topics, does not count towards `min_coverage`, and reports residual 0.

## `state`

| Key | Default | Description |
|---|---|---|
| `sidecar` | `false` | Also save each result to `<document>.skim-<result_id>.json` so it can be expanded after a restart (MCP `skim_expand_groups` with `path`). The CLI and the MCP server follow it; the GUI never saves results. A sidecar that cannot be written only costs a warning. |
| `max_results` | `64` | Results kept in memory for `expand`. |

**Sidecar files and the MCP server.** An MCP client may give any `path` the server's account can read. With `state.sidecar` or `embedding.cache_sidecar` on, the server also writes `<document>.skim-….json` next to that document, wherever it is. Leave both off for a server whose clients you do not trust with write access next to the files they name.
