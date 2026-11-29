# Configuration reference

Settings are read from `config.json`: the path given with `--config`, else `config.json` in the current directory, else at the project root. Every key is optional. Unknown keys are ignored with a warning; invalid values stop the program with a message. Dictionaries of named entries (`embedding.models`, `languages`, `selection.atomic_policies`) are merged over the built-in entries; `selection.budget` replaces the default as a whole. The CLI overrides any key with `--set dotted.key=value` (JSON values). MCP clients can change only selection parameters, per call. The GUI's "Save settings" rewrites the file in use (or creates `config.json` in the current directory) with its selection parameters, embedding model, device and list splitting, keeping every other value; with a query applied, the selection parameters go to `query_selection` instead of `selection`; the query itself is never saved, and keys Skim does not know are dropped. Its "Save as model defaults" writes the selection parameters into `embedding.models.<profile>.selection` (or its `query_selection` with a query applied) instead, and changes nothing else.

## `embedding`

| Key | Default | Description |
|---|---|---|
| `provider` | `"ollama"` | UnifiedAiClient provider. |
| `model` | `"bge-m3"` | Embedding model. |
| `url` | `null` | Provider endpoint; `null` keeps the client's own setting. Registered once with the client. |
| `timeout` | `null` | Seconds per request; `null` keeps the client's own setting. |
| `device` | `"cpu"` | `cpu` sends `num_gpu: 0` so the model stays off the GPU; `gpu` lets Ollama decide. Ollama only. |
| `keep_alive` | `"1m"` | How long Ollama keeps the embedding model loaded after a request. |
| `num_thread` | `null` | CPU threads for the model; `null` lets Ollama decide. |
| `batch_size` | `32` | Units per embedding request. |
| `oversize_policy` | `"split"` | Unit longer than the model context: `split` embeds it in pieces and averages them (the text stays whole); `error` stops with the unit ids. |
| `isolate_ratio` | `0.8` | Units estimated above this fraction of the context are sent alone. |
| `cache_sidecar` | `false` | Keep embeddings in `<document>.skim-embeddings.json`, reused while text, model and prefixes are unchanged. |
| `max_reported_context` | `8192` | Largest context taken from the provider for a model without a profile. Providers often report the whole window of the architecture (`embeddinggemma-2:270m` reports 262144), and Ollama reserves memory for all of `num_ctx`, so a larger value is capped. |
| `models` | see below | Per-model profiles. |

For Ollama every request carries `truncate: false`, `keep_alive`, the model context as `num_ctx` and as `num_batch`, and `num_gpu: 0` on the `cpu` device. Ollama embeds each input in one batch, so with its default `num_batch` of 2048 a longer input would be refused whatever `num_ctx` says. Other providers receive none of these options.

### `embedding.models.<name>`

| Key | Default | Description |
|---|---|---|
| `document_prefix` | `""` | Prepended to every unit before embedding. |
| `query_prefix` | `""` | Prepended to the query. |
| `context_tokens` | `2048` | Model context in tokens. |
| `selection` | `{}` | The model's default selection parameters: a partial `selection` section (see below), with `budget` given whole. |
| `query_selection` | `{}` | The model's defaults for calls with a query, in the same partial form (see [`query_selection`](#query_selection)). |

A model name is matched exactly, then without its `:tag`, then by the longest profile name it starts with: `embeddinggemma-2:270m` uses `embeddinggemma-2`, `embeddinggemma:latest` uses `embeddinggemma`, and `bge-m3-custom:q8` uses `bge-m3`. Without a match there are no prefixes, and the context is the one the provider reports for the model (Ollama reads it from the model file), capped at `max_reported_context`; when the provider cannot say, 2048 tokens are assumed. The report says which case applied.

| Profile | Document prefix | Query prefix | Context |
|---|---|---|---|
| `bge-m3` | none | none | 8192 |
| `embeddinggemma` (EmbeddingGemma v1) | `title: none \| text: ` | `task: search result \| query: ` | 2048 |
| `embeddinggemma-2` (every EmbeddingGemma 2 size) | `title: none \| text: ` | `task: search result \| query: ` | 2048 |
| `nomic-embed-text` | `search_document: ` | `search_query: ` | 8192 |
| `mxbai-embed-large` | none | `Represent this sentence for searching relevant passages: ` | 512 |

The calibrated models share the same shape of defaults, listed below.
- Without a query: the section topic with `tau` 3, `dependency_penalty` 1.0 and `lexical_weight` 0.5.
- With a query (`query_selection`): the query topic (`"theme_mode": null` undoes `section`) with `tau` 0.3, rank normalisation and a 30% ceiling, because `min_coverage` saturates with a small `tau`.

They differ only in the coverage target. The same length, about half of the original, needs a different target on each model, because their similarity ranges differ.

| Profile | `selection.budget` | `query_selection.budget` |
|---|---|---|
| `bge-m3` | `{"min_coverage": 0.87}` | `{"ratio": 0.3}` |
| `embeddinggemma` | `{"min_coverage": 0.84}` | `{"ratio": 0.3}` |
| `embeddinggemma-2` | `{"min_coverage": 0.93}` | `{"ratio": 0.3}` |

`nomic-embed-text`, `mxbai-embed-large` and models without a profile use the global defaults: no `tau` (pure coverage), `min_coverage` 0.9, and no query layer. A coverage target is model-specific: do not reuse one across model families.

## `implementation`

`"auto"` (default) uses numpy when installed and pure Python otherwise; `"python"` and `"numpy"` force one, and `"numpy"` without numpy is an error. Both give the same selections; scores agree within 1e-9.

## `segmentation`

| Key | Default | Description |
|---|---|---|
| `default_language` | `"en"` | Language when detection is inconclusive; must have an entry in `languages`. |
| `max_section_tokens` | `1200` | A section's own content above this size is split into synthetic sections. |
| `min_section_units` | `3` | Smallest synthetic section, in units. |
| `split_list_items` | `true` | Split each list item into sentences, like a paragraph; the sentences after the first lean on it, like a sentence opening with a connective (see `dependency_penalty`). `false` keeps every item as one unit. |
| `atomic_chunk_tokens` | `40` | Tables and code blocks longer than this are represented in the coverage by pieces of about this size (groups of rows, each with the header row, or groups of lines), so a large block weighs as much as the text it holds and is no longer always cut for its cost. All the pieces of a block weigh together at most as much as two units, so a long code block cannot outweigh the prose around it. The block is still kept or cut whole. Changing it re-embeds the document. `0` treats every block as one unit of coverage. |
| `reference_headings` | `null` | Heading titles that mark a reference section (its subsections included). `null` uses the built-in list, matched in every language: References, Bibliography, Works cited, Sources, See also, External links, Further reading and their Italian, French, German, Spanish and Portuguese equivalents (Bibliografia, Riferimenti, Fonti, Collegamenti esterni, Einzelnachweise, Weblinks...). A list replaces it. Titles are compared ignoring case, accents, a leading section number (`7.`, `IV.`), inline markup and a final colon; "Notes" is not in the list. |

## `languages.<code>`

| Key | Default | Description |
|---|---|---|
| `token_chars` | `4.4` (`en`), `3.9` (`it`); `4.0` for a language added without it | Characters per estimated token. The built-in values were measured on Markdown with the tokenizers of bge-m3, embeddinggemma and an LLM (qwen3.5), and set slightly below the average so the estimate stays a little above the real count: dense code and tables tokenise up to 20% denser. |
| `abbreviations` | built-in | Words whose final period does not end a sentence, lower case, without the period. Replaces the built-in list. |
| `connectives` | built-in | Opening words or phrases that make a unit dependent on the previous one. Replaces the built-in list. |

Built-in lists exist for `en` and `it`; another language code uses the English lists unless it provides its own.

## `selection`

Defaults of the selection parameters. Each can also be passed per call (CLI flags, MCP arguments, `SelectionParams`).

A parameter not given in the call is resolved in this order:
1. for a call with a query, a key present in the file's [`query_selection`](#query_selection);
2. for a call with a query, the `query_selection` of the embedding model's profile;
3. a key present in this section of the file;
4. the `selection` of the embedding model's profile;
5. the global default in the table below.

The more specific layer wins: with a query, the profile's query defaults beat the file's general `selection`. Within a layer the file beats the profile.

Keep in this section only what you want to pin for every model: a file copied whole from `config.json.example`, or saved with the GUI's "Save settings", sets every key, and then the model profiles no longer apply. In the GUI, "Load model defaults" still loads them when you switch model.

| Key | Default | Description |
|---|---|---|
| `theme_mode` | `null` | `document`, `section`, `query`, `mixed`; `null` means `query` with a query, else `document`. The document and section topics are the embedding of each section's text, the document's being the length-weighted mean of its sections'. They follow what the text is about, so thesis and definition sentences gain adherence and generic sentences and boilerplate lose it. Reference material and front matter are never part of the passages, whatever the policies; a section with nothing else takes its nearest ancestor's topic, else the document's. The passages are embedded once per analysis, the first time a topic is needed (about 15% more embedding time). The topic changes the selection only with `tau`; without it, only the reported adherence. |
| `mixed_centroid` | `"document"` | Topic blended with the query in `mixed` mode: the `document`'s or the unit's `section`'s. |
| `gamma` | `0.5` | Weight of the query in `mixed` mode. |
| `tau` | `null` | Topic temperature; `null` gives uniform weights (pure coverage). |
| `budget` | `{"min_coverage": 0.9}` | One of `ratio` (0 to 1], `max_tokens`, `min_coverage` (0 to 1]. The calibrated models have their own target. |
| `cost_exponent` | `1.0` | Exponent `r` of the cost in the gain/cost ratio; 0 ignores length. |
| `dependency_penalty` | `1.0` | Factor `p` removed from the gain of a dependent unit whose predecessor is cut. A unit is dependent when it opens with a connective of its language, or when it is a later sentence of a list item split into sentences. |
| `lexical_weight` | `0.5` | Weight of the bonus for rare terms, numbers and capitalised words. The bonus is scaled by the unit's topic weight, so with `tau` it only rewards on-topic units. |
| `relevance_normalization` | `"zscore"` | `zscore` or `rank`. |
| `atomic_policies` | see below | `keep`, `drop` or `select` per atomic block kind, and for `references`. |

Default policies: `code`, `table`, `math` and `html` are `select`; `image` is `keep`; `front_matter` and `references` are `drop`.

`references` applies to reference material whatever its kind: every unit of a reference section (see `segmentation.reference_headings`), the content of a LaTeX `thebibliography` environment, and paragraphs made only of bibliography commands (`\printbibliography`, `\addbibresource{…}`...), and link lists: a list, table or paragraph with at least 3 links whose anchors make up at least 70% of its visible letters and digits (site navigation, navboxes, tag lines). With `drop` it is cut behind one marker that can be expanded, and stays out of the coverage: it has weight 0, is not part of the document and section topics, does not count towards `min_coverage`, and reports residual 0.

## `query_selection`

Defaults for calls with a non-empty query: a partial `selection` section with the same keys and rules, `{}` by default, applied over every `selection` layer (see the order above). Use it for what should differ when a query is given, for example `{"tau": 0.3, "relevance_normalization": "rank"}`, or `{"theme_mode": null}` to undo a general `theme_mode: section` so that the query is the topic. The calibrated profiles fill their own `query_selection` (see above), so with them a query changes the selection out of the box. For a model without a profile, and with this section empty, a query alone does not change the selection: it only matters with `tau`.

## `state`

| Key | Default | Description |
|---|---|---|
| `sidecar` | `false` | Also save each result to `<document>.skim-<result_id>.json` so it can be expanded after a restart (MCP `skim_expand_groups` with `path`). |
| `max_results` | `64` | Results kept in memory for `expand`. |
