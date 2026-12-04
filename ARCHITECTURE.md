# Architecture

## Bird's eye view

Skim takes a document and returns a shorter one made only of passages of the original, in the original order, with every cut replaced by an expandable marker. The question it answers is "which sentences can go with the least loss of what the document (or a query) is about?", and it answers it with embeddings alone: no generative model ever runs.

Selection maximises a weighted facility-location coverage,

    F(S) = sum_i w(i) * max_{j in S} sim(i, j)

where `S` is the set of kept units, `sim` the cosine similarity of their embeddings clipped to `[0, 1]`, and `w(i)` a topic weight. Every cut unit should be represented by a kept one; the weight says how much that matters. A large table or code block is represented in the sum by pieces of itself (groups of rows or lines that share the block's weight, together at most two units' worth), while it is still kept or cut whole. Uniform weights give pure coverage, weights concentrated on a topic give topical condensation that is still diverse within the topic.

The work is split in two phases with very different costs. The **analysis** parses the text and embeds every unit (seconds to minutes on CPU). The **selection** scores, chooses and renders (milliseconds to about a second) and can be repeated with any parameters on the same analysis.

## Codemap

`skim.markdown_parser` reads Markdown (or plain text) block by block and produces a `ParsedDocument`: sections from headings, paragraphs, and **units** (sentences of prose, list items, and indivisible atomic blocks: code, tables, display math, HTML, images, front matter). Its output is a **tiling**: every character of the input belongs to exactly one `Span` (heading, unit or glue), and glue is everything structural between units (blank lines, bullets, quote prefixes, thematic breaks, link definitions). Units are found on a working copy where bullets and quote prefixes are blanked with spaces, so offsets never shift; a byte order mark at the start is glue. The parser also flags **reference material**: sections whose heading is a known reference title in any supported language, with their subsections, LaTeX bibliography blocks, and link lists (a list, table or paragraph with at least 3 links whose anchors make up at least 70% of its visible letters and digits: navigation, navboxes, tag lines). What the text of a block means lives in `skim.markdown_text`: the text each unit is embedded from, heading normalisation, link-list detection, and the fence and table-row rules that the parser and the coverage pieces of `skim.subunits` share, so a block and its pieces are embedded from the same text. `skim.sentences` splits prose with regular expressions and per-language abbreviations from `skim.language`, which also detects the language from stopword counts and lists the connectives that make a unit dependent on its predecessor.

`skim.embedding` turns unit texts into vectors through UnifiedAiClient. It writes the model's document and query prefixes, sends one `get_embeddings()` call per batch with per-call options (`keep_alive`, context size as both `num_ctx` and `num_batch`, `truncate: False`) and the `spare_gpu` flag, isolates units close to the context limit, and when a batch overflows retries its inputs one by one to find the culprit, which it either reports or embeds in pieces and averages. Any other failure of the provider becomes one `EmbeddingProviderError`. It also registers the endpoint and timeout with the client, and owns the optional sidecar cache of embeddings.

`skim.analysis` runs the expensive phase: parse, embed, normalise, call `skim.segmentation` to carve synthetic sections out of documents without headings or out of oversized sections (TextTiling-style valleys of similarity between consecutive units), and build one **coverage block** per leaf section with its similarity matrix. The matrix has one column per unit of the section (the candidates) and one row per client, what has to be represented: every unit, except that a table or code block longer than `subunits.PIECE_TOKENS` (40) is replaced by its **coverage pieces** from `skim.subunits`, embedded with the units in the same requests. A piece is fully covered by its own block, and any client sees a block with pieces through the best of the block and its pieces. The pieces of a block weigh together at most `subunits.MAX_PIECE_WEIGHT` (2) units' worth, so a short table keeps its weight while a long code block cannot outweigh the prose of its section. `AnalysisData` is the reusable result. Its data never changes after the analysis; what is derived later (query vectors, text themes, the layout, the lexical scores) is computed once, behind a lock, so one analysis can serve concurrent calls.

`skim.vector_ops` holds the two interchangeable backends, pure Python and numpy, for the handful of operations the other modules need (normalisation, block similarities, centroids, the vectorised marginal gains of a block and the cover update).

`skim.scoring` computes, for one set of parameters, each unit's policy (`references` for reference material whatever its kind, the kind's own policy for other atomic blocks, `select` for prose), the topic vector of each unit, the adherence normalised over the coverage universe (`drop` units get 0, so cut material never shifts the weights of the rest), the weights `exp(rel/tau)`, the lexical bonus (scaled by the topic weight, so it never outweighs the topic) and the dependency links. The **focus** is not a parameter: the presence of a query chooses it. Without a query each unit follows the text theme of its own section (the embedding of the section's text; a section without a passage of its own takes its nearest ancestor's theme, else the document's, the length-weighted mean of the sections) with `tau` 3 and z-score adherence, a mild preference for what each section is about. With a query every unit follows the query embedding with `tau` 0.3 and rank adherence, so the selection concentrates on it. Both were calibrated and found the same on every embedding model tried.

`skim.settings` holds the defaults. The selection parameters (`selection` section: budget, lexical weight, block policies) are the same for every model and call. What depends on the model is the meaning of a **length preset**: `SkimSettings.resolve_budget` turns `short`, `medium` or `long` into the coverage target the model's profile calibrated for it (about 40, 55 and 70% of a typical document; a model without a profile takes the mean of the built-in ones), or, for a call with a query, into a ceiling of 20, 30 or 40% of the original, the same for every model. An empty budget means "none given": `condense` then applies the settings' budget, else `medium`, and `analyze` makes no selection. `skim.api` resolves the budget once the embedding model of the analysis is known, so the CLI, MCP and GUI agree.

`skim.layout` knows the geometry of cut groups: which units form a group, where its hidden slice starts and ends, what its marker says, and the exact rendered length of any selection. `skim.selection` runs the greedy over that model: the ratio of weighted gain to cost in estimated tokens (markers included), lazy re-evaluation of only what each choice changes, the three budget modes, the single-unit comparison of Lin and Bilmes, the full greedy order that yields every unit's rank and scores, and the residuals.

`skim.rendering` turns kept units into `CutGroup` records and renders text with any subset of groups expanded, with numbered markers or, on request, a plain `[...]` in the same place; `skim.store` keeps results in memory (and, for a store built to do so, next to the document) for `expand`, behind a lock. `skim.api` ties everything into `condense`, `analyze` and `expand`, assembling the JSON-serialisable result types of `skim.models`; a `SkimResult` also carries the original text, so it renders and expands itself without a store.

The interfaces sit on top: `skim.__main__` (argparse CLI, which also launches the MCP server and the GUI), `skim.mcp_tools` (the three MCP tools), and `skim.gui` (Streamlit app, a pure view model, one custom component for the document pane, and a file picker run in a child process).

## Invariants

- **Extractive output.** Rendered text is original slices plus markers, nothing else. The only text written after a marker is a copy of original glue (a blank line, a bullet or a quote prefix) when a group would otherwise swallow a paragraph break. Units are never edited.
- **Exact reversibility.** Expanding every group gives the original back character for character. No whitespace is normalised, line endings included: files and standard input are read as they are, and output is written without newline translation, so offsets in results point into the input.
- **The ceiling holds.** With `ratio` or `max_tokens`, the estimated tokens of the rendered text never exceed the budget. Selection tracks the rendered length exactly, counting marker ids at their largest possible width.
- **Coverage stays local.** A unit can only be represented by units of its own leaf section. Adherence may still refer to the whole document or a query.
- **Units stay whole.** Coverage pieces exist only as rows of the coverage matrices; candidates, costs, markers and output are always whole units. Without pieces in a section its matrix is the square similarity of its units.
- **`drop` is outside the universe.** A `drop` unit (front matter and reference material by default) has weight 0, is not in `F(V)`, is not part of the text themes or of the adherence normalisation, and reports residual 0. The coverage target therefore measures only content that could be kept.
- **Selection never embeds, except on first use.** Everything after `prepare_analysis()` reuses its vectors; only a query not seen before costs one embedding, and the text themes embed each section's text the first time they are used (one passage per section, cached in `AnalysisData`). Shared state (analysis caches, result stores, the lazy values of an analysis) is locked, because the MCP server runs tool calls concurrently.
- **Same choices on both backends.** Every comparison that decides an outcome is rounded to a fixed number of decimals, and ties go to the earliest unit.
- **One renderer.** The CLI, MCP and GUI render from `CutGroup` records and the original text; none of them selects anything.
- **The core never imports the interfaces.** No core module imports `mcp`, `streamlit` or `skim.gui`. numpy is optional and imported only by `skim.vector_ops`.
- **Embedding options travel per call.** Skim never registers model options provider-wide, so a chat model used by the same process keeps its own settings.

## Boundaries

Between parsing and embedding sits the unit's `embed_text`: a cleaned copy (inline Markdown stripped, bullets and prefixes gone) used only to compute the vector. Output is always built from offsets into the original, never from `embed_text`.

Between analysis and selection sits `AnalysisData`. It is the only thing the selection needs, which is why the GUI and the MCP server can cache it and rerun selections freely.

Between selection and rendering sits the kept mask. `Layout` computes from it both the cost the greedy optimises and the groups the renderer prints, so the cost model and the output cannot disagree.

Between Skim and UnifiedAiClient sits `EmbeddingClient`, a three-method protocol: embed a batch, embed one text, and report the model's context (asked only for a model without a profile). The tests replace it with a deterministic fake that also reproduces the client's context-overflow error.

## Cross-cutting concerns

**Token estimates.** One estimator, characters divided by a per-language factor and rounded up, serves for unit sizes, budgets, marker labels and reports. It is approximate by design and says so in every report.

**Determinism.** Same text, parameters and embeddings give the same result, `result_id` included: the id is a hash of the analysis, the effective parameters, the query, the backend, the language and the cut groups, so two results that `expand` would answer differently never share an id.

**Errors.** The core raises typed exceptions, all `SkimError`: `ParameterError` (also for an input file that is missing or not UTF-8), `BudgetTooSmallError` with the smallest reachable size, `EmbeddingContextError`, `EmbeddingProviderError`, `UnknownResultError` (also for a saved result that cannot be read), `ConfigurationError`. The CLI turns them into a message and exit code 1 (a malformed flag is a usage error, exit code 2), the MCP tools into `ToolError`, the GUI into an error box; the GUI also turns any unexpected failure into an error box rather than a traceback.

**Logging.** Messages go through the project's multi-backend logger. The library logs the expensive steps (embedding, caches) but nothing while it selects; the CLI and the MCP server log each result's figures themselves. The CLI sends log lines to standard error whenever the condensed text goes to standard output, the MCP server always does, and the GUI shows the analysis log in the page.
