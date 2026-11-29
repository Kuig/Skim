# Choosing and tuning the selection

This guide shows how to get the condensation you want: which budget to use, how to focus on a topic, how to find what was lost, and what Skim cannot do.

## Pick a budget

Give one budget mode, or none to use the default, unless `config.json` sets one:
- without a query, the model's calibrated target (`min_coverage` 0.87 for bge-m3, 0.84 for embeddinggemma v1, 0.93 for embeddinggemma-2), else 0.9;
- with a query, a ceiling of 30% for the calibrated models.

- **The text must fit a context window.** Use a ceiling: `--max-tokens 2000`, or `--ratio 0.3` for a fraction of the original. The ceiling counts kept text, headings and markers, in estimated tokens.
- **You want to drop redundancy without losing topics, and length may vary.** Use `--min-coverage 0.85`. Skim keeps the shortest text whose weighted coverage reaches the target, so a repetitive document shrinks a lot and a dense one little. A higher target never gives a shorter text.
- **The original already fits.** It comes back unchanged and the report says so (`drop` blocks such as front matter are still removed).
- **The ceiling is too small.** Headings, `keep` blocks and markers alone may not fit. The error states the smallest size reachable; retry with at least that.

Markers cost about 8 tokens each, so on very short documents a low ratio may be impossible.

## Focus on a topic

```bash
skim condense report.md --query "security risks" --tau 0.3 --ratio 0.4
```

- `--query` makes the query the topic vector (`theme_mode` `query`). It changes the selection only with `tau`: with uniform weights the selection still covers everything.
  - Calls with a query take their own defaults from `query_selection` (in the settings file or the model profile).
  - The calibrated profiles (bge-m3, embeddinggemma, embeddinggemma-2) set `tau` 0.3 there, with rank normalisation and a 30% ceiling. So on them a query focuses the result out of the box.
  - For other models, set `tau` there once for every query.
- `--tau` sets how sharply the weights favour on-topic units: no `tau` is pure coverage, 1 is a gentle preference, 0.3 a strong one, 0.1 nearly topic-only. Selection stays diverse within the relevant part, because a unit similar to one already kept adds little.
- `--theme-mode section` measures adherence to each unit's own section, which keeps the sentences most typical of each section; `--theme-mode mixed --gamma 0.3` blends the query with the document topic (or, with `--mixed-centroid section`, the section's).
- The document and section topics are built from the embedding of each section's text, not from the mean of its sentences. They rank thesis and definition sentences higher and boilerplate (navigation, metadata) lower; with `--tau 1` and no query, boilerplate is kept no more often than content. Each section is embedded once per analysis, the first time a topic is needed (about 15% more embedding time).

Adherence is normalised within the document (z-scores, or ranks with `--relevance-normalization rank`), so a given `tau` behaves alike across embedding models with different similarity ranges.

With a query and `tau` ≤ 0.5, give a ceiling (`--ratio` or `--max-tokens`) instead of a coverage target. The weighted coverage saturates almost at once, so a `--min-coverage` budget returns very little text. With `tau` 0.1 or less nearly every weight vanishes, and the ceiling may be left largely unused.

## Shape the output

- `--cost-exponent` (default 1) trades value for length: 0 ignores length, 2 strongly prefers short sentences.
- `--dependency-penalty` (default 0.3, 1.0 for the calibrated models) discourages keeping a sentence that opens with "However", "This", "Inoltre"... when the sentence before it is cut, which would leave it dangling. The later sentences of a list item split into sentences are treated the same way, so an item's follow-up is not kept without its opening, which often carries its label ("**Pane in pentola:** …").
- `--lexical-weight 0.5` adds a bonus for rare terms, numbers and capitalised names, a partial remedy for embeddings' blindness to details. The calibrated models use 0.5 by default. The bonus is multiplied by the unit's topic weight, so with a query and `tau` an off-topic sentence full of figures gets no bonus.
- `--policy code=keep`, `--policy table=drop`: per block kind, `keep` always keeps (and counts in the budget), `drop` always cuts, `select` lets the block compete. Atomic blocks are never split. A large table or code block competes by the content it holds: in the coverage it counts as one piece per group of rows or lines (`segmentation.atomic_chunk_tokens`), so it is kept when nothing else says what it says, and cut when the prose around it already does. Its pieces weigh together at most as much as two units, so a long code listing or CLI reference does not take the budget from the prose.
- **Reference sections are cut by default.** Sections titled References, Bibliography, External links, See also and the like (in several languages), and LaTeX bibliographies, become one marker under their heading. So do link lists: a list, table or paragraph with at least 3 links whose anchors make up at least 70% of its text, such as site navigation, navboxes, "related posts" and tag lines. Lists of links with a description, and lists of plain terms, are content and are not affected. They are left out of the coverage, so they cost nothing and do not dilute the coverage target. To include them, use `--policy references=select` (they compete like prose) or `references=keep`. To expand them later, use the marker.

## Find what was lost

Every cut unit has a **residual**: 1 minus its similarity to the best kept unit of its section (1 when nothing in its section was kept). `drop` blocks (front matter, reference sections) are outside the coverage and report residual 0, so they never rank among the worst losses. Every cut group reports the maximum and mean residual of its units.

- An LLM using the MCP tool asks for `structured=True`, sorts groups by `residual_max`, and calls `skim_expand_groups` on the worst ones.
- In the GUI, the residual heatmap highlights poorly represented cut text; the weighted option multiplies by the topic weight, so only losses that matter for the chosen topic stand out. In the condensed view the markers take their group's residual.
- `skim analyze --ratio 0.4` gives the same numbers as JSON without rendering.

## Known limits

- **Details are not guaranteed.** A cut sentence that repeats the topic of a kept one but changes a number, a negation or an exception is considered covered. Check high-residual groups, and use the lexical bonus when figures matter.
- **Coverage stops at section boundaries.** A sentence can only be represented by its own section, so duplicates across sections are both kept. Long sections and documents without headings are split into synthetic sections first.
- **Token counts are estimates**: characters divided by a per-language factor, not a tokenizer count.
- **Sentence splitting is rule-based.** It merges a sentence that starts with a lower-case word into the previous one, splits after an abbreviation missing from the list when a capitalised word follows (`Gen. Motors`), does not split after a single initial (`... Malcolm X. Then`), splits after `etc.` followed by a proper noun, and ignores line breaks without final punctuation. It never splits inside parentheses, square brackets or double quotes (up to 600 characters), so a quotation of several sentences is kept or cut whole. Lists and headings inside blockquotes are read as prose.
- **Reference sections are recognised by their heading only.** A bibliography under an unusual title, or none, competes as prose. Add its title to `segmentation.reference_headings`.
- **A link list needs at least 3 links.** A line such as "Read also: [title](url)" stays prose, and so does a footer that mixes links with text (address, phone).
- **Large blocks weigh by their size.** A table or code block that nothing else covers adds uncovered weight even when it is cut, so with `min_coverage` a document with such blocks keeps them or keeps more prose. A large table of navigation links or placeholder values is treated like real content.
- **List items** are split into sentences, so part of an item can be cut, but its later sentences lean on its first one (see `--dependency-penalty`), so an item can lose its tail, not its head. With `segmentation.split_list_items` set to `false` (or the GUI's "Split list items" box unticked) every item is kept or cut whole.
