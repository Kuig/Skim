# Choosing and tuning the selection

This guide shows how to get the condensation you want: which length to ask for, how to focus on a topic, how to find what was lost, and what Skim cannot do.

## Pick a length

Give `--length short`, `medium` (the default) or `long`, or a token ceiling:
- **without a query**, the presets keep about 40, 55 and 70% of a typical document. Each is a coverage target calibrated for the embedding model, so the length adapts to the document: a repetitive one shrinks more, a dense one less (at `medium`, between about 45 and 65% on the test corpus).
- **with a query**, the presets are ceilings of 20, 30 and 40% of the original.
- **The text must fit a context window.** Use `--max-tokens 2000` instead. The ceiling counts kept text, headings and markers, in estimated tokens.
- **The original already fits.** It comes back unchanged and the report says so (`drop` blocks such as front matter are still removed).
- **The ceiling is too small.** Headings, `keep` blocks and markers alone may not fit. The error states the smallest size reachable; retry with at least that.

Markers cost about 8 tokens each, so on very short documents a small ceiling may be impossible.

The "advanced" CLI flags (and the GUI's custom length) set the budget directly: `--ratio 0.3` is a ceiling as a fraction of the original, `--min-coverage 0.85` keeps the shortest text whose weighted coverage reaches the target (a higher target never gives a shorter text). A coverage target means a different length on each embedding model, which is why the presets exist. With a query, prefer a preset or a ceiling: the weights concentrate on a few units, so a coverage target is reached with very little text.

## Focus on a topic

```bash
skim condense report.md --query "security risks" --length long
```

- **Without a query**, each unit is weighed by how close it is to the topic of its own section, gently. The topic of a section is the embedding of its text, so thesis and definition sentences weigh more and boilerplate (navigation, metadata) less, while every section stays covered.
- **With a query**, each unit is weighed by how close it is to the query, sharply: the result concentrates on the passages about it and keeps little else. Selection stays diverse within the relevant part, because a unit similar to one already kept adds little.
- How sharp each focus is was calibrated on several embedding models and is not a setting. The adherence is normalised within the document, over the units that can be kept (material cut by a `drop` policy does not count), so the same focus behaves alike across models with different similarity ranges, and adding a dropped bibliography does not change what is kept of the content.

## Shape the output

- Each step keeps the unit with the best value per token: its coverage gain (plus the lexical bonus) divided by the tokens it adds.
- A sentence that opens with "However", "This", "Inoltre"... is not kept while the sentence before it is cut, which would leave it dangling: it gets no coverage gain until then, only its lexical bonus. The later sentences of a list item split into sentences are treated the same way, so an item's follow-up is not kept without its opening, which often carries its label ("**Pane in pentola:** …").
- `--lexical-weight` (default 0.5) sets a bonus for rare terms, numbers and capitalised names, a partial remedy for embeddings' blindness to details. The bonus is multiplied by the unit's topic weight, so with a query an off-topic sentence full of figures gets no bonus.
- `--policy code=keep`, `--policy table=drop`: per block kind, `keep` always keeps (and counts in the budget), `drop` always cuts, `select` lets the block compete. Atomic blocks are never split. A large table or code block competes by the content it holds: in the coverage it counts as one piece per group of rows or lines (about 40 tokens each), so it is kept when nothing else says what it says, and cut when the prose around it already does. Its pieces weigh together at most as much as two units, so a long code listing or CLI reference does not take the budget from the prose.
- **Reference sections are cut by default.** Sections titled References, Bibliography, External links, See also and the like (in several languages), and LaTeX bibliographies, become one marker under their heading. So do link lists: a list, table or paragraph with at least 3 links whose anchors make up at least 70% of its text, such as site navigation, navboxes, "related posts" and tag lines. Lists of links with a description, and lists of plain terms, are content and are not affected. They are left out of the coverage, so they cost nothing and do not dilute the coverage target. To include them, use `--policy references=select` (they compete like prose) or `references=keep`. To expand them later, use the marker.

## Plain markers

`--plain-markers` (and, in the GUI, "Save output" with "Detailed markers" unticked; in the library, `result.render(plain=True)`) shows each cut as a plain `[...]` instead of its numbered marker, in the same place. Use it for a reader who only needs to know that something was left out. A plain marker cannot be expanded, and looks like a `[...]` already present in the original; the JSON result keeps the numbered markers and the offsets of every cut.

## Find what was lost

Every cut unit has a **residual**: 1 minus its similarity to the best kept unit of its section (1 when nothing in its section was kept). `drop` blocks (front matter, reference sections) are outside the coverage and report residual 0, so they never rank among the worst losses. Every cut group reports the maximum and mean residual of its units.

- An LLM using the MCP tool asks for `structured=True`, sorts groups by `residual_max`, and calls `skim_expand_groups` on the worst ones.
- In the GUI, the residual heatmap highlights poorly represented cut text; the weighted option multiplies by the topic weight, so only losses that matter for the chosen topic stand out. In the condensed view the markers take their group's residual.
- `skim analyze --length short` gives the same numbers as JSON without rendering.

## Known limits

- **Details are not guaranteed.** A cut sentence that repeats the topic of a kept one but changes a number, a negation or an exception is considered covered. Check high-residual groups, and use the lexical bonus when figures matter.
- **Coverage stops at section boundaries.** A sentence can only be represented by its own section, so duplicates across sections are both kept. Long sections and documents without headings are split into synthetic sections first.
- **Token counts are estimates**: characters divided by a per-language factor, not a tokenizer count.
- **Sentence splitting is rule-based.** It merges a sentence that starts with a lower-case word into the previous one, splits after an abbreviation missing from the list when a capitalised word follows (`Gen. Motors`), does not split after a single initial (`... Malcolm X. Then`), splits after `etc.` followed by a proper noun, and ignores line breaks without final punctuation. It never splits inside parentheses, square brackets or double quotes (up to 600 characters), so a quotation of several sentences is kept or cut whole. Lists and headings inside blockquotes are read as prose.
- **Reference sections are recognised by their heading only.** A bibliography under an unusual title, or none, competes as prose. Add its title to `segmentation.reference_headings`.
- **A link list needs at least 3 links.** A line such as "Read also: [title](url)" stays prose, and so does a footer that mixes links with text (address, phone).
- **Large blocks weigh by their size.** A table or code block that nothing else covers adds uncovered weight even when it is cut, so with `min_coverage` a document with such blocks keeps them or keeps more prose. A large table of navigation links or placeholder values is treated like real content.
- **List items** are split into sentences, so part of an item can be cut, but its later sentences lean on its first one, so an item can lose its tail, not its head. With `segmentation.split_list_items` set to `false` (or the GUI's "Split list items" box unticked) every item is kept or cut whole.
