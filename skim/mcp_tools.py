"""MCP tools: condense, analyze and expand over stdio.

Only selection parameters are exposed to the client; provider, model, GPU sparing,
implementation and file locations stay in the settings the server was started
with. The server keeps the analyses of recent documents (so a second call with
other parameters costs no embedding) and the results (so their cut groups can
be expanded) in memory for its whole life.
"""
from __future__ import annotations

from collections.abc import Callable

from skim.logger import log_metric
from skim.settings import SkimSettings

__all__ = ["register_tools", "format_header"]

_ANALYSIS_CACHE_SIZE = 8


def format_header(result: object) -> str:
    """First line of a plain-text tool answer: result id and summary."""
    report = result.report  # type: ignore[attr-defined]
    return (
        f"[skim result_id={result.result_id} · {len(result.groups)} cut groups · "  # type: ignore[attr-defined]
        f"~{report.result_tokens}/{report.original_tokens} tok · coverage {report.coverage:.2f}]"
    )


def register_tools(server: object, settings: SkimSettings | None = None) -> None:
    """Register the Skim tools on an ``MCPServer``.

    Errors are raised as ``ToolError`` so the client sees a tool error with
    the message, never something that looks like a condensed text.

    Args:
        server: An ``mcp.server.mcpserver.MCPServer`` (anything with a
            ``tool()`` decorator).
        settings: Settings in force; defaults to ``config.json`` or defaults.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    from skim.api import AnalysisCache, analyze, build_params, condense, expand, render_partial
    from skim.store import ResultStore

    config = settings or SkimSettings.load()
    cache = AnalysisCache(_ANALYSIS_CACHE_SIZE)
    store = ResultStore.from_settings(config)

    def _run(call: Callable[[], str]) -> str:
        try:
            return call()
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

    def _params(**values: object) -> object:
        return build_params(config, **values)  # type: ignore[arg-type]

    @server.tool()  # type: ignore[attr-defined]
    def skim_condense_text(
        text: str | None = None,
        path: str | None = None,
        query: str | None = None,
        length: str | None = None,
        max_tokens: int | None = None,
        atomic_policies: dict[str, str] | None = None,
        language: str | None = None,
        input_format: str | None = None,
        structured: bool = False,
    ) -> str:
        """Condense a Markdown or plain-text document by keeping a subset of its own sentences.

        Skim never rewrites anything: the output is made only of passages of the
        original, in their original order, plus cut markers. It picks the units
        (sentences, list items, code blocks, tables...) that best cover the document,
        or the query when one is given, using an embedding model only (no LLM).

        What it guarantees and what it does not: it preserves topical coverage, not
        every detail. Embeddings capture what a passage is about better than its
        exact content, so numbers, negations and exceptions inside cut text can be
        lost. Headings are always kept.

        Markers: each run of cut text is replaced by one marker such as
        `[…#12 · 3 sentences · ~85 tok]`, `[…#4 · table · ~120 tok]` or, under a
        heading, `[…#5 · section · 6 sentences · ~190 tok]`. The number after `#`
        is the cut group id; `~N tok` is the estimated size of the hidden text.
        Plain ellipses like `[...]` or `[…]` are original text, never markers. If
        the document itself contains `[…#`, markers use `⟦…#N ⟧` instead.

        Recovering cut text: call skim_expand_groups with the result_id and the
        group ids. With structured=True each group carries residual_max and
        residual_mean (0 = well represented by kept text, 1 = nothing similar
        kept): expand the groups with the highest residual first.

        Query: without one, Skim keeps what best covers every section of the
        document; with one, it concentrates on the passages about the query and
        keeps little else.

        Budget: give at most one of length and max_tokens. length is 'short',
        'medium' (the default) or 'long': about 40, 55 and 70% of the text
        without a query, 20, 30 and 40% with one. Without a query the exact
        length adapts to the document: a repetitive text loses more than a dense
        one. max_tokens is a hard ceiling in estimated tokens, markers included:
        use it when the result must fit a fixed context.

        Args:
            text: The document text. Give either text or path, not both.
            path: Path of a .md or .txt file on the server's machine.
            query: Optional text describing what matters.
            length: 'short', 'medium' or 'long' (default: 'medium').
            max_tokens: Ceiling in estimated tokens, instead of length.
            atomic_policies: Per block kind ('code', 'table', 'math', 'html',
                'image', 'front_matter') and for 'references' (bibliography,
                external links and similar sections, and lists or tables made
                of links such as site navigation, cut by default behind one
                expandable marker): 'keep', 'drop' or 'select'.
            language: Language code such as 'en' or 'it' (default: detected).
            input_format: 'markdown' or 'text' (default: from the file extension,
                markdown for text input).
            structured: Return the full structured result as JSON (units, groups
                with residuals, report) instead of the text.

        Returns:
            Without structured: a header line `[skim result_id=… · N cut groups ·
            ~kept/original tok · coverage C]`, a blank line, then the condensed
            text. With structured: the JSON result, whose `text` field holds the
            condensed text.
        """
        def call() -> str:
            params = _params(length=length, max_tokens=max_tokens, atomic_policies=atomic_policies)
            result = condense(text, path=path, query=query, params=params, settings=config, language=language,
                              input_format=input_format, cache=cache, store=store)
            log_metric(format_header(result))
            if structured:
                return result.to_json()
            return f"{format_header(result)}\n\n{result.text}"

        return _run(call)

    @server.tool()  # type: ignore[attr-defined]
    def skim_analyze_text(
        text: str | None = None,
        path: str | None = None,
        query: str | None = None,
        length: str | None = None,
        max_tokens: int | None = None,
        atomic_policies: dict[str, str] | None = None,
        language: str | None = None,
        input_format: str | None = None,
    ) -> str:
        """Score every unit of a document without condensing it.

        Returns, for each unit (sentence, list item, block), its offsets, section,
        adherence to the topic (`adherence`), weighted coverage gain
        (`coverage_gain`), combined score and rank in the greedy order. With a
        budget (length or max_tokens) it also returns the hypothetical
        selection: which units would be kept, the cut groups and each unit's
        residual (how poorly the kept text represents it). Same guarantees and
        limits as skim_condense_text.

        Args:
            text: The document text. Give either text or path, not both.
            path: Path of a .md or .txt file on the server's machine.
            query: Optional text describing what matters.
            length: Hypothetical length: 'short', 'medium' or 'long'.
            max_tokens: Hypothetical ceiling in estimated tokens.
            atomic_policies: Per block kind, and 'references': 'keep', 'drop'
                or 'select'.
            language: Language code (default: detected).
            input_format: 'markdown' or 'text'.

        Returns:
            The analysis as JSON.
        """
        def call() -> str:
            params = _params(length=length, max_tokens=max_tokens, atomic_policies=atomic_policies)
            result = analyze(text, path=path, query=query, params=params, settings=config, language=language,
                             input_format=input_format, cache=cache)
            return result.to_json(indent=None)

        return _run(call)

    @server.tool()  # type: ignore[attr-defined]
    def skim_expand_groups(
        result_id: str,
        group_ids: list[int],
        render: bool = False,
        path: str | None = None,
    ) -> str:
        """Recover the original text hidden behind cut markers of a skim_condense_text result.

        Args:
            result_id: The result_id returned by skim_condense_text.
            group_ids: Cut group numbers, the N of each `[…#N · …]` marker.
            render: False returns only the requested groups' text; True returns
                the whole condensed text with those groups expanded in place and
                every other marker unchanged.
            path: The document path given to skim_condense_text, to find a result
                saved next to it after a server restart (only when the server
                saves results).

        Returns:
            Without render: one block per group, `[#N]` followed by its original
            text. With render: the partially expanded text. An unknown or expired
            result_id is an error: call skim_condense_text again (the same input and
            parameters give the same result_id), or read the document directly.
        """
        def call() -> str:
            if render:
                return render_partial(result_id, group_ids, store=store, path=path)
            texts = expand(result_id, group_ids, store=store, path=path)
            return "\n\n".join(f"[#{gid}]\n{body}" for gid, body in texts.items())

        return _run(call)
