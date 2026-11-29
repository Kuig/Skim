"""Command-line entry point: ``skim condense | analyze | mcp | gui``."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from skim import logger
from skim.logger import log_error, log_save

_SELECTION_FLAGS = ("theme_mode", "mixed_centroid", "gamma", "theme_source", "tau", "ratio", "max_tokens",
                    "min_coverage", "cost_exponent", "dependency_penalty", "lexical_weight", "relevance_normalization")


def _parse_assignment(raw: str, flag: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"{flag} expects KEY=VALUE, got '{raw}'.")
    key, value = raw.split("=", 1)
    return key.strip(), value.strip()


def _json_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def load_settings(args: argparse.Namespace) -> Any:
    """Settings from ``--config`` (or the default lookup) with ``--set`` and shortcut flags applied.

    Args:
        args: Parsed arguments.

    Returns:
        The validated settings.
    """
    from skim.settings import SkimSettings

    settings = SkimSettings.load(args.config)
    data = settings.to_dict()
    # Only the selection keys the file sets stay explicit, so the model profile still applies to the others.
    data["selection"] = {key: value for key, value in data["selection"].items() if key in settings.explicit_selection}
    overrides = list(getattr(args, "set", None) or [])
    for flag, key in (("model", "embedding.model"), ("device", "embedding.device"),
                      ("implementation", "implementation")):
        value = getattr(args, flag, None)
        if value is not None:
            overrides.append(f"{key}={json.dumps(value)}")
    for raw in overrides:
        key, value = _parse_assignment(raw, "--set")
        target = data
        parts = key.split(".")
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                target[part] = {}
            target = target[part]
        target[parts[-1]] = _json_value(value)
    return SkimSettings.from_dict(data, source="command-line settings")


def selection_params(args: argparse.Namespace, settings: Any) -> Any:
    """Selection parameters from the command-line flags over the settings' defaults."""
    from skim.api import build_params

    policies = dict(_parse_assignment(raw, "--policy") for raw in (args.policy or []))
    values = {name: getattr(args, name) for name in _SELECTION_FLAGS}
    return build_params(settings, query=args.query, atomic_policies=policies or None, **values)


def _read_input(source: str) -> tuple[str | None, str | None]:
    if source == "-":
        return sys.stdin.read(), None
    return None, source


def _write(text: str, output: str | None) -> None:
    if output:
        Path(output).write_text(text, encoding="utf-8")
        log_save(f"Written to {output}")
    else:
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()


def _route_logs(args: argparse.Namespace) -> None:
    # The product goes to stdout when no output file is given: send the log
    # lines to stderr (the backend MCP uses for the same reason) so that the
    # text can be piped.
    if not args.output:
        logger.set_backend("mcp")


def cmd_condense(args: argparse.Namespace) -> None:
    """Handle ``condense``: print or write the condensed text (or the JSON result)."""
    from skim.api import condense

    _route_logs(args)
    settings = load_settings(args)
    text, path = _read_input(args.input)
    result = condense(text, path=path, query=args.query, params=selection_params(args, settings),
                      settings=settings, language=args.language, input_format=args.input_format)
    if args.structured_output:
        Path(args.structured_output).write_text(result.to_json(), encoding="utf-8")
        log_save(f"Structured result written to {args.structured_output}")
    _write(result.to_json() if args.json else result.text, args.output)


def cmd_analyze(args: argparse.Namespace) -> None:
    """Handle ``analyze``: print or write the per-unit scores as JSON."""
    from skim.api import analyze
    from skim.models import BudgetSpec

    _route_logs(args)
    settings = load_settings(args)
    text, path = _read_input(args.input)
    params = selection_params(args, settings)
    budget = BudgetSpec(ratio=args.ratio, max_tokens=args.max_tokens, min_coverage=args.min_coverage)
    result = analyze(text, path=path, query=args.query, params=params,
                     budget=budget if budget.mode else None, settings=settings,
                     language=args.language, input_format=args.input_format)
    _write(result.to_json(), args.output)


def cmd_mcp(args: argparse.Namespace) -> None:
    """Handle ``mcp``: serve the tools over stdio."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        log_error("'mcp' 2.x is not installed. Run: pip install \"mcp>=2.3,<3\"")
        sys.exit(1)
    logger.set_backend("mcp")
    from skim.mcp_tools import register_tools

    settings = load_settings(args)
    server = MCPServer("Skim")
    register_tools(server, settings)
    server.run()


def cmd_gui(args: argparse.Namespace) -> None:
    """Handle ``gui``: launch the Streamlit interface."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        raise SystemExit("The GUI requires the 'gui' extra. Install it with: pip install -e .[gui]")
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).parent / "gui" / "app.py")]
    extra: list[str] = []
    if args.input:
        extra += ["--input", str(Path(args.input).resolve())]
    if args.config:
        extra += ["--config", str(Path(args.config).resolve())]
    if extra:
        command += ["--"] + extra
    subprocess.run(command)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="Markdown or text file to read ('-' reads standard input; .txt is plain text).")
    parser.add_argument("--query", help="Text that orients the selection towards a topic.")
    parser.add_argument("--theme-mode", choices=("document", "section", "query", "mixed"),
                        help="Topic vector (default: query when --query is given, else document).")
    parser.add_argument("--mixed-centroid", choices=("document", "section"),
                        help="Centroid blended with the query in mixed mode.")
    parser.add_argument("--gamma", type=float, help="Weight of the query in mixed mode, 0 to 1.")
    parser.add_argument("--theme-source", choices=("centroid", "text"),
                        help="Document and section topic: embedding of each section's text (default) "
                             "or mean of the unit vectors.")
    parser.add_argument("--tau", type=float,
                        help="Topic temperature; smaller values focus on the topic (default: pure coverage).")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--ratio", type=float, help="Token ceiling as a fraction of the original, in (0, 1].")
    budget.add_argument("--max-tokens", type=int, help="Token ceiling in estimated tokens.")
    budget.add_argument("--min-coverage", type=float, help="Stop when weighted coverage reaches this fraction.")
    parser.add_argument("--cost-exponent", type=float, help="Exponent of the cost in the gain/cost ratio.")
    parser.add_argument("--dependency-penalty", type=float,
                        help="Penalty, 0 to 1, for a unit opening with a connective whose predecessor is cut.")
    parser.add_argument("--lexical-weight", type=float, help="Weight of the bonus for rare terms and numbers.")
    parser.add_argument("--relevance-normalization", choices=("zscore", "rank"), help="Normalisation of adherence.")
    parser.add_argument("--policy", action="append", metavar="KIND=POLICY",
                        help="Block policy, e.g. code=keep, table=drop or references=select (repeatable).")
    parser.add_argument("--language", help="Language code (default: detected).")
    parser.add_argument("--input-format", choices=("markdown", "text"), help="Input format (default: from extension).")
    parser.add_argument("--output", help="Write the result to this file instead of standard output.")
    _add_settings(parser)


def _add_settings(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Settings file (default: config.json in the current directory).")
    parser.add_argument("--model", help="Embedding model (shortcut for --set embedding.model=...).")
    parser.add_argument("--device", choices=("cpu", "gpu"), help="Embedding device.")
    parser.add_argument("--implementation", choices=("auto", "python", "numpy"), help="Vector implementation.")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="Override any setting, e.g. embedding.batch_size=16 (value parsed as JSON when possible).")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with its subcommands."""
    parser = argparse.ArgumentParser(
        prog="skim",
        description="Skim: extractive condensation of Markdown or text by embedding-based selection.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_condense = subparsers.add_parser("condense", help="Condense a document, replacing cut text with markers.")
    _add_common(p_condense)
    p_condense.add_argument("--json", action="store_true", help="Print the structured result as JSON instead of the text.")
    p_condense.add_argument("--structured-output", help="Also write the structured result as JSON to this file.")
    p_condense.set_defaults(func=cmd_condense)

    p_analyze = subparsers.add_parser("analyze", help="Score every unit (JSON), with an optional hypothetical selection.")
    _add_common(p_analyze)
    p_analyze.set_defaults(func=cmd_analyze)

    p_mcp = subparsers.add_parser("mcp", help="Start the MCP server on stdio.")
    _add_settings(p_mcp)
    p_mcp.set_defaults(func=cmd_mcp)

    p_gui = subparsers.add_parser("gui", help="Launch the Streamlit interface.")
    p_gui.add_argument("input", nargs="?", help="Document to open.")
    p_gui.add_argument("--config", help="Settings file.")
    p_gui.set_defaults(func=cmd_gui)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the command line.

    Args:
        argv: Arguments without the program name; defaults to ``sys.argv[1:]``.
    """
    try:
        from unified_ai_client import silence_sdks

        silence_sdks()
    except ImportError:
        pass
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        log_error("Interrupted.")
        sys.exit(130)
    except Exception as exc:
        log_error(f"{type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
