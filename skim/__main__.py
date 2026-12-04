"""Command-line entry point: ``skim condense | analyze | mcp | gui``.

Text is read and written exactly as it is: UTF-8, with its own line endings,
so the offsets in a JSON result point into the input file and a condensed
text keeps the input's line endings.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from skim import logger
from skim.logger import log_error, log_metric, log_save, log_success
from skim.models import LENGTHS
from skim.settings import describe_length_presets

_SELECTION_FLAGS = ("length", "ratio", "max_tokens", "min_coverage", "lexical_weight")


def _parse_assignment(raw: str, flag: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"{flag} expects KEY=VALUE, got '{raw}'.")
    key, value = raw.split("=", 1)
    return key.strip(), value.strip()


def _policy(raw: str) -> tuple[str, str]:
    """A ``--policy KIND=POLICY`` value; a malformed one is a usage error."""
    return _parse_assignment(raw, "--policy")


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
    overrides = list(getattr(args, "set", None) or [])
    for flag, key in (("model", "embedding.model"), ("spare_gpu", "embedding.spare_gpu"),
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

    policies = dict(args.policy or [])
    values = {name: getattr(args, name) for name in _SELECTION_FLAGS}
    return build_params(settings, atomic_policies=policies or None, **values)


def _read_input(source: str) -> tuple[str | None, str | None]:
    if source != "-":
        return None, source
    raw = getattr(sys.stdin, "buffer", None)
    return (raw.read().decode("utf-8") if raw is not None else sys.stdin.read()), None


def _write_file(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _write(text: str, output: str | None) -> None:
    if output:
        _write_file(output, text)
        log_save(f"Written to {output}")
        return
    if not text.endswith(("\n", "\r")):
        text += "\n"
    sys.stdout.flush()
    raw = getattr(sys.stdout, "buffer", None)
    if raw is None:  # a text-only stream (an IDE console): it decides the line endings
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    raw.write(text.encode("utf-8"))
    raw.flush()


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
    report = result.report
    log_metric(f"{report.original_tokens} -> {report.result_tokens} estimated tokens "
               f"(ratio {report.ratio:.2f}, coverage {report.coverage:.2f})")
    log_success(f"Condensed into result {result.result_id} with {len(result.groups)} cut groups")
    if args.structured_output:
        _write_file(args.structured_output, result.to_json())
        log_save(f"Structured result written to {args.structured_output}")
    if args.json:
        output = result.to_json()
    elif args.plain_markers:
        output = result.render(plain=True)
    else:
        output = result.text
    _write(output, args.output)


def cmd_analyze(args: argparse.Namespace) -> None:
    """Handle ``analyze``: print or write the per-unit scores as JSON."""
    from skim.api import analyze

    _route_logs(args)
    settings = load_settings(args)
    text, path = _read_input(args.input)
    result = analyze(text, path=path, query=args.query, params=selection_params(args, settings),
                     settings=settings, language=args.language, input_format=args.input_format)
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
    returncode = subprocess.run(command).returncode
    if returncode:
        sys.exit(returncode)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="Markdown or text file to read ('-' reads standard input; .txt is plain text).")
    parser.add_argument("--query", help="Text describing what matters; the selection concentrates on it.")
    parser.add_argument("--length", choices=LENGTHS,
                        help=f"How much to keep: {describe_length_presets()} (default: medium).".replace("%", "%%"))
    parser.add_argument("--max-tokens", type=int, help="Hard ceiling in estimated tokens, markers included.")
    parser.add_argument("--policy", action="append", metavar="KIND=POLICY", type=_policy,
                        help="Block policy, e.g. code=keep, table=drop or references=select (repeatable).")
    parser.add_argument("--language", help="Language code (default: detected).")
    parser.add_argument("--input-format", choices=("markdown", "text"), help="Input format (default: from extension).")
    parser.add_argument("--output", help="Write the result to this file instead of standard output.")
    advanced = parser.add_argument_group("advanced", "Give at most one budget: --length, --max-tokens, --ratio or "
                                                     "--min-coverage.")
    advanced.add_argument("--ratio", type=float, help="Token ceiling as a fraction of the original, in (0, 1].")
    advanced.add_argument("--min-coverage", type=float,
                          help="Keep the shortest text whose weighted coverage reaches this fraction.")
    advanced.add_argument("--lexical-weight", type=float, help="Weight of the bonus for rare terms and numbers.")
    _add_settings(parser)


def _add_settings(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Settings file (default: config.json in the current directory).")
    parser.add_argument("--model", help="Embedding model (shortcut for --set embedding.model=...).")
    parser.add_argument("--spare-gpu", action=argparse.BooleanOptionalAction, default=None,
                        help="Leave the GPU to the models already on it (Ollama): reuse the embedding model if it "
                             "is loaded, else load it on the CPU while another model is on the GPU.")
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
    shape = p_condense.add_mutually_exclusive_group()
    shape.add_argument("--json", action="store_true", help="Print the structured result as JSON instead of the text.")
    shape.add_argument("--plain-markers", action="store_true",
                       help="Show each cut as a plain [...], without group id and size (the JSON keeps them).")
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
