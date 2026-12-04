from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from skim import logger
from skim.__main__ import build_parser, load_settings, main
from skim.mcp_tools import register_tools
from skim.settings import SkimSettings

from fake_embedder import FakeEmbeddingClient
from test_api import DOC


class FakeServer:
    """Collects the functions registered with ``@server.tool()``."""

    def __init__(self) -> None:
        self.tools: dict = {}
        self.ran = False

    def tool(self):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            return fn
        return decorator

    def run(self) -> None:
        self.ran = True


def fake_client_factory(provider: str, model: str) -> FakeEmbeddingClient:
    return FakeEmbeddingClient()


class InterfaceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.doc = self.dir / "doc.md"
        self.doc.write_bytes(DOC.encode("utf-8"))  # LF on every platform: files are read as they are
        self.config = self.dir / "config.json"
        self.config.write_text(json.dumps({"implementation": "python"}), encoding="utf-8")
        patcher = mock.patch("skim.embedding.UacEmbeddingClient", side_effect=fake_client_factory)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        logger.set_backend("console")
        self.tmp.cleanup()

    def cli(self, *argv: str, stdin: str | bytes | None = None) -> tuple[int, str, str]:
        """Run the command line in process, with byte streams like a real console's."""
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="")
        err = io.StringIO()
        code = 0
        if stdin is not None:
            raw = stdin if isinstance(stdin, bytes) else stdin.encode("utf-8")
            stdin_patch = mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))
        else:
            stdin_patch = mock.patch.object(sys, "stdin", sys.stdin)
        with redirect_stdout(out), redirect_stderr(err), stdin_patch:
            try:
                main(list(argv))
            except SystemExit as exc:
                code = int(exc.code or 0)
        logger.set_backend("silent")
        out.flush()
        return code, out.buffer.getvalue().decode("utf-8"), err.getvalue()

    def tools(self) -> dict:
        server = FakeServer()
        logger.set_backend("silent")
        register_tools(server, SkimSettings.load(self.config))
        return server.tools


class CliTest(InterfaceTestCase):
    def test_condense_to_stdout_keeps_logs_off_stdout(self) -> None:
        code, out, err = self.cli("condense", str(self.doc), "--config", str(self.config), "--ratio", "0.5")
        self.assertEqual(code, 0)
        self.assertIn("# Overview", out)
        self.assertIn("[…#", out)
        self.assertNotIn("✅", out)
        self.assertIn("✅", err)

    def test_outputs_to_files(self) -> None:
        output = self.dir / "out.md"
        structured = self.dir / "out.json"
        code, out, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--ratio", "0.5",
                                   "--output", str(output), "--structured-output", str(structured))
        self.assertEqual(code, 0)
        self.assertIn("Written to", out)
        data = json.loads(structured.read_text(encoding="utf-8"))
        self.assertEqual(data["text"], output.read_text(encoding="utf-8"))

    def test_text_keeps_its_line_endings_and_characters(self) -> None:
        crlf = self.dir / "crlf.md"
        raw = DOC.replace("\n", "\r\n").replace("Overview", "Panoramica: perch\u00e9 \u00e8 cos\u00ec")
        crlf.write_bytes(raw.encode("utf-8"))
        output = self.dir / "out.md"
        code, _out, _err = self.cli("condense", str(crlf), "--config", str(self.config), "--ratio", "0.5",
                                    "--output", str(output))
        self.assertEqual(code, 0)
        written = output.read_bytes().decode("utf-8")
        self.assertNotIn("\r\r", written)
        self.assertEqual(written.count("\n"), written.count("\r\n"))
        self.assertIn("perch\u00e9 \u00e8 cos\u00ec", written)
        code, out, _err = self.cli("condense", str(crlf), "--config", str(self.config), "--ratio", "0.5")
        self.assertEqual(out, written)
        code, out, _err = self.cli("condense", "-", "--config", str(self.config), "--json", "--ratio", "0.5",
                                    stdin=raw.encode("utf-8"))
        data = json.loads(out)
        self.assertEqual(data["text"], written)
        unit = data["units"][0]
        self.assertEqual(raw[unit["start"]:unit["end"]].strip(), raw[unit["start"]:unit["end"]])

    def test_stdin_input_and_flags(self) -> None:
        code, out, _err = self.cli(
            "condense", "-", "--config", str(self.config), "--json", "--query", "vectors",
            "--policy", "code=keep", "--policy", "table=drop", "--set", "embedding.batch_size=4",
            "--lexical-weight", "0.3", "--language", "en", "--input-format", "markdown",
            "--min-coverage", "0.7", stdin=DOC,
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        params = data["report"]["params"]
        self.assertEqual(params["atomic_policies"]["code"], "keep")
        self.assertEqual(params["atomic_policies"]["table"], "drop")
        self.assertEqual(params["lexical_weight"], 0.3)
        self.assertEqual(set(params), {"budget", "lexical_weight", "atomic_policies"})
        self.assertEqual(params["budget"], {"length": None, "ratio": None, "max_tokens": None, "min_coverage": 0.7})
        self.assertEqual((data["report"]["query"], data["report"]["focus"]), ("vectors", "query"))

    def test_plain_markers(self) -> None:
        _code, marked, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--ratio", "0.5")
        _code, plain, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--ratio", "0.5",
                                      "--plain-markers")
        self.assertIn("[…#", marked)
        self.assertNotIn("[…#", plain)
        self.assertEqual(plain.count("[...]"), marked.count("[…#"))
        self.assertIn("# Overview", plain)
        code, _out, err = self.cli("condense", str(self.doc), "--config", str(self.config), "--ratio", "0.5",
                                   "--plain-markers", "--json")
        self.assertEqual(code, 2)  # one output shape: the JSON always keeps the numbered markers
        self.assertIn("not allowed with", err)

    def test_focus_flags_are_not_offered(self) -> None:
        for flag in ("--tau", "--theme-mode", "--relevance-normalization"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    build_parser().parse_args(["condense", "x", flag, "1"])

    def test_analyze(self) -> None:
        code, out, _err = self.cli("analyze", str(self.doc), "--config", str(self.config))
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertFalse(data["has_selection"])
        code, out, _err = self.cli("analyze", str(self.doc), "--config", str(self.config), "--max-tokens", "200")
        self.assertTrue(json.loads(out)["has_selection"])

    def test_errors_exit_with_message(self) -> None:
        code, out, err = self.cli("condense", str(self.dir / "missing.md"), "--config", str(self.config))
        self.assertEqual(code, 1)
        self.assertIn("ParameterError: Input file not found", err)
        code, _out, err = self.cli("condense", str(self.doc), "--config", str(self.config), "--max-tokens", "2")
        self.assertEqual(code, 1)
        self.assertIn("BudgetTooSmallError", err)
        code, _out, err = self.cli("condense", str(self.doc), "--config", str(self.config), "--policy", "code")
        self.assertEqual(code, 2)  # a usage error, reported by argparse
        self.assertIn("KEY=VALUE", err)
        code, _out, err = self.cli("condense", str(self.doc), "--config", str(self.config), "--set", "embedding.spare_gpu=maybe")
        self.assertEqual(code, 1)
        self.assertIn("ConfigurationError", err)
        for budget in (["--ratio", "0.5", "--max-tokens", "9"], ["--length", "short", "--min-coverage", "0.8"]):
            with self.subTest(budget=budget):
                code, _out, err = self.cli("condense", str(self.doc), "--config", str(self.config), *budget)
                self.assertEqual(code, 1)
                self.assertIn("mutually exclusive", err)
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                build_parser().parse_args(["condense", "x", "--length", "tiny"])

    def test_keyboard_interrupt(self) -> None:
        with mock.patch("skim.api.condense", side_effect=KeyboardInterrupt):
            code, out, err = self.cli("condense", str(self.doc), "--config", str(self.config))
        self.assertEqual(code, 130)
        self.assertIn("Interrupted", out + err)

    def test_settings_shortcuts(self) -> None:
        args = build_parser().parse_args([
            "condense", "x", "--config", str(self.config), "--model", "embeddinggemma", "--no-spare-gpu",
            "--implementation", "python", "--set", "segmentation.max_section_tokens=99", "--set", "new.key=1",
        ])
        with mock.patch("skim.serialization.log_warning"):
            settings = load_settings(args)
        self.assertEqual(settings.embedding.model, "embeddinggemma")
        self.assertIs(settings.embedding.spare_gpu, False)
        args = build_parser().parse_args(["condense", "x", "--config", str(self.config), "--spare-gpu",
                                          "--set", "embedding.spare_gpu=false"])
        self.assertIs(load_settings(args).embedding.spare_gpu, True)  # the shortcut wins over --set
        self.assertEqual(settings.segmentation.max_section_tokens, 99)

    def test_mcp_subcommand(self) -> None:
        server = FakeServer()
        with mock.patch("mcp.server.mcpserver.MCPServer", return_value=server):
            code, _out, _err = self.cli("mcp", "--config", str(self.config))
        self.assertEqual(code, 0)
        self.assertTrue(server.ran)
        self.assertEqual(set(server.tools), {"skim_condense_text", "skim_analyze_text", "skim_expand_groups"})

    def test_gui_subcommand(self) -> None:
        with mock.patch("skim.__main__.subprocess.run") as run:
            run.return_value.returncode = 0
            code, _out, _err = self.cli("gui", str(self.doc), "--config", str(self.config))
        self.assertEqual(code, 0)
        command = run.call_args.args[0]
        self.assertEqual(command[1:4], ["-m", "streamlit", "run"])
        self.assertTrue(command[4].endswith("app.py"))
        self.assertEqual(command[5:], ["--", "--input", str(self.doc.resolve()), "--config", str(self.config.resolve())])
        with mock.patch("skim.__main__.subprocess.run") as run:
            run.return_value.returncode = 3
            code, _out, _err = self.cli("gui")
        self.assertEqual(len(run.call_args.args[0]), 5)
        self.assertEqual(code, 3)  # Streamlit's own exit code
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with self.assertRaises(SystemExit) as caught:
                main(["gui"])
        self.assertIn("gui", str(caught.exception))


class McpTest(InterfaceTestCase):
    def test_condense_header_and_expand(self) -> None:
        tools = self.tools()
        answer = tools["skim_condense_text"](path=str(self.doc), length="short")
        header, _, body = answer.partition("\n\n")
        self.assertRegex(header, r"^\[skim result_id=[0-9a-f]{16} · \d+ cut groups · ~\d+/\d+ tok · coverage \d\.\d\d\]$")
        result_id = header.split("result_id=")[1].split(" ")[0]
        expanded = tools["skim_expand_groups"](result_id=result_id, group_ids=[1])
        self.assertTrue(expanded.startswith("[#1]\n"))
        rendered = tools["skim_expand_groups"](result_id=result_id, group_ids=[1], render=True)
        self.assertNotIn("[…#1 ", rendered)
        self.assertIn("# Overview", body)

    def test_errors_are_tool_errors(self) -> None:
        from mcp.server.mcpserver.exceptions import ToolError

        tools = self.tools()
        with self.assertRaises(ToolError) as caught:
            tools["skim_expand_groups"](result_id="0123456789abcdef", group_ids=[1])
        self.assertIn("UnknownResultError", str(caught.exception))
        with self.assertRaises(ToolError):
            tools["skim_condense_text"](text=DOC, length="short", max_tokens=200)
        with self.assertRaises(ToolError):
            tools["skim_condense_text"](text=DOC, path=str(self.doc))
        with self.assertRaises(ToolError):
            tools["skim_condense_text"](text=DOC, length="tiny")

    def test_tool_parameters(self) -> None:
        import inspect

        tools = self.tools()
        shared = ["text", "path", "query", "length", "max_tokens", "atomic_policies", "language", "input_format"]
        self.assertEqual(list(inspect.signature(tools["skim_condense_text"]).parameters), [*shared, "structured"])
        self.assertEqual(list(inspect.signature(tools["skim_analyze_text"]).parameters), shared)

    def test_analyze_tool(self) -> None:
        tools = self.tools()
        data = json.loads(tools["skim_analyze_text"](text=DOC, length="long"))
        self.assertTrue(data["has_selection"])
        data = json.loads(tools["skim_analyze_text"](text=DOC))
        self.assertFalse(data["has_selection"])

    def test_cli_and_mcp_agree(self) -> None:
        tools = self.tools()
        for flags, kwargs in (
            (["--length", "long"], {"length": "long"}),
            (["--length", "short", "--query", "cosine"], {"length": "short", "query": "cosine"}),
            (["--max-tokens", "220", "--policy", "code=drop"], {"max_tokens": 220, "atomic_policies": {"code": "drop"}}),
        ):
            with self.subTest(flags=flags):
                _code, out, _err = self.cli("condense", str(self.doc), "--config", str(self.config), "--json", *flags)
                mcp_json = tools["skim_condense_text"](path=str(self.doc), structured=True, **kwargs)
                self.assertEqual(json.loads(out), json.loads(mcp_json))
                _code, out, _err = self.cli("analyze", str(self.doc), "--config", str(self.config), *flags)
                mcp_json = tools["skim_analyze_text"](path=str(self.doc), **kwargs)
                self.assertEqual(json.loads(out), json.loads(mcp_json))


class DocstringTest(unittest.TestCase):
    def test_preset_shares_match_the_constants(self) -> None:
        # the tool description is static text: it must say what the constants say
        from skim.settings import QUERY_LENGTH_RATIOS, TYPICAL_LENGTH_SHARES

        server = FakeServer()
        register_tools(server, SkimSettings())
        doc = " ".join(server.tools["skim_condense_text"].__doc__.split())

        def spoken(values: dict) -> str:
            numbers = [str(round(values[name] * 100)) for name in ("short", "medium", "long")]
            return f"{numbers[0]}, {numbers[1]} and {numbers[2]}%"

        self.assertIn(f"about {spoken(TYPICAL_LENGTH_SHARES)} of the text without a query", doc)
        self.assertIn(f"{spoken(QUERY_LENGTH_RATIOS)} with one", doc)

    def test_no_em_dashes_in_tool_descriptions(self) -> None:
        server = FakeServer()
        register_tools(server, SkimSettings())
        for name, fn in server.tools.items():
            with self.subTest(tool=name):
                self.assertTrue(name.startswith("skim_"))
                self.assertNotIn("—", fn.__doc__)
                self.assertIn("Args:", fn.__doc__)
                self.assertIn("Returns:", fn.__doc__)


if __name__ == "__main__":
    unittest.main()
