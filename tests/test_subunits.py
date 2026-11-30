from __future__ import annotations

import unittest
from unittest import mock

from skim import subunits
from skim.markdown_text import build_embed_text
from skim.subunits import coverage_pieces
from skim.tokens import TokenEstimator

EST = TokenEstimator(4.0)

TABLE = (
    "| Phase | Time |\n"
    "|---|:---:|\n"
    "| First rise | 15 minutes |\n"
    "| Second rise | 30 minutes |\n"
    "| Baking | 45 minutes |\n"
)


def pieces_of(kind: str, raw: str, estimator: TokenEstimator, size: int) -> list[str]:
    """Pieces of ``raw`` with pieces of ``size`` tokens (the constant patched for the call)."""
    with mock.patch.object(subunits, "PIECE_TOKENS", size):
        return coverage_pieces(kind, raw, estimator)


class TablePiecesTest(unittest.TestCase):
    def test_rows_with_header_and_no_delimiter(self) -> None:
        pieces = pieces_of("table", TABLE, EST, 7)
        self.assertEqual(pieces, ["Phase Time First rise 15 minutes", "Phase Time Second rise 30 minutes",
                                  "Phase Time Baking 45 minutes"])

    def test_rows_grouped_within_the_target(self) -> None:
        pieces = pieces_of("table", TABLE, EST, 15)
        self.assertEqual(pieces, ["Phase Time First rise 15 minutes Second rise 30 minutes",
                                  "Phase Time Baking 45 minutes"])

    def test_small_table_is_one_unit(self) -> None:
        self.assertEqual(pieces_of("table", TABLE, EST, 40), [])
        self.assertEqual(pieces_of("table", "| a |", EST, 1), [])

    def test_pieces_read_the_text_the_block_is_embedded_from(self) -> None:
        # Quote-like prompts (a Python session, a diff) are content of the block: its pieces keep
        # them exactly as the block's own embedding text does.
        code = "```\n" + "".join(f">>> value_{i} = compute(argument_{i})\n" for i in range(6)) + "```"
        pieces = pieces_of("code", code, EST, 12)
        self.assertGreater(len(pieces), 1)
        self.assertEqual(" ".join(pieces), build_embed_text("code", code))


class CodePiecesTest(unittest.TestCase):
    CODE = "```python\nimport os\n\nprint(os.getcwd())\nvalue = compute_something_long(argument_one, argument_two)\n```"

    def test_lines_without_fences(self) -> None:
        pieces = pieces_of("code", self.CODE, EST, 6)
        self.assertEqual(pieces, ["import os", "print(os.getcwd())",
                                  "value = compute_something_long(argument_one, argument_two)"])

    def test_long_line_is_its_own_piece_and_blank_lines_are_dropped(self) -> None:
        pieces = pieces_of("code", "```\na\n\n\nb\n" + "x" * 80 + "\n```", EST, 2)
        self.assertEqual(pieces, ["a b", "x" * 80])

    def test_indented_code_and_unclosed_fence(self) -> None:
        self.assertEqual(pieces_of("code", "    one line\n    two line\n", EST, 3), ["one line", "two line"])
        self.assertEqual(pieces_of("code", "```\nfirst line\nsecond line", EST, 3), ["first line", "second line"])


class OtherKindsTest(unittest.TestCase):
    def test_default_size(self) -> None:
        self.assertEqual(subunits.PIECE_TOKENS, 40)
        self.assertEqual(coverage_pieces("table", TABLE, EST), [])

    def test_no_pieces(self) -> None:
        self.assertEqual(pieces_of("math", "$$\na\n$$\nb\n$$", EST, 1), [])
        self.assertEqual(pieces_of("sentence", "One. Two. Three.", EST, 1), [])
        self.assertEqual(pieces_of("table", TABLE, EST, 0), [])


if __name__ == "__main__":
    unittest.main()
