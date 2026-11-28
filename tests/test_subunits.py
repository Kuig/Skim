from __future__ import annotations

import unittest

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


class TablePiecesTest(unittest.TestCase):
    def test_rows_with_header_and_no_delimiter(self) -> None:
        pieces = coverage_pieces("table", TABLE, EST, 7)
        self.assertEqual(pieces, ["Phase Time First rise 15 minutes", "Phase Time Second rise 30 minutes",
                                  "Phase Time Baking 45 minutes"])

    def test_rows_grouped_within_the_target(self) -> None:
        pieces = coverage_pieces("table", TABLE, EST, 15)
        self.assertEqual(pieces, ["Phase Time First rise 15 minutes Second rise 30 minutes",
                                  "Phase Time Baking 45 minutes"])

    def test_small_table_is_one_unit(self) -> None:
        self.assertEqual(coverage_pieces("table", TABLE, EST, 40), [])
        self.assertEqual(coverage_pieces("table", "| a |", EST, 1), [])

    def test_quoted_table(self) -> None:
        quoted = "".join("> " + line + "\n" for line in TABLE.splitlines())
        self.assertEqual(coverage_pieces("table", quoted, EST, 7), coverage_pieces("table", TABLE, EST, 7))


class CodePiecesTest(unittest.TestCase):
    CODE = "```python\nimport os\n\nprint(os.getcwd())\nvalue = compute_something_long(argument_one, argument_two)\n```"

    def test_lines_without_fences(self) -> None:
        pieces = coverage_pieces("code", self.CODE, EST, 6)
        self.assertEqual(pieces, ["import os", "print(os.getcwd())",
                                  "value = compute_something_long(argument_one, argument_two)"])

    def test_long_line_is_its_own_piece_and_blank_lines_are_dropped(self) -> None:
        pieces = coverage_pieces("code", "```\na\n\n\nb\n" + "x" * 80 + "\n```", EST, 2)
        self.assertEqual(pieces, ["a b", "x" * 80])

    def test_indented_code_and_unclosed_fence(self) -> None:
        self.assertEqual(coverage_pieces("code", "    one line\n    two line\n", EST, 3), ["one line", "two line"])
        self.assertEqual(coverage_pieces("code", "```\nfirst line\nsecond line", EST, 3), ["first line", "second line"])


class OtherKindsTest(unittest.TestCase):
    def test_no_pieces(self) -> None:
        self.assertEqual(coverage_pieces("math", "$$\na\n$$\nb\n$$", EST, 1), [])
        self.assertEqual(coverage_pieces("sentence", "One. Two. Three.", EST, 1), [])
        self.assertEqual(coverage_pieces("table", TABLE, EST, 0), [])


if __name__ == "__main__":
    unittest.main()
