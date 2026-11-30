from __future__ import annotations

import unittest

from skim.language import resolve_language
from skim.markdown_parser import parse_document
from skim.markdown_text import build_embed_text, is_link_list, link_profile, normalise_heading
from skim.settings import SkimSettings
from skim.tokens import TokenEstimator
from support import assert_tiling, parse, unit_texts

SAMPLE = """---
title: Sample
tags: [a, b]
---

# Introduction

Dense embeddings capture topics. They miss numbers, e.g. 3.14 or 42. See Dr. Smith for details!

## Data

| Name | Value |
|------|------:|
| a    | 1     |
| b    | 2     |

```python
# not a heading
def f():

    return 1
```

$$
E = mc^2
$$

- First item with **bold** text.
- Second item
  continues here.
  - Nested item.
1. Ordered one.

> Quoted sentence spans
> two lines. Another quoted one.
>
> Second quote paragraph.

![Figure 1](img/fig1.png "A caption")

Text with an inline ![icon](i.png) image. [Link](http://x.y) text.

***

[ref]: http://example.com

<div class="note">
Some <b>html</b> content.
</div>

<!-- a comment
spanning lines -->

Setext Title
============

Final paragraph. However, it ends here.
"""


class TilingTest(unittest.TestCase):
    def test_sample_tiles_exactly(self) -> None:
        assert_tiling(self, parse(SAMPLE))

    def test_crlf_and_cr_line_endings(self) -> None:
        for newline in ("\r\n", "\r"):
            with self.subTest(newline=repr(newline)):
                text = SAMPLE.replace("\n", newline)
                doc = parse(text)
                assert_tiling(self, doc)
                self.assertEqual(len(doc.units), len(parse(SAMPLE).units))

    def test_byte_order_mark_is_glue(self) -> None:
        for text in ("﻿# Title\n\nOne sentence. Two sentence.\n", "﻿---\ntitle: x\n---\n\nBody here.\n"):
            with self.subTest(text=text[:8]):
                doc = parse(text)
                assert_tiling(self, doc)
                self.assertEqual(doc.spans[0].kind, "glue")
                self.assertEqual((doc.spans[0].start, doc.spans[0].end), (0, 1))
                self.assertEqual([u.kind for u in doc.units][0], "sentence" if "#" in text else "front_matter")
        self.assertEqual(parse("﻿# Title\n\nOne.\n").sections[1].title, "Title")

    def test_no_trailing_newline(self) -> None:
        doc = parse("# T\n\nOne. Two")
        assert_tiling(self, doc)
        self.assertEqual(unit_texts(doc), ["One.", "Two"])

    def test_empty_and_blank_documents(self) -> None:
        for text in ("", "   \n\n  ", "---\n", "***\n\n[x]: http://a"):
            with self.subTest(text=text):
                doc = parse(text)
                assert_tiling(self, doc)
                self.assertEqual(doc.units, [])

    def test_unknown_format(self) -> None:
        from skim.language import resolve_language
        from skim.settings import SkimSettings
        from skim.tokens import TokenEstimator

        with self.assertRaises(ValueError):
            parse_document("x", resolve_language("en", SkimSettings().languages), TokenEstimator(4.0),
                           input_format="rst")


class StructureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = parse(SAMPLE)
        self.by_kind: dict[str, list[str]] = {}
        for unit in self.doc.units:
            self.by_kind.setdefault(unit.kind, []).append(self.doc.unit_text(unit.id))

    def test_sections(self) -> None:
        titles = [(s.title, s.level, s.parent_id) for s in self.doc.sections]
        self.assertEqual(titles, [(None, 0, None), ("Introduction", 1, 0), ("Data", 2, 1), ("Setext Title", 1, 0)])
        self.assertEqual(self.doc.sections[1].children, [2])
        self.assertTrue(self.doc.has_headings)

    def test_atomic_blocks_are_whole(self) -> None:
        self.assertEqual(len(self.by_kind["front_matter"]), 1)
        self.assertTrue(self.by_kind["front_matter"][0].startswith("---") and self.by_kind["front_matter"][0].endswith("---"))
        self.assertEqual(len(self.by_kind["table"]), 1)
        self.assertEqual(self.by_kind["table"][0].count("\n"), 3)
        self.assertEqual(len(self.by_kind["code"]), 1)
        self.assertIn("return 1", self.by_kind["code"][0])
        self.assertTrue(self.by_kind["code"][0].endswith("```"))
        self.assertEqual(self.by_kind["math"], ["$$\nE = mc^2\n$$"])
        self.assertEqual(len(self.by_kind["html"]), 2)
        self.assertEqual(self.by_kind["image"], ['![Figure 1](img/fig1.png "A caption")'])

    def test_heading_inside_code_is_ignored(self) -> None:
        self.assertNotIn("not a heading", [s.title for s in self.doc.sections])

    def test_list_items(self) -> None:
        self.assertEqual(
            self.by_kind["list_item"],
            ["First item with **bold** text.", "Second item\n  continues here.", "Nested item.", "Ordered one."],
        )
        list_paragraphs = [p for p in self.doc.paragraphs if p.kind == "list"]
        self.assertEqual(len(list_paragraphs), 1)
        self.assertEqual(len(list_paragraphs[0].unit_ids), 4)

    def test_sentences(self) -> None:
        sentences = self.by_kind["sentence"]
        self.assertIn("Dense embeddings capture topics.", sentences)
        self.assertIn("They miss numbers, e.g. 3.14 or 42.", sentences)
        self.assertIn("See Dr. Smith for details!", sentences)
        self.assertIn("Quoted sentence spans\n> two lines.", sentences)
        self.assertIn("Another quoted one.", sentences)
        self.assertIn("Second quote paragraph.", sentences)
        self.assertIn("Text with an inline ![icon](i.png) image.", sentences)
        self.assertIn("However, it ends here.", sentences)

    def test_units_belong_to_their_sections(self) -> None:
        section_of = {self.doc.unit_text(u.id): u.section_id for u in self.doc.units}
        self.assertEqual(section_of["Dense embeddings capture topics."], 1)
        self.assertEqual(section_of["Final paragraph."], 3)
        self.assertEqual(section_of[self.by_kind["front_matter"][0]], 0)

    def test_quote_paragraphs_are_separate(self) -> None:
        quoted = [u for u in self.doc.units if self.doc.unit_text(u.id).startswith(("Quoted", "Second quote"))]
        self.assertNotEqual(quoted[0].paragraph_id, quoted[1].paragraph_id)

    def test_glue_holds_structure(self) -> None:
        glue = "".join(self.doc.text[s.start:s.end] for s in self.doc.spans if s.kind == "glue")
        self.assertIn("[ref]: http://example.com", glue)
        self.assertIn("***", glue)
        self.assertIn("- ", glue)
        self.assertIn("> ", glue)

    def test_dependent_units(self) -> None:
        flags = {self.doc.unit_text(u.id): u.dependent for u in self.doc.units}
        self.assertTrue(flags["They miss numbers, e.g. 3.14 or 42."])
        self.assertTrue(flags["However, it ends here."])
        self.assertFalse(flags["Dense embeddings capture topics."])
        self.assertFalse(flags[self.by_kind["table"][0]])


class BlockEdgeCasesTest(unittest.TestCase):
    def test_atx_variants(self) -> None:
        doc = parse("#hashtag is text\n\n### Closed ###\n\n#\n\n####### seven")
        self.assertEqual([s.title for s in doc.sections[1:]], ["Closed", ""])
        self.assertEqual(unit_texts(doc), ["#hashtag is text", "####### seven"])

    def test_unclosed_fence_runs_to_end(self) -> None:
        doc = parse("Intro.\n\n~~~\ncode\n\n# still code\n")
        self.assertEqual([u.kind for u in doc.units], ["sentence", "code"])
        self.assertEqual(len(doc.sections), 1)
        assert_tiling(self, doc)

    def test_backtick_info_with_backtick_is_not_a_fence(self) -> None:
        doc = parse("``` a ` b\ntext.")
        self.assertEqual([u.kind for u in doc.units], ["sentence"])

    def test_single_line_math_and_brackets(self) -> None:
        doc = parse("$$x^2$$\n\n\\[\ny\n\\]\n\n\\[z\\]\n\n$$ unclosed\ntext.")
        self.assertEqual([u.kind for u in doc.units], ["math", "math", "math", "sentence"])

    def test_html_variants(self) -> None:
        doc = parse('<img src="a.png" alt="Diagram">\n\n<script>\nlet a = 1;\n\nlet b;\n</script>\n\n<custom-tag>\n\nAfter.')
        kinds = [u.kind for u in doc.units]
        self.assertEqual(kinds, ["image", "html", "html", "sentence"])
        self.assertIn("let b;", doc.unit_text(1))

    def test_inline_html_paragraph_is_prose(self) -> None:
        doc = parse("<b>Bold</b> starts this sentence. Then another.")
        self.assertEqual([u.kind for u in doc.units], ["sentence", "sentence"])

    def test_table_needs_delimiter_row(self) -> None:
        doc = parse("a | b\nc | d\n\nx | y\n---\n")
        self.assertEqual([u.kind for u in doc.units], ["sentence"])
        self.assertEqual(doc.sections[1].title, "x | y")

    def test_indented_code(self) -> None:
        doc = parse("Para.\n\n    code line\n\n    more\nAfter.")
        self.assertEqual([u.kind for u in doc.units], ["sentence", "code", "sentence"])
        self.assertEqual(doc.unit_text(1), "    code line\n\n    more")

    def test_loose_list_and_multi_paragraph_item(self) -> None:
        doc = parse("- one\n\n- two\n\n  still two\n\nAfter.")
        self.assertEqual(unit_texts(doc), ["one", "two\n\n  still two", "After."])
        self.assertEqual(doc.units[0].paragraph_id, doc.units[1].paragraph_id)

    def test_list_ends_at_block(self) -> None:
        doc = parse("- a\n# H\n- b\n```\nc\n```\n- d\n\n> q")
        self.assertEqual([u.kind for u in doc.units], ["list_item", "list_item", "code", "list_item", "sentence"])

    def test_empty_bullet_and_lazy_continuation(self) -> None:
        doc = parse("-\n- item\nlazy line\n")
        self.assertEqual(unit_texts(doc), ["item\nlazy line"])

    def test_list_items_split_into_sentences(self) -> None:
        text = "- Short item.\n- First sentence. Second sentence.\n  Third sentence.\n- last\n"
        doc = parse(text)
        self.assertEqual([u.kind for u in doc.units], ["list_item", "sentence", "sentence", "sentence", "list_item"])
        self.assertEqual(unit_texts(doc)[1:4], ["First sentence.", "Second sentence.", "Third sentence."])
        self.assertEqual({u.paragraph_id for u in doc.units}, {0})
        assert_tiling(self, doc)

    def test_later_sentences_of_an_item_depend_on_its_first(self) -> None:
        text = ("- **Pane in pentola:** Lascia lievitare 12 ore. Il risultato è soffice. Si conserva bene.\n"
                "- Plain item. Its second sentence.\n- Single sentence.\n\n"
                "1. **Step:** Mix it. Then wait.\n")
        doc = parse(text)
        flags = [(u.kind, u.dependent) for u in doc.units]
        self.assertEqual(flags, [("sentence", False), ("sentence", True), ("sentence", True),
                                 ("sentence", False), ("sentence", True), ("list_item", False),
                                 ("sentence", False), ("sentence", True)])
        whole = parse(text, split_list_items=False)
        self.assertEqual([u.dependent for u in whole.units], [False] * 4)
        prose = parse("First sentence. Second sentence.\n")
        self.assertEqual([u.dependent for u in prose.units], [False, False])

    def test_list_items_kept_whole(self) -> None:
        text = "- Short item.\n- First sentence. Second sentence.\n  Third sentence.\n- last\n"
        doc = parse(text, split_list_items=False)
        self.assertEqual([u.kind for u in doc.units], ["list_item"] * 3)
        self.assertEqual(unit_texts(doc)[1], "First sentence. Second sentence.\n  Third sentence.")
        assert_tiling(self, doc)

    def test_setext_levels(self) -> None:
        doc = parse("Main\n===\n\nSub title\ncontinued\n---\n\nText.")
        self.assertEqual([(s.title, s.level) for s in doc.sections[1:]], [("Main", 1), ("Sub title continued", 2)])
        self.assertEqual(doc.sections[2].parent_id, 1)

    def test_front_matter_only_at_start(self) -> None:
        doc = parse("Intro.\n\n---\nkey: v\n---\n")
        self.assertNotIn("front_matter", [u.kind for u in doc.units])
        doc = parse("---\nnever closed\n")
        self.assertNotIn("front_matter", [u.kind for u in doc.units])
        doc = parse("+++\nk = 1\n+++\nBody.")
        self.assertEqual([u.kind for u in doc.units], ["front_matter", "sentence"])

    def test_linked_image_and_reference_image(self) -> None:
        doc = parse("[![Badge](b.svg)](http://x)\n\n![Alt][ref] ![B](c.png)\n")
        self.assertEqual([u.kind for u in doc.units], ["image", "image"])

    def test_marker_like_text_is_ordinary_text(self) -> None:
        doc = parse("Ellipsis [...] and […] and […#3 · 2 sentences · ~9 tok] stay. Next one.")
        self.assertEqual(len(doc.units), 2)


class PlainTextTest(unittest.TestCase):
    def test_markdown_syntax_is_prose(self) -> None:
        doc = parse("# Not a heading\nstill same paragraph.\n\n- not a list. Second.", input_format="text")
        self.assertFalse(doc.has_headings)
        self.assertEqual([u.kind for u in doc.units], ["sentence", "sentence", "sentence"])
        self.assertEqual(doc.input_format, "text")
        assert_tiling(self, doc)


class EmbedTextTest(unittest.TestCase):
    def test_inline_markup_is_stripped(self) -> None:
        text = build_embed_text("sentence", "See **bold**, _it_, `code`, [link](http://a) and ![alt](b.png) <i>x</i>[^1].")
        self.assertEqual(text, "See bold, it, code, link and alt x .")

    def test_snake_case_survives(self) -> None:
        self.assertEqual(build_embed_text("sentence", "Use my_var here."), "Use my_var here.")

    def test_atomic_kinds(self) -> None:
        self.assertEqual(build_embed_text("code", "```py\nx = 1\n```"), "x = 1")
        self.assertEqual(build_embed_text("table", "| A | B |\n|---|---|\n| 1 | **2** |"), "A B 1 2")
        self.assertEqual(build_embed_text("math", "$$ a+b $$"), "a+b")
        self.assertEqual(build_embed_text("html", "<div>Hi</div>"), "Hi")
        self.assertEqual(build_embed_text("html", "<br>"), "<br>")
        self.assertEqual(build_embed_text("image", '![Chart](c.png "Sales by year")'), "Chart Sales by year")
        self.assertEqual(build_embed_text("image", "![](plots/sales.png)"), "sales.png")
        self.assertEqual(build_embed_text("image", '<img src="x" alt="Logo">'), "Logo")
        self.assertEqual(build_embed_text("front_matter", "---\ntitle: T\n---"), "title: T")
        self.assertEqual(build_embed_text("image", "![](noext)"), "image")
        self.assertEqual(build_embed_text("front_matter", "---"), "---")

    def test_never_empty(self) -> None:
        self.assertEqual(build_embed_text("code", "```\n```"), "code")
        self.assertEqual(build_embed_text("front_matter", "---\n---"), "front matter")

    def test_alert_marker_is_stripped(self) -> None:
        self.assertEqual(build_embed_text("sentence", "  [!IMPORTANT] **Abstract** The study."), "Abstract The study.")
        self.assertEqual(build_embed_text("sentence", "Keep [!NOTE] inside."), "Keep [!NOTE] inside.")


class MathAndFootnoteTest(unittest.TestCase):
    def test_escaped_brackets_are_prose(self) -> None:
        text = ("# R\n\n\\[1\\] A. Daoud, “Money laundering,” 2023.\n\n"
                "\\[3\\], \\[4\\]. Consequently, banks act.\n\nDone.\n")
        doc = parse(text)
        self.assertNotIn("math", [u.kind for u in doc.units])
        self.assertIn("\\[1\\] A. Daoud, “Money laundering,” 2023.", unit_texts(doc))
        assert_tiling(self, doc)

    def test_backslash_bracket_math_forms(self) -> None:
        doc = parse("Text.\n\n\\[\nx^2 + y^2\n\\]\n\n\\[ a = b \\]\n\nEnd.")
        self.assertEqual([u.kind for u in doc.units], ["sentence", "math", "math", "sentence"])

    def test_unclosed_display_math_stops_at_blank_line(self) -> None:
        text = "Law states:\n$$ where the variables are\n\n## Next\n\nBody text.\n\n$$\nx\n$$\n"
        doc = parse(text)
        self.assertEqual([s.title for s in doc.sections[1:]], ["Next"])
        self.assertEqual([u.kind for u in doc.units][-1], "math")
        self.assertNotIn("Next", "".join(doc.unit_text(u.id) for u in doc.units if u.kind == "math"))
        assert_tiling(self, doc)

    def test_display_math_does_not_cross_a_heading(self) -> None:
        doc = parse("$$\nx = 1\n# Title\n$$\n")
        self.assertEqual([s.title for s in doc.sections[1:]], ["Title"])
        self.assertNotIn("math", [u.kind for u in doc.units])

    def test_footnote_definition_with_indented_continuation(self) -> None:
        text = ("Body with a note.[^1]\n\n[^1]: First line of the note.\n    Second line, indented.\n\n"
                "    A second paragraph of the note.\n\nAfter the notes.\n")
        doc = parse(text)
        self.assertNotIn("code", [u.kind for u in doc.units])
        texts = unit_texts(doc)
        self.assertIn("A second paragraph of the note.", texts)
        self.assertEqual(texts[-1], "After the notes.")
        assert_tiling(self, doc)


class ReferenceTest(unittest.TestCase):
    def flagged(self, text: str) -> list[str]:
        doc = parse(text)
        assert_tiling(self, doc)
        return [doc.unit_text(u.id) for u in doc.units if u.reference]

    def test_headings_in_several_languages_and_forms(self) -> None:
        for heading in ("## References", "## 7. REFERENCES", "## _Bibliografia_", "### Literatur:",
                        "## Références", "## IV. Bibliography", "## External links", "## Collegamenti esterni",
                        "## Referencias", "Bibliography\n------------"):
            with self.subTest(heading=heading):
                flagged = self.flagged(f"# Doc\n\nBody sentence.\n\n{heading}\n\n- Smith, J., A book, 2020.\n")
                self.assertEqual(flagged, ["Smith, J., A book, 2020."])

    def test_non_reference_headings(self) -> None:
        for heading in ("## API reference", "## Reference implementation", "## Notes", "## Note",
                        "## Sources of error", "## A references"):
            with self.subTest(heading=heading):
                self.assertEqual(self.flagged(f"# Doc\n\n{heading}\n\nOrdinary content here.\n"), [])

    def test_subsections_inherit_and_siblings_do_not(self) -> None:
        text = ("# Doc\n\nIntro.\n\n## References\n\nEntry one.\n\n### Primary sources\n\nEntry two.\n\n"
                "## Appendix\n\nContent again.\n")
        doc = parse(text)
        self.assertEqual([doc.unit_text(u.id) for u in doc.units if u.reference], ["Entry one.", "Entry two."])
        self.assertEqual([s.title for s in doc.sections if s.reference], ["References", "Primary sources"])

    def test_latex_bibliography(self) -> None:
        text = ("Body sentence.\n\n\\begin{thebibliography}{9}\n\n\\bibitem{a} A. Author. Title. 2020.\n\n"
                "\\end{thebibliography}\n\nAfter it.\n\n\\addbibresource{refs.bib}\n\\printbibliography\n")
        flagged = self.flagged(text)
        self.assertIn("\\bibitem{a} A. Author.", flagged)
        self.assertIn("\\addbibresource{refs.bib}\n\\printbibliography", flagged)
        self.assertNotIn("After it.", flagged)
        self.assertNotIn("Body sentence.", flagged)

    def test_custom_headings_replace_builtin(self) -> None:
        settings = SkimSettings()
        resources = resolve_language("en", settings.languages)
        doc = parse_document("## Sources cited\n\nEntry.\n\n## References\n\nOther.\n", resources,
                             TokenEstimator(4.0), reference_headings=["Sources cited"])
        self.assertEqual([doc.unit_text(u.id) for u in doc.units if u.reference], ["Entry."])

    def test_link_lists_are_reference_material(self) -> None:
        menu = "- [Home](/)\n- [Our kitchen](/kitchen/)\n- [The menu](/menu/)\n- [Contacts](/contacts/)\n"
        navbox = ("| Machine learning | |\n|---|---|\n"
                  "| Concepts | [Supervised learning](/a) · [Inference](/b) · [Overfitting](/c) "
                  "· [Regularization](/d) |\n"
                  "| Models | [Transformer](/e) · [Diffusion model](/f) · [Autoencoder](/g) · [Perceptron](/h) |\n")
        tags = "**tags:** #[bread](/t?bread) #[recipe](/t?recipe) #[home](/t?home) #[dough](/t?dough)\n"
        urls = "- https://example.org/a\n- <https://example.org/b>\n- [Third](https://example.org/c)\n"
        for block in (menu, navbox, tags, urls):
            with self.subTest(block=block[:20]):
                doc = parse(f"# Doc\n\nBody sentence about bread.\n\n{block}\nClosing sentence.\n")
                assert_tiling(self, doc)
                start = doc.text.index(block)
                inside = [u for u in doc.units if start <= u.start < start + len(block)]
                self.assertTrue(inside)
                self.assertEqual([u for u in doc.units if u.reference], inside)
                self.assertEqual([doc.unit_text(u.id) for u in doc.units if not u.reference],
                                 ["Body sentence about bread.", "Closing sentence."])

    def test_content_with_links_is_not_a_link_list(self) -> None:
        for block in (
            "- [docs/configuration.md](docs/configuration.md): every field of the configuration file.\n"
            "- [docs/api.md](docs/api.md): the library functions and their parameters.\n"
            "- [CHANGELOG.md](CHANGELOG.md): notable changes per release.\n",
            "- 6 g yeast\n- Flour\n- Salt\n- Water\n",
            "Every field is documented in [the configuration guide](docs/configuration.md), see [the API](api.md).\n",
            "**Read also:** [How to bake a loaf](/a/) and [Sourdough](/b/)\n",
            "See \\[1\\], \\[2\\] and \\[3\\] for the details of the method.\n",
            "![one](a.png) ![two](b.png) ![three](c.png)\n",
        ):
            with self.subTest(block=block[:20]):
                self.assertEqual(self.flagged(f"# Doc\n\nBody sentence.\n\n{block}"), [])

    def test_link_profile(self) -> None:
        self.assertEqual(link_profile("- [Home](/)\n- [Menu](/menu/)"), (2, 1.0))
        self.assertEqual(link_profile("[](#)"), (1, 0.0))
        self.assertEqual(link_profile("no links at all"), (0, 0.0))
        links, share = link_profile("**Read:** [Bread at home](https://x.org/a)")
        self.assertEqual(links, 1)
        self.assertAlmostEqual(share, 11 / 15)
        self.assertEqual(link_profile("[\\[email protected\\]](/contacts/)"), (1, 1.0))
        self.assertTrue(is_link_list("[a](/a) [b](/b) [c](/c)"))
        self.assertFalse(is_link_list("[a](/a) [b](/b)"))

    def test_normalise_heading(self) -> None:
        self.assertEqual(normalise_heading("7. **REFERENCES**:"), "references")
        self.assertEqual(normalise_heading("2.1 Bibliografía"), "bibliografia")
        self.assertEqual(normalise_heading("A) Fonti"), "fonti")
        self.assertEqual(normalise_heading("Weblinks\\:"), "weblinks")


if __name__ == "__main__":
    unittest.main()
