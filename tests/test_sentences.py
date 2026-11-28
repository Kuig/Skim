from __future__ import annotations

import unittest

from skim.language import detect_language, resolve_language
from skim.sentences import split_sentences
from skim.settings import LanguageProfile, SkimSettings
from skim.tokens import TokenEstimator

LANGS = SkimSettings().languages


def split(text: str, language: str = "en") -> list[str]:
    resources = resolve_language(language, LANGS)
    return [text[s:e] for s, e in split_sentences(text, 0, len(text), resources)]


class EnglishSplitTest(unittest.TestCase):
    def test_basic_terminators(self) -> None:
        self.assertEqual(split("One. Two! Three? Four"), ["One.", "Two!", "Three?", "Four"])

    def test_abbreviations_and_initials(self) -> None:
        self.assertEqual(split("Mr. Smith met Dr. Jones. J. R. R. Tolkien wrote it."),
                         ["Mr. Smith met Dr. Jones.", "J. R. R. Tolkien wrote it."])
        self.assertEqual(split("See e.g. Fig. 3 for i.e. details. Next."), ["See e.g. Fig. 3 for i.e. details.", "Next."])

    def test_numbers_urls_and_lowercase(self) -> None:
        self.assertEqual(split("Pi is 3.14 and www.example.com is a site. it continues. Then stop."),
                         ["Pi is 3.14 and www.example.com is a site. it continues.", "Then stop."])

    def test_quotes_and_brackets(self) -> None:
        self.assertEqual(split('He said "Stop." Then left. (A remark.) "Quoted start." Done.'),
                         ['He said "Stop."', "Then left.", "(A remark.)", '"Quoted start."', "Done."])

    def test_no_split_inside_enclosures(self) -> None:
        self.assertEqual(split('They wrote "It is certain. It will change." Then left.'),
                         ['They wrote "It is certain. It will change."', "Then left."])
        self.assertEqual(split("He said “Stop. Now.” Then left."), ["He said “Stop. Now.”", "Then left."])
        self.assertEqual(split("A remark (see Table 1. It matters.) ends here. Next."),
                         ["A remark (see Table 1. It matters.) ends here.", "Next."])
        self.assertEqual(split("Nested (a [b. C] d. E) f. G."), ["Nested (a [b. C] d. E) f.", "G."])

    def test_unbalanced_or_long_enclosures_still_split(self) -> None:
        self.assertEqual(split("Cover it. (NOTE: it is sticky. Then wait."),
                         ["Cover it.", "(NOTE: it is sticky.", "Then wait."])
        self.assertEqual(split('One "odd. Two. Three.'), ['One "odd.', "Two.", "Three."])
        long_inner = " ".join(["Word."] * 150)
        pieces = split(f"Start ({long_inner}) end.")
        self.assertGreater(len(pieces), 100)

    def test_ellipsis(self) -> None:
        self.assertEqual(split("Wait… and see... Then go… Now."), ["Wait… and see...", "Then go…", "Now."])

    def test_terminal_abbreviation(self) -> None:
        self.assertEqual(split("Apples, pears, etc. Then more. Also etc. and so on."),
                         ["Apples, pears, etc.", "Then more.", "Also etc. and so on."])

    def test_digit_start_and_offsets(self) -> None:
        text = "  Done. 2024 was a year.  "
        resources = resolve_language("en", LANGS)
        self.assertEqual(split_sentences(text, 0, len(text), resources), [(2, 7), (8, 24)])
        self.assertEqual(split_sentences(text, 8, 26, resources), [(8, 24)])

    def test_punctuation_only_pieces_merge(self) -> None:
        self.assertEqual(split("Hello. ... Fine."), ["Hello. ...", "Fine."])
        self.assertEqual(split("Hello. … ! Fine."), ["Hello. … !", "Fine."])
        self.assertEqual(split("... Start here."), ["... Start here."])
        self.assertEqual(split("!!! ?"), [])
        self.assertEqual(split("   "), [])

    def test_leading_opener_period(self) -> None:
        self.assertEqual(split("Ends with (. Next one."), ["Ends with (.", "Next one."])


class ItalianSplitTest(unittest.TestCase):
    def test_italian_abbreviations(self) -> None:
        self.assertEqual(
            split("Il Sig. Rossi e il Dott. Bianchi, cfr. Cap. 2, sono qui. Poi vedi pag. 4 ecc. Fine.", "it"),
            ["Il Sig. Rossi e il Dott. Bianchi, cfr. Cap. 2, sono qui.", "Poi vedi pag. 4 ecc.", "Fine."],
        )

    def test_guillemets(self) -> None:
        self.assertEqual(split("Disse «Basta.» Poi tacque. «Ancora?» Sì.", "it"),
                         ["Disse «Basta.»", "Poi tacque.", "«Ancora?»", "Sì."])


class LanguageTest(unittest.TestCase):
    def test_detection(self) -> None:
        self.assertEqual(detect_language("Il gatto è sul tavolo e la casa della nonna non è qui.", "en"), "it")
        self.assertEqual(detect_language("The cat is on the table and it was not there for the day.", "it"), "en")
        self.assertEqual(detect_language("Short text.", "it"), "it")
        self.assertEqual(detect_language("il the e and di of la to", "en"), "en")
        self.assertEqual(detect_language("the of and to in", "it", candidates={"it": 1}), "it")
        self.assertEqual(detect_language("anything", "xx", candidates={"fr": 1}), "xx")

    def test_configured_lists_replace_builtin(self) -> None:
        profiles = {"en": LanguageProfile(abbreviations=["Foo."], connectives=["Bar", "baz qux"])}
        resources = resolve_language("en", profiles)
        self.assertEqual(resources.abbreviations, frozenset({"foo"}))
        self.assertEqual(resources.connectives, ("baz qux", "bar"))
        self.assertEqual(resources.terminal_abbreviations, frozenset())

    def test_other_language_uses_english_lists(self) -> None:
        resources = resolve_language("fr", {"fr": LanguageProfile(token_chars=3.8)})
        self.assertIn("dr", resources.abbreviations)
        self.assertEqual(resources.token_chars, 3.8)
        with self.assertRaises(KeyError):
            resolve_language("de", LANGS)


class TokenEstimatorTest(unittest.TestCase):
    def test_estimates(self) -> None:
        est = TokenEstimator(4.0)
        self.assertEqual(est.count(""), 0)
        self.assertEqual(est.count("abcd"), 1)
        self.assertEqual(est.count("abcde"), 2)
        self.assertEqual(est.to_chars(3), 12)
        self.assertEqual(est.to_chars(0), 0)
        self.assertIn("4", est.describe())

    def test_to_chars_is_inverse_bound(self) -> None:
        for factor in (3.6, 4.0, 3.3):
            est = TokenEstimator(factor)
            for tokens in range(1, 200):
                with self.subTest(factor=factor, tokens=tokens):
                    self.assertLessEqual(est.from_chars(est.to_chars(tokens)), tokens)
                    self.assertGreater(est.from_chars(est.to_chars(tokens) + 1), tokens)


if __name__ == "__main__":
    unittest.main()
