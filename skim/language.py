"""Language detection and per-language resources.

Detection counts the occurrences of a short list of very frequent function
words (stopwords) for each supported language and picks the language with the
most hits. A text with fewer than :data:`MIN_STOPWORD_HITS` hits, or with a
tie, falls back to the configured default language. Only Italian and English
have built-in resources; any other language code configured in the settings
uses the English abbreviation and connective lists unless it provides its own.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from skim.settings import LanguageProfile

__all__ = [
    "MIN_STOPWORD_HITS",
    "LanguageResources",
    "detect_language",
    "resolve_language",
]

MIN_STOPWORD_HITS = 5

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "the of and to in is that it for was on are as with be by this at from or an "
        "which have not but were they has their been its would there what about can "
        "these when also into only than other some such".split()
    ),
    "it": frozenset(
        "il lo la gli le di del della dei delle che è e non per un una sono con nel "
        "nella si da al alla anche come più ma questo questa essere ha hanno era "
        "dove quando molto tra fra degli sul sulla".split()
    ),
}

_ABBREVIATIONS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "mr mrs ms dr prof sr jr st vs etc e.g i.e cf al fig figs eq eqs no nos vol vols "
        "pp p ch sec ed eds approx dept est inc ltd co corp jan feb mar apr jun jul aug "
        "sep sept oct nov dec mt ft gen col lt sgt capt rev ref refs".split()
    ),
    "it": frozenset(
        "sig sigg sig.ra dott dott.ssa prof prof.ssa ing avv arch geom rag on sen dr "
        "ecc etc es cfr pag pagg p pp vol voll cap capp art artt fig figg tab n nr num "
        "ca c.a s.p.a spa srl s.r.l v vd ved sez par cit op ibid id tel ss sgg".split()
    ),
}

_TERMINAL_ABBREVIATIONS: frozenset[str] = frozenset({"etc", "ecc"})
"""Abbreviations that may also end a sentence: a split happens when the next word is capitalised."""

_CONNECTIVES: dict[str, tuple[str, ...]] = {
    "en": (
        "however", "moreover", "furthermore", "therefore", "thus", "hence", "also",
        "additionally", "besides", "nevertheless", "nonetheless", "consequently",
        "instead", "meanwhile", "otherwise", "similarly", "likewise", "indeed",
        "still", "then", "so", "but", "and", "yet", "it", "this", "these", "those",
        "that", "they", "he", "she", "its", "their", "such", "here", "there",
        "in addition", "as a result", "for example", "for instance", "in contrast",
        "on the other hand", "in other words", "in fact", "by contrast", "even so",
    ),
    "it": (
        "tuttavia", "inoltre", "quindi", "dunque", "pertanto", "perciò", "infatti",
        "invece", "anche", "ma", "però", "eppure", "ciononostante", "comunque",
        "allora", "poi", "così", "questo", "questa", "questi", "queste", "quello",
        "quella", "quelli", "quelle", "esso", "essa", "essi", "esse", "ciò", "egli",
        "ella", "lui", "lei", "loro", "tale", "tali", "qui", "lì", "là", "altrimenti",
        "analogamente", "similmente", "in particolare", "per esempio", "ad esempio",
        "in altre parole", "d'altra parte", "al contrario", "di conseguenza",
        "in effetti", "oltre a ciò", "a sua volta",
    ),
}

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)


@dataclass(frozen=True)
class LanguageResources:
    """Resources in force for one document.

    Attributes:
        code: Language code.
        token_chars: Average characters per token.
        abbreviations: Lower-case abbreviations without the final period.
        terminal_abbreviations: Abbreviations that can also end a sentence.
        connectives: Lower-case opening words or phrases that make a unit
            dependent on its predecessor, longest first.
    """

    code: str
    token_chars: float
    abbreviations: frozenset[str]
    terminal_abbreviations: frozenset[str]
    connectives: tuple[str, ...]


def detect_language(text: str, default: str, candidates: Mapping[str, object] | None = None) -> str:
    """Guess the language of a text from stopword frequencies.

    Args:
        text: The text to inspect.
        default: Language returned when the evidence is too weak or tied.
        candidates: Language codes allowed as an answer; defaults to the
            languages with built-in stopwords.

    Returns:
        A language code.
    """
    allowed = [code for code in (candidates or _STOPWORDS) if code in _STOPWORDS]
    counts = {code: 0 for code in allowed}
    for match in _WORD_RE.finditer(text[:200_000].lower()):
        word = match.group(0)
        for code in allowed:
            if word in _STOPWORDS[code]:
                counts[code] += 1
    if not counts:
        return default
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    best_code, best = ranked[0]
    if best < MIN_STOPWORD_HITS or (len(ranked) > 1 and ranked[1][1] == best):
        return default
    return best_code


def resolve_language(code: str, profiles: Mapping[str, LanguageProfile]) -> LanguageResources:
    """Build the resources for a language from the settings and built-in lists.

    Args:
        code: Language code; it must be a key of ``profiles``.
        profiles: Per-language settings.

    Returns:
        The resources, with configured lists replacing the built-in ones.

    Raises:
        KeyError: ``code`` has no profile.
    """
    profile = profiles[code]
    base = code if code in _ABBREVIATIONS else "en"
    abbreviations = (
        frozenset(a.lower().rstrip(".") for a in profile.abbreviations)
        if profile.abbreviations is not None
        else _ABBREVIATIONS[base]
    )
    connectives = (
        tuple(c.lower() for c in profile.connectives)
        if profile.connectives is not None
        else _CONNECTIVES[base]
    )
    return LanguageResources(
        code=code,
        token_chars=profile.token_chars,
        abbreviations=abbreviations,
        terminal_abbreviations=_TERMINAL_ABBREVIATIONS & abbreviations,
        connectives=tuple(sorted(set(connectives), key=lambda c: (-len(c), c))),
    )
