"""Text tokenisation for the TF-IDF retriever.

Deliberately small and dependency-free: lower-casing, alphanumeric token
extraction, English stop-word removal, and a light suffix stemmer so that
e.g. "symptoms" / "symptom" and "testing" / "test" meet in the index.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the and or but if then else when while of at by for with about
    against between into through during before after above below to from
    up down in out on off over under again further once here there all any
    both each few more most other some such no nor not only own same so
    than too very can will just should now i me my we our you your he she
    it its they them their what which who whom this that these those am is
    are was were be been being have has had having do does did doing would
    could shall may might must as how why where
    """.split()
)


def _stem(token: str) -> str:
    """Very light suffix stemming (not Porter; just common inflections)."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(token) > 4 and token.endswith("ed"):
        stem = token[:-2]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(token) > 3 and token.endswith("es") and not token.endswith("ss"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Return normalised tokens for ``text``.

    >>> tokenize("What does an HbA1c test measure?")
    ['hba1c', 'test', 'measure']
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return tokens


def ngrams(tokens: list[str], ngram_range: tuple[int, int] = (1, 2)) -> list[str]:
    """All n-grams (joined with ``_``) for n in ``ngram_range`` inclusive."""
    lo, hi = ngram_range
    out: list[str] = []
    for n in range(lo, hi + 1):
        if n == 1:
            out.extend(tokens)
        else:
            out.extend("_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return out
