"""TF-IDF vectoriser implemented from scratch in NumPy.

Design choices (all standard, all explicit):
  * sublinear term frequency:  tf = 1 + log(count)   for count > 0
  * smoothed inverse document frequency:
        idf = log((1 + N) / (1 + df)) + 1
  * L2-normalised document vectors, so cosine similarity is a dot product
  * unigrams + bigrams by default, so phrases like "blood pressure"
    become features of their own
"""

from __future__ import annotations

import numpy as np

from .tokenizer import ngrams, tokenize


class TfidfVectorizer:
    """Fit a vocabulary + IDF weights on a corpus and transform text."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_features: int | None = None,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None
        self.document_frequency_: dict[str, int] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        df: dict[str, int] = {}
        for doc in documents:
            for term in set(ngrams(tokenize(doc), self.ngram_range)):
                df[term] = df.get(term, 0) + 1
        terms = [t for t, c in df.items() if c >= self.min_df]
        # Most widely distributed terms first if we must truncate.
        terms.sort(key=lambda t: (-df[t], t))
        if self.max_features is not None:
            terms = terms[: self.max_features]
        terms.sort()  # stable, alphabetical feature order
        self.vocabulary_ = {t: i for i, t in enumerate(terms)}
        self.document_frequency_ = {t: df[t] for t in terms}
        n_docs = len(documents)
        df_vec = np.array([df[t] for t in terms], dtype=np.float64)
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + df_vec)) + 1.0
        return self

    # ------------------------------------------------------------- transform
    def transform(self, documents: list[str]) -> np.ndarray:
        if self.idf_ is None:
            raise RuntimeError("TfidfVectorizer must be fitted before transform()")
        matrix = np.zeros((len(documents), len(self.vocabulary_)), dtype=np.float64)
        for row, doc in enumerate(documents):
            counts: dict[int, int] = {}
            for term in ngrams(tokenize(doc), self.ngram_range):
                idx = self.vocabulary_.get(term)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0) + 1
            for idx, count in counts.items():
                matrix[row, idx] = 1.0 + np.log(count)
        matrix *= self.idf_
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0  # empty / all-OOV docs stay zero vectors
        return matrix / norms

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        return self.fit(documents).transform(documents)

    # -------------------------------------------------------------- helpers
    @property
    def feature_names(self) -> list[str]:
        return [t for t, _ in sorted(self.vocabulary_.items(), key=lambda kv: kv[1])]

    def top_terms(self, n: int = 20) -> list[tuple[str, float]]:
        """Highest-IDF (most discriminative) terms in the vocabulary."""
        if self.idf_ is None:
            raise RuntimeError("TfidfVectorizer must be fitted first")
        order = np.argsort(-self.idf_)[:n]
        names = self.feature_names
        return [(names[i], float(self.idf_[i])) for i in order]
