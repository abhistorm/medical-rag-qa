"""Cosine-similarity retrieval over TF-IDF chunk vectors.

Indexing: each chunk is indexed together with its entry title (repeated,
so title terms carry extra weight) and the entry's keywords. At query
time chunk scores are aggregated to entry level by taking the best
(max) chunk score per entry, which keeps one long entry from crowding
out the top-k list with several of its own chunks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .knowledge_base import Chunk, KnowledgeBase, chunk_entries
from .tfidf import TfidfVectorizer

TITLE_REPEAT = 3
KEYWORD_REPEAT = 2


@dataclass(frozen=True)
class RetrievedEntry:
    entry_id: str
    title: str
    category: str
    score: float
    best_chunk: str
    best_chunk_index: int


class Retriever:
    """TF-IDF + cosine retriever over a :class:`KnowledgeBase`."""

    def __init__(
        self,
        kb: KnowledgeBase,
        chunk_words: int = 55,
        overlap_words: int = 15,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        self.kb = kb
        self.chunks: list[Chunk] = chunk_entries(kb, chunk_words, overlap_words)
        keywords_by_id = {e.id: " ".join(e.keywords) for e in kb.entries}
        index_docs = [
            " ".join(
                [chunk.title] * TITLE_REPEAT
                + [keywords_by_id[chunk.entry_id]] * KEYWORD_REPEAT
                + [chunk.text]
            )
            for chunk in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range)
        self.chunk_matrix = self.vectorizer.fit_transform(index_docs)

    # ---------------------------------------------------------------- query
    def chunk_scores(self, query: str) -> np.ndarray:
        """Cosine similarity of ``query`` against every chunk."""
        query_vec = self.vectorizer.transform([query])[0]
        return self.chunk_matrix @ query_vec

    def search(self, query: str, top_k: int = 5) -> list[RetrievedEntry]:
        """Top-``top_k`` entries for ``query``, best first, scores in [0, 1]."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self.chunk_scores(query)
        best: dict[str, RetrievedEntry] = {}
        for chunk, score in zip(self.chunks, scores):
            score = float(score)
            current = best.get(chunk.entry_id)
            if current is None or score > current.score:
                best[chunk.entry_id] = RetrievedEntry(
                    entry_id=chunk.entry_id,
                    title=chunk.title,
                    category=chunk.category,
                    score=score,
                    best_chunk=chunk.text,
                    best_chunk_index=chunk.chunk_index,
                )
        ranked = sorted(best.values(), key=lambda r: (-r.score, r.entry_id))
        return ranked[:top_k]

    @property
    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)
