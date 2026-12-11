"""Extractive answer composition with citations.

No generative model is involved: the answer is assembled from the most
query-relevant sentences of the retrieved entries, each followed by a
citation to its source entry title. That keeps every sentence traceable
to the knowledge base — the property that matters most for health
information — and makes the whole system runnable offline with no API key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .knowledge_base import KnowledgeBase
from .retriever import RetrievedEntry, Retriever
from .tokenizer import tokenize

DISCLAIMER = (
    "General information only — not medical advice. This tool does not "
    "diagnose or treat any condition. For personal health concerns, "
    "please consult a qualified healthcare professional."
)

# Below this cosine score the retrieved material is treated as unrelated
# and the system says so instead of dressing up a weak match as an answer.
# 0.10 sits below the weakest correct top-1 score on the evaluation set
# (0.135) while rejecting single-generic-term matches (e.g. "bicycle
# chain" matching "short-chain fatty acids" at 0.094).
MIN_SCORE = 0.10

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: tuple[str, ...]
    retrieved: tuple[RetrievedEntry, ...]
    disclaimer: str = DISCLAIMER


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def _relevant_sentences(query: str, text: str, limit: int = 3) -> list[str]:
    """Sentences of ``text`` ranked by token overlap with ``query``.

    Original order is preserved in the output so the answer still reads
    as coherent prose.
    """
    query_tokens = set(tokenize(query))
    sentences = _sentences(text)
    if not sentences:
        return []
    scored = [
        (len(query_tokens & set(tokenize(s))), i, s) for i, s in enumerate(sentences)
    ]
    chosen = sorted(scored, key=lambda t: (-t[0], t[1]))[:limit]
    chosen.sort(key=lambda t: t[1])
    return [s for _, _, s in chosen]


def compose_answer(
    question: str,
    kb: KnowledgeBase,
    retriever: Retriever,
    top_k: int = 3,
    min_score: float = MIN_SCORE,
) -> Answer:
    retrieved = retriever.search(question, top_k=top_k)
    usable = [r for r in retrieved if r.score >= min_score]
    if not usable:
        return Answer(
            question=question,
            text=(
                "I could not find relevant information in the knowledge "
                "base for that question. Try rephrasing, or ask about a "
                "common lab test, condition, or lifestyle topic."
            ),
            citations=(),
            retrieved=tuple(retrieved),
        )

    by_id = kb.by_id
    paragraphs: list[str] = []
    citations: list[str] = []
    for rank, hit in enumerate(usable):
        entry = by_id[hit.entry_id]
        # Lead with more sentences from the best match, fewer from the rest.
        limit = 3 if rank == 0 else 2
        sentences = _relevant_sentences(question, entry.text, limit=limit)
        if not sentences:
            continue
        paragraphs.append(" ".join(sentences) + f" [{entry.title}]")
        citations.append(entry.title)

    return Answer(
        question=question,
        text="\n\n".join(paragraphs),
        citations=tuple(citations),
        retrieved=tuple(retrieved),
    )
