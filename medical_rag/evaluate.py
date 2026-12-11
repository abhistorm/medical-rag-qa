"""Retrieval evaluation: hit-rate (accuracy@k) and MRR.

Each evaluation question names the knowledge-base entry that should be
retrieved. A question is a "hit at k" when that entry appears in the
top-k results. Mean reciprocal rank additionally rewards putting the
right entry first rather than merely in the list.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .knowledge_base import DEFAULT_EVAL_PATH
from .retriever import Retriever


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    expected_entry_id: str


@dataclass
class EvalResult:
    n_questions: int
    accuracy_at: dict[int, float]
    mrr: float
    mean_top1_score: float
    rows: list[dict]


def load_eval_questions(path: str | Path = DEFAULT_EVAL_PATH) -> list[EvalQuestion]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalQuestion(question=item["question"], expected_entry_id=item["expected_entry_id"])
        for item in raw["questions"]
    ]


def evaluate(
    retriever: Retriever,
    questions: list[EvalQuestion],
    ks: tuple[int, ...] = (1, 3, 5),
) -> EvalResult:
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    top1_scores: list[float] = []
    rows: list[dict] = []

    for item in questions:
        results = retriever.search(item.question, top_k=max_k)
        ranked_ids = [r.entry_id for r in results]
        rank = (
            ranked_ids.index(item.expected_entry_id) + 1
            if item.expected_entry_id in ranked_ids
            else None
        )
        for k in ks:
            if rank is not None and rank <= k:
                hits[k] += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        top1_scores.append(results[0].score if results else 0.0)
        rows.append(
            {
                "question": item.question,
                "expected_entry_id": item.expected_entry_id,
                "rank": rank,
                "top1_entry_id": ranked_ids[0] if ranked_ids else None,
                "top1_score": results[0].score if results else 0.0,
                "retrieved": [
                    {"entry_id": r.entry_id, "title": r.title, "score": r.score}
                    for r in results
                ],
            }
        )

    n = len(questions)
    return EvalResult(
        n_questions=n,
        accuracy_at={k: hits[k] / n for k in ks},
        mrr=sum(reciprocal_ranks) / n,
        mean_top1_score=sum(top1_scores) / n,
        rows=rows,
    )
