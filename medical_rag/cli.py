"""Command-line interface.

    python -m medical_rag "What does an HbA1c test measure?"
    python -m medical_rag --top-k 5 "Why is sleep important?"
    python -m medical_rag --evaluate
    python -m medical_rag            # interactive prompt
"""

from __future__ import annotations

import argparse
import sys

from .answer import DISCLAIMER, compose_answer
from .evaluate import evaluate, load_eval_questions
from .knowledge_base import load_knowledge_base
from .retriever import Retriever


def _print_answer(question: str, kb, retriever: Retriever, top_k: int) -> None:
    answer = compose_answer(question, kb, retriever, top_k=top_k)
    print(f"\nQ: {question}\n")
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for title in answer.citations:
            print(f"  - {title}")
    print("\nRetrieved entries (cosine score):")
    for hit in answer.retrieved:
        print(f"  {hit.score:.3f}  {hit.title}  [{hit.category}]")
    print(f"\nDisclaimer: {DISCLAIMER}")


def _run_evaluation(retriever: Retriever) -> int:
    questions = load_eval_questions()
    result = evaluate(retriever, questions)
    print(f"Evaluation on {result.n_questions} questions")
    for k, acc in sorted(result.accuracy_at.items()):
        print(f"  accuracy@{k}: {acc:.3f}  ({round(acc * result.n_questions)}/{result.n_questions})")
    print(f"  MRR:          {result.mrr:.3f}")
    print(f"  mean top-1 cosine score: {result.mean_top1_score:.3f}")
    misses = [r for r in result.rows if r["rank"] != 1]
    if misses:
        print("\nNot ranked first:")
        for row in misses:
            print(
                f"  rank={row['rank']}  expected={row['expected_entry_id']}  "
                f"top1={row['top1_entry_id']}  Q: {row['question']}"
            )
    print(f"\nDisclaimer: {DISCLAIMER}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="medical-rag",
        description=(
            "Retrieval-augmented general health information Q&A "
            "(TF-IDF + cosine retrieval, from scratch). " + DISCLAIMER
        ),
    )
    parser.add_argument("question", nargs="*", help="question to answer")
    parser.add_argument("--top-k", type=int, default=3, help="entries to retrieve (default 3)")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="run retrieval evaluation (accuracy@1/@3/@5, MRR) and exit",
    )
    args = parser.parse_args(argv)

    kb = load_knowledge_base()
    retriever = Retriever(kb)

    if args.evaluate:
        return _run_evaluation(retriever)

    question = " ".join(args.question).strip()
    if question:
        _print_answer(question, kb, retriever, args.top_k)
        return 0

    print("Medical RAG Q&A — general health information")
    print(f"Knowledge base: {len(kb)} entries, {len(retriever.chunks)} chunks, "
          f"{retriever.vocabulary_size} TF-IDF features")
    print(f"Disclaimer: {DISCLAIMER}")
    print("Type a question, or 'quit' to exit.")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.lower() in {"quit", "exit", "q"}:
            return 0
        if line:
            _print_answer(line, kb, retriever, args.top_k)


if __name__ == "__main__":
    sys.exit(main())
