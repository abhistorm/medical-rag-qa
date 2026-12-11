"""Generate README figures from actual run data (matplotlib only).

    python scripts/make_figures.py

Writes docs/images/{architecture,accuracy_at_k,score_distribution,
kb_composition}.png using live evaluation results — no hard-coded metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medical_rag import Retriever, evaluate, load_eval_questions, load_knowledge_base
from medical_rag.answer import MIN_SCORE

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
TEAL, BLUE, AMBER, GREY = "#0e7c7b", "#2563eb", "#d97706", "#64748b"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "figure.dpi": 150})


def architecture(kb, retriever) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    boxes = [
        (0.15, "Knowledge base\n%d entries (JSON)" % len(kb), TEAL),
        (2.15, "Chunking\n%d chunks\n55 words, 15 overlap" % len(retriever.chunks), BLUE),
        (4.15, "TF-IDF index\n%s features\nunigrams + bigrams" % f"{retriever.vocabulary_size:,}", BLUE),
        (6.15, "Cosine retrieval\ntop-k entries\n+ scores", AMBER),
        (8.15, "Cited answer\nextractive sentences\n+ disclaimer", TEAL),
    ]
    for x, label, colour in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.15), 1.7, 1.5,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=colour, edgecolor="none", alpha=0.92,
            )
        )
        ax.text(x + 0.85, 1.9, label, ha="center", va="center", color="white", fontsize=9.5)
    for x in (1.85, 3.85, 5.85, 7.85):
        ax.add_patch(
            FancyArrowPatch((x, 1.9), (x + 0.3, 1.9), arrowstyle="->",
                            mutation_scale=16, color=GREY, lw=1.6)
        )
    ax.text(5.0, 3.15, "Medical RAG Q&A — retrieval pipeline (NumPy only, no API keys)",
            ha="center", fontsize=12, fontweight="bold")
    ax.text(5.0, 0.55, "Question → tokenize/stem → TF-IDF query vector → cosine vs chunk matrix "
                       "→ max-chunk aggregation per entry",
            ha="center", fontsize=9.5, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", bbox_inches="tight")
    plt.close(fig)


def accuracy_chart(result) -> None:
    ks = sorted(result.accuracy_at)
    values = [result.accuracy_at[k] * 100 for k in ks]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar([f"accuracy@{k}" for k in ks], values,
                  color=[TEAL, BLUE, AMBER], width=0.55)
    for bar, value in zip(bars, values):
        hits = round(value / 100 * result.n_questions)
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                f"{value:.1f}%\n({hits}/{result.n_questions})",
                ha="center", fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Hit rate (%)")
    ax.set_title(f"Retrieval accuracy on {result.n_questions} evaluation questions\n"
                 f"MRR = {result.mrr:.3f}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_at_k.png", bbox_inches="tight")
    plt.close(fig)


def score_distribution(result) -> None:
    top1 = np.array([row["top1_score"] for row in result.rows])
    all_top5 = np.array(
        [hit["score"] for row in result.rows for hit in row["retrieved"]]
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(0, 0.65, 14)
    ax.hist(all_top5, bins=bins, color=BLUE, alpha=0.45,
            label=f"All top-5 scores (n={len(all_top5)})")
    ax.hist(top1, bins=bins, color=TEAL, alpha=0.9,
            label=f"Top-1 scores (n={len(top1)})")
    ax.axvline(MIN_SCORE, color=AMBER, ls="--", lw=1.8,
               label=f"Answer threshold ({MIN_SCORE:.2f})")
    ax.axvline(top1.mean(), color=GREY, ls=":", lw=1.6,
               label=f"Mean top-1 ({top1.mean():.3f})")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Questions / retrieved entries")
    ax.set_title("Retrieval score distribution (evaluation set)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "score_distribution.png", bbox_inches="tight")
    plt.close(fig)


def kb_composition(kb, retriever) -> None:
    categories = kb.categories()
    chunk_counts = {c: 0 for c in categories}
    for chunk in retriever.chunks:
        chunk_counts[chunk.category] += 1
    labels = list(categories)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    b1 = ax.bar(x - 0.2, [categories[c] for c in labels], width=0.4,
                color=TEAL, label="Entries")
    b2 = ax.bar(x + 0.2, [chunk_counts[c] for c in labels], width=0.4,
                color=BLUE, alpha=0.75, label="Chunks (indexed)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
                    f"{int(bar.get_height())}", ha="center", fontsize=9.5)
    ax.set_xticks(x, [c.replace(" & ", " &\n") for c in labels], fontsize=9.5)
    ax.set_ylabel("Count")
    ax.set_title(f"Knowledge base composition — {len(kb)} entries, "
                 f"{len(retriever.chunks)} chunks")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "kb_composition.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kb = load_knowledge_base()
    retriever = Retriever(kb)
    result = evaluate(retriever, load_eval_questions())
    architecture(kb, retriever)
    accuracy_chart(result)
    score_distribution(result)
    kb_composition(kb, retriever)
    print(f"entries={len(kb)} chunks={len(retriever.chunks)} "
          f"features={retriever.vocabulary_size}")
    print("accuracy@", {k: round(v, 3) for k, v in result.accuracy_at.items()},
          "MRR", round(result.mrr, 3))
    for path in sorted(OUT.glob("*.png")):
        print(path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
