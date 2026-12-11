"""Knowledge-base loading and chunking.

The knowledge base is a curated JSON file of short, general-information
entries (``data/knowledge_base.json``). Each entry is split into
overlapping word-window chunks before indexing — the same step a
production RAG system applies to long documents, kept here so retrieval
scores are computed at passage level and then aggregated back to entries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
DEFAULT_EVAL_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"


@dataclass(frozen=True)
class Entry:
    id: str
    title: str
    category: str
    keywords: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Chunk:
    entry_id: str
    title: str
    category: str
    chunk_index: int
    text: str

    @property
    def index_text(self) -> str:
        """Text actually indexed: title/keywords are folded in by the caller."""
        return self.text


@dataclass
class KnowledgeBase:
    entries: list[Entry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def by_id(self) -> dict[str, Entry]:
        return {e.id: e for e in self.entries}

    def categories(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.category] = counts.get(entry.category, 0) + 1
        return dict(sorted(counts.items()))


def load_knowledge_base(path: str | Path = DEFAULT_KB_PATH) -> KnowledgeBase:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [
        Entry(
            id=item["id"],
            title=item["title"],
            category=item["category"],
            keywords=tuple(item.get("keywords", [])),
            text=item["text"].strip(),
        )
        for item in raw["entries"]
    ]
    ids = [e.id for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate entry ids in knowledge base")
    return KnowledgeBase(entries=entries)


def chunk_text(text: str, chunk_words: int = 55, overlap_words: int = 15) -> list[str]:
    """Split ``text`` into overlapping word windows.

    Short texts return a single chunk. The overlap keeps a fact that
    straddles a boundary retrievable from either side.
    """
    if chunk_words <= 0 or not (0 <= overlap_words < chunk_words):
        raise ValueError("need 0 <= overlap_words < chunk_words")
    words = text.split()
    if len(words) <= chunk_words:
        return [text.strip()] if words else []
    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def chunk_entries(
    kb: KnowledgeBase, chunk_words: int = 55, overlap_words: int = 15
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for entry in kb.entries:
        for i, piece in enumerate(chunk_text(entry.text, chunk_words, overlap_words)):
            chunks.append(
                Chunk(
                    entry_id=entry.id,
                    title=entry.title,
                    category=entry.category,
                    chunk_index=i,
                    text=piece,
                )
            )
    return chunks
