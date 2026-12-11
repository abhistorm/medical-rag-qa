"""Medical RAG Q&A: TF-IDF + cosine retrieval over a curated health KB.

General information only — not medical advice.
"""

from .answer import DISCLAIMER, Answer, compose_answer
from .evaluate import EvalQuestion, EvalResult, evaluate, load_eval_questions
from .knowledge_base import Entry, KnowledgeBase, load_knowledge_base
from .retriever import RetrievedEntry, Retriever
from .tfidf import TfidfVectorizer
from .tokenizer import tokenize

__version__ = "1.0.0"

__all__ = [
    "DISCLAIMER",
    "Answer",
    "Entry",
    "EvalQuestion",
    "EvalResult",
    "KnowledgeBase",
    "RetrievedEntry",
    "Retriever",
    "TfidfVectorizer",
    "compose_answer",
    "evaluate",
    "load_eval_questions",
    "load_knowledge_base",
    "tokenize",
]
