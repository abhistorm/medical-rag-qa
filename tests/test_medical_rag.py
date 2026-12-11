"""Unit tests (stdlib unittest; also runnable under pytest if installed).

    python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from medical_rag import (
    Retriever,
    TfidfVectorizer,
    compose_answer,
    evaluate,
    load_eval_questions,
    load_knowledge_base,
    tokenize,
)
from medical_rag.answer import DISCLAIMER
from medical_rag.knowledge_base import chunk_text
from medical_rag.tokenizer import ngrams


class TestTokenizer(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(tokenize("HbA1c, TEST!"), ["hba1c", "test"])

    def test_removes_stopwords(self):
        self.assertEqual(
            tokenize("What does an HbA1c test measure?"),
            ["hba1c", "test", "measure"],
        )

    def test_light_stemming(self):
        self.assertEqual(tokenize("symptoms"), tokenize("symptom"))
        self.assertEqual(tokenize("testing"), ["test"])
        self.assertEqual(tokenize("allergies"), ["allergy"])

    def test_empty_and_stopword_only(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("what is the"), [])

    def test_bigrams(self):
        self.assertEqual(
            ngrams(["blood", "pressure", "high"], (1, 2)),
            ["blood", "pressure", "high", "blood_pressure", "pressure_high"],
        )


class TestTfidf(unittest.TestCase):
    DOCS = [
        "blood pressure blood sugar",
        "blood cholesterol lipid",
        "sleep hygiene sleep",
    ]

    def setUp(self):
        self.vec = TfidfVectorizer()
        self.matrix = self.vec.fit_transform(self.DOCS)

    def test_shape_and_vocabulary(self):
        self.assertEqual(self.matrix.shape[0], 3)
        self.assertEqual(self.matrix.shape[1], len(self.vec.vocabulary_))
        self.assertIn("blood_pressure", self.vec.vocabulary_)

    def test_rows_are_l2_normalised(self):
        norms = np.linalg.norm(self.matrix, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-9)

    def test_rare_term_has_higher_idf_than_common_term(self):
        idf = dict(zip(self.vec.feature_names, self.vec.idf_))
        self.assertGreater(idf["cholesterol"], idf["blood"])

    def test_identical_document_has_cosine_one(self):
        query = self.vec.transform([self.DOCS[0]])[0]
        self.assertAlmostEqual(float(self.matrix[0] @ query), 1.0, places=9)

    def test_oov_query_is_zero_vector(self):
        query = self.vec.transform(["quantum chromodynamics"])[0]
        np.testing.assert_allclose(query, np.zeros_like(query))

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            TfidfVectorizer().transform(["blood"])


class TestChunking(unittest.TestCase):
    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("one two three"), ["one two three"])

    def test_long_text_overlapping_chunks_cover_all_words(self):
        words = [f"w{i}" for i in range(120)]
        chunks = chunk_text(" ".join(words), chunk_words=55, overlap_words=15)
        self.assertGreater(len(chunks), 1)
        covered = set()
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), 55)
            covered.update(chunk.split())
        self.assertEqual(covered, set(words))

    def test_invalid_overlap_raises(self):
        with self.assertRaises(ValueError):
            chunk_text("a b c", chunk_words=10, overlap_words=10)


class TestRetrievalAndAnswer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge_base()
        cls.retriever = Retriever(cls.kb)

    def test_knowledge_base_size_and_unique_ids(self):
        self.assertGreaterEqual(len(self.kb), 60)
        self.assertEqual(len(self.kb.by_id), len(self.kb))

    def test_hba1c_question_retrieves_hba1c_first(self):
        hits = self.retriever.search("What does an HbA1c test measure?", top_k=3)
        self.assertEqual(hits[0].entry_id, "hba1c")
        self.assertGreater(hits[0].score, hits[1].score)

    def test_scores_sorted_and_in_unit_range(self):
        hits = self.retriever.search("how to sleep better at night", top_k=5)
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))

    def test_no_duplicate_entries_in_top_k(self):
        hits = self.retriever.search("blood test cholesterol diabetes", top_k=5)
        self.assertEqual(len({h.entry_id for h in hits}), len(hits))

    def test_answer_has_citations_and_disclaimer(self):
        answer = compose_answer("What does an HbA1c test measure?", self.kb, self.retriever)
        self.assertIn("HbA1c Test", answer.citations)
        self.assertIn("[HbA1c Test]", answer.text)
        self.assertEqual(answer.disclaimer, DISCLAIMER)
        self.assertIn("not medical advice", answer.disclaimer)

    def test_irrelevant_question_is_not_answered(self):
        answer = compose_answer(
            "How do I fix a bicycle chain?", self.kb, self.retriever
        )
        self.assertEqual(answer.citations, ())
        self.assertIn("could not find", answer.text)


class TestEvaluation(unittest.TestCase):
    def test_evaluation_runs_and_is_consistent(self):
        kb = load_knowledge_base()
        retriever = Retriever(kb)
        questions = load_eval_questions()
        self.assertEqual(len(questions), 30)
        # Every expected id must exist in the knowledge base.
        for q in questions:
            self.assertIn(q.expected_entry_id, kb.by_id)
        result = evaluate(retriever, questions)
        self.assertLessEqual(result.accuracy_at[1], result.accuracy_at[3])
        self.assertLessEqual(result.accuracy_at[3], result.accuracy_at[5])
        # Regression guard: retrieval quality stays high on the fixed set.
        self.assertGreaterEqual(result.accuracy_at[1], 0.85)
        self.assertGreaterEqual(result.accuracy_at[3], 0.95)
        self.assertGreater(result.mrr, 0.85)


if __name__ == "__main__":
    unittest.main()
