# Medical RAG Q&A

Retrieval-augmented question answering over a curated general-health
knowledge base — TF-IDF + cosine retrieval implemented from scratch in
NumPy, with extractive, cited answers. No LLM, no API keys, no network:
the whole system runs offline, and every sentence in an answer is
traceable to a knowledge-base entry.

> **Disclaimer:** General information only — not medical advice. This
> project does not diagnose or treat any condition, and its knowledge
> base contains educational overviews only (no individual diagnosis or
> treatment instructions). For personal health concerns, consult a
> qualified healthcare professional.

![Architecture](docs/images/architecture.png)

*Figure 1 — The retrieval pipeline. 73 curated entries are chunked into
176 overlapping passages, indexed as 6,812 TF-IDF features (unigrams +
bigrams), and searched by cosine similarity; answers are composed
extractively from the retrieved entries with citations.*

## Problem

Health questions are exactly where retrieval-augmented generation (RAG)
has to be careful: an answer is only as trustworthy as the source it
came from. This project builds the retrieval half of RAG end-to-end,
from first principles, so every design choice is visible and testable:

- **Curated knowledge base** — 73 short entries written for this project
  (lab tests like HbA1c/TSH/lipid profile, common conditions, lifestyle
  and prevention, screening), stored as plain JSON.
- **Chunking** — entries split into 55-word windows with 15-word overlap,
  the same passage-level indexing a production system applies to long
  documents.
- **TF-IDF from scratch** — tokenizer with stop-word removal and light
  stemming, sublinear term frequency, smoothed IDF, L2-normalised
  vectors, unigram + bigram features (so "blood pressure" is a feature).
- **Cosine retrieval** — chunk scores aggregated to entry level by max
  chunk, so one long entry cannot crowd out the top-k list.
- **Cited extractive answers** — the most query-relevant sentences of
  the top entries, each followed by `[Entry Title]`, plus the retrieval
  scores. Below a cosine threshold of 0.10 the system refuses to answer
  instead of dressing up a weak match.
- **Measured evaluation** — accuracy@1/@3/@5 and MRR on 30 natural
  questions with known expected entries (below).

## Knowledge base

| Category | Entries | Chunks indexed |
|---|---:|---:|
| Conditions | 27 | 57 |
| Lifestyle & Prevention | 20 | 49 |
| Lab Tests | 16 | 45 |
| Screening & General | 10 | 25 |
| **Total** | **73** | **176** |

![Knowledge base composition](docs/images/kb_composition.png)

*Figure 2 — Knowledge-base composition. Entries average ~94 words, so
each yields 2–3 overlapping chunks. Content is general educational
information only — what a test measures, what a condition is, warning
signs that need care — never instructions for treating an individual.*

## Approach

**Indexing.** Each chunk is indexed together with its entry title
(repeated 3×) and keywords (2×), so title/keyword terms carry extra
weight — a simple, transparent form of field boosting. TF-IDF uses
sublinear TF (`1 + log count`) and smoothed IDF
(`log((1+N)/(1+df)) + 1`); vectors are L2-normalised, making cosine
similarity a single matrix–vector product in NumPy.

**Retrieval.** The query goes through the same tokenizer/stemmer, is
vectorised against the fitted vocabulary, and scored against all 176
chunk vectors. Chunk scores are aggregated per entry by maximum, and
the top-k entries are returned with their scores.

**Answer composition.** For each retrieved entry above the 0.10 cosine
threshold, sentences are ranked by token overlap with the question and
the best ones are quoted in original order with a citation. The
threshold sits below the weakest correct top-1 score on the evaluation
set (0.135) while rejecting single-generic-term matches — e.g. "How do
I fix a bicycle chain?" matches "short-chain fatty acids" at 0.094 and
is correctly refused.

## Results (measured)

Evaluation: 30 questions written as natural user questions (not copies
of entry titles), each labelled with the entry that should be retrieved
(`data/eval_questions.json`). Run it yourself with
`python -m medical_rag --evaluate`.

| Metric | Value |
|---|---|
| Accuracy@1 | **93.3%** (28/30) |
| Accuracy@3 | **100%** (30/30) |
| Accuracy@5 | **100%** (30/30) |
| MRR | **0.967** |
| Mean top-1 cosine score | 0.344 |

![Accuracy at k](docs/images/accuracy_at_k.png)

*Figure 3 — Retrieval hit-rate on the 30-question evaluation set. The
correct entry is always in the top 3 and ranked first for 28 of 30
questions (MRR 0.967).*

The two questions not ranked first are instructive near-misses, both
ranked 2nd: "How does dengue spread and what are its warning signs?"
retrieves *Stroke Warning Signs* first (the phrase "warning signs"
dominates), and "What sleep habits help me fall asleep and stay
asleep?" retrieves *Insomnia Overview* ahead of *Sleep Hygiene*. These
are the classic lexical-retrieval failure modes that semantic
embeddings or query expansion would address next.

![Score distribution](docs/images/score_distribution.png)

*Figure 4 — Cosine scores across the evaluation set: top-1 scores
(teal, mean 0.344) separate cleanly from the rest of the top-5, and all
sit above the 0.10 answer threshold (dashed).*

## Example

```
$ python -m medical_rag "What does an HbA1c test measure?"

Q: What does an HbA1c test measure?

HbA1c, also called glycated hemoglobin or A1C, is a blood test that
reflects average blood glucose over roughly the previous two to three
months. ... Unlike a fasting glucose test, HbA1c usually does not
require fasting. [HbA1c Test]
...

Sources:
  - HbA1c Test
  - Fasting Blood Glucose Test
  - Type 2 Diabetes Overview

Retrieved entries (cosine score):
  0.328  HbA1c Test  [Lab Tests]
  0.084  Fasting Blood Glucose Test  [Lab Tests]
  0.062  Type 2 Diabetes Overview  [Conditions]

Disclaimer: General information only — not medical advice. ...
```

## How to run

```bash
pip install -r requirements.txt        # numpy (+ matplotlib for figures)

python -m medical_rag "Which test checks thyroid function?"
python -m medical_rag --top-k 5 "Why is dietary fibre good for gut health?"
python -m medical_rag                  # interactive prompt
python -m medical_rag --evaluate       # accuracy@1/@3/@5 + MRR

python -m unittest discover -s tests -v   # 21 tests
python scripts/make_figures.py            # regenerate docs/images/*
```

As a library:

```python
from medical_rag import load_knowledge_base, Retriever, compose_answer

kb = load_knowledge_base()
retriever = Retriever(kb)
answer = compose_answer("What does a high CRP mean?", kb, retriever)
print(answer.text)        # cited, extractive answer
print(answer.citations)   # source entry titles
print(answer.disclaimer)  # always attached
```

## Project structure

```
medical_rag/
  tokenizer.py       # tokenisation, stop-words, light stemming, n-grams
  tfidf.py           # TF-IDF vectoriser from scratch (NumPy)
  knowledge_base.py  # KB loading + overlapping chunking
  retriever.py       # cosine retrieval, max-chunk aggregation, field boosting
  answer.py          # extractive cited answers + refusal threshold + disclaimer
  evaluate.py        # accuracy@k / MRR evaluation
  cli.py             # command-line interface
data/
  knowledge_base.json   # 73 curated general-information entries
  eval_questions.json   # 30 labelled evaluation questions
tests/test_medical_rag.py   # 21 unittest tests (tokenizer/TF-IDF/retrieval/answer/eval)
scripts/make_figures.py     # figures from live run data
docs/images/                # architecture, accuracy@k, scores, KB composition
```

## Tech stack

- **Python 3.12**, standard library only for the core package
- **NumPy** — TF-IDF matrix, cosine similarity
- **Matplotlib** — README figures (generated from actual run data)
- **unittest** — 21 tests, all passing

## Limitations & next steps

- Lexical retrieval cannot match synonyms it has never seen ("sugar
  disease" → diabetes); dense embeddings or a synonym map are the
  natural upgrade, and the evaluation harness here would measure the gain.
- The knowledge base is deliberately small and curated; scaling it
  needs editorial review, not just more text, for health content.
- Extractive answers are safe and traceable but less fluent than
  generated ones; an LLM could rephrase *only* the retrieved sentences,
  keeping citations — the retrieval layer built here is the part that
  makes that safe.

## License

MIT © 2026 Abhinav Gupta. See [LICENSE](LICENSE).

*General information only — not medical advice.*
