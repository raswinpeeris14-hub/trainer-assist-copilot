<<<<<<< HEAD
# Trainer-Assist Teaching Copilot
=======
﻿# Trainer-Assist Teaching Copilot

A local-first, PII-free, and explainable backend service for trainers and course teams, built with **FastAPI**, **Pydantic v2**, **SQLite**, and **`scikit-learn`** (TF-IDF + cosine similarity + connected-component clustering).

## Why Local-Only & Explainable

- **Zero external cloud or LLM calls:** All retrieval, doubt clustering, and quiz suggestion run locally in Python with no external API keys or third-party model dependencies.
- **PII-free by design:** Course notes, anonymized student doubts, and quiz items are stored locally in SQLite (`copilot.db`) without student personal identifiers.
- **Explainable outputs:** Answers surface verbatim excerpts grounded in stored course notes rather than opaque generated text, and doubt clusters select verbatim member doubts as cluster representatives.
- **Protected private routes:** All data ingestion, retrieval, clustering, and quiz endpoints require a valid `X-API-Key` header, while `/api/health` remains unauthenticated for liveness checks.

## Project Structure

```text
trainer-assist-copilot/
├── app/
│   ├── main.py            # FastAPI app, API key dependency, and HTTP endpoints
│   ├── db.py              # SQLite connection and schema initialization
│   ├── models.py          # Pydantic v2 request/response and validation models
│   ├── ingestion.py       # Batch upserts, row-level validation, UTC timestamps, cache hooks
│   ├── retrieval.py       # TF-IDF + cosine similarity retrieval, verbatim excerpts, JSONL fallback log
│   ├── clustering.py      # Per-topic graph connected-component clustering over TF-IDF similarity
│   └── quiz_suggester.py  # Topic/difficulty filtering, option parsing, deduplication, limit clamping
├── tests/
│   └── test_copilot_pipeline.py  # Isolated pytest integration tests using tmp_path
├── .env.example
├── .gitignore
└── README.md
>>>>>>> 12eb93e (docs: add README for Trainer-Assist Teaching Copilot)
