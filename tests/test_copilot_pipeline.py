import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient
import pytest

import app.clustering as clustering_mod
import app.ingestion as ingestion_mod
import app.main as main_mod
import app.quiz_suggester as quiz_mod
import app.retrieval as retrieval_mod


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "copilot_test.db"
    log_file = tmp_path / "low_confidence_queries.jsonl"
    api_key = "test-secret-api-key"

    monkeypatch.setattr(main_mod, "EXPECTED_API_KEY", api_key)
    monkeypatch.setattr(retrieval_mod, "LOW_CONFIDENCE_LOG_PATH", log_file)
    retrieval_mod.invalidate_retrieval_cache()

    monkeypatch.setattr(ingestion_mod, "DB_PATH", db_file)
    monkeypatch.setattr(retrieval_mod, "DB_PATH", db_file)
    monkeypatch.setattr(clustering_mod, "DB_PATH", db_file)
    monkeypatch.setattr(quiz_mod, "DB_PATH", db_file)

    orig_ingest_notes = ingestion_mod.ingest_notes_batch
    orig_ingest_doubts = ingestion_mod.ingest_doubts_batch
    orig_ingest_quiz = ingestion_mod.ingest_quiz_batch
    orig_ask = retrieval_mod.answer_copilot_question
    orig_clusters = clustering_mod.get_doubt_clusters
    orig_suggest = quiz_mod.suggest_quiz_questions

    monkeypatch.setattr(
        main_mod,
        "ingest_notes_batch",
        lambda payload, db_path=db_file: orig_ingest_notes(payload, db_path=db_file),
    )
    monkeypatch.setattr(
        main_mod,
        "ingest_doubts_batch",
        lambda payload, db_path=db_file: orig_ingest_doubts(payload, db_path=db_file),
    )
    monkeypatch.setattr(
        main_mod,
        "ingest_quiz_batch",
        lambda payload, db_path=db_file: orig_ingest_quiz(payload, db_path=db_file),
    )
    monkeypatch.setattr(
        main_mod,
        "answer_copilot_question",
        lambda req, db_path=db_file, log_path=log_file: orig_ask(
            req, db_path=db_path, log_path=log_path
        ),
    )
    monkeypatch.setattr(
        main_mod,
        "get_doubt_clusters",
        lambda topic=None, similarity_threshold=clustering_mod.DEFAULT_SIMILARITY_THRESHOLD, db_path=db_file: orig_clusters(
            topic=topic, similarity_threshold=similarity_threshold, db_path=db_file
        ),
    )
    monkeypatch.setattr(
        main_mod,
        "suggest_quiz_questions",
        lambda topic, difficulty, limit=quiz_mod.DEFAULT_QUIZ_LIMIT, db_path=db_file: orig_suggest(
            topic=topic, difficulty=difficulty, limit=limit, db_path=db_file
        ),
    )

    with TestClient(main_mod.app) as test_client:
        yield test_client, {"X-API-Key": api_key}, db_file, log_file


def test_health_and_api_key_auth(client):
    test_client, auth_headers, _, _ = client

    assert test_client.get("/api/health").status_code == 200
    assert test_client.get("/api/auth/check").status_code == 401
    assert test_client.get("/api/auth/check", headers={"X-API-Key": "wrong"}).status_code == 401

    ok = test_client.get("/api/auth/check", headers=auth_headers)
    assert ok.status_code == 200
    assert ok.json()["status"] == "authorized"


def test_notes_ingestion_and_copilot_retrieval(client):
    test_client, auth_headers, _, log_file = client

    body_text = (
        "Indexes speed up SELECT lookups on indexed columns "
        "while adding write cost during INSERT, UPDATE, and DELETE."
    )
    upload = test_client.post(
        "/api/notes/upload",
        headers=auth_headers,
        json={
            "items": [
                {
                    "note_id": "n-1",
                    "topic": "SQLite Indexing",
                    "week_no": 2,
                    "title": "Index Tradeoffs",
                    "body_text": body_text,
                },
                {
                    "note_id": "n-bad",
                    "topic": "",
                    "week_no": 2,
                    "title": "Invalid Note",
                    "body_text": "Missing topic",
                },
            ]
        },
    )
    assert upload.status_code == 200
    assert upload.json()["status"] == "partial_success"
    assert upload.json()["inserted"] == 1
    assert upload.json()["rejected"] == 1

    hit = test_client.post(
        "/api/copilot/ask",
        headers=auth_headers,
        json={"question": "How do indexes speed up SELECT lookups and affect writes?"},
    )
    assert hit.status_code == 200
    assert hit.json()["matched"] is True
    assert hit.json()["note_id"] == "n-1"
    assert hit.json()["excerpt"] in body_text

    miss = test_client.post(
        "/api/copilot/ask",
        headers=auth_headers,
        json={"question": "What is the capital city of Mars?"},
    )
    assert miss.status_code == 200
    assert miss.json()["matched"] is False
    assert log_file.exists()
    assert json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])["question"] == (
        "What is the capital city of Mars?"
    )


def test_doubts_clustering_and_quiz_suggestion(client):
    test_client, auth_headers, _, _ = client

    doubts = test_client.post(
        "/api/doubts/upload",
        headers=auth_headers,
        json={
            "items": [
                {
                    "doubt_id": "d-1",
                    "topic": "SQLite Indexing",
                    "raw_text": "Why does an index slow down insert queries?",
                    "batch_id": "b-1",
                },
                {
                    "doubt_id": "d-2",
                    "topic": "SQLite Indexing",
                    "raw_text": "Why does an index slow down insert queries?",
                    "batch_id": "b-1",
                },
            ]
        },
    )
    assert doubts.status_code == 200
    assert doubts.json()["inserted"] == 2

    clusters = test_client.get(
        "/api/doubts/clusters",
        params={"topic": "SQLite Indexing"},
        headers=auth_headers,
    )
    assert clusters.status_code == 200
    assert clusters.json()["total_clusters"] >= 1
    assert clusters.json()["clusters"][0]["member_count"] == 2

    quiz_up = test_client.post(
        "/api/quiz/upload",
        headers=auth_headers,
        json={
            "items": [
                {
                    "question_id": "q-1",
                    "topic": "SQLite Indexing",
                    "difficulty": "easy",
                    "question_text": "Which speeds up SELECT lookups?",
                    "options": "Index|Heap|Log",
                    "correct_option": "Index",
                },
                {
                    "question_id": "q-2",
                    "topic": "SQLite Indexing",
                    "difficulty": "easy",
                    "question_text": "Which speeds up SELECT lookups?",
                    "options": "Index|Heap|Log",
                    "correct_option": "Index",
                },
            ]
        },
    )
    assert quiz_up.status_code == 200

    suggest = test_client.get(
        "/api/quiz/suggest",
        params={"topic": "SQLite Indexing", "difficulty": "easy", "limit": 5},
        headers=auth_headers,
    )
    assert suggest.status_code == 200
    assert suggest.json()["returned_count"] == 1
    assert suggest.json()["questions"][0]["options"] == ["Index", "Heap", "Log"]
