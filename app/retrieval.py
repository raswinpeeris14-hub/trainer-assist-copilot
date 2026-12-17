import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.db import DB_PATH, init_db
from app.ingestion import register_notes_changed_hook
from app.models import CopilotAskRequest, CopilotAskResponse

logger = logging.getLogger("teaching_copilot.retrieval")

DEFAULT_CONFIDENCE_THRESHOLD = 0.25
MAX_EXCERPT_CHARS = 320
LOW_CONFIDENCE_LOG_PATH = Path("logs/low_confidence_queries.jsonl")


@dataclass(frozen=True)
class _NoteRecord:
    note_id: str
    topic: str
    week_no: int
    title: str
    body_text: str


@dataclass
class _TfidfIndex:
    notes: list[_NoteRecord]
    vectorizer: TfidfVectorizer
    matrix: Any


_cached_index: _TfidfIndex | None = None
_cached_db_path: Path | None = None


def invalidate_retrieval_cache() -> None:
    """Clear cached TF-IDF vectors whenever course notes are inserted or updated."""
    global _cached_index, _cached_db_path
    _cached_index = None
    _cached_db_path = None


register_notes_changed_hook(invalidate_retrieval_cache)


def _load_notes(db_path: Path = DB_PATH) -> list[_NoteRecord]:
    init_db(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT note_id, topic, week_no, title, body_text
            FROM course_notes
            ORDER BY week_no ASC, note_id ASC
            """
        ).fetchall()
        return [
            _NoteRecord(
                note_id=row["note_id"],
                topic=row["topic"],
                week_no=row["week_no"],
                title=row["title"],
                body_text=row["body_text"],
            )
            for row in rows
        ]
    finally:
        conn.close()


def _get_index(db_path: Path = DB_PATH) -> _TfidfIndex | None:
    global _cached_index, _cached_db_path
    resolved = db_path.resolve()
    if _cached_index is not None and _cached_db_path == resolved:
        return _cached_index

    notes = _load_notes(resolved)
    if not notes:
        _cached_index = None
        _cached_db_path = resolved
        return None

    corpus = [f"{n.title}. {n.topic}. {n.body_text}" for n in notes]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(corpus)
    _cached_index = _TfidfIndex(notes=notes, vectorizer=vectorizer, matrix=matrix)
    _cached_db_path = resolved
    return _cached_index


def _extract_verbatim_excerpt(body_text: str, question: str, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    """Slice an exact substring directly from body_text without altering characters."""
    text = body_text
    if len(text) <= max_chars:
        return text

    tokens = [
        tok.lower()
        for tok in re.findall(r"[a-zA-Z0-9_]+", question)
        if len(tok) >= 3
    ]
    lower_text = text.lower()
    best_pos = 0
    best_hits = -1

    step = max(20, max_chars // 4)
    for start in range(0, max(1, len(text) - max_chars + 1), step):
        window = lower_text[start : start + max_chars]
        hits = sum(1 for tok in tokens if tok in window)
        if hits > best_hits:
            best_hits = hits
            best_pos = start

    end_pos = min(len(text), best_pos + max_chars)
    return text[best_pos:end_pos]


def _log_low_confidence_query(
    question: str,
    topic: str | None,
    confidence: float,
    threshold_used: float,
    log_path: Path = LOW_CONFIDENCE_LOG_PATH,
) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "topic": topic,
            "confidence": round(confidence, 4),
            "threshold_used": threshold_used,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Failed to write low-confidence query log: %s", exc)


def answer_copilot_question(
    request: CopilotAskRequest,
    db_path: Path = DB_PATH,
    default_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    log_path: Path = LOW_CONFIDENCE_LOG_PATH,
) -> CopilotAskResponse:
    threshold = request.min_confidence if request.min_confidence is not None else default_threshold
    index = _get_index(db_path)

    if index is None:
        _log_low_confidence_query(request.question, request.topic, 0.0, threshold, log_path)
        return CopilotAskResponse(
            matched=False,
            answer="No confident match",
            confidence=0.0,
            threshold_used=threshold,
        )

    if request.topic:
        target_topic = request.topic.strip().lower()
        candidate_indices = [
            i for i, n in enumerate(index.notes) if n.topic.strip().lower() == target_topic
        ]
    else:
        candidate_indices = list(range(len(index.notes)))

    if not candidate_indices:
        _log_low_confidence_query(request.question, request.topic, 0.0, threshold, log_path)
        return CopilotAskResponse(
            matched=False,
            answer="No confident match",
            confidence=0.0,
            threshold_used=threshold,
        )

    query_vec = index.vectorizer.transform([request.question])
    candidate_matrix = index.matrix[candidate_indices]
    scores = cosine_similarity(query_vec, candidate_matrix).flatten()

    best_local_idx = int(scores.argmax())
    best_score = float(scores[best_local_idx])
    best_note = index.notes[candidate_indices[best_local_idx]]
    clamped_score = round(max(0.0, min(1.0, float(scores[best_local_idx]))), 4)

    if clamped_score < threshold:
        _log_low_confidence_query(request.question, request.topic, clamped_score, threshold, log_path)
        return CopilotAskResponse(
            matched=False,
            answer="No confident match",
            confidence=round(clamped_score, 4),
            threshold_used=threshold,
        )

    excerpt = _extract_verbatim_excerpt(best_note.body_text, request.question)
    return CopilotAskResponse(
        matched=True,
        answer=excerpt,
        confidence=round(clamped_score, 4),
        threshold_used=threshold,
        note_id=best_note.note_id,
        topic=best_note.topic,
        title=best_note.title,
        excerpt=excerpt,
    )
    ask_copilot = answer_copilot_question