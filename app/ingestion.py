from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
from typing import Any, Callable, TypeVar

from fastapi import HTTPException, status
from pydantic import BaseModel, Field, ValidationError

from app.db import DB_PATH, init_db
from app.models import (
    BatchUploadResponse,
    DoubtUploadItem,
    NoteUploadItem,
    QuizUploadItem,
    RowValidationError,
)

logger = logging.getLogger("teaching_copilot.ingestion")

ItemModelT = TypeVar("ItemModelT", bound=BaseModel)

# Optional hook registered later by app/retrieval.py to clear cached TF-IDF state on note updates.
_on_notes_changed_hooks: list[Callable[[], None]] = []


class RawBatchPayload(BaseModel):
    """Accepts raw batch items so row-level errors can be collected without failing valid rows."""

    items: list[Any] = Field(..., min_length=1, max_length=1000)


def register_notes_changed_hook(hook: Callable[[], None]) -> None:
    if hook not in _on_notes_changed_hooks:
        _on_notes_changed_hooks.append(hook)


def notify_notes_changed() -> None:
    for hook in _on_notes_changed_hooks:
        hook()


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    init_db(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _extract_record_id(raw_item: Any, field_name: str) -> str | None:
    if isinstance(raw_item, dict):
        val = raw_item.get(field_name)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _format_validation_reason(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _compute_batch_status(valid_count: int, rejected_count: int) -> str:
    if rejected_count == 0:
        return "completed"
    if valid_count > 0:
        return "partial_success"
    return "failed"


def _resolve_submitted_at(item: DoubtUploadItem) -> str:
    raw_ts = getattr(item, "submitted_at", None)
    if isinstance(raw_ts, str) and raw_ts.strip():
        return raw_ts.strip()
    return datetime.now(timezone.utc).isoformat()


def ingest_notes_batch(payload: RawBatchPayload, db_path: Path = DB_PATH) -> BatchUploadResponse:
    valid_items: list[NoteUploadItem] = []
    errors: list[RowValidationError] = []

    for idx, raw_item in enumerate(payload.items):
        if not isinstance(raw_item, dict):
            reason = "Row must be a JSON object"
            errors.append(RowValidationError(row_index=idx, record_id=None, reason=reason))
            logger.warning("Rejected note row %d: %s", idx, reason)
            continue
        try:
            valid_items.append(NoteUploadItem.model_validate(raw_item))
        except ValidationError as exc:
            rec_id = _extract_record_id(raw_item, "note_id")
            reason = _format_validation_reason(exc)
            errors.append(RowValidationError(row_index=idx, record_id=rec_id, reason=reason))
            logger.warning("Rejected note row %d (note_id=%s): %s", idx, rec_id, reason)

    inserted = 0
    updated = 0

    if valid_items:
        conn = _get_connection(db_path)
        try:
            with conn:
                for item in valid_items:
                    existing = conn.execute(
                        "SELECT 1 FROM course_notes WHERE note_id = ?",
                        (item.note_id,),
                    ).fetchone()
                    conn.execute(
                        """
                        INSERT INTO course_notes (note_id, topic, week_no, title, body_text)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(note_id) DO UPDATE SET
                            topic = excluded.topic,
                            week_no = excluded.week_no,
                            title = excluded.title,
                            body_text = excluded.body_text
                        """,
                        (item.note_id, item.topic, item.week_no, item.title, item.body_text),
                    )
                    if existing:
                        updated += 1
                    else:
                        inserted += 1
            notify_notes_changed()
        except sqlite3.Error as exc:
            logger.error("SQLite error during course_notes batch upload: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database error while saving course notes",
            ) from exc
        finally:
            conn.close()

    rejected = len(errors)
    return BatchUploadResponse(
        status=_compute_batch_status(len(valid_items), rejected),
        total_received=len(payload.items),
        inserted=inserted,
        updated=updated,
        rejected=rejected,
        errors=errors,
    )


def ingest_doubts_batch(payload: RawBatchPayload, db_path: Path = DB_PATH) -> BatchUploadResponse:
    valid_items: list[DoubtUploadItem] = []
    errors: list[RowValidationError] = []

    for idx, raw_item in enumerate(payload.items):
        if not isinstance(raw_item, dict):
            reason = "Row must be a JSON object"
            errors.append(RowValidationError(row_index=idx, record_id=None, reason=reason))
            logger.warning("Rejected doubt row %d: %s", idx, reason)
            continue
        try:
            valid_items.append(DoubtUploadItem.model_validate(raw_item))
        except ValidationError as exc:
            rec_id = _extract_record_id(raw_item, "doubt_id")
            reason = _format_validation_reason(exc)
            errors.append(RowValidationError(row_index=idx, record_id=rec_id, reason=reason))
            logger.warning("Rejected doubt row %d (doubt_id=%s): %s", idx, rec_id, reason)

    inserted = 0
    updated = 0

    if valid_items:
        conn = _get_connection(db_path)
        try:
            with conn:
                for item in valid_items:
                    existing = conn.execute(
                        "SELECT 1 FROM student_doubts WHERE doubt_id = ?",
                        (item.doubt_id,),
                    ).fetchone()
                    submitted_value = _resolve_submitted_at(item)
                    conn.execute(
                        """
                        INSERT INTO student_doubts (doubt_id, topic, raw_text, batch_id, submitted_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(doubt_id) DO UPDATE SET
                            topic = excluded.topic,
                            raw_text = excluded.raw_text,
                            batch_id = excluded.batch_id,
                            submitted_at = excluded.submitted_at
                        """,
                        (
                            item.doubt_id,
                            item.topic,
                            item.raw_text,
                            item.batch_id,
                            submitted_value,
                        ),
                    )
                    if existing:
                        updated += 1
                    else:
                        inserted += 1
        except sqlite3.Error as exc:
            logger.error("SQLite error during student_doubts batch upload: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database error while saving student doubts",
            ) from exc
        finally:
            conn.close()

    rejected = len(errors)
    return BatchUploadResponse(
        status=_compute_batch_status(len(valid_items), rejected),
        total_received=len(payload.items),
        inserted=inserted,
        updated=updated,
        rejected=rejected,
        errors=errors,
    )


def ingest_quiz_batch(payload: RawBatchPayload, db_path: Path = DB_PATH) -> BatchUploadResponse:
    valid_items: list[QuizUploadItem] = []
    errors: list[RowValidationError] = []

    for idx, raw_item in enumerate(payload.items):
        if not isinstance(raw_item, dict):
            reason = "Row must be a JSON object"
            errors.append(RowValidationError(row_index=idx, record_id=None, reason=reason))
            logger.warning("Rejected quiz row %d: %s", idx, reason)
            continue
        try:
            valid_items.append(QuizUploadItem.model_validate(raw_item))
        except ValidationError as exc:
            rec_id = _extract_record_id(raw_item, "question_id")
            reason = _format_validation_reason(exc)
            errors.append(RowValidationError(row_index=idx, record_id=rec_id, reason=reason))
            logger.warning("Rejected quiz row %d (question_id=%s): %s", idx, rec_id, reason)

    inserted = 0
    updated = 0

    if valid_items:
        conn = _get_connection(db_path)
        try:
            with conn:
                for item in valid_items:
                    existing = conn.execute(
                        "SELECT 1 FROM quiz_bank WHERE question_id = ?",
                        (item.question_id,),
                    ).fetchone()
                    conn.execute(
                        """
                        INSERT INTO quiz_bank (
                            question_id, topic, difficulty, question_text, options, correct_option
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(question_id) DO UPDATE SET
                            topic = excluded.topic,
                            difficulty = excluded.difficulty,
                            question_text = excluded.question_text,
                            options = excluded.options,
                            correct_option = excluded.correct_option
                        """,
                        (
                            item.question_id,
                            item.topic,
                            item.difficulty,
                            item.question_text,
                            item.options,
                            item.correct_option,
                        ),
                    )
                    if existing:
                        updated += 1
                    else:
                        inserted += 1
        except sqlite3.Error as exc:
            logger.error("SQLite error during quiz_bank batch upload: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database error while saving quiz questions",
            ) from exc
        finally:
            conn.close()

    rejected = len(errors)
    return BatchUploadResponse(
        status=_compute_batch_status(len(valid_items), rejected),
        total_received=len(payload.items),
        inserted=inserted,
        updated=updated,
        rejected=rejected,
        errors=errors,
    )