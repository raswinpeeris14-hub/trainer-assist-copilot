import logging
import re
import sqlite3
from pathlib import Path
from typing import Literal

from app.db import DB_PATH, init_db
from app.models import DifficultyLevel, QuizSuggestResponse, QuizSuggestionItem

logger = logging.getLogger("teaching_copilot.quiz_suggester")

DEFAULT_QUIZ_LIMIT = 5
MAX_QUIZ_LIMIT = 50


def _parse_options(raw_options: str) -> list[str]:
    """Split pipe-separated option strings into clean non-empty choices."""
    parts = [part.strip() for part in (raw_options or "").split("|")]
    return [part for part in parts if part]


def _normalize_question_text(question_text: str) -> str:
    """Normalize question wording to deduplicate identical or near-identical prompts."""
    lowered = question_text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def suggest_quiz_questions(
    topic: str,
    difficulty: DifficultyLevel,
    limit: int = DEFAULT_QUIZ_LIMIT,
    db_path: Path = DB_PATH,
) -> QuizSuggestResponse:
    """Return deduplicated quiz items matching topic and difficulty, capped at limit."""
    cleaned_topic = topic.strip()
    clamped_limit = max(1, min(MAX_QUIZ_LIMIT, int(limit)))

    init_db(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT question_id, topic, difficulty, question_text, options, correct_option
            FROM quiz_bank
            WHERE LOWER(TRIM(topic)) = LOWER(TRIM(?))
              AND LOWER(TRIM(difficulty)) = LOWER(TRIM(?))
            ORDER BY question_id ASC
            """,
            (cleaned_topic, difficulty),
        ).fetchall()
    finally:
        conn.close()

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    suggestions: list[QuizSuggestionItem] = []

    for row in rows:
        qid = str(row["question_id"]).strip()
        qtext = str(row["question_text"]).strip()
        norm_text = _normalize_question_text(qtext)

        if not qid or not qtext or qid in seen_ids or (norm_text and norm_text in seen_texts):
            continue

        seen_ids.add(qid)
        if norm_text:
            seen_texts.add(norm_text)

        diff_value: Literal["easy", "medium", "hard"] = str(row["difficulty"]).strip().lower()  # type: ignore[assignment]
        suggestions.append(
            QuizSuggestionItem(
                question_id=qid,
                topic=str(row["topic"]).strip(),
                difficulty=diff_value,
                question_text=qtext,
                options=_parse_options(str(row["options"])),
                correct_option=str(row["correct_option"]).strip(),
            )
        )

        if len(suggestions) >= clamped_limit:
            break

    return QuizSuggestResponse(
        topic=cleaned_topic,
        difficulty=difficulty,
        requested_limit=clamped_limit,
        returned_count=len(suggestions),
        questions=suggestions,
    )