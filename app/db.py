import sqlite3
from pathlib import Path

DB_PATH = Path("copilot.db")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS course_notes (
    note_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    week_no INTEGER NOT NULL,
    title TEXT NOT NULL,
    body_text TEXT NOT NULL CHECK (length(trim(body_text)) > 0)
);

CREATE TABLE IF NOT EXISTS student_doubts (
    doubt_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    raw_text TEXT NOT NULL CHECK (length(trim(raw_text)) > 0),
    batch_id TEXT NOT NULL,
    submitted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quiz_bank (
    question_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    question_text TEXT NOT NULL CHECK (length(trim(question_text)) > 0),
    options TEXT NOT NULL,
    correct_option TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS doubt_clusters (
    cluster_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    representative_text TEXT NOT NULL,
    member_doubt_ids TEXT NOT NULL,
    member_count INTEGER NOT NULL CHECK (member_count >= 0)
);
"""


def init_db(db_path: Path = DB_PATH) -> None:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Initialized SQLite database at {DB_PATH.resolve()}")