from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


DifficultyLevel = Literal["easy", "medium", "hard"]


def _require_non_empty_text(value: str, field_name: str) -> str:
    """Strip outer whitespace and ensure the resulting string is non-empty."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    return cleaned


def _normalize_iso_timestamp(value: str | datetime | None) -> str:
    """Normalize optional timestamps into a consistent UTC ISO-8601 string."""
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return datetime.now(timezone.utc).isoformat()
        try:
            parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"submitted_at must be a valid ISO-8601 timestamp: {cleaned}") from exc
        dt = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    raise ValueError("submitted_at must be a valid ISO-8601 timestamp string or datetime")


# ---------------------------------------------------------------------------
# 1. Course Notes Ingestion Models (POST /api/notes/upload)
# ---------------------------------------------------------------------------

class NoteUploadItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    note_id: str = Field(..., min_length=1, max_length=120, description="Unique identifier for the note")
    topic: str = Field(..., min_length=1, max_length=160, description="Course topic or module name")
    week_no: int = Field(..., ge=1, le=104, description="Week number in the course schedule (1..104)")
    title: str = Field(..., min_length=1, max_length=240, description="Title of the course note")
    body_text: str = Field(..., min_length=1, description="Full instructional text of the note")

    @field_validator("note_id", "topic", "title", "body_text")
    @classmethod
    def validate_non_empty_fields(cls, v: str, info) -> str:
        return _require_non_empty_text(v, info.field_name)


class NoteBatchUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[NoteUploadItem] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Batch of course note records to insert or update",
    )


class StoredNote(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    note_id: str
    topic: str
    week_no: int
    title: str
    body_text: str


# ---------------------------------------------------------------------------
# 2. Anonymous Student Doubts Ingestion Models (POST /api/doubts/upload)
# ---------------------------------------------------------------------------

class DoubtUploadItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doubt_id: str = Field(..., min_length=1, max_length=120, description="Unique identifier for the doubt")
    topic: str = Field(..., min_length=1, max_length=160, description="Topic associated with the doubt")
    raw_text: str = Field(..., min_length=1, description="Anonymous student question or doubt text")
    batch_id: str = Field(..., min_length=1, max_length=120, description="Cohort or training batch ID")
    submitted_at: str | None = Field(
        default=None,
        description="Optional ISO-8601 timestamp; defaults to current UTC time if omitted",
    )

    @field_validator("doubt_id", "topic", "raw_text", "batch_id")
    @classmethod
    def validate_doubt_non_empty(cls, v: str, info) -> str:
        return _require_non_empty_text(v, info.field_name)

    @field_validator("submitted_at")
    @classmethod
    def validate_submitted_at(cls, v: str | None) -> str:
        return _normalize_iso_timestamp(v)


class DoubtBatchUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[DoubtUploadItem] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Batch of anonymous student doubts to ingest",
    )


# ---------------------------------------------------------------------------
# 3. Quiz Bank Ingestion Models (POST /api/quiz/upload)
# ---------------------------------------------------------------------------

class QuizUploadItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question_id: str = Field(..., min_length=1, max_length=120, description="Unique quiz question ID")
    topic: str = Field(..., min_length=1, max_length=160, description="Topic covered by the question")
    difficulty: DifficultyLevel = Field(
        ...,
        description="Difficulty tier restricted to 'easy', 'medium', or 'hard'",
    )
    question_text: str = Field(..., min_length=1, description="Prompt or stem of the quiz question")
    options: str | list[str] = Field(
        ...,
        description="Pipe-separated option string (e.g. 'A|B|C|D') or non-empty list of option strings",
    )
    correct_option: str = Field(..., min_length=1, max_length=240, description="Expected correct option")

    @field_validator("question_id", "topic", "question_text", "correct_option")
    @classmethod
    def validate_quiz_text_fields(cls, v: str, info) -> str:
        return _require_non_empty_text(v, info.field_name)

    @field_validator("difficulty", mode="before")
    @classmethod
    def normalize_difficulty(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("options")
    @classmethod
    def normalize_options_to_pipe_string(cls, v: str | list[str]) -> str:
        if isinstance(v, list):
            cleaned_opts = [_require_non_empty_text(item, "option") for item in v]
            if len(cleaned_opts) < 2:
                raise ValueError("options list must contain at least two non-empty choices")
            return "|".join(cleaned_opts)
        if isinstance(v, str):
            parts = [part.strip() for part in v.split("|")]
            non_empty_parts = [p for p in parts if p]
            if len(non_empty_parts) < 2 or len(non_empty_parts) != len(parts):
                raise ValueError(
                    "options string must contain at least two non-empty '|' -separated choices"
                )
            return "|".join(non_empty_parts)
        raise ValueError("options must be a '|'-separated string or a list of strings")


class QuizBatchUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[QuizUploadItem] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Batch of quiz questions to insert or update in quiz_bank",
    )


# ---------------------------------------------------------------------------
# 4. Shared Batch Ingestion Error & Summary Models
# ---------------------------------------------------------------------------

class RowValidationError(BaseModel):
    row_index: int = Field(..., ge=0, description="Zero-based index of the item within the batch")
    record_id: str | None = Field(default=None, description="Record ID if available on the row")
    reason: str = Field(..., description="Human-readable explanation of why the row was rejected")


class BatchUploadResponse(BaseModel):
    status: Literal["completed", "partial_success", "failed"]
    total_received: int = Field(..., ge=0)
    inserted: int = Field(default=0, ge=0)
    updated: int = Field(default=0, ge=0)
    rejected: int = Field(default=0, ge=0)
    errors: list[RowValidationError] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 5. Explainable Retrieval Models (POST /api/copilot/ask)
# ---------------------------------------------------------------------------

class CopilotAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(..., min_length=2, max_length=2000, description="Trainer or learner question")
    topic: str | None = Field(
        default=None,
        max_length=160,
        description="Optional topic filter to scope note retrieval",
    )
    min_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for minimum cosine similarity threshold (0.0..1.0)",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        return _require_non_empty_text(v, "question")

    @field_validator("topic")
    @classmethod
    def validate_optional_topic(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned if cleaned else None


class CopilotAskResponse(BaseModel):
    matched: bool = Field(..., description="True when cosine similarity meets or exceeds threshold")
    answer: str = Field(..., description="Verbatim supporting excerpt or 'No confident match'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Top cosine similarity score")
    threshold_used: float = Field(..., ge=0.0, le=1.0, description="Confidence threshold applied")
    note_id: str | None = Field(default=None, description="Matched note identifier when matched=True")
    topic: str | None = Field(default=None, description="Matched note topic when matched=True")
    title: str | None = Field(default=None, description="Matched note title when matched=True")
    excerpt: str | None = Field(default=None, description="Exact substring excerpt from course_notes.body_text")


# ---------------------------------------------------------------------------
# 6. Doubt Clustering & Quiz Suggestion Response Models
# ---------------------------------------------------------------------------

class DoubtClusterItem(BaseModel):
    cluster_id: str
    topic: str
    representative_text: str = Field(
        ...,
        description="Actual student doubt string selected from cluster members (never generated)",
    )
    member_doubt_ids: list[str] = Field(default_factory=list)
    member_count: int = Field(..., ge=1)


class DoubtClustersResponse(BaseModel):
    topic_filter: str | None = None
    total_clusters: int = Field(..., ge=0)
    clusters: list[DoubtClusterItem] = Field(default_factory=list)


class QuizSuggestionItem(BaseModel):
    question_id: str
    topic: str
    difficulty: DifficultyLevel
    question_text: str
    options: list[str]
    correct_option: str


class QuizSuggestResponse(BaseModel):
    topic: str
    difficulty: DifficultyLevel
    requested_limit: int = Field(..., ge=1)
    returned_count: int = Field(..., ge=0)
    questions: list[QuizSuggestionItem] = Field(default_factory=list)