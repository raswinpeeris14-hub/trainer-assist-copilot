import hmac
import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from app.clustering import get_doubt_clusters
from app.ingestion import (
    RawBatchPayload,
    ingest_doubts_batch,
    ingest_notes_batch,
    ingest_quiz_batch,
)
from app.models import (
    BatchUploadResponse,
    CopilotAskRequest,
    CopilotAskResponse,
    DifficultyLevel,
    DoubtClustersResponse,
    QuizSuggestResponse,
)
from app.quiz_suggester import suggest_quiz_questions
from app.retrieval import answer_copilot_question

load_dotenv()

app = FastAPI(
    title="Trainer-Assist Teaching Copilot",
    description="Local-only, explainable teaching copilot API with X-API-Key protection.",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXPECTED_API_KEY = (
    os.getenv("TEACHING_COPILOT_API_KEY") or os.getenv("COPILOT_API_KEY") or ""
).strip()


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> bool:
    """Validate the X-API-Key header before allowing access to protected routes."""
    if not EXPECTED_API_KEY or not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header",
        )

    if not hmac.compare_digest(x_api_key, EXPECTED_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header",
        )

    return True


@app.get("/api/health")
def health_check() -> dict[str, object]:
    """Health check endpoint to verify the server is up and env configuration is loaded."""
    return {
        "status": "ok",
        "service": "Trainer-Assist Teaching Copilot",
        "api_key_configured": bool(EXPECTED_API_KEY),
    }


@app.get("/api/auth/check", dependencies=[Depends(verify_api_key)])
def auth_check() -> dict[str, str]:
    """Sample protected endpoint to verify X-API-Key enforcement."""
    return {"status": "authorized", "message": "API key verified"}


@app.post(
    "/api/notes/upload",
    response_model=BatchUploadResponse,
    dependencies=[Depends(verify_api_key)],
)
def upload_notes(payload: RawBatchPayload) -> BatchUploadResponse:
    """Batch-insert or update course notes in SQLite."""
    return ingest_notes_batch(payload)


@app.post(
    "/api/doubts/upload",
    response_model=BatchUploadResponse,
    dependencies=[Depends(verify_api_key)],
)
def upload_doubts(payload: RawBatchPayload) -> BatchUploadResponse:
    """Batch-insert anonymous student doubts without altering derived clusters."""
    return ingest_doubts_batch(payload)


@app.post(
    "/api/quiz/upload",
    response_model=BatchUploadResponse,
    dependencies=[Depends(verify_api_key)],
)
def upload_quiz(payload: RawBatchPayload) -> BatchUploadResponse:
    """Batch-insert or update quiz bank items with validated difficulty levels."""
    return ingest_quiz_batch(payload)


@app.post(
    "/api/copilot/ask",
    response_model=CopilotAskResponse,
    dependencies=[Depends(verify_api_key)],
)
def copilot_ask(payload: CopilotAskRequest) -> CopilotAskResponse:
    """Answer a question using local TF-IDF retrieval over course_notes."""
    return answer_copilot_question(payload)

@app.get(
    "/api/doubts/clusters",
    response_model=DoubtClustersResponse,
    dependencies=[Depends(verify_api_key)],
)
def doubt_clusters(topic: str | None = None) -> DoubtClustersResponse:
    """Cluster anonymous student doubts per topic and return results ordered by size."""
    return get_doubt_clusters(topic=topic)

@app.get(
    "/api/quiz/suggest",
    response_model=QuizSuggestResponse,
    dependencies=[Depends(verify_api_key)],
)
def quiz_suggest(
    topic: str = Query(..., min_length=1),
    difficulty: DifficultyLevel = Query(...),
    limit: int = Query(default=5, ge=1, le=50),
) -> QuizSuggestResponse:
    """Suggest deduplicated quiz questions filtered by topic, difficulty, and limit."""
    return suggest_quiz_questions(topic=topic, difficulty=difficulty, limit=limit)