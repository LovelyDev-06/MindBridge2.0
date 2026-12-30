import json
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from pathlib import Path
from typing import Optional
from app.models import User
from app.security import get_current_user
from src.pipeline.rag_pipeline import RAGPipeline

from .schemas import (
    FeedbackRequest,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)

router = APIRouter(
    prefix="/api",
    tags=["RAG"]
)


#
# This variable will be injected by main.py
#
pipeline: Optional[RAGPipeline] = None


def set_pipeline(rag_pipeline):
    global pipeline
    pipeline = rag_pipeline


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check"
)
def health():

    if pipeline is None:
        return HealthResponse(
            status="initializing",
            pipeline_ready=False,
        )

    stats = pipeline.get_stats()

    return HealthResponse(
        status="ok",
        pipeline_ready=stats["indexes_built"],
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the RAG pipeline",
    description="Retrieve relevant context and generate a response using the RAG pipeline."
)
def query(
    request: QueryRequest,
    current_user: User = Depends(get_current_user),
):

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized.",
        )

    if request.user_id != str(current_user.id) or request.role != current_user.role:
        raise HTTPException(
            status_code=403,
            detail="Requested role or user_id does not match authenticated user.",
        )

    try:
        result = pipeline.query(
            query=request.query,
            role=current_user.role,
            user_id=str(current_user.id),
            top_k=request.top_k,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

    return QueryResponse(
        response=result.response,
        latency_ms=result.latency_ms,
        retrieved_chunks=len(result.retrieved_chunks),
    )


@router.post(
    "/feedback",
    summary="Submit user feedback"
)
def feedback(
    request: FeedbackRequest,
    current_user: User = Depends(get_current_user),
):
    # Store only non-personal aggregate metadata; never write raw query, answer, or user_id to logs.
    feedback_path = Path("logs") / "feedback.jsonl"
    feedback_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "feedback_id": str(uuid.uuid4()),
        "rating": request.rating,
        "role": current_user.role,
        "query_len": len(request.query),
        "answer_len": len(request.answer),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with feedback_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return {
        "status": "success",
        "message": "Feedback recorded."
    }