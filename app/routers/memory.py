import json
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ..database_session import get_db
from ..models import (
    ConversationSummary,
    DeletionJob,
    MemoryItem,
    MemoryPreference,
    User,
)
from ..schemas import (
    ConversationSummaryResponse,
    DeletionStatusResponse,
    MemoryItemResponse,
    MemoryItemUpdate,
    MemorySettingsUpdate,
)
from ..security import get_current_user, require_owner
from src.api import routes as rag_routes

router = APIRouter(prefix="/memory", tags=["Long-Term Memory"])


def _get_memory_manager():
    if rag_routes.pipeline is None:
        return None
    if hasattr(rag_routes.pipeline, "get_memory_manager"):
        return rag_routes.pipeline.get_memory_manager()
    return None


def _to_item_response(item: MemoryItem) -> MemoryItemResponse:
    return MemoryItemResponse(
        id=item.id,
        user_id=item.user_id,
        memory_key=item.memory_key,
        memory_type=item.memory_type,
        topic_key=item.topic_key,
        content=item.content,
        source=item.source,
        is_inferred=bool(item.is_inferred),
        confidence=float(item.confidence),
        importance=float(item.importance),
        status=item.status,
        supersedes_id=item.supersedes_id,
        superseded_by_id=item.superseded_by_id,
        event_at=item.event_at,
        created_at=item.created_at,
        updated_at=item.updated_at,
    )


def _to_summary_response(summary: ConversationSummary) -> ConversationSummaryResponse:
    return ConversationSummaryResponse(
        id=summary.id,
        user_id=summary.user_id,
        session_id=summary.session_id,
        summary_key=summary.summary_key,
        summary_text=summary.summary_text,
        is_inferred=bool(summary.is_inferred),
        confidence=float(summary.confidence),
        importance=float(summary.importance),
        created_at=summary.created_at,
        updated_at=summary.updated_at,
    )


@router.get("/{user_id}")
def list_user_memories(
    user_id: int,
    include_history: bool = Query(default=False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    pref = db.query(MemoryPreference).filter(MemoryPreference.user_id == user_id).first()
    memory_enabled = True if pref is None else bool(pref.memory_enabled)

    q = db.query(MemoryItem).filter(MemoryItem.user_id == user_id)
    if not include_history:
        q = q.filter(MemoryItem.status == "active")
    items = q.order_by(MemoryItem.event_at.desc(), MemoryItem.id.desc()).all()

    summaries = (
        db.query(ConversationSummary)
        .filter(ConversationSummary.user_id == user_id)
        .order_by(ConversationSummary.updated_at.desc())
        .all()
    )

    return {
        "user_id": user_id,
        "memory_enabled": memory_enabled,
        "memories": [_to_item_response(i).model_dump(mode="json") for i in items],
        "summaries": [_to_summary_response(s).model_dump(mode="json") for s in summaries],
    }


@router.get("/{user_id}/{memory_id}/history", response_model=List[MemoryItemResponse])
def get_memory_history(
    user_id: int,
    memory_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    target = (
        db.query(MemoryItem)
        .filter(MemoryItem.id == memory_id, MemoryItem.user_id == user_id)
        .first()
    )
    if not target:
        raise HTTPException(status_code=404, detail="Memory item not found.")

    chain = (
        db.query(MemoryItem)
        .filter(
            MemoryItem.user_id == user_id,
            MemoryItem.topic_key == target.topic_key,
        )
        .order_by(MemoryItem.created_at.asc(), MemoryItem.id.asc())
        .all()
    )
    return [_to_item_response(i) for i in chain]


@router.put("/{user_id}/settings")
def update_memory_settings(
    user_id: int,
    payload: MemorySettingsUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    pref = db.query(MemoryPreference).filter(MemoryPreference.user_id == user_id).first()
    if pref is None:
        pref = MemoryPreference(user_id=user_id, memory_enabled=bool(payload.memory_enabled))
        db.add(pref)
    else:
        pref.memory_enabled = bool(payload.memory_enabled)
    db.commit()
    return {"user_id": user_id, "memory_enabled": bool(pref.memory_enabled)}


@router.patch("/{memory_id}", response_model=MemoryItemResponse)
def correct_memory_item(
    memory_id: int,
    payload: MemoryItemUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item = db.query(MemoryItem).filter(MemoryItem.id == memory_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    require_owner(current_user, item.user_id)

    mm = _get_memory_manager()
    if mm is not None:
        new_item = mm.correct_memory(
            db=db,
            memory_item=item,
            role=current_user.role,
            new_content=payload.content,
            new_type=payload.memory_type,
            new_importance=payload.importance,
        )
        db.commit()
        db.refresh(new_item)
        return _to_item_response(new_item)

    raise HTTPException(status_code=503, detail="Memory service unavailable.")


@router.delete("/item/{memory_id}", response_model=DeletionStatusResponse)
def delete_single_memory(
    memory_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item = db.query(MemoryItem).filter(MemoryItem.id == memory_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    require_owner(current_user, item.user_id)

    mm = _get_memory_manager()
    if mm is None:
        raise HTTPException(status_code=503, detail="Memory service unavailable.")

    res = mm.delete_memory_item(db, item, current_user.role)
    if not res["ok"]:
        job = DeletionJob(
            user_id=item.user_id,
            scope="memory",
            status="partial_failure",
            completed_steps=json.dumps(res["completed"]),
            failed_steps=json.dumps(res["failed"]),
        )
        db.add(job)
        db.commit()
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=DeletionStatusResponse(
                status="partial_failure",
                job_id=job.id,
                completed=res["completed"],
                failed=res["failed"],
                retryable=True,
                message="Memory deletion partially failed. Safe to retry.",
            ).model_dump(),
        )

    return DeletionStatusResponse(
        status="completed",
        job_id=None,
        completed=res["completed"],
        failed={},
        retryable=False,
        message="Memory deleted.",
    )


@router.delete("/summary/{summary_id}", response_model=DeletionStatusResponse)
def delete_single_summary(
    summary_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    summary = db.query(ConversationSummary).filter(ConversationSummary.id == summary_id).first()
    if not summary:
        raise HTTPException(status_code=404, detail="Summary not found.")
    require_owner(current_user, summary.user_id)

    mm = _get_memory_manager()
    if mm is None:
        raise HTTPException(status_code=503, detail="Memory service unavailable.")

    res = mm.delete_summary(db, summary, current_user.role)
    if not res["ok"]:
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=DeletionStatusResponse(
                status="partial_failure",
                job_id=None,
                completed=res["completed"],
                failed=res["failed"],
                retryable=True,
                message="Summary deletion partially failed. Safe to retry.",
            ).model_dump(),
        )

    return DeletionStatusResponse(
        status="completed",
        job_id=None,
        completed=res["completed"],
        failed={},
        retryable=False,
        message="Summary deleted.",
    )


@router.delete("/{user_id}", response_model=DeletionStatusResponse)
def delete_all_memories(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    mm = _get_memory_manager()
    completed: List[str] = []
    failed = {}
    if mm is not None:
        res = mm.purge_user_memory_store(user_id, current_user.role)
        completed.extend(res["completed"])
        failed.update(res["failed"])

    if failed:
        job = DeletionJob(
            user_id=user_id,
            scope="memory",
            status="partial_failure",
            completed_steps=json.dumps(completed),
            failed_steps=json.dumps(failed),
        )
        db.add(job)
        db.commit()
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=DeletionStatusResponse(
                status="partial_failure",
                job_id=job.id,
                completed=completed,
                failed=failed,
                retryable=True,
                message="Memory deletion partially failed. Database rows kept for safe retry.",
            ).model_dump(),
        )

    # Clear self-FK links before bulk delete for SQLite/PostgreSQL safety.
    db.query(MemoryItem).filter(MemoryItem.user_id == user_id).update(
        {"supersedes_id": None, "superseded_by_id": None}
    )
    db.query(MemoryItem).filter(MemoryItem.user_id == user_id).delete()
    db.query(ConversationSummary).filter(ConversationSummary.user_id == user_id).delete()
    db.commit()
    completed.append("postgres")

    return DeletionStatusResponse(
        status="completed",
        job_id=None,
        completed=completed,
        failed={},
        retryable=False,
        message="All memories, summaries, and embeddings deleted.",
    )
