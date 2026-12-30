import json
import os
from typing import Dict, List

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ..models import (
    Attachment,
    ChatSession,
    ClinicianPatientAssignment,
    ConversationSummary,
    DeletionJob,
    Journal,
    MemoryItem,
    MemoryPreference,
    Message,
    MessageFeedback,
    Mood,
    PersonalDocument,
    User,
    UserProfile,
)
from ..database_session import get_db
from ..schemas import DeletionStatusResponse
from ..security import get_current_user, require_owner
from .onboarding import _get_pkb_service
from src.api import routes as rag_routes

router = APIRouter()


def _collect_attachment_paths(db: Session, user_id: int) -> List[str]:
    paths: List[str] = []
    sessions = db.query(ChatSession).filter(ChatSession.user_id == user_id).all()
    for session in sessions:
        messages = db.query(Message).filter(Message.session_id == session.id).all()
        for message in messages:
            attachments = db.query(Attachment).filter(Attachment.message_id == message.id).all()
            for att in attachments:
                if att.file_path:
                    paths.append(att.file_path)
    return paths


def _delete_files_safely(paths: List[str]) -> tuple[List[str], Dict[str, str]]:
    completed: List[str] = []
    failed: Dict[str, str] = {}
    for raw_path in paths:
        if not raw_path:
            continue
        try:
            if os.path.exists(raw_path):
                os.remove(raw_path)
        except Exception as e:
            failed[f"file:{os.path.basename(raw_path)}"] = type(e).__name__
    if not failed:
        completed.append("files")
    return completed, failed


@router.get("/deletion-status/{user_id}")
def get_deletion_status(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    jobs = (
        db.query(DeletionJob)
        .filter(DeletionJob.user_id == user_id)
        .order_by(DeletionJob.updated_at.desc())
        .all()
    )
    return [
        {
            "job_id": j.id,
            "scope": j.scope,
            "status": j.status,
            "completed": json.loads(j.completed_steps or "[]"),
            "failed": json.loads(j.failed_steps or "{}"),
            "retryable": j.status == "partial_failure",
            "updated_at": j.updated_at,
        }
        for j in jobs
    ]


@router.delete("/clear-data/{user_id}", response_model=DeletionStatusResponse)
def clear_all_data(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    attachment_paths = _collect_attachment_paths(db, user_id)
    pkb_docs = db.query(PersonalDocument).filter(PersonalDocument.user_id == user_id).all()
    pkb_paths = [d.file_path for d in pkb_docs if d.file_path]
    all_file_paths = attachment_paths + pkb_paths

    completed: List[str] = []
    failed: Dict[str, str] = {}

    pkb_service = _get_pkb_service()
    if pkb_service is not None:
        artifact_res = pkb_service.purge_user_artifacts(
            str(user_id),
            current_user.role,
            extra_file_paths=all_file_paths,
        )
        completed.extend(artifact_res["completed"])
        failed.update(artifact_res["failed"])
    else:
        file_completed, file_failed = _delete_files_safely(all_file_paths)
        completed.extend(file_completed)
        failed.update(file_failed)

    if rag_routes.pipeline is not None and hasattr(rag_routes.pipeline, "get_memory_manager"):
        mem_res = rag_routes.pipeline.get_memory_manager().purge_user_memory_store(
            user_id, current_user.role
        )
        completed.extend(mem_res["completed"])
        failed.update(mem_res["failed"])

    # Keep DB records intact on partial failure so the user can safely retry.
    if failed:
        job = (
            db.query(DeletionJob)
            .filter(
                DeletionJob.user_id == user_id,
                DeletionJob.scope == "all_data",
                DeletionJob.status == "partial_failure",
            )
            .first()
        )
        if not job:
            job = DeletionJob(user_id=user_id, scope="all_data")
            db.add(job)
        job.status = "partial_failure"
        job.completed_steps = json.dumps(completed)
        job.failed_steps = json.dumps(failed)
        job.pending_files = json.dumps(all_file_paths)
        db.commit()
        db.refresh(job)
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=DeletionStatusResponse(
                status="partial_failure",
                job_id=job.id,
                completed=completed,
                failed=failed,
                retryable=True,
                message="Deletion partially failed. Database records were kept so you can safely retry.",
            ).model_dump(),
        )

    # Remove Postgres records atomically once external stores/files succeed.
    db.query(Mood).filter(Mood.user_id == user_id).delete()
    db.query(Journal).filter(Journal.user_id == user_id).delete()

    db.query(MessageFeedback).filter(MessageFeedback.user_id == user_id).delete()
    sessions = db.query(ChatSession).filter(ChatSession.user_id == user_id).all()
    for session in sessions:
        messages = db.query(Message).filter(Message.session_id == session.id).all()
        for message in messages:
            db.query(Attachment).filter(Attachment.message_id == message.id).delete()
        db.query(Message).filter(Message.session_id == session.id).delete()
    db.query(ChatSession).filter(ChatSession.user_id == user_id).delete()

    db.query(MemoryItem).filter(MemoryItem.user_id == user_id).update(
        {"supersedes_id": None, "superseded_by_id": None}
    )
    db.query(MemoryItem).filter(MemoryItem.user_id == user_id).delete()
    db.query(ConversationSummary).filter(ConversationSummary.user_id == user_id).delete()
    db.query(MemoryPreference).filter(MemoryPreference.user_id == user_id).delete()

    db.query(PersonalDocument).filter(PersonalDocument.user_id == user_id).delete()
    db.query(UserProfile).filter(UserProfile.user_id == user_id).delete()
    db.query(ClinicianPatientAssignment).filter(
        (ClinicianPatientAssignment.patient_id == user_id)
        | (ClinicianPatientAssignment.clinician_id == user_id)
    ).delete()

    # Mark any previous partial deletion jobs as completed.
    prior_jobs = (
        db.query(DeletionJob)
        .filter(
            DeletionJob.user_id == user_id,
            DeletionJob.status == "partial_failure",
        )
        .all()
    )
    completed.append("postgres")
    for pj in prior_jobs:
        pj.status = "completed"
        pj.completed_steps = json.dumps(completed)
        pj.failed_steps = json.dumps({})
        pj.pending_files = json.dumps([])

    db.commit()

    return DeletionStatusResponse(
        status="completed",
        job_id=None,
        completed=completed,
        failed={},
        retryable=False,
        message="All user data deleted successfully",
    )


@router.delete("/clear-chat-history/{user_id}", response_model=DeletionStatusResponse)
def clear_chat_history(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    attachment_paths = _collect_attachment_paths(db, user_id)
    completed, failed = _delete_files_safely(attachment_paths)

    if failed:
        job = DeletionJob(
            user_id=user_id,
            scope="chat_history",
            status="partial_failure",
            completed_steps=json.dumps(completed),
            failed_steps=json.dumps(failed),
            pending_files=json.dumps(attachment_paths),
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=DeletionStatusResponse(
                status="partial_failure",
                job_id=job.id,
                completed=completed,
                failed=failed,
                retryable=True,
                message="Chat deletion partially failed. Database records were kept so you can safely retry.",
            ).model_dump(),
        )

    sessions = db.query(ChatSession).filter(ChatSession.user_id == user_id).all()
    if rag_routes.pipeline is not None and hasattr(rag_routes.pipeline, "get_memory_manager"):
        mm = rag_routes.pipeline.get_memory_manager()
        for session in sessions:
            res = mm.delete_session_summary(db, user_id, current_user.role, session.id)
            if not res["ok"]:
                failed.update(res["failed"])
        if failed:
            job = DeletionJob(
                user_id=user_id,
                scope="chat_history",
                status="partial_failure",
                completed_steps=json.dumps(completed),
                failed_steps=json.dumps(failed),
                pending_files=json.dumps(attachment_paths),
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            return JSONResponse(
                status_code=status.HTTP_207_MULTI_STATUS,
                content=DeletionStatusResponse(
                    status="partial_failure",
                    job_id=job.id,
                    completed=completed,
                    failed=failed,
                    retryable=True,
                    message="Summary deletion partially failed. Database records kept for safe retry.",
                ).model_dump(),
            )
        completed.append("summaries")
    else:
        db.query(ConversationSummary).filter(ConversationSummary.user_id == user_id).delete()

    db.query(MessageFeedback).filter(MessageFeedback.user_id == user_id).delete()
    for session in sessions:
        messages = db.query(Message).filter(Message.session_id == session.id).all()
        for message in messages:
            db.query(Attachment).filter(Attachment.message_id == message.id).delete()
        db.query(Message).filter(Message.session_id == session.id).delete()
    db.query(ChatSession).filter(ChatSession.user_id == user_id).delete()

    completed.append("postgres")
    db.commit()

    return DeletionStatusResponse(
        status="completed",
        job_id=None,
        completed=completed,
        failed={},
        retryable=False,
        message="Chat history deleted",
    )