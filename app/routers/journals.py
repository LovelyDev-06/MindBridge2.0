import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ..models import DeletionJob, Journal, PersonalDocument, User, UserProfile
from ..database_session import get_db
from ..schemas import JournalCreate
from ..security import (
    get_current_user,
    require_owner,
    require_owner_or_assigned_clinician,
)
from .onboarding import _get_pkb_service
from src.api import routes as rag_routes

router = APIRouter()


@router.post("/journal")
def create_journal(
    journal_data: JournalCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, journal_data.user_id)

    new_journal = Journal(
        user_id=journal_data.user_id,
        title=journal_data.title,
        content=journal_data.content
    )

    db.add(new_journal)
    db.flush()

    doc_key = f"jrn_{journal_data.user_id}_{new_journal.id}"
    doc = PersonalDocument(
        user_id=journal_data.user_id,
        doc_key=doc_key,
        source_type="journal",
        source_ref_id=new_journal.id,
        title=journal_data.title or "Journal Entry",
        size_bytes=len((journal_data.content or "").encode("utf-8")),
        chunk_count=0,
        index_status="pending_consent",
        share_with_clinician=False,
    )

    # Index ONLY when the user has granted explicit PKB consent.
    profile = db.query(UserProfile).filter(UserProfile.user_id == journal_data.user_id).first()
    pkb_service = _get_pkb_service()
    if profile and profile.consent_given and pkb_service is not None:
        text = f"{journal_data.title or ''}\n\n{journal_data.content or ''}".strip()
        try:
            doc.chunk_count = pkb_service.index_text(
                str(journal_data.user_id),
                current_user.role,
                doc_key,
                text,
                source_type="journal",
            )
            doc.index_status = "indexed"
        except Exception as e:
            doc.index_status = "failed"
            doc.error_message = type(e).__name__

    db.add(doc)
    db.commit()
    db.refresh(new_journal)

    # Extract long-term memories from journal if memory is enabled.
    if rag_routes.pipeline is not None and hasattr(rag_routes.pipeline, "get_memory_manager"):
        try:
            rag_routes.pipeline.get_memory_manager().extract_from_journal(
                db=db,
                user_id=journal_data.user_id,
                role=current_user.role,
                journal_id=new_journal.id,
                title=journal_data.title or "",
                content=journal_data.content or "",
            )
        except Exception:
            db.rollback()

    return {
        "message": "Journal added successfully",
        "id": new_journal.id,
        "index_status": doc.index_status,
    }


@router.get("/journals/{user_id}")
def get_journals(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner_or_assigned_clinician(db, current_user, user_id)

    user = db.query(User).filter(
        User.id == user_id
    ).first()

    if not user:
        return {"message": "User does not exist"}

    journals = (
        db.query(Journal)
        .filter(Journal.user_id == user_id)
        .order_by(Journal.created_at.desc())
        .all()
    )

    return journals


@router.delete("/journal/{journal_id}")
def delete_journal(
    journal_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    journal = db.query(Journal).filter(
        Journal.id == journal_id
    ).first()

    if not journal:
        return {"message": "Journal not found"}

    require_owner(current_user, journal.user_id)

    doc = (
        db.query(PersonalDocument)
        .filter(
            PersonalDocument.user_id == journal.user_id,
            PersonalDocument.source_type == "journal",
            PersonalDocument.source_ref_id == journal.id,
        )
        .first()
    )

    if doc is not None:
        pkb_service = _get_pkb_service()
        if pkb_service is not None:
            try:
                pkb_service.remove_document(str(journal.user_id), current_user.role, doc.doc_key)
            except Exception as e:
                job = DeletionJob(
                    user_id=journal.user_id,
                    scope="pkb_doc",
                    status="partial_failure",
                    completed_steps=json.dumps([]),
                    failed_steps=json.dumps({"faiss_and_graph": type(e).__name__}),
                )
                db.add(job)
                db.commit()
                return JSONResponse(
                    status_code=status.HTTP_207_MULTI_STATUS,
                    content={
                        "status": "partial_failure",
                        "job_id": job.id,
                        "completed": [],
                        "failed": {"faiss_and_graph": type(e).__name__},
                        "retryable": True,
                        "message": "Journal index removal failed. Safe to retry.",
                    },
                )
        db.delete(doc)

    db.delete(journal)
    db.commit()

    return {"message": "Journal deleted successfully"}