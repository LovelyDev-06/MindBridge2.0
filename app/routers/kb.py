import json
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ..database_session import get_db
from ..models import (
    ChatSession,
    ConversationSummary,
    DeletionJob,
    Journal,
    MemoryItem,
    Message,
    Mood,
    PersonalDocument,
    User,
    UserProfile,
)
from ..schemas import (
    DeletionStatusResponse,
    PersonalDocumentResponse,
    PersonalDocumentShareUpdate,
    PersonalDocumentUpdate,
)
from ..security import (
    get_current_user,
    is_assigned_clinician,
    require_owner,
    sanitize_filename,
)
from .onboarding import _get_pkb_service, _sync_user_content_into_pkb
from src.ingestion.pkb_service import ALLOWED_EXTENSIONS

router = APIRouter(prefix="/kb", tags=["Personal Knowledge Base"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _has_pkb_consent(db: Session, user_id: int) -> bool:
    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    return bool(profile and profile.consent_given)


def _to_response(doc: PersonalDocument) -> PersonalDocumentResponse:
    return PersonalDocumentResponse(
        id=doc.id,
        user_id=doc.user_id,
        doc_key=doc.doc_key,
        source_type=doc.source_type,
        title=doc.title,
        filename=doc.filename,
        mime_type=doc.mime_type,
        size_bytes=doc.size_bytes,
        chunk_count=doc.chunk_count,
        index_status=doc.index_status,
        share_with_clinician=doc.share_with_clinician,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post("/upload/{user_id}", response_model=PersonalDocumentResponse)
async def upload_kb_document(
    user_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    try:
        safe_name = sanitize_filename(file.filename or "")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    doc_key = f"doc_{user_id}_{uuid.uuid4().hex[:10]}"
    pkb_service = _get_pkb_service()

    file_path = None
    checksum = None
    if pkb_service is not None:
        file_path, checksum = pkb_service.save_uploaded_bytes(
            str(user_id), current_user.role, doc_key, safe_name, content
        )
    else:
        import hashlib
        import os

        folder = "clinicians" if current_user.role == "clinician" else "users"
        target_dir = Path("data") / "user_content" / "pkb" / folder / str(user_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = (target_dir / f"{doc_key}_{safe_name}").resolve()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(content)
        os.replace(tmp, dest)
        file_path = str(dest)
        checksum = hashlib.sha256(content).hexdigest()

    doc = PersonalDocument(
        user_id=user_id,
        doc_key=doc_key,
        source_type="upload",
        title=Path(safe_name).stem,
        filename=safe_name,
        file_path=file_path,
        mime_type=file.content_type,
        checksum=checksum,
        size_bytes=len(content),
        chunk_count=0,
        index_status="pending_consent",
        share_with_clinician=False,  # Off by default
    )

    # Index ONLY when the user has granted explicit PKB consent.
    if _has_pkb_consent(db, user_id) and pkb_service is not None:
        try:
            doc.chunk_count = pkb_service.index_file(
                str(user_id), current_user.role, doc_key, Path(file_path), source_type="upload"
            )
            doc.index_status = "indexed"
        except Exception as e:
            doc.index_status = "failed"
            doc.error_message = type(e).__name__

    db.add(doc)
    db.commit()
    db.refresh(doc)
    return _to_response(doc)


@router.get("/{user_id}/graph")
def get_user_pkb_graph(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Owner-only structured graph view (nodes & relations with provenance)."""
    require_owner(current_user, user_id)
    pkb_service = _get_pkb_service()
    if pkb_service is None:
        return {"user_id": user_id, "nodes": [], "edges": []}
    data = pkb_service.get_user_graph_data(str(user_id), current_user.role)
    return {"user_id": user_id, **data}


@router.get("/{user_id}/export")
def export_user_data(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Owner-only JSON export of all personal data (excluding password hashes)."""
    require_owner(current_user, user_id)

    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    docs = (
        db.query(PersonalDocument)
        .filter(PersonalDocument.user_id == user_id)
        .order_by(PersonalDocument.created_at.desc())
        .all()
    )
    journals = (
        db.query(Journal)
        .filter(Journal.user_id == user_id)
        .order_by(Journal.created_at.desc())
        .all()
    )
    moods = (
        db.query(Mood)
        .filter(Mood.user_id == user_id)
        .order_by(Mood.created_at.desc())
        .all()
    )
    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user_id)
        .order_by(ChatSession.created_at.desc())
        .all()
    )

    chat_export = []
    for s in sessions:
        msgs = (
            db.query(Message)
            .filter(Message.session_id == s.id)
            .order_by(Message.created_at.asc())
            .all()
        )
        chat_export.append(
            {
                "id": s.id,
                "title": s.title,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "messages": [
                    {
                        "id": m.id,
                        "sender": m.sender,
                        "message": m.message,
                        "created_at": m.created_at.isoformat() if m.created_at else None,
                    }
                    for m in msgs
                ],
            }
        )

    pkb_service = _get_pkb_service()
    graph_data = (
        pkb_service.get_user_graph_data(str(user_id), current_user.role)
        if pkb_service is not None
        else {"nodes": [], "edges": []}
    )

    return {
        "user": {
            "id": current_user.id,
            "username": current_user.username,
            "email": current_user.email,
            "role": current_user.role,
            "language": current_user.language,
            "is_adult_confirmed": bool(current_user.is_adult_confirmed),
        },
        "onboarding_profile": (
            {
                "age": profile.age,
                "profession": profile.profession,
                "interests": profile.interests,
                "relationship_status": profile.relationship_status,
                "preferences": profile.preferences,
                "preferred_tone": profile.preferred_tone,
                "onboarding_data": json.loads(profile.onboarding_json) if profile.onboarding_json else None,
                "check_in_skipped": bool(profile.check_in_skipped),
                "consent_given": profile.consent_given,
                "consent_version": profile.consent_version,
                "consent_at": profile.consent_at.isoformat() if profile.consent_at else None,
                "share_with_clinician": profile.share_with_clinician,
            }
            if profile
            else None
        ),
        "graph": graph_data,
        "personal_documents": [_to_response(d).model_dump(mode="json") for d in docs],
        "journals": [
            {
                "id": j.id,
                "title": j.title,
                "content": j.content,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in journals
        ],
        "moods": [
            {
                "id": m.id,
                "mood": m.mood,
                "note": m.note,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in moods
        ],
        "chat_sessions": chat_export,
        "memories": [
            {
                "id": m.id,
                "memory_key": m.memory_key,
                "memory_type": m.memory_type,
                "topic_key": m.topic_key,
                "content": m.content,
                "source": m.source,
                "is_inferred": bool(m.is_inferred),
                "confidence": float(m.confidence),
                "importance": float(m.importance),
                "status": m.status,
                "event_at": m.event_at.isoformat() if m.event_at else None,
            }
            for m in db.query(MemoryItem).filter(MemoryItem.user_id == user_id).all()
        ],
        "conversation_summaries": [
            {
                "id": s.id,
                "session_id": s.session_id,
                "summary_text": s.summary_text,
                "is_inferred": bool(s.is_inferred),
                "confidence": float(s.confidence),
                "updated_at": s.updated_at.isoformat() if s.updated_at else None,
            }
            for s in db.query(ConversationSummary).filter(ConversationSummary.user_id == user_id).all()
        ],
    }


@router.patch("/{doc_id}", response_model=PersonalDocumentResponse)
def update_kb_document(
    doc_id: int,
    payload: PersonalDocumentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.query(PersonalDocument).filter(PersonalDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    require_owner(current_user, doc.user_id)

    if payload.title is not None:
        doc.title = payload.title.strip()

    db.commit()
    db.refresh(doc)
    return _to_response(doc)


@router.get("/{user_id}", response_model=List[PersonalDocumentResponse])
def list_kb_documents(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    docs = (
        db.query(PersonalDocument)
        .filter(PersonalDocument.user_id == user_id)
        .order_by(PersonalDocument.created_at.desc())
        .all()
    )
    return [_to_response(d) for d in docs]


@router.patch("/{doc_id}/sharing", response_model=PersonalDocumentResponse)
def update_document_sharing(
    doc_id: int,
    payload: PersonalDocumentShareUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.query(PersonalDocument).filter(PersonalDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    require_owner(current_user, doc.user_id)

    doc.share_with_clinician = bool(payload.share_with_clinician)
    if doc.source_type == "onboarding":
        profile = db.query(UserProfile).filter(UserProfile.user_id == doc.user_id).first()
        if profile:
            profile.share_with_clinician = doc.share_with_clinician

    db.commit()
    db.refresh(doc)
    return _to_response(doc)


@router.delete("/{doc_id}", response_model=DeletionStatusResponse)
def delete_kb_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.query(PersonalDocument).filter(PersonalDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    require_owner(current_user, doc.user_id)

    completed: List[str] = []
    failed = {}

    pkb_service = _get_pkb_service()
    if pkb_service is not None:
        try:
            pkb_service.remove_document(str(doc.user_id), current_user.role, doc.doc_key)
            completed.append("faiss_and_graph")
        except Exception as e:
            failed["faiss_and_graph"] = type(e).__name__

    if doc.file_path:
        try:
            p = Path(doc.file_path)
            if p.exists():
                p.unlink()
            completed.append("file")
        except Exception as e:
            failed["file"] = type(e).__name__

    if failed:
        job = DeletionJob(
            user_id=doc.user_id,
            scope="pkb_doc",
            status="partial_failure",
            completed_steps=json.dumps(completed),
            failed_steps=json.dumps(failed),
            pending_files=json.dumps([doc.file_path] if doc.file_path else []),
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
                message="Document deletion partially failed. Safe to retry.",
            ).model_dump(),
        )

    db.delete(doc)
    db.commit()
    completed.append("postgres")
    return DeletionStatusResponse(
        status="completed",
        job_id=None,
        completed=completed,
        failed={},
        retryable=False,
        message="Document deleted from database, vector store, graph, and disk.",
    )


@router.post("/reindex/{user_id}")
def reindex_kb(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    if not profile or not profile.consent_given:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Explicit PKB consent is required before indexing.",
        )

    pkb_service = _get_pkb_service()
    if pkb_service is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized.")

    _sync_user_content_into_pkb(db, current_user, profile, pkb_service)
    db.commit()
    return {"status": "completed", "message": "Personal knowledge base re-indexed."}


@router.get("/{patient_id}/shared")
def get_shared_patient_kb(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "clinician":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clinician role required.",
        )
    if not is_assigned_clinician(db, current_user.id, patient_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient is not assigned to this clinician.",
        )

    shared_docs = (
        db.query(PersonalDocument)
        .filter(
            PersonalDocument.user_id == patient_id,
            PersonalDocument.share_with_clinician.is_(True),
        )
        .order_by(PersonalDocument.created_at.desc())
        .all()
    )

    profile = db.query(UserProfile).filter(UserProfile.user_id == patient_id).first()
    shared_profile = None
    if profile and profile.consent_given and profile.share_with_clinician:
        shared_profile = {
            "age": profile.age,
            "profession": profile.profession,
            "interests": profile.interests,
            "relationship_status": profile.relationship_status,
            "preferences": profile.preferences,
            "preferred_tone": profile.preferred_tone,
            "updated_at": profile.updated_at,
        }

    return {
        "patient_id": patient_id,
        "profile": shared_profile,
        "documents": [_to_response(d) for d in shared_docs],
    }
