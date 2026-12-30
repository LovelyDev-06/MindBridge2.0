import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ..database_session import get_db
from ..models import DeletionJob, Journal, PersonalDocument, User, UserProfile
from ..schemas import OnboardingProfileResponse, OnboardingProfileUpsert
from ..security import get_current_user, require_owner
from src.api import routes as rag_routes
from src.ingestion.pkb_service import format_onboarding_profile

router = APIRouter(prefix="/onboarding", tags=["Onboarding"])

MINOR_BLOCK_MESSAGE = (
    "MindBridge is currently available only to users aged 18 or older. "
    "No personal data was stored. If you need support right now, please reach out "
    "to a trusted adult or call the mental health helpline at 1800-599-0019."
)


def _get_pkb_service():
    if rag_routes.pipeline is None:
        return None
    if hasattr(rag_routes.pipeline, "get_pkb_service"):
        return rag_routes.pipeline.get_pkb_service()
    return None


def _sync_user_content_into_pkb(db: Session, user: User, profile: UserProfile, pkb_service) -> None:
    """Index profile, journals, and uploaded PKB docs once explicit consent is given."""
    # 1. Onboarding profile
    profile_text = format_onboarding_profile(profile)
    if profile_text:
        doc_key = profile.pkb_doc_key or f"onb_{user.id}_{uuid.uuid4().hex[:8]}"
        profile.pkb_doc_key = doc_key
        chunk_count = pkb_service.index_text(
            str(user.id), user.role, doc_key, profile_text, source_type="onboarding"
        )
        # Also write typed structured nodes & relations with user_id, source, timestamp, confidence.
        pkb_service.upsert_onboarding_graph(
            str(user.id),
            user.role,
            doc_key,
            profile,
            source="onboarding",
            confidence=1.0,
        )
        doc_row = (
            db.query(PersonalDocument)
            .filter(PersonalDocument.doc_key == doc_key)
            .first()
        )
        if not doc_row:
            doc_row = PersonalDocument(
                user_id=user.id,
                doc_key=doc_key,
                source_type="onboarding",
                title="Onboarding Profile",
                size_bytes=len(profile_text.encode("utf-8")),
                chunk_count=chunk_count,
                index_status="indexed" if chunk_count > 0 else "pending_consent",
                share_with_clinician=profile.share_with_clinician,
            )
            db.add(doc_row)
        else:
            doc_row.chunk_count = chunk_count
            doc_row.size_bytes = len(profile_text.encode("utf-8"))
            doc_row.index_status = "indexed" if chunk_count > 0 else "pending_consent"
            doc_row.share_with_clinician = profile.share_with_clinician
    elif profile.pkb_doc_key:
        pkb_service.remove_document(str(user.id), user.role, profile.pkb_doc_key)
        db.query(PersonalDocument).filter(
            PersonalDocument.doc_key == profile.pkb_doc_key
        ).delete()
        profile.pkb_doc_key = None

    # 2. Existing journals
    journals = db.query(Journal).filter(Journal.user_id == user.id).all()
    for journal in journals:
        j_doc = (
            db.query(PersonalDocument)
            .filter(
                PersonalDocument.user_id == user.id,
                PersonalDocument.source_type == "journal",
                PersonalDocument.source_ref_id == journal.id,
            )
            .first()
        )
        if not j_doc:
            j_doc = PersonalDocument(
                user_id=user.id,
                doc_key=f"jrn_{user.id}_{journal.id}",
                source_type="journal",
                source_ref_id=journal.id,
                title=journal.title or "Journal Entry",
                size_bytes=len((journal.content or "").encode("utf-8")),
                chunk_count=0,
                index_status="pending_consent",
                share_with_clinician=False,
            )
            db.add(j_doc)
            db.flush()

        text = f"{journal.title or ''}\n\n{journal.content or ''}".strip()
        try:
            count = pkb_service.index_text(
                str(user.id), user.role, j_doc.doc_key, text, source_type="journal"
            )
            j_doc.chunk_count = count
            j_doc.index_status = "indexed"
            j_doc.error_message = None
        except Exception as e:
            j_doc.index_status = "failed"
            j_doc.error_message = type(e).__name__

    # 3. Existing uploaded files
    uploads = (
        db.query(PersonalDocument)
        .filter(
            PersonalDocument.user_id == user.id,
            PersonalDocument.source_type == "upload",
        )
        .all()
    )
    for u_doc in uploads:
        if not u_doc.file_path or not Path(u_doc.file_path).exists():
            continue
        try:
            count = pkb_service.index_file(
                str(user.id),
                user.role,
                u_doc.doc_key,
                Path(u_doc.file_path),
                source_type="upload",
            )
            u_doc.chunk_count = count
            u_doc.index_status = "indexed"
            u_doc.error_message = None
        except Exception as e:
            u_doc.index_status = "failed"
            u_doc.error_message = type(e).__name__


@router.get("/{user_id}", response_model=OnboardingProfileResponse)
def get_onboarding_profile(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    if not profile:
        return OnboardingProfileResponse(
            user_id=user_id,
            is_adult_confirmed=bool(current_user.is_adult_confirmed),
            consent_given=False,
            consent_version="v1",
            share_with_clinician=False,
            indexed=False,
        )

    indexed = False
    if profile.pkb_doc_key:
        doc = (
            db.query(PersonalDocument)
            .filter(PersonalDocument.doc_key == profile.pkb_doc_key)
            .first()
        )
        indexed = bool(doc and doc.index_status == "indexed")

    return OnboardingProfileResponse(
        user_id=profile.user_id,
        age=profile.age,
        profession=profile.profession,
        interests=profile.interests,
        relationship_status=profile.relationship_status,
        preferences=profile.preferences,
        preferred_tone=profile.preferred_tone,
        onboarding_data=json.loads(profile.onboarding_json) if profile.onboarding_json else None,
        check_in_skipped=bool(profile.check_in_skipped),
        is_adult_confirmed=profile.is_adult_confirmed,
        consent_given=profile.consent_given,
        consent_version=profile.consent_version,
        consent_at=profile.consent_at,
        share_with_clinician=profile.share_with_clinician,
        indexed=indexed,
        updated_at=profile.updated_at,
    )


@router.put("/{user_id}", response_model=OnboardingProfileResponse)
def upsert_onboarding_profile(
    user_id: int,
    payload: OnboardingProfileUpsert,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    # Under-18 gate: block and store nothing if age < 18 or adult confirmation is missing.
    if (payload.age is not None and payload.age < 18) or not payload.is_adult_confirmed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=MINOR_BLOCK_MESSAGE,
        )

    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    was_consented = bool(profile and profile.consent_given)

    if not profile:
        profile = UserProfile(user_id=user_id)
        db.add(profile)

    profile.is_adult_confirmed = True
    profile.consent_version = payload.consent_version
    current_user.is_adult_confirmed = True

    pkb_service = _get_pkb_service()

    if payload.consent_given:
        profile.age = payload.age
        profile.profession = payload.profession
        profile.interests = payload.interests
        profile.relationship_status = payload.relationship_status
        profile.preferences = payload.preferences
        profile.preferred_tone = payload.preferred_tone
        profile.onboarding_json = (
            json.dumps(payload.onboarding_data)
            if payload.onboarding_data is not None
            else None
        )
        profile.check_in_skipped = bool(payload.check_in_skipped)
        profile.share_with_clinician = bool(payload.share_with_clinician)
        if not was_consented or profile.consent_at is None:
            profile.consent_at = datetime.now(timezone.utc)
        profile.consent_given = True
        db.flush()

        if pkb_service is not None:
            _sync_user_content_into_pkb(db, current_user, profile, pkb_service)
    else:
        # Strict consent-before-storage: store NO questionnaire data and remove ALL indexed entries.
        profile.age = None
        profile.profession = None
        profile.interests = None
        profile.relationship_status = None
        profile.preferences = None
        profile.preferred_tone = None
        profile.onboarding_json = None
        profile.check_in_skipped = False
        profile.share_with_clinician = False
        profile.consent_given = False
        profile.consent_at = None

        if pkb_service is not None:
            removal = pkb_service.remove_all_indexed_data(str(user_id), current_user.role)
            if not removal["ok"]:
                job = DeletionJob(
                    user_id=user_id,
                    scope="pkb_consent_withdrawal",
                    status="partial_failure",
                    completed_steps=json.dumps(removal["completed"]),
                    failed_steps=json.dumps(removal["failed"]),
                )
                db.add(job)
                db.commit()
                return JSONResponse(
                    status_code=status.HTTP_207_MULTI_STATUS,
                    content={
                        "status": "partial_failure",
                        "job_id": job.id,
                        "completed": removal["completed"],
                        "failed": removal["failed"],
                        "retryable": True,
                        "message": "Consent withdrawn, but some index entries could not be removed. Please retry.",
                    },
                )

        # Mark all user PKB docs as unindexed (raw records remain unless explicitly deleted).
        docs = db.query(PersonalDocument).filter(PersonalDocument.user_id == user_id).all()
        for doc in docs:
            if doc.source_type == "onboarding":
                db.delete(doc)
            else:
                doc.index_status = "pending_consent"
                doc.chunk_count = 0
                doc.error_message = None
        profile.pkb_doc_key = None

    db.commit()
    db.refresh(profile)

    indexed = False
    if profile.consent_given and profile.pkb_doc_key:
        doc = (
            db.query(PersonalDocument)
            .filter(PersonalDocument.doc_key == profile.pkb_doc_key)
            .first()
        )
        indexed = bool(doc and doc.index_status == "indexed")

    return OnboardingProfileResponse(
        user_id=profile.user_id,
        age=profile.age,
        profession=profile.profession,
        interests=profile.interests,
        relationship_status=profile.relationship_status,
        preferences=profile.preferences,
        preferred_tone=profile.preferred_tone,
        onboarding_data=json.loads(profile.onboarding_json) if profile.onboarding_json else None,
        check_in_skipped=bool(profile.check_in_skipped),
        is_adult_confirmed=profile.is_adult_confirmed,
        consent_given=profile.consent_given,
        consent_version=profile.consent_version,
        consent_at=profile.consent_at,
        share_with_clinician=profile.share_with_clinician,
        indexed=indexed,
        updated_at=profile.updated_at,
    )


@router.delete("/{user_id}")
def delete_onboarding_profile(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)
    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    if not profile:
        return {"status": "completed", "message": "No onboarding profile to delete."}

    pkb_service = _get_pkb_service()
    failed = {}
    completed = []

    if profile.pkb_doc_key and pkb_service is not None:
        try:
            pkb_service.remove_document(str(user_id), current_user.role, profile.pkb_doc_key)
            completed.append("pkb_index")
        except Exception as e:
            failed["pkb_index"] = type(e).__name__

    if failed:
        job = DeletionJob(
            user_id=user_id,
            scope="onboarding",
            status="partial_failure",
            completed_steps=json.dumps(completed),
            failed_steps=json.dumps(failed),
        )
        db.add(job)
        db.commit()
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content={
                "status": "partial_failure",
                "job_id": job.id,
                "completed": completed,
                "failed": failed,
                "retryable": True,
                "message": "Onboarding deletion partially failed. Safe to retry.",
            },
        )

    if profile.pkb_doc_key:
        db.query(PersonalDocument).filter(
            PersonalDocument.doc_key == profile.pkb_doc_key
        ).delete()
    db.delete(profile)
    db.commit()
    completed.append("postgres")
    return {
        "status": "completed",
        "completed": completed,
        "failed": {},
        "retryable": False,
        "message": "Onboarding profile deleted.",
    }
