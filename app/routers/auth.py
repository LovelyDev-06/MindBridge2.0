import json
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from passlib.context import CryptContext

from ..models import ClinicianPatientAssignment, User, UserProfile
from ..database_session import get_db
from ..schemas import UserSignup, UserLogin
from ..security import (
    create_access_token,
    get_current_user,
    require_clinician,
    require_owner,
)
from .onboarding import MINOR_BLOCK_MESSAGE, _get_pkb_service, _sync_user_content_into_pkb

router = APIRouter()

pwd_context = CryptContext(
    schemes=["pbkdf2_sha256"],
    deprecated="auto"
)


def _serialize_user(user: User) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "language": user.language,
        "is_adult_confirmed": bool(user.is_adult_confirmed),
    }


# SIGNUP
@router.post("/signup")
def signup(
    user_data: UserSignup,
    db: Session = Depends(get_db)
):
    if not user_data.is_adult_confirmed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=MINOR_BLOCK_MESSAGE,
        )

    if (
        user_data.onboarding is not None
        and user_data.onboarding.age is not None
        and user_data.onboarding.age < 18
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=MINOR_BLOCK_MESSAGE,
        )

    if user_data.role not in ("patient", "clinician"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid role.",
        )

    # Convert email to lowercase
    email_lower = user_data.email.lower()

    # CHECK EMAIL
    existing_email = db.query(User).filter(
        User.email == email_lower
    ).first()

    if existing_email:
        return {
            "message": "Email already exists"
        }

    # CHECK USERNAME
    existing_username = db.query(User).filter(
        User.username == user_data.username
    ).first()

    if existing_username:
        return {
            "message": "Username already exists"
        }

    # HASH PASSWORD
    hashed_password = pwd_context.hash(
        user_data.password
    )

    # CREATE USER
    new_user = User(
        username=user_data.username,
        email=email_lower,
        password=hashed_password,
        role=user_data.role,
        language=user_data.language,
        is_adult_confirmed=True,
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    # Store optional onboarding data ONLY if explicit consent was granted.
    if user_data.onboarding is not None and user_data.onboarding.consent_given:
        onb = user_data.onboarding
        profile = UserProfile(
            user_id=new_user.id,
            age=onb.age,
            profession=onb.profession,
            interests=onb.interests,
            relationship_status=onb.relationship_status,
            preferences=onb.preferences,
            preferred_tone=onb.preferred_tone,
            onboarding_json=(
                json.dumps(onb.onboarding_data)
                if onb.onboarding_data is not None
                else None
            ),
            check_in_skipped=bool(onb.check_in_skipped),
            is_adult_confirmed=True,
            consent_given=True,
            consent_version=onb.consent_version,
            consent_at=datetime.now(timezone.utc),
            share_with_clinician=bool(onb.share_with_clinician),
        )
        db.add(profile)
        db.flush()
        pkb_service = _get_pkb_service()
        if pkb_service is not None:
            _sync_user_content_into_pkb(db, new_user, profile, pkb_service)
        db.commit()

    token = create_access_token(new_user.id, new_user.role)

    return {
        "message": "User created successfully",
        "access_token": token,
        "token_type": "bearer",
        "user": _serialize_user(new_user),
    }


# LOGIN
@router.post("/login")
def login(
    login_data: UserLogin,
    db: Session = Depends(get_db)
):

    # Convert email to lowercase
    email_lower = login_data.email.lower()

    # FIND USER
    user = db.query(User).filter(
        User.email == email_lower,
        User.role == login_data.role
    ).first()

    if not user:
        return {
            "message": "User not found"
        }

    # VERIFY PASSWORD
    if not pwd_context.verify(
        login_data.password,
        user.password
    ):
        return {
            "message": "Incorrect password"
        }

    token = create_access_token(user.id, user.role)

    return {
        "message": "Login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": _serialize_user(user),
    }


@router.get("/patients")
def get_patients(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_clinician(current_user)

    patients = (
        db.query(User)
        .join(
            ClinicianPatientAssignment,
            ClinicianPatientAssignment.patient_id == User.id,
        )
        .filter(
            User.role == "patient",
            ClinicianPatientAssignment.clinician_id == current_user.id,
            ClinicianPatientAssignment.active.is_(True),
        )
        .all()
    )

    return [_serialize_user(p) for p in patients]


@router.post("/update-language/{user_id}")
def update_language(
    user_id: int,
    data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, user_id)

    user = db.query(User).filter(
        User.id == user_id
    ).first()

    if not user:
        return {
            "message": "User not found"
        }

    user.language = data.get(
        "language",
        "en"
    )

    db.commit()

    return {
        "message": "Language updated successfully",
        "language": user.language
    }