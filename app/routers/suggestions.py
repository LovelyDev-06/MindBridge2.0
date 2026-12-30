from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from ..database_session import get_db
from ..models import DoctorSuggestion, User
from ..schemas import SuggestionCreate
from ..security import (
    get_current_user,
    is_assigned_clinician,
    require_clinician,
    require_owner_or_assigned_clinician,
)

router = APIRouter()


@router.post("/suggestion")
def add_suggestion(
    data: SuggestionCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_clinician(current_user)
    if data.doctor_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="doctor_id must match authenticated clinician.",
        )
    if not is_assigned_clinician(db, current_user.id, data.patient_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient is not assigned to this clinician.",
        )

    suggestion = DoctorSuggestion(
        patient_id=data.patient_id,
        doctor_id=data.doctor_id,
        suggestion=data.suggestion
    )

    db.add(suggestion)

    db.commit()

    return {
        "message": "Suggestion added"
    }


@router.get("/suggestions/{patient_id}")
def get_suggestions(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner_or_assigned_clinician(db, current_user, patient_id)

    suggestions = db.query(
        DoctorSuggestion,
        User.username
    ).join(
        User,
        DoctorSuggestion.doctor_id == User.id
    ).filter(
        DoctorSuggestion.patient_id == patient_id
    ).all()

    return [

        {
            "id": suggestion.id,
            "suggestion": suggestion.suggestion,
            "doctor_name": doctor_name,
            "created_at": suggestion.created_at
        }

        for suggestion, doctor_name
        in suggestions
    ]