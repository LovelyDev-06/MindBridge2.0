from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..database_session import get_db
from ..models import ClinicianPatientAssignment, User
from ..security import get_current_user

router = APIRouter(tags=["Assignments"])


@router.get("/assignments/clinicians")
def list_available_clinicians(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    clinicians = db.query(User).filter(User.role == "clinician").all()
    return [
        {"id": c.id, "username": c.username}
        for c in clinicians
    ]


@router.get("/assignments")
def list_my_assignments(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role == "patient":
        rows = (
            db.query(ClinicianPatientAssignment, User)
            .join(User, ClinicianPatientAssignment.clinician_id == User.id)
            .filter(
                ClinicianPatientAssignment.patient_id == current_user.id,
                ClinicianPatientAssignment.active.is_(True),
            )
            .all()
        )
        return [
            {
                "assignment_id": a.id,
                "clinician_id": u.id,
                "clinician_username": u.username,
                "assigned_at": a.assigned_at,
                "active": a.active,
            }
            for a, u in rows
        ]

    rows = (
        db.query(ClinicianPatientAssignment, User)
        .join(User, ClinicianPatientAssignment.patient_id == User.id)
        .filter(
            ClinicianPatientAssignment.clinician_id == current_user.id,
            ClinicianPatientAssignment.active.is_(True),
        )
        .all()
    )
    return [
        {
            "assignment_id": a.id,
            "patient_id": u.id,
            "patient_username": u.username,
            "assigned_at": a.assigned_at,
            "active": a.active,
        }
        for a, u in rows
    ]


@router.post("/assignments/{clinician_id}")
def assign_clinician(
    clinician_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patients can manage clinician assignments.",
        )

    clinician = (
        db.query(User)
        .filter(User.id == clinician_id, User.role == "clinician")
        .first()
    )
    if not clinician:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Clinician not found.",
        )

    assignment = (
        db.query(ClinicianPatientAssignment)
        .filter(
            ClinicianPatientAssignment.clinician_id == clinician_id,
            ClinicianPatientAssignment.patient_id == current_user.id,
        )
        .first()
    )
    if assignment:
        assignment.active = True
    else:
        assignment = ClinicianPatientAssignment(
            clinician_id=clinician_id,
            patient_id=current_user.id,
            active=True,
        )
        db.add(assignment)

    db.commit()
    db.refresh(assignment)
    return {
        "message": "Clinician assigned.",
        "assignment_id": assignment.id,
        "clinician_id": clinician_id,
        "patient_id": current_user.id,
        "active": assignment.active,
    }


@router.delete("/assignments/{clinician_id}")
def revoke_clinician(
    clinician_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patients can manage clinician assignments.",
        )

    assignment = (
        db.query(ClinicianPatientAssignment)
        .filter(
            ClinicianPatientAssignment.clinician_id == clinician_id,
            ClinicianPatientAssignment.patient_id == current_user.id,
        )
        .first()
    )
    if not assignment or not assignment.active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active assignment not found.",
        )

    assignment.active = False
    db.commit()
    return {
        "message": "Clinician access revoked.",
        "clinician_id": clinician_id,
        "patient_id": current_user.id,
        "active": False,
    }
