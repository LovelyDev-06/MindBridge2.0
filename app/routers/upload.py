from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
import os
import shutil
import uuid

from ..database_session import get_db
from ..models import Attachment, ChatSession, Message, User
from ..security import get_current_user, require_owner, sanitize_filename

router = APIRouter()


class AttachmentUpdate(BaseModel):
    message_id: int


UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        safe_name = sanitize_filename(file.filename or "")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    file_path = os.path.join(UPLOAD_FOLDER, stored_name)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    new_attachment = Attachment(
        message_id=None,
        filename=safe_name,
        file_path=file_path,
        file_type=file.content_type,
    )

    db.add(new_attachment)
    db.commit()
    db.refresh(new_attachment)

    return {
        "id": new_attachment.id,
        "message_id": new_attachment.message_id,
        "filename": new_attachment.filename,
        "file_path": new_attachment.file_path,
        "file_type": new_attachment.file_type,
    }


@router.put("/attachment/{attachment_id}")
def update_attachment(
    attachment_id: int,
    data: AttachmentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    message = db.query(Message).filter(Message.id == data.message_id).first()
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")
    session = db.query(ChatSession).filter(ChatSession.id == message.session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found")
    require_owner(current_user, session.user_id)

    attachment = db.query(Attachment).filter(
        Attachment.id == attachment_id
    ).first()
    if not attachment:
        raise HTTPException(status_code=404, detail="Attachment not found")

    attachment.message_id = data.message_id
    db.commit()

    return {"message": "Attachment updated"}


@router.delete("/attachment/{attachment_id}")
def delete_attachment(
    attachment_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    attachment = db.query(Attachment).filter(
        Attachment.id == attachment_id
    ).first()

    if not attachment:
        raise HTTPException(
            status_code=404,
            detail="Attachment not found"
        )

    if attachment.message_id is not None:
        message = db.query(Message).filter(Message.id == attachment.message_id).first()
        if message:
            session = db.query(ChatSession).filter(ChatSession.id == message.session_id).first()
            if session:
                require_owner(current_user, session.user_id)

    # Delete file from uploads folder
    if os.path.exists(attachment.file_path):
        os.remove(attachment.file_path)

    # Delete from database
    db.delete(attachment)
    db.commit()

    return {
        "message": "Attachment deleted"
    }