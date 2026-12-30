import inspect
from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger
from sqlalchemy.orm import Session

from ..models import (
    Attachment,
    ChatSession,
    Message,
    MessageFeedback,
    Mood,
    User,
    UserProfile,
)
from ..database_session import get_db
from datetime import datetime, timedelta
from ..schemas import (
    ChatSessionCreate,
    MessageCreate,
    MessageFeedbackCreate,
    MessageFeedbackResponse,
)
from ..security import (
    get_current_user,
    require_owner,
    require_owner_or_assigned_clinician,
)
from src.api import routes as rag_routes
from src.dialogue.dialogue_manager import build_dialogue_context

router = APIRouter()


@router.post("/chat-session")
def create_chat_session(
    session_data: ChatSessionCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_owner(current_user, session_data.user_id)

    new_session = ChatSession(
        user_id=session_data.user_id,
        title=session_data.title
    )

    db.add(new_session)
    db.commit()
    db.refresh(new_session)

    return {
        "message": "Chat session created",
        "session_id": new_session.id
    }


@router.get("/chat-sessions/{user_id}")
def get_chat_sessions(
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

    sessions = db.query(ChatSession).filter(
        ChatSession.user_id == user_id
    ).order_by(
        ChatSession.updated_at.desc()
    ).all()

    return sessions


@router.post("/message")
def create_message(
    message_data: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(ChatSession).filter(
        ChatSession.id == message_data.session_id
    ).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session does not exist",
        )
    require_owner(current_user, session.user_id)

    new_message = Message(
        session_id=message_data.session_id,
        sender=message_data.sender,
        message=message_data.message
    )

    db.add(new_message)
    db.commit()
    db.refresh(new_message)

    # Update with IST timezone
    session.updated_at = datetime.utcnow() + timedelta(hours=5, minutes=30)

    db.commit()

    if message_data.sender != "user":
        return {
            "message": "Message added",
            "id": new_message.id,
            "bot_reply": None
        }

    user = db.query(User).filter(
        User.id == session.user_id
    ).first()

    mapped_role = user.role if user.role in ("patient", "clinician") else "patient"

    if rag_routes.pipeline is None:
        return {
            "message": "Message added",
            "id": new_message.id,
            "bot_reply": None,
            "error": "RAG pipeline not initialized"
        }

    # Retrieve active, ranked long-term memories for this user (if enabled).
    memory_manager = (
        rag_routes.pipeline.get_memory_manager()
        if hasattr(rag_routes.pipeline, "get_memory_manager")
        else None
    )
    memory_results = []
    if memory_manager is not None:
        try:
            memory_results = memory_manager.retrieve_memories(
                db=db,
                query=message_data.message,
                user_id=session.user_id,
                role=mapped_role,
            )
        except Exception:
            memory_results = []

    # Build dialogue context from user preferences, recent mood cue, feedback, and relevant memories.
    profile = db.query(UserProfile).filter(UserProfile.user_id == session.user_id).first()
    recent_fb_rows = (
        db.query(MessageFeedback)
        .filter(MessageFeedback.user_id == session.user_id)
        .order_by(MessageFeedback.created_at.desc())
        .limit(5)
        .all()
    )
    recent_fb = [{"rating": r.rating, "reason": r.reason} for r in recent_fb_rows]
    recent_mood_row = (
        db.query(Mood)
        .filter(Mood.user_id == session.user_id)
        .order_by(Mood.created_at.desc())
        .first()
    )
    recent_mood_summary = (
        f"latest check-in was '{recent_mood_row.mood}'" if recent_mood_row and recent_mood_row.mood else None
    )
    dialogue_context = build_dialogue_context(
        query=message_data.message,
        role=mapped_role,
        preferred_tone=profile.preferred_tone if profile else None,
        preferences_text=profile.preferences if profile else None,
        onboarding_json=profile.onboarding_json if profile else None,
        recent_mood_summary=recent_mood_summary,
        recent_feedback=recent_fb,
        memory_results=memory_results,
    )

    query_kwargs = {
        "query": message_data.message,
        "role": mapped_role,
        "user_id": str(session.user_id),
        "top_k": 5,
    }
    if memory_results:
        query_kwargs["memory_results"] = memory_results
    query_params = inspect.signature(rag_routes.pipeline.query).parameters
    if "dialogue_context" in query_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in query_params.values()
    ):
        query_kwargs["dialogue_context"] = dialogue_context
    result = rag_routes.pipeline.query(**query_kwargs)

    bot_message = Message(
        session_id=message_data.session_id,
        sender="bot",
        message=result.response
    )

    db.add(bot_message)
    db.commit()
    db.refresh(bot_message)

    session.updated_at = datetime.utcnow() + timedelta(hours=5, minutes=30)
    db.commit()

    # Post-conversation memory extraction + rolling session summary.
    if memory_manager is not None:
        try:
            memory_manager.extract_from_conversation(
                db=db,
                user_id=session.user_id,
                role=mapped_role,
                session_id=session.id,
                user_message=message_data.message,
                message_id=new_message.id,
            )
        except Exception:
            db.rollback()

    return {
        "message": "Message added",
        "id": new_message.id,
        "bot_reply": result.response,
        "bot_message_id": bot_message.id
    }


@router.post("/message/{message_id}/feedback", response_model=MessageFeedbackResponse)
def submit_message_feedback(
    message_id: int,
    payload: MessageFeedbackCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    msg = db.query(Message).filter(Message.id == message_id).first()
    if not msg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found.")
    session = db.query(ChatSession).filter(ChatSession.id == msg.session_id).first()
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    require_owner(current_user, session.user_id)

    if msg.sender != "bot":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Feedback can only be submitted for assistant replies.",
        )

    reason = payload.reason if payload.rating == "down" else None
    existing = (
        db.query(MessageFeedback)
        .filter(
            MessageFeedback.user_id == current_user.id,
            MessageFeedback.message_id == message_id,
        )
        .first()
    )
    if existing:
        existing.rating = payload.rating
        existing.reason = reason
        fb = existing
    else:
        fb = MessageFeedback(
            message_id=message_id,
            session_id=session.id,
            user_id=current_user.id,
            rating=payload.rating,
            reason=reason,
        )
        db.add(fb)

    db.commit()
    db.refresh(fb)
    # Log aggregate feedback metadata only (never personal text or user_id).
    logger.info(f"Message feedback saved (role={current_user.role}, rating={fb.rating}, reason={fb.reason or 'none'})")
    return MessageFeedbackResponse(
        message_id=fb.message_id,
        rating=fb.rating,
        reason=fb.reason,
        created_at=fb.created_at,
    )


@router.get("/messages/{session_id}")
def get_messages(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id
    ).first()

    if not session:
        return {"message": "Chat session does not exist"}

    require_owner_or_assigned_clinician(db, current_user, session.user_id)

    messages = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .all()
    )

    feedback_rows = (
        db.query(MessageFeedback)
        .filter(
            MessageFeedback.session_id == session_id,
            MessageFeedback.user_id == session.user_id,
        )
        .all()
    )
    feedback_by_msg = {
        fb.message_id: {"rating": fb.rating, "reason": fb.reason}
        for fb in feedback_rows
    }

    result = []

    for message in messages:

        attachments = db.query(Attachment).filter(
            Attachment.message_id == message.id
        ).all()

        result.append({
            "id": message.id,
            "sender": message.sender,
            "message": message.message,
            "feedback": feedback_by_msg.get(message.id),
            "attachments": [
                {
                    "id": attachment.id,
                    "filename": attachment.filename,
                    "file_path": attachment.file_path,
                    "file_type": attachment.file_type
                }
                for attachment in attachments
            ]
        })

    return result


@router.delete("/chat-session/{session_id}")
def delete_chat_session(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):

    session = db.query(ChatSession).filter(
        ChatSession.id == session_id
    ).first()

    if not session:
        return {
            "message": "Session not found"
        }

    require_owner(current_user, session.user_id)

    messages = db.query(Message).filter(
        Message.session_id == session_id
    ).all()

    db.query(MessageFeedback).filter(MessageFeedback.session_id == session_id).delete()

    for message in messages:

        attachments = db.query(Attachment).filter(
            Attachment.message_id == message.id
        ).all()

        for attachment in attachments:
            db.delete(attachment)

        db.delete(message)

    # IMPORTANT
    db.flush()

    db.delete(session)

    db.commit()

    return {
        "message": "Chat deleted successfully"
    }