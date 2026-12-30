from sqlalchemy import (
    Boolean,
    Column,
    Integer,
    String,
    ForeignKey,
    DateTime,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base
from datetime import datetime, timedelta, timezone

Base = declarative_base()


def _utc_now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True)
    email = Column(String, unique=True)
    password = Column(String)
    role = Column(String)
    language = Column(String, default="en")
    is_adult_confirmed = Column(Boolean, default=False)


class ClinicianPatientAssignment(Base):
    __tablename__ = "clinician_patient_assignments"
    __table_args__ = (
        UniqueConstraint("clinician_id", "patient_id", name="uq_clinician_patient"),
    )

    id = Column(Integer, primary_key=True, index=True)
    clinician_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    patient_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    active = Column(Boolean, default=True, nullable=False)
    assigned_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class UserProfile(Base):
    __tablename__ = "user_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False, index=True)
    age = Column(Integer, nullable=True)
    profession = Column(String, nullable=True)
    interests = Column(Text, nullable=True)
    relationship_status = Column(String, nullable=True)
    preferences = Column(Text, nullable=True)
    preferred_tone = Column(String, nullable=True)
    onboarding_json = Column(Text, nullable=True)
    check_in_skipped = Column(Boolean, default=False, nullable=False)
    is_adult_confirmed = Column(Boolean, default=False, nullable=False)
    consent_given = Column(Boolean, default=False, nullable=False)
    consent_version = Column(String, default="v1", nullable=False)
    consent_at = Column(DateTime(timezone=True), nullable=True)
    share_with_clinician = Column(Boolean, default=False, nullable=False)
    pkb_doc_key = Column(String, nullable=True)
    updated_at = Column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)


class PersonalDocument(Base):
    __tablename__ = "personal_documents"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    doc_key = Column(String, unique=True, nullable=False, index=True)
    source_type = Column(String, nullable=False)  # "upload" | "journal" | "onboarding"
    source_ref_id = Column(Integer, nullable=True)
    title = Column(String, nullable=False)
    filename = Column(String, nullable=True)
    file_path = Column(String, nullable=True)
    mime_type = Column(String, nullable=True)
    checksum = Column(String, nullable=True)
    size_bytes = Column(Integer, default=0, nullable=False)
    chunk_count = Column(Integer, default=0, nullable=False)
    index_status = Column(String, default="pending_consent", nullable=False)
    error_message = Column(String, nullable=True)
    share_with_clinician = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)


class DeletionJob(Base):
    __tablename__ = "deletion_jobs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    scope = Column(String, nullable=False)  # "all_data" | "chat_history" | "pkb_doc" | "memory"
    status = Column(String, default="pending", nullable=False)  # pending | partial_failure | completed
    completed_steps = Column(Text, default="[]", nullable=False)
    failed_steps = Column(Text, default="{}", nullable=False)
    pending_files = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)


class MemoryPreference(Base):
    __tablename__ = "memory_preferences"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False, index=True)
    memory_enabled = Column(Boolean, default=True, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)


class MemoryItem(Base):
    __tablename__ = "memory_items"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    memory_key = Column(String, unique=True, nullable=False, index=True)
    memory_type = Column(String, nullable=False)  # conversation_fact | journal_memory | significant_event | recurring_concern | mood_pattern | preference
    topic_key = Column(String, nullable=False, index=True)
    content = Column(Text, nullable=False)
    source = Column(String, nullable=False)  # chat | journal | mood | user_edit
    source_ref_id = Column(Integer, nullable=True)
    is_inferred = Column(Boolean, default=False, nullable=False)
    confidence = Column(String, default="0.9", nullable=False)  # stored as stringified float for cross-DB compatibility
    importance = Column(String, default="0.6", nullable=False)
    status = Column(String, default="active", nullable=False, index=True)  # active | superseded | deleted
    supersedes_id = Column(Integer, ForeignKey("memory_items.id"), nullable=True)
    superseded_by_id = Column(Integer, ForeignKey("memory_items.id"), nullable=True)
    event_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)


class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"), unique=True, nullable=False, index=True)
    summary_key = Column(String, unique=True, nullable=False, index=True)
    summary_text = Column(Text, nullable=False)
    is_inferred = Column(Boolean, default=True, nullable=False)
    confidence = Column(String, default="0.75", nullable=False)
    importance = Column(String, default="0.7", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)

class Mood(Base):
    __tablename__ = "moods"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
    Integer,
    ForeignKey("users.id")
    )
    mood = Column(String)
    note = Column(String)
    created_at = Column(
    DateTime,
    default=lambda: datetime.utcnow() + timedelta(hours=5, minutes=30)
    )
    
class Journal(Base):
    __tablename__ = "journals"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
    Integer,
    ForeignKey("users.id")
    )
    title = Column(String)
    content = Column(Text)
    created_at = Column(
    DateTime,
    default=lambda: datetime.utcnow() + timedelta(hours=5, minutes=30)
    )
    
class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
    Integer,
    ForeignKey("users.id")
    )
    title = Column(String)
    created_at = Column(
        DateTime,
        default=lambda: datetime.utcnow() + timedelta(hours=5, minutes=30)
    )
    updated_at = Column(
        DateTime,
        default=lambda: datetime.utcnow() + timedelta(hours=5, minutes=30)
    )
 
class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(
    Integer,
    ForeignKey("chat_sessions.id")
    )
    sender = Column(String)
    message = Column(Text)
    created_at = Column(
    DateTime,
    default=lambda: datetime.utcnow() + timedelta(hours=5, minutes=30)
    )


class MessageFeedback(Base):
    __tablename__ = "message_feedback"
    __table_args__ = (
        UniqueConstraint("user_id", "message_id", name="uq_user_message_feedback"),
    )

    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey("messages.id"), nullable=False, index=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    rating = Column(String, nullable=False)  # "up" | "down"
    reason = Column(String, nullable=True)  # optional short enum tag; never personal text
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)

class Attachment(Base):
    __tablename__ = "attachments"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    message_id = Column(
        Integer,
        ForeignKey("messages.id"),
        nullable=True
    )

    filename = Column(String)

    file_path = Column(String)

    file_type = Column(String)
    
    
class DoctorSuggestion(Base):

    __tablename__ = "doctor_suggestions"
    id = Column(Integer, primary_key=True)
    patient_id = Column(
        Integer,
        ForeignKey("users.id")
    )
    doctor_id = Column(
        Integer,
        ForeignKey("users.id")
    )
    suggestion = Column(Text)

    created_at = Column(
        DateTime,
        default=lambda:
            datetime.utcnow() +
            timedelta(hours=5, minutes=30)
    )    
