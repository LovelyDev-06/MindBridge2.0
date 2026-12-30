from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class MoodCreate(BaseModel):
    user_id: int
    mood: str
    note: str


class JournalCreate(BaseModel):
    user_id: int
    title: str
    content: str


class ChatSessionCreate(BaseModel):
    user_id: int
    title: str


class MessageCreate(BaseModel):
    session_id: int
    sender: str
    message: str


class UserLogin(BaseModel):
    email: str
    password: str
    role: str


class AttachmentCreate(BaseModel):
    message_id: int
    filename: str
    file_path: str
    file_type: str


class AttachmentResponse(BaseModel):
    id: int
    message_id: int
    filename: str
    file_path: str
    file_type: str


class SuggestionCreate(BaseModel):
    patient_id: int
    doctor_id: int
    suggestion: str


class PersonalDocumentShareUpdate(BaseModel):
    share_with_clinician: bool


class PersonalDocumentUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)


class PersonalDocumentResponse(BaseModel):
    id: int
    user_id: int
    doc_key: str
    source_type: str
    title: str
    filename: Optional[str] = None
    mime_type: Optional[str] = None
    size_bytes: int
    chunk_count: int
    index_status: str
    share_with_clinician: bool
    created_at: datetime
    updated_at: datetime


class OnboardingProfileUpsert(BaseModel):
    age: Optional[int] = Field(default=None, ge=1, le=120)
    profession: Optional[str] = Field(default=None, max_length=120)
    interests: Optional[str] = Field(default=None, max_length=1000)
    relationship_status: Optional[str] = Field(default=None, max_length=80)
    preferences: Optional[str] = Field(default=None, max_length=1500)
    preferred_tone: Optional[str] = Field(default=None, max_length=60)
    onboarding_data: Optional[dict] = None
    check_in_skipped: bool = False
    is_adult_confirmed: bool = False
    consent_given: bool = False
    consent_version: str = "v1"
    share_with_clinician: bool = False


class OnboardingProfileResponse(BaseModel):
    user_id: int
    age: Optional[int] = None
    profession: Optional[str] = None
    interests: Optional[str] = None
    relationship_status: Optional[str] = None
    preferences: Optional[str] = None
    preferred_tone: Optional[str] = None
    onboarding_data: Optional[dict] = None
    check_in_skipped: bool = False
    is_adult_confirmed: bool
    consent_given: bool
    consent_version: str
    consent_at: Optional[datetime] = None
    share_with_clinician: bool
    indexed: bool = False
    updated_at: Optional[datetime] = None


class UserSignup(BaseModel):
    username: str
    email: str
    password: str
    role: str
    language: str = "en"
    is_adult_confirmed: bool = False
    onboarding: Optional[OnboardingProfileUpsert] = None


class DeletionStatusResponse(BaseModel):
    status: str  # "completed" | "partial_failure"
    job_id: Optional[int] = None
    completed: List[str]
    failed: Dict[str, str]
    retryable: bool
    message: str


class MemorySettingsUpdate(BaseModel):
    memory_enabled: bool


class MemoryItemUpdate(BaseModel):
    content: str = Field(..., min_length=1, max_length=1500)
    memory_type: Optional[str] = None
    importance: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class MemoryItemResponse(BaseModel):
    id: int
    user_id: int
    memory_key: str
    memory_type: str
    topic_key: str
    content: str
    source: str
    is_inferred: bool
    confidence: float
    importance: float
    status: str
    supersedes_id: Optional[int] = None
    superseded_by_id: Optional[int] = None
    event_at: datetime
    created_at: datetime
    updated_at: datetime


class ConversationSummaryResponse(BaseModel):
    id: int
    user_id: int
    session_id: int
    summary_key: str
    summary_text: str
    is_inferred: bool
    confidence: float
    importance: float
    created_at: datetime
    updated_at: datetime


class MessageFeedbackCreate(BaseModel):
    rating: Literal["up", "down"]
    reason: Optional[
        Literal[
            "too_long",
            "too_brief",
            "too_many_questions",
            "wrong_tone",
            "not_relevant",
        ]
    ] = None


class MessageFeedbackResponse(BaseModel):
    message_id: int
    rating: Literal["up", "down"]
    reason: Optional[str] = None
    created_at: datetime
