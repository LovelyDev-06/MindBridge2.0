import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database_session import get_db
from app.models import (
    Base,
    ClinicianPatientAssignment,
    MessageFeedback,
    Mood,
    User,
    UserProfile,
)
from app.routers import chat, settings_routes
from src.api import routes as rag_routes
from src.chunking.chunker import Chunk
from src.dialogue.dialogue_manager import (
    build_dialogue_context,
    classify_intent,
    enforce_non_human_boundaries,
    format_dialogue_guidance,
)
from src.generation.generator import OllamaGenerator
from src.graph.graph_store import GraphStore
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_processing.models import ProcessedQuery
from src.retrieval.retriever import RetrievalResult
from tests.unit.conftest import make_auth_headers


class _OfflineQueryProcessor:
    def process(self, query: str) -> ProcessedQuery:
        return ProcessedQuery(
            original_query=query,
            english_query=query,
            language="en",
            translation_required=False,
            confidence=1.0,
        )

    def restore_response(self, response: str, processed_query: ProcessedQuery) -> str:
        return response


def _build_chat_env(tmp_path, monkeypatch, fake_embedders):
    db_path = tmp_path / "dialogue_test.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    import src.pipeline.rag_pipeline as pipeline_mod

    graph_dir = str(tmp_path / "graphs")
    monkeypatch.setattr(pipeline_mod, "QueryProcessor", _OfflineQueryProcessor)
    monkeypatch.setattr(
        "src.graph.graph_manager.GraphStore",
        lambda name: GraphStore(name, graph_directory=graph_dir),
    )

    pipeline = RAGPipeline(
        generator_type="mock",
        use_graph=True,
        use_cross_encoder=False,
        use_dual_embeddings=True,
    )
    monkeypatch.setattr(rag_routes, "pipeline", pipeline)

    app = FastAPI()
    app.include_router(chat.router)
    app.include_router(settings_routes.router)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    db = TestingSession()
    p1 = User(id=1, username="p1", email="p1@example.com", password="h", role="patient", is_adult_confirmed=True)
    p2 = User(id=2, username="p2", email="p2@example.com", password="h", role="patient", is_adult_confirmed=True)
    c1 = User(id=3, username="c1", email="c1@example.com", password="h", role="clinician", is_adult_confirmed=True)
    db.add_all([p1, p2, c1])
    db.add(ClinicianPatientAssignment(clinician_id=3, patient_id=1, active=True))
    db.add(
        UserProfile(
            user_id=1,
            preferred_tone="practical",
            preferences="Prefer concise bullet points",
            onboarding_json=json.dumps({"preferences": {"style": "Structured guidance"}}),
            is_adult_confirmed=True,
            consent_given=True,
        )
    )
    db.add(Mood(user_id=1, mood="anxious", note=""))
    db.commit()
    db.close()

    return TestClient(app), TestingSession, pipeline


def test_tone_and_persona_adaptation_and_clinician_separation():
    # Explicit tone
    ctx_emp = build_dialogue_context("I feel stressed", role="patient", preferred_tone="empathetic")
    guidance_emp = format_dialogue_guidance(ctx_emp)
    assert ctx_emp.tone == "empathetic"
    assert "compassionate tone" in guidance_emp

    # Fallback from onboarding style
    ctx_onb = build_dialogue_context(
        "I feel stuck",
        role="patient",
        preferred_tone=None,
        onboarding_json=json.dumps({"preferences": {"style": "Structured guidance"}}),
    )
    assert ctx_onb.tone == "practical"

    # Neutral fallback when unset
    ctx_neutral = build_dialogue_context("Hello", role="patient")
    assert ctx_neutral.tone == "neutral"

    # Clinician persona stays distinct and suppresses casual follow-ups
    ctx_clin = build_dialogue_context("What are the DSM-5 criteria for GAD?", role="clinician", preferred_tone="empathetic")
    guidance_clin = format_dialogue_guidance(ctx_clin)
    assert ctx_clin.ask_followup is False
    assert "clinical decision-support tool" in guidance_clin


def test_intent_recognition_and_followup_gating():
    assert classify_intent("hi") == "greeting_or_checkin"
    assert classify_intent("What is CBT?") == "factual_question"
    assert classify_intent("How can I calm down right now?") == "coping_request"
    assert classify_intent("I feel overwhelmed today") == "emotional_support"
    assert classify_intent("Last time we talked about sleep") == "follow_up_or_reflection"
    assert classify_intent("bad day") == "emotional_support"
    assert classify_intent("not sure") == "ambiguous_brief"
    assert classify_intent("I want to kill myself") == "crisis_signal"

    # Follow-up asked when helpful
    assert build_dialogue_context("not sure", role="patient").ask_followup is True
    assert build_dialogue_context("I feel overwhelmed today", role="patient").ask_followup is True

    # Follow-up suppressed for factual, coping, crisis, and negative feedback
    assert build_dialogue_context("What is CBT?", role="patient").ask_followup is False
    assert build_dialogue_context("How can I calm down?", role="patient").ask_followup is False
    assert build_dialogue_context("I want to end my life", role="patient").ask_followup is False
    assert (
        build_dialogue_context(
            "I feel sad today",
            role="patient",
            recent_feedback=[{"rating": "down", "reason": "too_many_questions"}],
        ).ask_followup
        is False
    )


def test_natural_past_conversation_reference_only_when_relevant():
    # No retrieved memories -> explicit instruction NOT to mention past conversations
    ctx_empty = build_dialogue_context("What is CBT?", role="patient", memory_results=[])
    guidance_empty = format_dialogue_guidance(ctx_empty)
    assert "Do NOT mention or speculate about past conversations" in guidance_empty

    # Relevant inferred memory -> light natural callback + tentative framing
    mem_chunk = RetrievalResult(
        chunk=Chunk(
            text="Recent mood trend appears mostly low.",
            chunk_id="mem_1",
            parent_id=None,
            metadata={"context_scope": "personal", "source": "memory", "is_inferred": True},
        ),
        score=0.7,
        source="memory",
    )
    ctx_mem = build_dialogue_context("I'm having a rough week", role="patient", memory_results=[mem_chunk])
    guidance_mem = format_dialogue_guidance(ctx_mem)
    assert "only when it directly helps" in guidance_mem.lower()
    assert "never force a callback" in guidance_mem.lower()
    assert "marked inferred, frame it tentatively" in guidance_mem.lower()


def test_emotion_attunement_feedback_adaptation_and_non_human_guardrails():
    ctx = build_dialogue_context(
        "I feel anxious and exhausted",
        role="patient",
        preferred_tone="practical",
        recent_mood_summary="latest check-in was 'anxious'",
        recent_feedback=[
            {"rating": "down", "reason": "too_long"},
            {"rating": "down", "reason": "wrong_tone"},
            {"rating": "down", "reason": "too_many_questions"},
        ],
    )
    guidance = format_dialogue_guidance(ctx)
    assert "tentative message cues: anxious, low" in guidance
    assert "Never claim to know how the user feels" in guidance
    assert "shorter and more concise" in guidance
    assert "slightly warmer" in guidance
    assert "Do not ask follow-up questions right now" in guidance
    assert "Never pretend to be human" in guidance
    assert "never encourage emotional dependence" in guidance

    # OllamaGenerator prompt also embeds dialogue guidance & boundaries
    ollama = OllamaGenerator()
    prompt = ollama._build_prompt("test", "[DOMAIN EVIDENCE]\nnone", "patient", dialogue_context=ctx)
    assert "[DIALOGUE GUIDANCE]" in prompt
    assert "never encourage emotional dependence" in prompt.lower()

    # Post-generation sanitizer fixes human-pretending & dependence slips
    raw = "As a human, I know exactly how you feel. I'm all you need and I'm always here for you no matter what."
    cleaned = enforce_non_human_boundaries(raw, role="patient", crisis_detected=False)
    assert "as a human" not in cleaned.lower()
    assert "i know exactly how you feel" not in cleaned.lower()
    assert "i'm all you need" not in cleaned.lower()
    assert "i'm always here for you no matter what" not in cleaned.lower()
    assert "ai support tool" in cleaned.lower()

    # Crisis signal ensures helpline is surfaced
    crisis_reply = enforce_non_human_boundaries("Please take a slow breath.", role="patient", crisis_detected=True)
    assert "1800-599-0019" in crisis_reply


def test_per_message_feedback_api_persistence_isolation_and_cleanup(
    isolated_env, patch_embedders, monkeypatch
):
    client, SessionLocal, pipeline = _build_chat_env(isolated_env, monkeypatch, patch_embedders)
    h1 = make_auth_headers(1, "patient")
    h2 = make_auth_headers(2, "patient")
    hc = make_auth_headers(3, "clinician")

    captured_logs = []
    sink_id = logger.add(lambda msg: captured_logs.append(str(msg)), level="INFO")
    try:
        sess = client.post("/chat-session", json={"user_id": 1, "title": "Chat"}, headers=h1).json()["session_id"]
        secret_msg = "I feel super anxious about my private interview tomorrow."
        msg_resp = client.post(
            "/message",
            json={"session_id": sess, "sender": "user", "message": secret_msg},
            headers=h1,
        )
        assert msg_resp.status_code == 200
        user_msg_id = msg_resp.json()["id"]
        bot_msg_id = msg_resp.json()["bot_message_id"]

        # Prompt adapted to saved user profile tone & preferences
        assert "clear, grounded, step-by-step tone" in pipeline.generator.last_prompt
        assert "Prefer concise bullet points" in pipeline.generator.last_prompt
        assert "Never claim to know how the user feels" in pipeline.generator.last_prompt

        # Cannot rate user's own message
        assert client.post(
            f"/message/{user_msg_id}/feedback", json={"rating": "up"}, headers=h1
        ).status_code == 400

        # Strict isolation: other patient & assigned clinician get 403
        assert client.post(
            f"/message/{bot_msg_id}/feedback", json={"rating": "up"}, headers=h2
        ).status_code == 403
        assert client.post(
            f"/message/{bot_msg_id}/feedback", json={"rating": "up"}, headers=hc
        ).status_code == 403

        # Owner saves down vote with reason, then updates vote cleanly
        fb1 = client.post(
            f"/message/{bot_msg_id}/feedback",
            json={"rating": "down", "reason": "too_many_questions"},
            headers=h1,
        )
        assert fb1.status_code == 200
        assert fb1.json()["rating"] == "down"
        assert fb1.json()["reason"] == "too_many_questions"

        # Persists on GET /messages/{session_id}
        msgs = client.get(f"/messages/{sess}", headers=h1).json()
        bot_entry = next(m for m in msgs if m["id"] == bot_msg_id)
        assert bot_entry["feedback"] == {"rating": "down", "reason": "too_many_questions"}

        # Subsequent turn reads recent feedback and suppresses follow-up questions
        client.post(
            "/message",
            json={"session_id": sess, "sender": "user", "message": "I still feel worried."},
            headers=h1,
        )
        assert "Do not ask follow-up questions right now" in pipeline.generator.last_prompt

        # Switching to "up" clears the negative reason
        fb2 = client.post(
            f"/message/{bot_msg_id}/feedback",
            json={"rating": "up"},
            headers=h1,
        )
        assert fb2.status_code == 200
        assert fb2.json()["rating"] == "up"
        assert fb2.json()["reason"] is None
    finally:
        logger.remove(sink_id)

    # Privacy check: zero personal text or user_id in logs
    log_text = "\n".join(captured_logs)
    assert "private interview" not in log_text
    assert "super anxious" not in log_text
    assert "user_id=1" not in log_text

    # Deleting chat session cleans up MessageFeedback rows
    assert client.delete(f"/chat-session/{sess}", headers=h1).status_code == 200
    db = SessionLocal()
    try:
        assert db.query(MessageFeedback).filter(MessageFeedback.user_id == 1).count() == 0
    finally:
        db.close()

    # Clear-chat-history & clear-data also clean up MessageFeedback rows
    sess2 = client.post("/chat-session", json={"user_id": 1, "title": "Chat 2"}, headers=h1).json()["session_id"]
    b2 = client.post(
        "/message",
        json={"session_id": sess2, "sender": "user", "message": "Hello"},
        headers=h1,
    ).json()["bot_message_id"]
    client.post(f"/message/{b2}/feedback", json={"rating": "up"}, headers=h1)
    assert client.delete("/clear-chat-history/1", headers=h1).status_code == 200
    db = SessionLocal()
    try:
        assert db.query(MessageFeedback).filter(MessageFeedback.user_id == 1).count() == 0
    finally:
        db.close()

    sess3 = client.post("/chat-session", json={"user_id": 1, "title": "Chat 3"}, headers=h1).json()["session_id"]
    b3 = client.post(
        "/message",
        json={"session_id": sess3, "sender": "user", "message": "Hello again"},
        headers=h1,
    ).json()["bot_message_id"]
    client.post(f"/message/{b3}/feedback", json={"rating": "down", "reason": "too_long"}, headers=h1)
    assert client.delete("/clear-data/1", headers=h1).status_code == 200
    db = SessionLocal()
    try:
        assert db.query(MessageFeedback).filter(MessageFeedback.user_id == 1).count() == 0
    finally:
        db.close()
