from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.database_session import get_db
from app.models import Attachment, User
from app.routers import chat, journals, moods, settings_routes
from src.api import routes as rag_routes
from src.generation.generator import MockGenerator
from src.pipeline.rag_pipeline import PipelineResult
from tests.unit.conftest import make_auth_headers


def _build_client(TestingSessionLocal):
    app = FastAPI()
    app.include_router(chat.router)
    app.include_router(moods.router)
    app.include_router(journals.router)
    app.include_router(settings_routes.router)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    return TestClient(app)


def test_mood_journal_chat_and_clear_data_offline(monkeypatch, tmp_path, test_db_session):
    session, TestingSessionLocal, _ = test_db_session
    user = User(
        username="alice",
        email="alice@example.com",
        password="hashed-password",
        role="patient",
        is_adult_confirmed=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    headers = make_auth_headers(user.id, user.role)

    mock_gen = MockGenerator()

    class _MockPipeline:
        def query(self, query, role, user_id, top_k=5):
            return PipelineResult(
                response=mock_gen.generate_with_context(query, [], role),
                retrieved_chunks=[],
                latency_ms=1.0,
                role=role,
                user_id=user_id,
            )

    monkeypatch.setattr(rag_routes, "pipeline", _MockPipeline())
    client = _build_client(TestingSessionLocal)

    # Moods + streak
    assert (
        client.post(
            "/mood",
            json={"user_id": user.id, "mood": "calm", "note": "walk"},
            headers=headers,
        ).status_code
        == 200
    )
    mood_list = client.get(f"/moods/{user.id}", headers=headers).json()
    assert len(mood_list) == 1
    assert client.get(f"/streak/{user.id}", headers=headers).json() == {"streak": 1}

    # Journals
    assert (
        client.post(
            "/journal",
            json={"user_id": user.id, "title": "Day 1", "content": "Practiced breathing."},
            headers=headers,
        ).status_code
        == 200
    )
    journal_list = client.get(f"/journals/{user.id}", headers=headers).json()
    assert len(journal_list) == 1

    # Chat session + user message -> bot reply stored
    sess_resp = client.post(
        "/chat-session",
        json={"user_id": user.id, "title": "Check-in"},
        headers=headers,
    )
    session_id = sess_resp.json()["session_id"]

    msg_resp = client.post(
        "/message",
        json={"session_id": session_id, "sender": "user", "message": "I feel anxious."},
        headers=headers,
    )
    assert msg_resp.status_code == 200
    msg_data = msg_resp.json()
    assert "[MOCK PATIENT RESPONSE]" in msg_data["bot_reply"]

    # Non-user message does not trigger RAG
    note_resp = client.post(
        "/message",
        json={"session_id": session_id, "sender": "system", "message": "info"},
        headers=headers,
    )
    assert note_resp.json()["bot_reply"] is None

    msgs = client.get(f"/messages/{session_id}", headers=headers).json()
    assert len(msgs) == 3

    # Attach a temp file and verify clear-data removes it without touching repo uploads
    temp_file = tmp_path / "att.txt"
    temp_file.write_text("temp", encoding="utf-8")
    session.add(
        Attachment(
            message_id=msg_data["id"],
            filename="att.txt",
            file_path=str(temp_file),
            file_type="text/plain",
        )
    )
    session.commit()

    clear_resp = client.delete(f"/clear-data/{user.id}", headers=headers)
    assert clear_resp.status_code == 200
    assert clear_resp.json()["status"] == "completed"
    assert not temp_file.exists()
    assert client.get(f"/moods/{user.id}", headers=headers).json() == []
    assert client.get(f"/journals/{user.id}", headers=headers).json() == []
    assert client.get(f"/chat-sessions/{user.id}", headers=headers).json() == []


def test_message_when_pipeline_not_initialized(monkeypatch, test_db_session):
    session, TestingSessionLocal, _ = test_db_session
    user = User(
        username="bob",
        email="bob@example.com",
        password="hashed-password",
        role="patient",
        is_adult_confirmed=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    headers = make_auth_headers(user.id, user.role)

    monkeypatch.setattr(rag_routes, "pipeline", None)
    client = _build_client(TestingSessionLocal)

    session_id = client.post(
        "/chat-session",
        json={"user_id": user.id, "title": "Init"},
        headers=headers,
    ).json()["session_id"]
    resp = client.post(
        "/message",
        json={"session_id": session_id, "sender": "user", "message": "Hello"},
        headers=headers,
    )
    assert resp.status_code == 200
    assert resp.json()["bot_reply"] is None
    assert resp.json()["error"] == "RAG pipeline not initialized"
