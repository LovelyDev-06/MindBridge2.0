from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database_session import get_db
from app.models import (
    Base,
    ChatSession,
    ClinicianPatientAssignment,
    ConversationSummary,
    MemoryItem,
    MemoryPreference,
    Message,
    Mood,
    User,
)
from app.routers import chat, journals, kb, memory, moods, onboarding, settings_routes
from src.api import routes as rag_routes
from src.chunking.chunker import Chunk
from src.generation.generator import assemble_labeled_context
from src.graph.graph_store import GraphStore
from src.memory.memory_manager import MemoryManager
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_processing.models import ProcessedQuery
from src.vectorstore.store import VectorStoreManager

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


def _build_env(tmp_path, monkeypatch, fake_embedders):
    db_path = tmp_path / "memory_test.db"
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
    app.include_router(journals.router)
    app.include_router(moods.router)
    app.include_router(memory.router)
    app.include_router(kb.router)
    app.include_router(settings_routes.router)
    app.include_router(onboarding.router)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Seed users: patient 1, patient 2, clinician 3 (assigned to patient 1)
    db = TestingSession()
    p1 = User(id=1, username="p1", email="p1@example.com", password="h", role="patient", is_adult_confirmed=True)
    p2 = User(id=2, username="p2", email="p2@example.com", password="h", role="patient", is_adult_confirmed=True)
    c1 = User(id=3, username="c1", email="c1@example.com", password="h", role="clinician", is_adult_confirmed=True)
    db.add_all([p1, p2, c1])
    db.add(ClinicianPatientAssignment(clinician_id=3, patient_id=1, active=True))
    db.commit()
    db.close()

    return TestClient(app), TestingSession, pipeline


def test_extraction_conversation_journal_mood_and_inferred_flags(
    isolated_env, patch_embedders, monkeypatch
):
    client, SessionLocal, pipeline = _build_env(isolated_env, monkeypatch, patch_embedders)
    headers = make_auth_headers(1, "patient")

    # Conversation extraction -> explicit fact + event + recurring concern (inferred) + summary (inferred)
    sess = client.post(
        "/chat-session",
        json={"user_id": 1, "title": "Check-in"},
        headers=headers,
    ).json()["session_id"]
    resp = client.post(
        "/message",
        json={
            "session_id": sess,
            "sender": "user",
            "message": "I lost my job last week and I feel overwhelmed with anxiety.",
        },
        headers=headers,
    )
    assert resp.status_code == 200

    # Journal extraction
    jresp = client.post(
        "/journal",
        json={
            "user_id": 1,
            "title": "Sleep note",
            "content": "I can't sleep well lately because of upcoming exams.",
        },
        headers=headers,
    )
    assert jresp.status_code == 200

    # Mood extraction over time (3 low check-ins -> inferred mood trend)
    for mval in ("sad", "anxious", "stressed"):
        mr = client.post(
            "/mood",
            json={"user_id": 1, "mood": mval, "note": ""},
            headers=headers,
        )
        assert mr.status_code == 200

    listed = client.get("/memory/1", headers=headers).json()
    mems = listed["memories"]
    summaries = listed["summaries"]

    assert len(summaries) == 1
    assert summaries[0]["is_inferred"] is True

    by_topic = {m["topic_key"]: m for m in mems}
    assert by_topic["job_status"]["is_inferred"] is False
    assert by_topic["job_status"]["source"] == "chat"
    assert 0.0 < by_topic["job_status"]["confidence"] <= 1.0
    assert by_topic["job_status"]["event_at"]

    assert by_topic["event_job_change"]["memory_type"] == "significant_event"
    assert by_topic["concern_anxiety"]["is_inferred"] is True
    assert by_topic["sleep_quality"]["source"] == "journal"
    assert by_topic["mood_trend"]["is_inferred"] is True
    assert "mostly low" in by_topic["mood_trend"]["content"].lower()


def test_contradictory_memory_supersedes_old_and_keeps_history(
    isolated_env, patch_embedders, monkeypatch
):
    client, SessionLocal, pipeline = _build_env(isolated_env, monkeypatch, patch_embedders)
    headers = make_auth_headers(1, "patient")

    sess = client.post("/chat-session", json={"user_id": 1, "title": "Work"}, headers=headers).json()["session_id"]

    # Old fact
    client.post(
        "/message",
        json={"session_id": sess, "sender": "user", "message": "I lost my job yesterday."},
        headers=headers,
    )
    # Contradicting new fact on same topic_key=job_status
    client.post(
        "/message",
        json={"session_id": sess, "sender": "user", "message": "I got a new job today!"},
        headers=headers,
    )

    active = client.get("/memory/1", headers=headers).json()["memories"]
    active_job = [m for m in active if m["topic_key"] == "job_status"]
    assert len(active_job) == 1
    assert "new job" in active_job[0]["content"].lower()
    assert active_job[0]["status"] == "active"

    # Full history preserves superseded entry with bidirectional links
    history = client.get(f"/memory/1/{active_job[0]['id']}/history", headers=headers).json()
    assert len(history) == 2
    old_item, new_item = history[0], history[1]
    assert old_item["status"] == "superseded"
    assert "lost my job" in old_item["content"].lower()
    assert old_item["superseded_by_id"] == new_item["id"]
    assert new_item["supersedes_id"] == old_item["id"]

    # Old superseded embedding must NOT be retrieved from FAISS
    db = SessionLocal()
    try:
        mm = pipeline.get_memory_manager()
        hits = mm.retrieve_memories(db, "my new job", user_id=1, role="patient", top_k=5)
        # Old superseded memory item & embedding must NOT be retrieved from FAISS
        store = pipeline.vector_store_manager.get_store("memory_1_private", dimension=384)
        assert all(
            r.metadata.get("memory_key") != old_item["memory_key"]
            for r in store.records.values()
        )
        mem_hits = [
            h for h in hits if h.chunk.metadata.get("memory_type") != "conversation_summary"
        ]
        hit_texts = " ".join(h.chunk.text.lower() for h in mem_hits)
        assert "new job" in hit_texts
        assert "lost my job" not in hit_texts
    finally:
        db.close()


def test_outdated_vs_recent_and_importance_ranking(
    isolated_env, patch_embedders, monkeypatch
):
    _, SessionLocal, pipeline = _build_env(isolated_env, monkeypatch, patch_embedders)
    mm = pipeline.get_memory_manager()
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)

    db = SessionLocal()
    try:
        # Identical relevance & importance: recent memory must outrank outdated (90 days old)
        old_mem = mm.upsert_memory(
            db, 1, "patient", "conversation_fact", "sleep_old",
            "My sleep routine improved with chamomile tea.", "chat",
            is_inferred=False, confidence=0.9, importance=0.5,
            event_at=now - timedelta(days=90), supersede_topic=False,
        )
        new_mem = mm.upsert_memory(
            db, 1, "patient", "conversation_fact", "sleep_new",
            "My sleep routine improved with chamomile tea lately.", "chat",
            is_inferred=False, confidence=0.9, importance=0.5,
            event_at=now - timedelta(days=1), supersede_topic=False,
        )
        db.commit()

        ranked = mm.retrieve_memories(
            db, "sleep routine chamomile tea", user_id=1, role="patient", top_k=2, now=now
        )
        assert [r.chunk.chunk_id for r in ranked] == [new_mem.memory_key, old_mem.memory_key]

        # Same timestamp & relevance: high-importance significant event outranks minor note
        minor = mm.upsert_memory(
            db, 1, "patient", "journal_memory", "minor_work",
            "Work meeting happened on Monday morning.", "journal",
            is_inferred=False, confidence=0.9, importance=0.2,
            event_at=now, supersede_topic=False,
        )
        major = mm.upsert_memory(
            db, 1, "patient", "significant_event", "major_work",
            "Work meeting brought a major promotion decision.", "journal",
            is_inferred=False, confidence=0.9, importance=0.95,
            event_at=now, supersede_topic=False,
        )
        db.commit()

        ranked_imp = mm.retrieve_memories(
            db, "work meeting", user_id=1, role="patient", top_k=2, now=now
        )
        assert [r.chunk.chunk_id for r in ranked_imp] == [major.memory_key, minor.memory_key]
    finally:
        db.close()


def test_irrelevant_memories_excluded_and_prompt_labels_inferred_vs_fact(
    isolated_env, patch_embedders, monkeypatch
):
    _, SessionLocal, pipeline = _build_env(isolated_env, monkeypatch, patch_embedders)
    mm = pipeline.get_memory_manager()

    db = SessionLocal()
    try:
        mm.upsert_memory(
            db, 1, "patient", "conversation_fact", "job_status",
            "I got a new job as a graphic designer.", "chat",
            is_inferred=False, confidence=0.9, importance=0.85,
        )
        mm.upsert_memory(
            db, 1, "patient", "mood_pattern", "mood_trend",
            "Recent mood trend appears mostly low after work stress.", "mood",
            is_inferred=True, confidence=0.72, importance=0.75,
        )
        db.commit()

        # Unrelated query -> zero memories returned
        unrel = mm.retrieve_memories(
            db, "What are the DSM-5 diagnostic criteria for schizophrenia?",
            user_id=1, role="patient", top_k=5,
        )
        assert unrel == []

        # Relevant query -> separate labels for Fact vs Inferred inside [PERSONAL CONTEXT]
        rel = mm.retrieve_memories(
            db, "mood trend work stress and new job graphic designer", user_id=1, role="patient", top_k=5
        )
        assert len(rel) >= 1
        ctx = assemble_labeled_context(rel)
        assert "[PERSONAL CONTEXT]" in ctx
        assert "| Fact" in ctx
        assert "| Inferred" in ctx
    finally:
        db.close()


def test_user_controls_edit_disable_delete_partial_failure_and_isolation(
    isolated_env, patch_embedders, monkeypatch
):
    client, SessionLocal, pipeline = _build_env(isolated_env, monkeypatch, patch_embedders)
    h1 = make_auth_headers(1, "patient")
    h2 = make_auth_headers(2, "patient")
    hc = make_auth_headers(3, "clinician")

    sess = client.post("/chat-session", json={"user_id": 1, "title": "Main"}, headers=h1).json()["session_id"]
    client.post(
        "/message",
        json={"session_id": sess, "sender": "user", "message": "I feel very anxious about exams."},
        headers=h1,
    )

    mems = client.get("/memory/1", headers=h1).json()["memories"]
    inferred_item = next(m for m in mems if m["is_inferred"])

    # Edit/correct turns inferred -> fact (confidence 1.0, source user_edit) and keeps history
    patched = client.patch(
        f"/memory/{inferred_item['id']}",
        json={"content": "I am calm and prepared for my exams."},
        headers=h1,
    )
    assert patched.status_code == 200
    edited = patched.json()
    assert edited["is_inferred"] is False
    assert edited["confidence"] == 1.0
    assert edited["source"] == "user_edit"
    assert edited["supersedes_id"] == inferred_item["id"]

    # Strict isolation: other patient AND assigned clinician get 403
    assert client.get("/memory/1", headers=h2).status_code == 403
    assert client.get("/memory/1", headers=hc).status_code == 403
    assert client.put("/memory/1/settings", json={"memory_enabled": False}, headers=h2).status_code == 403
    assert client.patch(f"/memory/{edited['id']}", json={"content": "hacked"}, headers=hc).status_code == 403
    assert client.delete(f"/memory/item/{edited['id']}", headers=h2).status_code == 403
    assert client.delete("/memory/1", headers=h2).status_code == 403

    # Export includes memories and summaries for owner
    export = client.get("/kb/1/export", headers=h1).json()
    assert len(export["memories"]) >= 1
    assert len(export["conversation_summaries"]) == 1

    # Disable memory stops extraction & retrieval
    off = client.put("/memory/1/settings", json={"memory_enabled": False}, headers=h1)
    assert off.status_code == 200 and off.json()["memory_enabled"] is False

    before_count = len(client.get("/memory/1?include_history=true", headers=h1).json()["memories"])
    client.post(
        "/message",
        json={"session_id": sess, "sender": "user", "message": "I moved to Boston today."},
        headers=h1,
    )
    after_count = len(client.get("/memory/1?include_history=true", headers=h1).json()["memories"])
    assert after_count == before_count

    db = SessionLocal()
    try:
        assert pipeline.get_memory_manager().retrieve_memories(db, "exams calm", 1, "patient") == []
    finally:
        db.close()

    # Delete single memory removes DB row + FAISS vector
    del_resp = client.delete(f"/memory/item/{edited['id']}", headers=h1)
    assert del_resp.status_code == 200
    store = pipeline.vector_store_manager.get_store("memory_1_private", dimension=384)
    assert all(r.metadata.get("memory_key") != edited["memory_key"] for r in store.records.values())

    # Delete single summary removes DB row + FAISS vector
    summ_id = client.get("/memory/1", headers=h1).json()["summaries"][0]["id"]
    summ_key = client.get("/memory/1", headers=h1).json()["summaries"][0]["summary_key"]
    assert client.delete(f"/memory/summary/{summ_id}", headers=h1).status_code == 200
    assert all(r.metadata.get("memory_key") != summ_key for r in store.records.values())

    # Re-enable and verify partial failure keeps DB rows for safe retry on DELETE /memory/{user_id}
    client.put("/memory/1/settings", json={"memory_enabled": True}, headers=h1)
    mm = pipeline.get_memory_manager()
    real_purge = mm.purge_user_memory_store
    monkeypatch.setattr(
        mm,
        "purge_user_memory_store",
        lambda uid, role: {"completed": [], "failed": {"memory_store": "RuntimeError"}, "ok": False},
    )
    pf = client.delete("/memory/1", headers=h1)
    assert pf.status_code == 207
    assert pf.json()["status"] == "partial_failure"
    assert len(client.get("/memory/1?include_history=true", headers=h1).json()["memories"]) >= 1

    # Retry succeeds and clears DB + store
    monkeypatch.setattr(mm, "purge_user_memory_store", real_purge)
    ok = client.delete("/memory/1", headers=h1)
    assert ok.status_code == 200
    assert client.get("/memory/1?include_history=true", headers=h1).json()["memories"] == []
    assert client.get("/memory/1", headers=h1).json()["summaries"] == []


def test_clear_all_data_and_clear_chat_history_remove_memories_and_summaries(
    isolated_env, patch_embedders, monkeypatch
):
    client, SessionLocal, pipeline = _build_env(isolated_env, monkeypatch, patch_embedders)
    h1 = make_auth_headers(1, "patient")

    sess = client.post("/chat-session", json={"user_id": 1, "title": "S1"}, headers=h1).json()["session_id"]
    client.post(
        "/message",
        json={"session_id": sess, "sender": "user", "message": "I got a new job and I feel hopeful."},
        headers=h1,
    )
    assert len(client.get("/memory/1", headers=h1).json()["summaries"]) == 1

    # clear-chat-history removes summaries + summary embeddings
    cch = client.delete("/clear-chat-history/1", headers=h1)
    assert cch.status_code == 200
    assert client.get("/memory/1", headers=h1).json()["summaries"] == []
    store = pipeline.vector_store_manager.get_store("memory_1_private", dimension=384)
    assert all(r.metadata.get("source") != "conversation_summary" for r in store.records.values())

    # clear-data removes remaining memories, preferences, and memory store
    cad = client.delete("/clear-data/1", headers=h1)
    assert cad.status_code == 200
    assert client.get("/memory/1?include_history=true", headers=h1).json()["memories"] == []
    db = SessionLocal()
    try:
        assert db.query(MemoryItem).filter(MemoryItem.user_id == 1).count() == 0
        assert db.query(ConversationSummary).filter(ConversationSummary.user_id == 1).count() == 0
        assert db.query(MemoryPreference).filter(MemoryPreference.user_id == 1).count() == 0
    finally:
        db.close()


def test_memory_extraction_logs_contain_no_sensitive_text(
    isolated_env, patch_embedders, monkeypatch
):
    client, _, _ = _build_env(isolated_env, monkeypatch, patch_embedders)
    h1 = make_auth_headers(1, "patient")

    secret_msg = "I lost my job because of a terrible conflict with my manager."
    captured = []
    sink_id = logger.add(lambda msg: captured.append(str(msg)), level="INFO")
    try:
        sess = client.post("/chat-session", json={"user_id": 1, "title": "Private"}, headers=h1).json()["session_id"]
        client.post(
            "/message",
            json={"session_id": sess, "sender": "user", "message": secret_msg},
            headers=h1,
        )
        client.post(
            "/journal",
            json={"user_id": 1, "title": "SecretTitle", "content": "I can't sleep after the breakup."},
            headers=h1,
        )
    finally:
        logger.remove(sink_id)

    log_text = "\n".join(captured)
    assert "terrible conflict" not in log_text
    assert "lost my job" not in log_text
    assert "SecretTitle" not in log_text
    assert "breakup" not in log_text
    assert "user_id=1" not in log_text
