import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.database_session import get_db
from app.models import PersonalDocument, User
from app.routers import (
    assignments,
    auth,
    history,
    journals,
    kb,
    onboarding,
    settings_routes,
    suggestions,
)
from src.api import routes as rag_routes
from src.chunking.chunker import ParentChildChunker
from src.graph.graph_manager import GraphManager
from src.graph.graph_store import GraphStore
from src.ingestion.pkb_service import PKBService
from tests.unit.conftest import make_auth_headers


def _build_app_and_pipeline(monkeypatch, isolated_env, patch_embedders, TestingSessionLocal):
    graph_dir = str(isolated_env / "graphs")
    monkeypatch.setattr(
        "src.graph.graph_manager.GraphStore",
        lambda name: GraphStore(name, graph_directory=graph_dir),
    )

    from src.vectorstore.store import VectorStoreManager

    vsm = VectorStoreManager(index_path=str(isolated_env / "indexes"))
    gm = GraphManager()
    pkb = PKBService(
        vector_store_manager=vsm,
        graph_manager=gm,
        chunker=ParentChildChunker(),
        sbert_embedder=patch_embedders["sbert"],
        medcpt_embedder=patch_embedders["medcpt"],
        base_dir=isolated_env / "pkb",
    )

    class _FakePipeline:
        def get_pkb_service(self):
            return pkb

        def get_stats(self):
            return {"indexes_built": True}

    monkeypatch.setattr(rag_routes, "pipeline", _FakePipeline())

    app = FastAPI()
    for router in (
        auth.router,
        assignments.router,
        onboarding.router,
        kb.router,
        journals.router,
        settings_routes.router,
        history.router,
        suggestions.router,
        rag_routes.router,
    ):
        app.include_router(router)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    return TestClient(app), pkb, vsm, gm


def _signup_and_headers(client, username, email, role="patient"):
    resp = client.post(
        "/signup",
        json={
            "username": username,
            "email": email,
            "password": "StrongPassword123!",
            "role": role,
            "is_adult_confirmed": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert "password" not in data["user"]
    return data["user"], {"Authorization": f"Bearer {data['access_token']}"}


def test_under_18_blocked_on_signup_and_onboarding(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, pkb, vsm, _ = _build_app_and_pipeline(
        monkeypatch, isolated_env, patch_embedders, TestingSessionLocal
    )

    # Signup without 18+ confirmation is blocked and stores nothing
    resp_minor = client.post(
        "/signup",
        json={
            "username": "minor_user",
            "email": "minor@example.com",
            "password": "StrongPassword123!",
            "role": "patient",
            "is_adult_confirmed": False,
        },
    )
    assert resp_minor.status_code == 403
    assert "18" in resp_minor.json()["detail"]
    assert session.query(User).filter(User.email == "minor@example.com").first() is None

    # Adult user supplying age < 18 in onboarding is blocked and not indexed
    user, headers = _signup_and_headers(client, "adult1", "adult1@example.com")
    resp_age = client.put(
        f"/onboarding/{user['id']}",
        json={
            "age": 16,
            "profession": "student",
            "is_adult_confirmed": True,
            "consent_given": True,
        },
        headers=headers,
    )
    assert resp_age.status_code == 403
    assert vsm.get_user_store(str(user["id"])).index.ntotal == 0


def test_consent_gates_journals_uploads_and_withdrawal_removes_all(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, pkb, vsm, gm = _build_app_and_pipeline(
        monkeypatch, isolated_env, patch_embedders, TestingSessionLocal
    )

    user, headers = _signup_and_headers(client, "pat_consent", "pat_consent@example.com")
    uid = user["id"]

    # 1. Without consent: journal and upload are saved, NOT indexed
    j_resp = client.post(
        "/journal",
        json={
            "user_id": uid,
            "title": "Anxiety note",
            "content": "Feeling anxiety and insomnia today.",
        },
        headers=headers,
    )
    assert j_resp.status_code == 200
    assert j_resp.json()["index_status"] == "pending_consent"

    u_resp = client.post(
        f"/kb/upload/{uid}",
        files={"file": ("notes.txt", b"CBT coping notes for depression.", "text/plain")},
        headers=headers,
    )
    assert u_resp.status_code == 200
    assert u_resp.json()["index_status"] == "pending_consent"
    assert u_resp.json()["share_with_clinician"] is False

    assert vsm.get_user_store(str(uid)).index.ntotal == 0
    assert gm.get_patient_graph(str(uid)).get_stats()["nodes"] == 0

    # 2. Grant explicit consent -> profile, journal, and upload ALL get indexed
    onb_resp = client.put(
        f"/onboarding/{uid}",
        json={
            "age": 28,
            "profession": "Engineer",
            "interests": "Hiking, reading",
            "relationship_status": "Single",
            "preferences": "Calm and concise replies",
            "is_adult_confirmed": True,
            "consent_given": True,
            "share_with_clinician": False,
        },
        headers=headers,
    )
    assert onb_resp.status_code == 200
    assert onb_resp.json()["consent_given"] is True
    assert onb_resp.json()["share_with_clinician"] is False
    assert onb_resp.json()["indexed"] is True
    assert vsm.get_user_store(str(uid)).index.ntotal >= 3
    assert gm.get_patient_graph(str(uid)).get_stats()["nodes"] >= 1

    # 3. Withdraw consent -> ALL vectors and graph entries removed
    withdraw_resp = client.put(
        f"/onboarding/{uid}",
        json={
            "age": 28,
            "is_adult_confirmed": True,
            "consent_given": False,
            "share_with_clinician": False,
        },
        headers=headers,
    )
    assert withdraw_resp.status_code == 200
    assert withdraw_resp.json()["consent_given"] is False
    assert vsm.get_user_store(str(uid)).index.ntotal == 0
    assert gm.get_patient_graph(str(uid)).get_stats()["nodes"] == 0

    docs = client.get(f"/kb/{uid}", headers=headers).json()
    assert all(d["index_status"] == "pending_consent" for d in docs)


def test_clinician_sees_shared_items_only_for_assigned_patients(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, _, _, _ = _build_app_and_pipeline(
        monkeypatch, isolated_env, patch_embedders, TestingSessionLocal
    )

    patient, p_headers = _signup_and_headers(client, "pat1", "pat1@example.com", "patient")
    other_patient, op_headers = _signup_and_headers(client, "pat2", "pat2@example.com", "patient")
    clinician, c_headers = _signup_and_headers(client, "doc1", "doc1@example.com", "clinician")

    # Unauthenticated access rejected
    assert client.get("/patients").status_code == 401
    assert client.get(f"/kb/{patient['id']}/shared").status_code == 401

    # Upload two docs: keep doc1 private (default), share doc2 explicitly
    d1 = client.post(
        f"/kb/upload/{patient['id']}",
        files={"file": ("private.txt", b"Private note.", "text/plain")},
        headers=p_headers,
    ).json()
    d2 = client.post(
        f"/kb/upload/{patient['id']}",
        files={"file": ("shared.txt", b"Shared note.", "text/plain")},
        headers=p_headers,
    ).json()
    assert d1["share_with_clinician"] is False
    assert d2["share_with_clinician"] is False

    client.patch(
        f"/kb/{d2['id']}/sharing",
        json={"share_with_clinician": True},
        headers=p_headers,
    )

    # Save consented onboarding profile, initially NOT shared
    client.put(
        f"/onboarding/{patient['id']}",
        json={
            "age": 30,
            "profession": "Designer",
            "is_adult_confirmed": True,
            "consent_given": True,
            "share_with_clinician": False,
        },
        headers=p_headers,
    )

    # Unassigned clinician is BLOCKED (403) and GET /patients is empty
    assert client.get("/patients", headers=c_headers).json() == []
    assert client.get(f"/kb/{patient['id']}/shared", headers=c_headers).status_code == 403
    assert client.get(f"/history/{patient['id']}", headers=c_headers).status_code == 403

    # Patient assigns clinician
    assert client.post(f"/assignments/{clinician['id']}", headers=p_headers).status_code == 200

    # Clinician sees only assigned patient (without password hash)
    patients_list = client.get("/patients", headers=c_headers).json()
    assert len(patients_list) == 1
    assert patients_list[0]["id"] == patient["id"]
    assert "password" not in patients_list[0]

    # Clinician sees ONLY explicitly shared doc, and NOT unshared profile
    shared = client.get(f"/kb/{patient['id']}/shared", headers=c_headers).json()
    assert [d["id"] for d in shared["documents"]] == [d2["id"]]
    assert shared["profile"] is None

    # Other patient remains inaccessible
    assert client.get(f"/kb/{other_patient['id']}/shared", headers=c_headers).status_code == 403

    # Revoking access immediately blocks clinician again
    assert client.delete(f"/assignments/{clinician['id']}", headers=p_headers).status_code == 200
    assert client.get(f"/kb/{patient['id']}/shared", headers=c_headers).status_code == 403


def test_partial_failure_deletion_reports_and_retries_safely(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, pkb, vsm, gm = _build_app_and_pipeline(
        monkeypatch, isolated_env, patch_embedders, TestingSessionLocal
    )

    user, headers = _signup_and_headers(client, "del_user", "del_user@example.com")
    other, o_headers = _signup_and_headers(client, "keep_user", "keep_user@example.com")
    uid = user["id"]

    client.put(
        f"/onboarding/{uid}",
        json={"age": 25, "profession": "Teacher", "is_adult_confirmed": True, "consent_given": True},
        headers=headers,
    )
    up = client.post(
        f"/kb/upload/{uid}",
        files={"file": ("mine.txt", b"Sensitive depression journal text.", "text/plain")},
        headers=headers,
    ).json()
    other_up = client.post(
        f"/kb/upload/{other['id']}",
        files={"file": ("other.txt", b"Keep this document.", "text/plain")},
        headers=o_headers,
    ).json()

    saved_path = Path(
        session.query(PersonalDocument).filter(PersonalDocument.id == up["id"]).first().file_path
    )
    assert saved_path.exists()

    # Simulate partial failure on FAISS store deletion
    real_delete_user_store = vsm.delete_user_store

    def _boom(user_id):
        raise OSError("simulated disk lock")

    monkeypatch.setattr(vsm, "delete_user_store", _boom)

    first_del = client.delete(f"/clear-data/{uid}", headers=headers)
    assert first_del.status_code == 207
    body = first_del.json()
    assert body["status"] == "partial_failure"
    assert body["retryable"] is True
    assert "faiss_store" in body["failed"]
    # DB rows kept intact so retry is safe
    assert session.query(PersonalDocument).filter(PersonalDocument.user_id == uid).count() >= 1

    # Now restore FAISS delete and retry -> completes cleanly
    monkeypatch.setattr(vsm, "delete_user_store", real_delete_user_store)
    retry_del = client.delete(f"/clear-data/{uid}", headers=headers)
    assert retry_del.status_code == 200
    assert retry_del.json()["status"] == "completed"
    assert retry_del.json()["retryable"] is False

    assert not saved_path.exists()
    assert session.query(PersonalDocument).filter(PersonalDocument.user_id == uid).count() == 0
    assert vsm.get_user_store(str(uid)).index.ntotal == 0
    assert gm.get_patient_graph(str(uid)).get_stats()["nodes"] == 0

    # Other user's data is completely untouched
    other_docs = client.get(f"/kb/{other['id']}", headers=o_headers).json()
    assert [d["id"] for d in other_docs] == [other_up["id"]]


def test_feedback_logs_contain_no_personal_text(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    _, TestingSessionLocal, _ = test_db_session
    client, _, _, _ = _build_app_and_pipeline(
        monkeypatch, isolated_env, patch_embedders, TestingSessionLocal
    )

    user, headers = _signup_and_headers(client, "fb_user", "fb_user@example.com")
    secret_query = "VERY_PRIVATE_SYMPTOM_TEXT_12345"
    secret_answer = "VERY_PRIVATE_BOT_ANSWER_67890"

    resp = client.post(
        "/api/feedback",
        json={
            "query": secret_query,
            "answer": secret_answer,
            "rating": 4,
            "role": "patient",
            "user_id": str(user["id"]),
        },
        headers=headers,
    )
    assert resp.status_code == 200

    log_path = isolated_env / "logs" / "feedback.jsonl"
    raw = log_path.read_text(encoding="utf-8")
    assert secret_query not in raw
    assert secret_answer not in raw
    record = json.loads(raw.strip())
    assert "query" not in record
    assert "answer" not in record
    assert "user_id" not in record
    assert record["rating"] == 4
