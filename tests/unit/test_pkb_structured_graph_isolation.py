from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.database_session import get_db
from app.models import User, UserProfile
from app.routers import (
    assignments,
    auth,
    chat,
    history,
    journals,
    kb,
    moods,
    onboarding,
    settings_routes,
    suggestions,
)
from src.api import routes as rag_routes
from src.chunking.chunker import Chunk, ParentChildChunker
from src.graph.graph_expander import GraphExpander
from src.graph.graph_manager import GraphManager
from src.graph.graph_store import GraphStore
from src.ingestion.pkb_service import PKBService
from src.retrieval.retriever import PatientRetriever
from src.vectorstore.store import VectorStoreManager


def _build_env(monkeypatch, isolated_env, patch_embedders, TestingSessionLocal):
    graph_dir = str(isolated_env / "graphs")
    monkeypatch.setattr(
        "src.graph.graph_manager.GraphStore",
        lambda name: GraphStore(name, graph_directory=graph_dir),
    )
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
    for r in (
        auth.router,
        assignments.router,
        onboarding.router,
        kb.router,
        journals.router,
        moods.router,
        chat.router,
        history.router,
        suggestions.router,
        settings_routes.router,
        rag_routes.router,
    ):
        app.include_router(r)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    return TestClient(app), pkb, vsm, gm


def test_signup_inline_onboarding_consent_and_structured_graph(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, _, vsm, gm = _build_env(monkeypatch, isolated_env, patch_embedders, TestingSessionLocal)

    # 1. Age < 18 in inline signup onboarding is blocked; zero rows created
    r_minor = client.post(
        "/signup",
        json={
            "username": "teen",
            "email": "teen@example.com",
            "password": "Password123!",
            "role": "patient",
            "is_adult_confirmed": True,
            "onboarding": {"age": 15, "consent_given": True},
        },
    )
    assert r_minor.status_code == 403
    assert session.query(User).filter(User.email == "teen@example.com").first() is None

    # 2. Inline onboarding WITHOUT consent stores zero personal fields, vectors, or graph nodes
    r_no_consent = client.post(
        "/signup",
        json={
            "username": "noconsent",
            "email": "noconsent@example.com",
            "password": "Password123!",
            "role": "patient",
            "is_adult_confirmed": True,
            "onboarding": {
                "age": 29,
                "profession": "Architect",
                "interests": "music, chess",
                "relationship_status": "Married",
                "preferences": "short bullets",
                "preferred_tone": "calm",
                "consent_given": False,
            },
        },
    )
    assert r_no_consent.status_code == 200
    nc_user = r_no_consent.json()["user"]
    assert session.query(UserProfile).filter(UserProfile.user_id == nc_user["id"]).first() is None
    assert vsm.get_user_store(str(nc_user["id"])).index.ntotal == 0
    assert gm.get_patient_graph(str(nc_user["id"])).get_stats()["nodes"] == 0

    # 3. Inline onboarding WITH consent stores typed nodes & edges with required provenance
    r_ok = client.post(
        "/signup",
        json={
            "username": "consented",
            "email": "consented@example.com",
            "password": "Password123!",
            "role": "patient",
            "is_adult_confirmed": True,
            "onboarding": {
                "age": 31,
                "profession": "Engineer",
                "interests": "hiking, painting",
                "relationship_status": "Single",
                "preferences": "short actionable steps",
                "preferred_tone": "empathetic",
                "consent_given": True,
            },
        },
    )
    assert r_ok.status_code == 200
    user = r_ok.json()["user"]
    headers = {"Authorization": f"Bearer {r_ok.json()['access_token']}"}
    uid = str(user["id"])

    graph_resp = client.get(f"/kb/{user['id']}/graph", headers=headers)
    assert graph_resp.status_code == 200
    graph_data = graph_resp.json()
    relations = {e["relation"] for e in graph_data["edges"]}
    assert {
        "has_age",
        "has_profession",
        "has_interest",
        "has_relationship_status",
        "has_preference",
        "prefers_tone",
    }.issubset(relations)

    # Every node and edge must carry user_id, source, timestamp, and confidence
    for node in graph_data["nodes"]:
        assert node["user_id"] == uid
        assert node["source"] == "onboarding"
        assert node["timestamp"]
        assert node["confidence"] == 1.0
    for edge in graph_data["edges"]:
        assert edge["user_id"] == uid
        assert edge["source"] == "onboarding"
        assert edge["timestamp"]
        assert edge["confidence"] == 1.0

    # 4. Edit onboarding replaces old profession/tone nodes cleanly (no stale entries)
    client.put(
        f"/onboarding/{user['id']}",
        json={
            "age": 31,
            "profession": "Teacher",
            "preferred_tone": "practical",
            "is_adult_confirmed": True,
            "consent_given": True,
        },
        headers=headers,
    )
    updated_graph = client.get(f"/kb/{user['id']}/graph", headers=headers).json()
    node_labels = {n["label"] for n in updated_graph["nodes"]}
    assert "Teacher" in node_labels
    assert "practical" in node_labels
    assert "Engineer" not in node_labels
    assert "empathetic" not in node_labels

    # 5. Export returns full JSON without password hash
    export_resp = client.get(f"/kb/{user['id']}/export", headers=headers)
    assert export_resp.status_code == 200
    exported = export_resp.json()
    assert "password" not in exported["user"]
    assert exported["onboarding_profile"]["preferred_tone"] == "practical"
    assert len(exported["graph"]["edges"]) >= 3

    # 6. Edit document title via PATCH /kb/{doc_id}
    docs = client.get(f"/kb/{user['id']}", headers=headers).json()
    assert len(docs) >= 1
    patch_resp = client.patch(
        f"/kb/{docs[0]['id']}",
        json={"title": "Renamed Profile"},
        headers=headers,
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["title"] == "Renamed Profile"


def test_strict_isolation_across_users_and_roles_and_poisoned_stores(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    _, TestingSessionLocal, _ = test_db_session
    client, _, vsm, gm = _build_env(monkeypatch, isolated_env, patch_embedders, TestingSessionLocal)

    def _make_user(username, role):
        r = client.post(
            "/signup",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "Password123!",
                "role": role,
                "is_adult_confirmed": True,
                "onboarding": {
                    "age": 27,
                    "profession": f"{username}_job",
                    "preferred_tone": "calm",
                    "consent_given": True,
                },
            },
        )
        assert r.status_code == 200
        return r.json()["user"], {"Authorization": f"Bearer {r.json()['access_token']}"}

    pat_a, a_hdr = _make_user("pat_a", "patient")
    pat_b, b_hdr = _make_user("pat_b", "patient")
    doc, d_hdr = _make_user("doc_x", "clinician")

    # Even after patient A assigns clinician, private PKB/graph/export/onboarding stay owner-only
    client.post(f"/assignments/{doc['id']}", headers=a_hdr)

    for attacker_hdr in (b_hdr, d_hdr):
        assert client.get(f"/onboarding/{pat_a['id']}", headers=attacker_hdr).status_code == 403
        assert client.get(f"/kb/{pat_a['id']}", headers=attacker_hdr).status_code == 403
        assert client.get(f"/kb/{pat_a['id']}/graph", headers=attacker_hdr).status_code == 403
        assert client.get(f"/kb/{pat_a['id']}/export", headers=attacker_hdr).status_code == 403

    # Patient cannot access clinician private PKB/graph/export
    assert client.get(f"/kb/{doc['id']}", headers=a_hdr).status_code == 403
    assert client.get(f"/kb/{doc['id']}/graph", headers=a_hdr).status_code == 403
    assert client.get(f"/kb/{doc['id']}/export", headers=a_hdr).status_code == 403

    # Defense-in-depth: inject foreign user_id vector into pat_a's FAISS store
    sbert = patch_embedders["sbert"]
    poison_chunk = Chunk(
        text="Patient B secret anxiety note",
        chunk_id="poison_b",
        parent_id="poison_p",
        metadata={"chunk_type": "child", "user_id": str(pat_b["id"]), "source": "poison"},
    )
    vsm.get_user_store(str(pat_a["id"])).add_chunks(
        [poison_chunk], sbert.embed([poison_chunk.text])
    )
    retriever = PatientRetriever(vsm, use_dual_embeddings=False)
    results = retriever.retrieve("secret anxiety note", str(pat_a["id"]), top_k=5)
    assert all(r.chunk.chunk_id != "poison_b" for r in results)

    # Defense-in-depth: inject foreign user_id node into pat_a's graph
    pat_a_graph = gm.get_patient_graph(str(pat_a["id"]))
    pat_a_graph.add_node(
        "depression",
        "depression",
        "disorder",
        document_id="foreign_doc",
        user_id=str(pat_b["id"]),
        source="onboarding",
        timestamp="2026-01-01T00:00:00+00:00",
        confidence=1.0,
    )
    pat_a_graph.add_node(
        "foreign_secret",
        "foreign_secret",
        "general",
        document_id="foreign_doc",
        user_id=str(pat_b["id"]),
        source="onboarding",
        timestamp="2026-01-01T00:00:00+00:00",
        confidence=1.0,
    )
    pat_a_graph.add_edge(
        "depression",
        "foreign_secret",
        "related_to",
        document_id="foreign_doc",
        user_id=str(pat_b["id"]),
        edge_source="onboarding",
        timestamp="2026-01-01T00:00:00+00:00",
        confidence=1.0,
    )
    expanded = GraphExpander().expand([pat_a_graph], ["depression"], request_user_id=str(pat_a["id"]))
    assert "foreign_secret" not in expanded
    assert all(n["user_id"] == str(pat_a["id"]) for n in pat_a_graph.get_structured_data(str(pat_a["id"]))["nodes"])


def test_consent_withdrawal_and_delete_clear_postgres_vectors_and_graph(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, _, vsm, gm = _build_env(monkeypatch, isolated_env, patch_embedders, TestingSessionLocal)

    r = client.post(
        "/signup",
        json={
            "username": "wipe_me",
            "email": "wipe_me@example.com",
            "password": "Password123!",
            "role": "patient",
            "is_adult_confirmed": True,
            "onboarding": {
                "age": 34,
                "profession": "Nurse",
                "interests": "yoga",
                "relationship_status": "Single",
                "preferences": "gentle",
                "preferred_tone": "empathetic",
                "consent_given": True,
            },
        },
    )
    user = r.json()["user"]
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    uid = user["id"]

    assert len(client.get(f"/kb/{uid}/graph", headers=headers).json()["edges"]) >= 5

    # Withdraw consent -> Postgres profile fields cleared AND vectors + graph wiped
    w = client.put(
        f"/onboarding/{uid}",
        json={"is_adult_confirmed": True, "consent_given": False},
        headers=headers,
    )
    assert w.status_code == 200
    profile = session.query(UserProfile).filter(UserProfile.user_id == uid).first()
    assert profile.profession is None
    assert profile.preferred_tone is None
    assert profile.interests is None
    assert client.get(f"/kb/{uid}/graph", headers=headers).json()["nodes"] == []
    assert vsm.get_user_store(str(uid)).index.ntotal == 0

    # Grant again, then DELETE /onboarding/{id} removes profile + structured graph entries
    client.put(
        f"/onboarding/{uid}",
        json={
            "age": 34,
            "profession": "Nurse",
            "preferred_tone": "calm",
            "is_adult_confirmed": True,
            "consent_given": True,
        },
        headers=headers,
    )
    assert len(client.get(f"/kb/{uid}/graph", headers=headers).json()["edges"]) >= 3
    d = client.delete(f"/onboarding/{uid}", headers=headers)
    assert d.status_code == 200
    assert session.query(UserProfile).filter(UserProfile.user_id == uid).first() is None
    assert client.get(f"/kb/{uid}/graph", headers=headers).json()["nodes"] == []
    assert vsm.get_user_store(str(uid)).index.ntotal == 0


def test_five_category_onboarding_graph_excludes_declined_and_exports(
    monkeypatch, isolated_env, patch_embedders, test_db_session
):
    session, TestingSessionLocal, _ = test_db_session
    client, _, vsm, gm = _build_env(monkeypatch, isolated_env, patch_embedders, TestingSessionLocal)

    r = client.post(
        "/signup",
        json={
            "username": "graph5",
            "email": "graph5@example.com",
            "password": "Password123!",
            "role": "patient",
            "is_adult_confirmed": True,
            "onboarding": {
                "age": 26,
                "profession": "Student",
                "relationship_status": "Prefer not to say",
                "preferred_tone": "empathetic",
                "onboarding_data": {
                    "about_you": {"location": "Prefer not to say", "schedule": "Class-based"},
                    "check_in": {
                        "sad": "Often",
                        "anxious": "Almost always",
                        "irregular_sleep": "Prefer not to say",
                        "stress_sources": ["Academics", "Work"],
                        "cope": ["Music", "Journaling"],
                    },
                    "preferences": {
                        "style": "Empathetic conversation",
                        "focus_areas": ["Anxiety", "Sleep"],
                        "mood_tracking": "Daily",
                    },
                },
                "consent_given": True,
            },
        },
    )
    assert r.status_code == 200
    uid = r.json()["user"]["id"]
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

    graph_data = client.get(f"/kb/{uid}/graph", headers=headers).json()
    node_types = {n["entity_type"] for n in graph_data["nodes"]}
    node_labels = {n["label"] for n in graph_data["nodes"]}

    # All 5 prototype categories present
    assert {"life_context", "stressor", "pattern", "coping", "preference"}.issubset(node_types)
    assert "Academics" in node_labels
    assert "Music" in node_labels
    assert "Low mood" in node_labels
    assert "Frequent worry" in node_labels
    # Declined answers excluded from graph
    assert "Prefer not to say" not in node_labels
    assert "Irregular sleep" not in node_labels

    # Confidence scores: 1.0 for direct answers, 0.8 for derived check-in patterns
    for n in graph_data["nodes"]:
        assert n["user_id"] == str(uid)
        assert n["source"] == "onboarding"
        assert n["timestamp"]
        if n["entity_type"] == "pattern":
            assert n["confidence"] == 0.8
        else:
            assert n["confidence"] == 1.0

    # Export includes onboarding_data and excludes password
    exp = client.get(f"/kb/{uid}/export", headers=headers).json()
    assert "password" not in exp["user"]
    assert exp["onboarding_profile"]["onboarding_data"]["check_in"]["stress_sources"] == ["Academics", "Work"]

    # Withdrawing consent clears onboarding_json + removes all graph nodes and vectors
    client.put(
        f"/onboarding/{uid}",
        json={"is_adult_confirmed": True, "consent_given": False},
        headers=headers,
    )
    profile = session.query(UserProfile).filter(UserProfile.user_id == uid).first()
    assert profile.onboarding_json is None
    assert client.get(f"/kb/{uid}/graph", headers=headers).json()["nodes"] == []
    assert vsm.get_user_store(str(uid)).index.ntotal == 0

