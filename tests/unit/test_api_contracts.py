import importlib
import sys

import pytest
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from src.api import routes as rag_routes
from src.api.schemas import HealthResponse


def test_health_response_schema_matches_route():
    model = HealthResponse(status="ok", pipeline_ready=True)
    assert model.status == "ok"
    assert model.pipeline_ready is True


def test_health_endpoint_initializing_and_ready(monkeypatch):
    app = FastAPI()
    app.include_router(rag_routes.router)
    monkeypatch.setattr(rag_routes, "pipeline", None)

    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "initializing", "pipeline_ready": False}

    class _FakePipeline:
        def get_stats(self):
            return {"indexes_built": True}

    monkeypatch.setattr(rag_routes, "pipeline", _FakePipeline())
    resp_ready = client.get("/api/health")
    assert resp_ready.status_code == 200
    assert resp_ready.json() == {"status": "ok", "pipeline_ready": True}


def test_database_url_missing_raises_runtime_error(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delitem(sys.modules, "app.database", raising=False)

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        importlib.import_module("app.database")


def test_upload_static_mount_matches_upload_folder(monkeypatch, tmp_path, test_db_session):
    # Switch into tmp_path BEFORE importing upload/main so no real ./uploads folder is created.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "app.routers.upload", raising=False)
    monkeypatch.delitem(sys.modules, "src.api.main", raising=False)

    from app.database_session import get_db
    from app.routers import upload as upload_router

    api_main = importlib.import_module("src.api.main")

    # Verify the mounted static directory matches upload_router.UPLOAD_FOLDER.
    uploads_route = next(r for r in api_main.app.routes if getattr(r, "path", None) == "/uploads")
    assert isinstance(uploads_route.app, StaticFiles)
    assert str(uploads_route.app.directory).replace("\\", "/").endswith(
        upload_router.UPLOAD_FOLDER.replace("\\", "/")
    )
    assert upload_router.UPLOAD_FOLDER == "uploads"

    # Exercise upload -> static GET -> delete entirely inside tmp_path.
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(upload_router, "UPLOAD_FOLDER", str(upload_dir))

    session, TestingSessionLocal, _ = test_db_session
    from app.models import User
    from tests.unit.conftest import make_auth_headers

    user = User(
        username="uploader",
        email="uploader@example.com",
        password="hashed-password",
        role="patient",
        is_adult_confirmed=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    headers = make_auth_headers(user.id, user.role)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    api_main.app.dependency_overrides[get_db] = _override_get_db
    try:
        client = TestClient(api_main.app)
        payload = b"offline test attachment content"
        up_resp = client.post(
            "/upload",
            files={"file": ("note.txt", payload, "text/plain")},
            headers=headers,
        )
        assert up_resp.status_code == 200
        data = up_resp.json()
        assert data["filename"] == "note.txt"
        saved_name = data["file_path"].replace("\\", "/").split("/")[-1]
        assert (upload_dir / saved_name).exists()

        serve_resp = client.get(f"/uploads/{saved_name}")
        assert serve_resp.status_code == 200
        assert serve_resp.content == payload

        del_resp = client.delete(f"/attachment/{data['id']}", headers=headers)
        assert del_resp.status_code == 200
        assert not (upload_dir / saved_name).exists()
    finally:
        api_main.app.dependency_overrides.clear()
