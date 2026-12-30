import hashlib
import os
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure DATABASE_URL points to an isolated temporary SQLite database before any
# app module is imported. Cleaned up in pytest_sessionfinish.
_TEST_TMP_ROOT = Path(tempfile.mkdtemp(prefix="mindbridge_pytest_"))
_TEST_DB_PATH = _TEST_TMP_ROOT / "test_mindbridge.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH.as_posix()}"
os.environ["JWT_SECRET_KEY"] = secrets.token_hex(32)


def make_auth_headers(user_id: int, role: str) -> Dict[str, str]:
    from app.security import create_access_token

    token = create_access_token(user_id=user_id, role=role)
    return {"Authorization": f"Bearer {token}"}


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_TMP_ROOT, ignore_errors=True)


import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _deterministic_vector(text: str, dim: int) -> np.ndarray:
    """Create a deterministic, L2-normalized hashed bag-of-tokens vector offline.

    Texts sharing tokens achieve positive cosine similarity while unrelated
    texts remain near orthogonal, matching real embedder relevance gating.
    """
    tokens = _TOKEN_RE.findall((text or "").lower())
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(f"{dim}:{tok}".encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


class FakeEmbedder:
    """Deterministic offline stand-in for SBERTEmbedder (384) and MedCPTEmbedder (768)."""

    def __init__(self, dimension: int, name: str):
        self.dimension = dimension
        self.name = name

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([_deterministic_vector(t, self.dimension) for t in texts]).astype(
            np.float32
        )

    def embed_query(self, query: str) -> np.ndarray:
        return _deterministic_vector(query, self.dimension)


@pytest.fixture
def fake_embedders() -> Dict[str, FakeEmbedder]:
    return {
        "sbert": FakeEmbedder(384, "sbert"),
        "medcpt": FakeEmbedder(768, "medcpt"),
    }


@pytest.fixture
def patch_embedders(monkeypatch, fake_embedders):
    import src.embeddings.embedder as embedder_mod
    import src.pipeline.rag_pipeline as pipeline_mod
    import src.retrieval.retriever as retriever_mod

    def _fake_get_embedder(name: str):
        if name not in fake_embedders:
            raise ValueError(f"Unknown embedder: {name}")
        return fake_embedders[name]

    monkeypatch.setattr(embedder_mod, "_EMBEDDER_CACHE", dict(fake_embedders))
    monkeypatch.setattr(embedder_mod, "get_embedder", _fake_get_embedder)
    monkeypatch.setattr(retriever_mod, "get_embedder", _fake_get_embedder)
    monkeypatch.setattr(pipeline_mod, "get_embedder", _fake_get_embedder)
    return fake_embedders


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    """Run inside tmp_path with config pointing solely to temporary directories."""
    from src.utils.config import config

    monkeypatch.chdir(tmp_path)
    original_config = config._config
    config._config = {
        "models": {
            "sbert": {"name": "fake-sbert", "device": "cpu", "max_length": 512},
            "medcpt": {"name": "fake-medcpt", "device": "cpu", "max_length": 512},
            "reranker": {"name": "fake-reranker", "device": "cpu", "max_length": 512},
            "generator": {
                "name": "mock",
                "device": "cpu",
                "max_length": 2048,
                "temperature": 0.0,
                "top_p": 0.9,
            },
        },
        "chunking": {"parent_size": 512, "child_size": 128, "overlap_sentences": 1},
        "retrieval": {
            "dense_top_k": 10,
            "sparse_top_k": 10,
            "rrf_k": 60,
            "final_top_k": 5,
            "kg_expansion_limit": 10,
        },
        "reranker": {"type": "lightweight"},
        "vectorstore": {
            "index_path": str(tmp_path / "indexes"),
            "collections": [
                "curated_kb_sbert",
                "curated_kb_medcpt",
                "user_private",
                "clinician_private",
            ],
        },
        "data": {
            "curated_kb_path": str(tmp_path / "data" / "curated_kb"),
            "user_content_path": str(tmp_path / "data" / "user_content"),
        },
        "logging": {"level": "INFO"},
    }
    try:
        yield tmp_path
    finally:
        config._config = original_config


@pytest.fixture
def vector_store_manager(isolated_env):
    from src.vectorstore.store import VectorStoreManager

    return VectorStoreManager(index_path=str(isolated_env / "indexes"))


@pytest.fixture
def test_db_session(tmp_path):
    from app.models import Base

    db_path = tmp_path / "unit_test.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session, TestingSessionLocal, engine
    finally:
        session.close()
        engine.dispose()
