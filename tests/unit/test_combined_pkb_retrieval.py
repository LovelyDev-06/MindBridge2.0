import numpy as np
from loguru import logger

from src.chunking.chunker import Chunk
from src.generation.generator import OllamaGenerator, assemble_labeled_context
from src.graph.graph_store import GraphStore
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_processing.models import ProcessedQuery
from src.retrieval.retriever import (
    ClinicianRetriever,
    PatientRetriever,
    retrieve_pkb_facts,
)
from src.vectorstore.store import VectorStoreManager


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


def _unit_vec(values, dim):
    v = np.zeros(dim, dtype=np.float32)
    for idx, val in values:
        v[idx] = val
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _seed_patient_graph(graph_dir: str, uid: str) -> GraphStore:
    gs = GraphStore(f"patient_{uid}", graph_directory=graph_dir)
    ts = "2026-12-30T00:00:00+00:00"
    center = f"user:{uid}"
    gs.add_node(center, center, "user", document_id="onb_1", user_id=uid, source="onboarding", timestamp=ts, confidence=1.0)
    items = [
        ("stressor", f"stressor:{uid}:academics", "Academics", "has_stressor", 1.0),
        ("pattern", f"pattern:{uid}:irregular sleep", "Irregular sleep", "shows_pattern", 0.8),
        ("coping", f"coping:{uid}:music", "Music", "uses_coping", 1.0),
        ("life_context", f"relationship_status:{uid}:single", "Single", "has_relationship_status", 1.0),
        ("life_context", f"profession:{uid}:student", "Student", "has_profession", 1.0),
    ]
    for etype, nid, label, rel, conf in items:
        gs.add_node(nid, label, etype, document_id="onb_1", user_id=uid, source="onboarding", timestamp=ts, confidence=conf)
        gs.add_edge(center, nid, rel, document_id="onb_1", user_id=uid, edge_source="onboarding", timestamp=ts, confidence=conf)
    gs.save()
    return gs


def test_pre_ranking_filter_blocks_higher_scoring_foreign_and_cross_role_records(isolated_env, monkeypatch):
    """Foreign higher-scoring vector must be excluded BEFORE top-k ranking."""
    import src.retrieval.retriever as retriever_mod

    class _ControlledEmbedder:
        def embed_query(self, query):
            return _unit_vec([(0, 1.0)], 384)

    monkeypatch.setattr(retriever_mod, "get_embedder", lambda name: _ControlledEmbedder())
    vsm = VectorStoreManager(index_path=str(isolated_env / "indexes"))

    user_store = vsm.get_user_store("p1")
    # Higher similarity (1.0) but belongs to another user (p2)
    foreign = Chunk(
        text="Patient 2 secret note",
        chunk_id="foreign_best",
        parent_id="fp",
        metadata={"chunk_type": "child", "data_type": "user_private", "user_id": "p2"},
    )
    # Higher similarity (1.0) but clinician_private role
    cross_role = Chunk(
        text="Clinician private intake",
        chunk_id="clin_best",
        parent_id="cp",
        metadata={"chunk_type": "child", "data_type": "clinician_private", "clinician_id": "c1"},
    )
    # Lower similarity (0.6) legitimate owner record
    owner = Chunk(
        text="Patient 1 relevant journal note",
        chunk_id="owner_ok",
        parent_id="op",
        metadata={"chunk_type": "child", "data_type": "user_private", "user_id": "p1"},
    )
    user_store.add_chunks(
        [foreign, cross_role, owner],
        np.vstack([
            _unit_vec([(0, 1.0)], 384),
            _unit_vec([(0, 1.0)], 384),
            _unit_vec([(0, 0.6), (1, 0.8)], 384),
        ]),
    )

    # Search with top_k=1 — if filtering happened AFTER ranking, foreign_best would win and owner_ok would be lost!
    hits = user_store.search(
        _unit_vec([(0, 1.0)], 384),
        top_k=1,
        filter_fn=lambda rec: retriever_mod.is_allowed_for_user(rec, "patient", "p1"),
    )
    assert [r.chunk_id for r, _ in hits] == ["owner_ok"]

    # Cross-role clinician check also rejects user_private even when IDs match
    clin_hits = user_store.search(
        _unit_vec([(0, 1.0)], 384),
        top_k=5,
        filter_fn=lambda rec: retriever_mod.is_allowed_for_user(rec, "clinician", "p1"),
    )
    assert all(r.metadata.get("data_type") != "user_private" for r, _ in clin_hits)


def test_pkb_facts_included_only_when_relevant(isolated_env):
    gs = _seed_patient_graph(str(isolated_env / "graphs"), "42")

    # Relevant query -> pulls stressors, sleep pattern, coping strategy, NOT Single/Student
    rel = retrieve_pkb_facts(
        "I can't sleep because of exams and stress, how do I calm down?",
        gs,
        role="patient",
        user_id="42",
    )
    rel_texts = " ".join(r.chunk.text for r in rel)
    assert len(rel) >= 1
    assert any(k in rel_texts for k in ("Academics", "Irregular sleep", "Music"))
    assert "Single" not in rel_texts
    assert "Student" not in rel_texts

    # Unrelated domain query -> zero PKB facts injected
    unrel = retrieve_pkb_facts(
        "What are the DSM-5 diagnostic criteria for schizophrenia?",
        gs,
        role="patient",
        user_id="42",
    )
    assert unrel == []

    # Wrong role or wrong user_id -> zero facts (pre-ranking gate)
    assert retrieve_pkb_facts("I can't sleep", gs, role="clinician", user_id="42") == []
    assert retrieve_pkb_facts("I can't sleep", gs, role="patient", user_id="99") == []


def test_prompt_labels_domain_and_personal_separately_and_logs_without_text(
    monkeypatch, isolated_env, patch_embedders
):
    import src.pipeline.rag_pipeline as pipeline_mod

    graph_dir = str(isolated_env / "graphs")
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

    sbert = patch_embedders["sbert"]
    medcpt = patch_embedders["medcpt"]

    dbt_chunk = Chunk(
        text="DBT grounding and paced breathing help calm acute stress.",
        chunk_id="dbt_ground_1",
        parent_id="dbt_p1",
        metadata={"source": "data/curated_kb/dbt_skills.pdf", "chunk_type": "child"},
    )
    pipeline.vector_store_manager.get_store("curated_kb_sbert", dimension=384).add_chunks(
        [dbt_chunk], sbert.embed([dbt_chunk.text])
    )
    dsm_chunk = Chunk(
        text="DSM-5 schizophrenia criteria involve persistent psychotic symptoms.",
        chunk_id="dsm_sz_1",
        parent_id="dsm_p1",
        metadata={"source": "data/curated_kb/dsm5_psychosis.txt", "chunk_type": "child"},
    )
    pipeline.vector_store_manager.get_store("curated_kb_medcpt", dimension=768).add_chunks(
        [dsm_chunk], medcpt.embed([dsm_chunk.text])
    )

    _seed_patient_graph(graph_dir, "42")

    captured_logs = []
    sink_id = logger.add(lambda msg: captured_logs.append(str(msg)), level="INFO")
    try:
        secret_query = "I can't sleep because of exams and stress, how do I calm down?"
        result = pipeline.query(secret_query, role="patient", user_id="42", top_k=5)
    finally:
        logger.remove(sink_id)

    # Separate sections in prompt
    prompt = result.prompt
    assert "[DOMAIN EVIDENCE]" in prompt
    assert "[PERSONAL CONTEXT]" in prompt
    assert "dbt_ground_1" in prompt
    assert any(k in prompt for k in ("Academics", "Irregular sleep", "Music"))
    assert "Single" not in prompt

    # Ollama prompt template also separates sections cleanly
    ollama_gen = OllamaGenerator()
    labeled_ctx = assemble_labeled_context(result.retrieved_chunks)
    ollama_prompt = ollama_gen._build_prompt("test", labeled_ctx, "patient")
    assert "[DOMAIN EVIDENCE]" in ollama_prompt
    assert "[PERSONAL CONTEXT]" in ollama_prompt

    # Safe text-free audit log check
    log_text = "\n".join(captured_logs)
    assert "Retrieved items" in log_text
    assert "domain_count=" in log_text
    assert "personal_count=" in log_text
    assert "dbt_ground_1" in log_text
    assert "pkb_fact" in log_text
    # ZERO sensitive text in logs
    assert secret_query not in log_text
    assert "DBT grounding" not in log_text
    assert "Academics" not in log_text
    assert "Irregular sleep" not in log_text
    assert "Music" not in log_text
    assert "user_id=42" not in log_text

    # Unrelated query shows empty personal section
    res_unrel = pipeline.query(
        "What are the DSM-5 criteria for schizophrenia?",
        role="patient",
        user_id="42",
        top_k=5,
    )
    assert "[PERSONAL CONTEXT]\nNone relevant to this query." in res_unrel.prompt
