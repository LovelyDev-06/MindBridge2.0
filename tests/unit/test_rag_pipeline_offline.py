import pytest

from src.chunking.chunker import Chunk
from src.graph.graph_store import GraphStore
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_processing.models import ProcessedQuery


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


def _chunk(chunk_id: str, text: str, source: str, extra: dict | None = None) -> Chunk:
    metadata = {"source": source, "chunk_type": "child"}
    if extra:
        metadata.update(extra)
    return Chunk(text=text, chunk_id=chunk_id, parent_id=f"{chunk_id}_p", metadata=metadata)


def test_rag_pipeline_offline_role_isolation(monkeypatch, isolated_env, patch_embedders):
    import src.pipeline.rag_pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "QueryProcessor", _OfflineQueryProcessor)

    # Ensure GraphManager stores graphs strictly under tmp_path / "graphs"
    # while still exercising the real GraphManager implementation.
    graph_dir = str(isolated_env / "graphs")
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

    # Curated stores
    dbt_chunks = [
        _chunk(
            "dbt_kb_1",
            "DBT emotion regulation skills help with intense sadness.",
            "data/curated_kb/dbt-emotion-regulation.pdf",
        )
    ]
    pipeline.vector_store_manager.get_store("curated_kb_sbert", dimension=384).add_chunks(
        dbt_chunks, sbert.embed([c.text for c in dbt_chunks])
    )

    dsm_chunks = [
        _chunk(
            "dsm_kb_1",
            "DSM-5 major depressive disorder criteria include depressed mood.",
            "data/curated_kb/dsm5_depression.txt",
        )
    ]
    pipeline.vector_store_manager.get_store("curated_kb_medcpt", dimension=768).add_chunks(
        dsm_chunks, medcpt.embed([c.text for c in dsm_chunks])
    )

    # Private stores
    p_chunks = [
        _chunk(
            "pat_secret_1",
            "My private patient journal about feeling sad this week.",
            "data/user_content/users/p1/journal.txt",
            {"user_id": "p1", "data_type": "user_private"},
        )
    ]
    pipeline.vector_store_manager.get_user_store("p1").add_chunks(
        p_chunks, sbert.embed([c.text for c in p_chunks])
    )

    c_chunks = [
        _chunk(
            "clin_secret_1",
            "Clinician intake note: consider SSRI titration plan.",
            "data/user_content/clinicians/c1/intake.txt",
            {"clinician_id": "c1", "data_type": "clinician_private"},
        )
    ]
    pipeline.vector_store_manager.get_clinician_store("c1").add_chunks(
        c_chunks, medcpt.embed([c.text for c in c_chunks])
    )

    # Patient query
    pat_result = pipeline.query(
        "DBT skills feeling sad private patient journal",
        role="patient",
        user_id="p1",
        top_k=5,
    )
    pat_ids = {r.chunk.chunk_id for r in pat_result.retrieved_chunks}
    assert "[MOCK PATIENT RESPONSE]" in pat_result.response
    assert "dbt_kb_1" in pat_ids
    assert "pat_secret_1" in pat_ids
    assert "clin_secret_1" not in pat_ids

    # Clinician query
    clin_result = pipeline.query(
        "DSM-5 criteria clinician intake note SSRI titration plan",
        role="clinician",
        user_id="c1",
        top_k=5,
    )
    clin_ids = {r.chunk.chunk_id for r in clin_result.retrieved_chunks}
    assert "[MOCK CLINICIAN RESPONSE]" in clin_result.response
    assert "clin_secret_1" in clin_ids
    assert "pat_secret_1" not in clin_ids

    # Unknown role rejected
    with pytest.raises(ValueError, match="Unknown role"):
        pipeline.query("hello", role="admin", user_id="x")
