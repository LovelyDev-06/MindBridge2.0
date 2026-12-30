from src.chunking.chunker import Chunk
from src.retrieval.retriever import PatientRetriever


def _make_chunk(chunk_id: str, text: str, source: str, extra: dict | None = None) -> Chunk:
    metadata = {"source": source, "chunk_type": "child"}
    if extra:
        metadata.update(extra)
    return Chunk(
        text=text,
        chunk_id=chunk_id,
        parent_id=f"{chunk_id}_parent",
        metadata=metadata,
    )


def _populate_stores(vector_store_manager, fake_embedders):
    sbert_embedder = fake_embedders["sbert"]
    medcpt_embedder = fake_embedders["medcpt"]

    # CBT / DBT / self-help chunks go into curated_kb_sbert (384-dim)
    sbert_chunks = [
        _make_chunk(
            "dbt_1",
            "DBT distress tolerance TIPP skills help reduce intense acute anxiety quickly.",
            "data/curated_kb/dbt-distress-tolerance-skills-standard-english.pdf",
        ),
        _make_chunk(
            "cbt_1",
            "CBT cognitive restructuring challenges automatic negative thoughts in depression.",
            "data/curated_kb/cbt_self_help_guide.txt",
        ),
    ]
    curated_sbert = vector_store_manager.get_store("curated_kb_sbert", dimension=384)
    curated_sbert.add_chunks(sbert_chunks, sbert_embedder.embed([c.text for c in sbert_chunks]))

    # Clinical guideline chunks go into curated_kb_medcpt (768-dim)
    medcpt_chunks = [
        _make_chunk(
            "dsm_1",
            "DSM-5 major depressive disorder requires five or more symptoms over two weeks.",
            "data/curated_kb/dsm5_depression.txt",
        ),
        _make_chunk(
            "nhs_1",
            "NHS guidance recommends talking therapies and grounding exercises for anxiety.",
            "data/curated_kb/nhs/nhs_0.txt",
        ),
    ]
    curated_medcpt = vector_store_manager.get_store("curated_kb_medcpt", dimension=768)
    curated_medcpt.add_chunks(
        medcpt_chunks, medcpt_embedder.embed([c.text for c in medcpt_chunks])
    )

    # Patient A private journal chunks (384-dim SBERT)
    user_a_chunks = [
        _make_chunk(
            "user_a_1",
            "Patient A journal: walking my dog outside reduced my evening panic.",
            "data/user_content/users/patient_a/journal.txt",
            {"user_id": "patient_a", "data_type": "user_private"},
        ),
    ]
    user_a_store = vector_store_manager.get_user_store("patient_a")
    user_a_store.add_chunks(user_a_chunks, sbert_embedder.embed([c.text for c in user_a_chunks]))

    # Patient B private journal chunks (384-dim SBERT) for isolation check
    user_b_chunks = [
        _make_chunk(
            "user_b_1",
            "Patient B private secret note: DBT TIPP skills and evening panic recovery.",
            "data/user_content/users/patient_b/journal.txt",
            {"user_id": "patient_b", "data_type": "user_private"},
        ),
    ]
    user_b_store = vector_store_manager.get_user_store("patient_b")
    user_b_store.add_chunks(user_b_chunks, sbert_embedder.embed([c.text for c in user_b_chunks]))


def test_patient_retriever_dual_embeddings_searches_user_and_sbert_kb(
    vector_store_manager, patch_embedders
):
    """
    Reproduces the 768 vs 384 FAISS dimension crash when use_dual_embeddings=True
    and verifies CBT/DBT/self-help (curated_kb_sbert) and private user docs are searched.
    """
    _populate_stores(vector_store_manager, patch_embedders)

    retriever = PatientRetriever(vector_store_manager, use_dual_embeddings=True)
    # Query relevant to BOTH DBT curated KB and patient_a's panic journal
    results = retriever.retrieve("DBT TIPP skills for evening panic", "patient_a", top_k=5)
    chunk_ids = {r.chunk.chunk_id for r in results}

    assert "dbt_1" in chunk_ids, f"Expected DBT/self-help chunk from curated_kb_sbert, got {chunk_ids}"
    assert "user_a_1" in chunk_ids, f"Expected patient_a private chunk, got {chunk_ids}"
    assert "user_b_1" not in chunk_ids, "Cross-patient privacy leak detected!"

    # Unrelated query does NOT pull patient_a's evening panic journal
    unrelated = retriever.retrieve("CBT cognitive restructuring", "patient_a", top_k=5)
    assert "user_a_1" not in {r.chunk.chunk_id for r in unrelated}


def test_patient_retriever_single_embedding_mode(vector_store_manager, patch_embedders):
    _populate_stores(vector_store_manager, patch_embedders)

    retriever = PatientRetriever(vector_store_manager, use_dual_embeddings=False)
    results = retriever.retrieve("CBT cognitive restructuring evening panic dog", "patient_a", top_k=5)
    chunk_ids = {r.chunk.chunk_id for r in results}

    assert "cbt_1" in chunk_ids
    assert "user_a_1" in chunk_ids
    assert "user_b_1" not in chunk_ids


def test_patient_retriever_bm25_returns_hits(vector_store_manager, patch_embedders):
    _populate_stores(vector_store_manager, patch_embedders)

    retriever = PatientRetriever(vector_store_manager, use_dual_embeddings=True)
    results = retriever.retrieve("DSM-5 TIPP restructuring", "patient_a", top_k=5)
    sources = {r.source for r in results}
    chunk_ids = {r.chunk.chunk_id for r in results}

    assert retriever._bm25_built is True
    assert "dbt_1" in chunk_ids or "dsm_1" in chunk_ids or "cbt_1" in chunk_ids
    assert sources & {"dense_sbert", "dense_medcpt", "bm25"}
