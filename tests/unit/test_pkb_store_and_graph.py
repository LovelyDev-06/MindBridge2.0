from docx import Document as DocxDocument

from src.chunking.chunker import Chunk
from src.graph.graph_store import GraphStore
from src.ingestion.base import DocxFileParser
from src.vectorstore.store import VectorStoreManager


def test_faiss_delete_by_doc_id_and_delete_store(vector_store_manager, patch_embedders):
    sbert = patch_embedders["sbert"]
    store = vector_store_manager.get_user_store("u1")

    chunks = [
        Chunk(text="doc one chunk a", chunk_id="c1", parent_id="p1", metadata={"doc_id": "d1", "chunk_type": "child"}),
        Chunk(text="doc two chunk b", chunk_id="c2", parent_id="p2", metadata={"doc_id": "d2", "chunk_type": "child"}),
    ]
    store.add_chunks(chunks, sbert.embed([c.text for c in chunks]))
    assert store.index.ntotal == 2

    removed = store.delete_by_doc_id("d1")
    assert removed == 1
    assert store.index.ntotal == 1
    remaining_ids = [r.chunk_id for r in store.records.values()]
    assert remaining_ids == ["c2"]

    index_file = store._get_index_file()
    meta_file = store._get_metadata_file()
    assert index_file.exists() and meta_file.exists()

    vector_store_manager.delete_user_store("u1")
    assert not index_file.exists()
    assert not meta_file.exists()


def test_graph_store_remove_document_prunes_orphans_and_keeps_shared(tmp_path):
    gs = GraphStore("patient_test", graph_directory=str(tmp_path / "graphs"))
    gs.add_node("depression", "depression", "disorder", document_id="doc_1", chunk_id="c1")
    gs.add_node("depression", "depression", "disorder", document_id="doc_2", chunk_id="c2")
    gs.add_node("insomnia", "insomnia", "symptom", document_id="doc_1", chunk_id="c1")
    gs.add_edge("insomnia", "depression", "symptom_of", document_id="doc_1", chunk_id="c1")
    gs.save()

    stats = gs.remove_document("doc_1")
    assert stats["removed_edges"] == 1
    assert stats["removed_nodes"] == 1
    assert gs.has_node("insomnia") is False
    assert gs.has_node("depression") is True
    assert gs.get_node("depression")["document_ids"] == {"doc_2"}

    gs.delete_graph()
    assert not (tmp_path / "graphs" / "patient_test.pkl").exists()


def test_docx_file_parser_reads_paragraphs(tmp_path):
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_paragraph("First coping strategy paragraph.")
    doc.add_paragraph("Second breathing exercise paragraph.")
    doc.save(str(docx_path))

    parsed = DocxFileParser().parse(docx_path)
    assert len(parsed) == 1
    assert "First coping strategy paragraph." in parsed[0].content
    assert "Second breathing exercise paragraph." in parsed[0].content
