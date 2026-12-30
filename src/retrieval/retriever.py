import hashlib
import os
import re
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from loguru import logger

from src.utils.config import config
from src.vectorstore.store import FAISSVectorStore, VectorRecord
from src.embeddings.embedder import get_embedder
from src.chunking.chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "how", "i", "if", "in", "is", "it", "me",
    "my", "of", "on", "or", "should", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "why", "with", "would", "you", "your",
}

_CONCEPT_CUES = {
    "sleep": {"sleep", "insomnia", "tired", "fatigue", "rest", "night", "energy", "awake"},
    "stress": {"stress", "stressed", "stressor", "pressure", "overwhelmed", "exam", "exams", "deadline", "workload", "work", "academics"},
    "anxiety": {"anxious", "anxiety", "worry", "worried", "worrying", "panic", "nervous", "tense", "relax", "overthink", "overthinking"},
    "mood": {"sad", "low", "down", "depressed", "depression", "mood", "hopeless", "numb", "lonely"},
    "coping": {"cope", "coping", "calm", "grounding", "help", "manage", "strategy", "strategies", "relax", "soothe", "handle"},
    "focus": {"focus", "concentrate", "concentration", "distracted", "attention", "study"},
    "support": {"support", "alone", "connected", "friends", "family", "relationship", "relationships", "talk"},
    "tone": {"tone", "style", "empathetic", "concise", "structured", "practical", "gentle", "prefer"},
}


def _tokenize_meaningful(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in _STOPWORDS}


def is_domain_record(record: VectorRecord) -> bool:
    """Allow only non-private domain chunks in curated/BM25 retrieval."""
    meta = record.metadata or {}
    return meta.get("data_type") not in ("user_private", "clinician_private")


def is_allowed_for_user(record: VectorRecord, role: str, user_id: str) -> bool:
    """Pre-ranking role and user_id ownership predicate for private stores."""
    meta = record.metadata or {}
    expected_uid = str(user_id)
    data_type = meta.get("data_type")

    if role == "patient":
        if data_type == "clinician_private":
            return False
        rec_uid = meta.get("user_id")
        if rec_uid is not None and str(rec_uid) != expected_uid:
            return False
        clin_uid = meta.get("clinician_id")
        if clin_uid is not None and str(clin_uid) != expected_uid:
            return False
        return True

    if role == "clinician":
        if data_type == "user_private":
            return False
        clin_uid = meta.get("clinician_id")
        if clin_uid is not None and str(clin_uid) != expected_uid:
            return False
        rec_uid = meta.get("user_id")
        if rec_uid is not None and str(rec_uid) != expected_uid:
            return False
        return True

    return False


def _with_scope(results: List["RetrievalResult"], scope: str) -> List["RetrievalResult"]:
    tagged: List[RetrievalResult] = []
    for r in results:
        meta = dict(r.chunk.metadata or {})
        meta["context_scope"] = scope
        new_rec = VectorRecord(
            chunk_id=r.chunk.chunk_id,
            parent_id=r.chunk.parent_id,
            text=r.chunk.text,
            metadata=meta,
            embedding=r.chunk.embedding,
        )
        tagged.append(RetrievalResult(chunk=new_rec, score=r.score, source=r.source))
    return tagged


def retrieve_pkb_facts(
    query: str,
    graph_store,
    role: str,
    user_id: str,
    min_score: float = None,
    max_facts: int = None,
) -> List["RetrievalResult"]:
    """Retrieve query-relevant structured PKB facts with pre-ranking role and user_id filtering."""
    if graph_store is None or role not in ("patient", "clinician"):
        return []

    expected_uid = str(user_id)
    expected_prefix = "clinician_" if role == "clinician" else "patient_"
    graph_name = getattr(graph_store, "graph_name", "")
    if graph_name and graph_name != f"{expected_prefix}{expected_uid}":
        return []

    min_score = config.get("retrieval.pkb_min_relevance", 0.25) if min_score is None else min_score
    max_facts = config.get("retrieval.pkb_max_facts", 3) if max_facts is None else max_facts

    # Pre-ranking user_id filter inside graph_store.
    data = graph_store.get_structured_data(user_id=expected_uid)
    edge_by_target = {e["to"]: e for e in data.get("edges", []) if str(e.get("user_id")) == expected_uid}

    query_tokens = _tokenize_meaningful(query)
    if not query_tokens:
        return []

    query_cues = {
        concept for concept, cue_words in _CONCEPT_CUES.items() if query_tokens & cue_words
    }

    scored_facts: List[Tuple[float, RetrievalResult]] = []
    for node in data.get("nodes", []):
        if node.get("entity_type") == "user":
            continue
        if str(node.get("user_id")) != expected_uid:
            continue

        node_id = node["id"]
        edge = edge_by_target.get(node_id, {})
        relation = edge.get("relation", "related_to")
        label = str(node.get("label", ""))
        entity_type = str(node.get("entity_type", "general"))
        confidence = float(node.get("confidence", 1.0) or 1.0)

        fact_tokens = _tokenize_meaningful(f"{label} {relation.replace('_', ' ')} {entity_type}")
        overlap = query_tokens & fact_tokens
        token_score = len(overlap) / max(1, len(fact_tokens))

        fact_cues = {
            concept for concept, cue_words in _CONCEPT_CUES.items() if fact_tokens & cue_words
        }
        cue_overlap = query_cues & fact_cues
        cue_score = 0.55 if cue_overlap else 0.0

        # Require direct token overlap OR a matched mental-health concept cue.
        relevance = min(1.0, max(token_score, cue_score) + (0.15 if overlap and cue_overlap else 0.0))
        if entity_type in ("stressor", "pattern", "coping") and cue_overlap:
            relevance = min(1.0, relevance + 0.1)

        if relevance < min_score:
            continue

        opaque_hash = hashlib.sha1(node_id.encode("utf-8")).hexdigest()[:8]
        fact_id = f"fact_{entity_type}_{opaque_hash}"
        text = f"Personal fact ({entity_type}): {relation.replace('_', ' ')} -> {label}"

        record = VectorRecord(
            chunk_id=fact_id,
            parent_id=None,
            text=text,
            metadata={
                "source": "pkb_fact",
                "source_type": "onboarding_fact",
                "context_scope": "personal",
                "fact_id": fact_id,
                "user_id": expected_uid,
                "role": role,
                "entity_type": entity_type,
                "relation": relation,
                "confidence": confidence,
                "timestamp": node.get("timestamp"),
                "data_type": "clinician_private" if role == "clinician" else "user_private",
            },
            embedding=np.zeros(1, dtype=np.float32),
        )
        scored_facts.append(
            (
                relevance * confidence,
                RetrievalResult(chunk=record, score=float(relevance), source="pkb_fact"),
            )
        )

    scored_facts.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored_facts[:max_facts]]


@dataclass
class RetrievalResult:
    chunk: VectorRecord
    score: float
    source: str


class BM25Retriever:
    def __init__(self):
        self.corpus = []
        self.doc_ids = []
        self.bm25 = None

    def build_index(self, chunks: List[Chunk]):
        from rank_bm25 import BM25Okapi
        self.corpus = [chunk.text.split() for chunk in chunks]
        self.doc_ids = [chunk.chunk_id for chunk in chunks]
        self.bm25 = BM25Okapi(self.corpus)
        logger.info(f"BM25 index built with {len(chunks)} documents")

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.bm25 is None:
            return []
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]


def _filter_private_results(results: List[RetrievalResult], owner_id: str, owner_key: str = "user_id") -> List[RetrievalResult]:
    """Compatibility wrapper: enforce role and owner check."""
    role = "clinician" if owner_key == "clinician_id" else "patient"
    return [r for r in results if is_allowed_for_user(r.chunk, role, owner_id)]


class DenseRetriever:
    def __init__(self, embedder_type: str):
        self.embedder = get_embedder(embedder_type)
        self.embedder_type = embedder_type

    def search(
        self,
        store: FAISSVectorStore,
        query: str,
        top_k: int = None,
        filter_fn=None,
    ) -> List[RetrievalResult]:
        top_k = top_k or config.get("retrieval.dense_top_k", 20)
        query_embedding = self.embedder.embed_query(query)
        results = store.search(query_embedding, top_k, filter_fn=filter_fn)
        return [
            RetrievalResult(chunk=record, score=score, source=f"dense_{self.embedder_type}")
            for record, score in results
        ]


class KnowledgeGraphExpander:
    def __init__(self):
        self.medical_terms = {
            "depression": ["MDD", "major depressive disorder", "melancholia", "dysthymia"],
            "anxiety": ["GAD", "generalized anxiety disorder", "panic disorder", "phobia"],
            "therapy": ["CBT", "cognitive behavioral therapy", "psychotherapy", "counseling"],
            "medication": ["SSRI", "SNRI", "antidepressant", "anxiolytic"],
            "symptom": ["insomnia", "fatigue", "concentration", "appetite", "mood"],
        }

    def expand_query(self, query: str) -> List[str]:
        expanded = [query]
        query_lower = query.lower()
        for term, synonyms in self.medical_terms.items():
            if term in query_lower:
                expanded.extend(synonyms)
        return expanded

    def expand_results(self, results: List[RetrievalResult], limit: int = None) -> List[RetrievalResult]:
        limit = limit or config.get("retrieval.kg_expansion_limit", 10)
        return results[:limit]


class PatientRetriever:

    def __init__(
        self,
        vector_store_manager,
        use_dual_embeddings=True,
    ):

        self.vector_store_manager = vector_store_manager

        self.use_dual_embeddings = use_dual_embeddings

        self.sbert_retriever = DenseRetriever("sbert")
        self.medcpt_retriever = (
            DenseRetriever("medcpt") if self.use_dual_embeddings else None
        )
        self.dense_retriever = (
            self.medcpt_retriever if self.use_dual_embeddings else self.sbert_retriever
        )

        self.bm25_retriever = BM25Retriever()
        self._bm25_records: Dict[str, VectorRecord] = {}
        self._bm25_built = False

    def _build_bm25_if_needed(self, stores: List[FAISSVectorStore]):
        if self._bm25_built:
            return

        chunks = []
        record_map: Dict[str, VectorRecord] = {}
        for store in stores:
            if store.index.ntotal == 0:
                continue
            for r in store.records.values():
                if r.metadata.get("chunk_type") == "child" and is_domain_record(r):
                    chunks.append(
                        Chunk(
                            text=r.text,
                            chunk_id=r.chunk_id,
                            parent_id=r.parent_id,
                            metadata=r.metadata,
                        )
                    )
                    record_map[r.chunk_id] = r

        if chunks:
            self.bm25_retriever.build_index(chunks)
            self._bm25_records = record_map
            self._bm25_built = True

    def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int = None,
        graph_store=None,
    ) -> List[RetrievalResult]:
        top_k = top_k or config.get("retrieval.final_top_k", 5)
        pkb_vec_min = config.get("retrieval.pkb_vector_min_score", 0.25)
        logger.info(f"Patient retrieval started (query_len={len(query)})")

        curated_sbert_store = self.vector_store_manager.get_store("curated_kb_sbert")
        curated_stores = [curated_sbert_store]

        result_lists = []
        curated_sbert_results = _with_scope(
            self.sbert_retriever.search(
                curated_sbert_store, query, top_k * 2, filter_fn=is_domain_record
            ),
            "domain",
        )
        result_lists.append(curated_sbert_results)

        if self.use_dual_embeddings and self.medcpt_retriever is not None:
            curated_medcpt_store = self.vector_store_manager.get_store("curated_kb_medcpt")
            curated_stores.append(curated_medcpt_store)
            curated_medcpt_results = _with_scope(
                self.medcpt_retriever.search(
                    curated_medcpt_store, query, top_k * 2, filter_fn=is_domain_record
                ),
                "domain",
            )
            result_lists.append(curated_medcpt_results)

        # Apply role + user_id filter BEFORE vector ranking.
        user_store = self.vector_store_manager.get_user_store(user_id)
        raw_user_results = self.sbert_retriever.search(
            user_store,
            query,
            top_k,
            filter_fn=lambda rec: is_allowed_for_user(rec, "patient", user_id),
        )
        # Include personal vector chunks only when relevant to the query.
        user_results = _with_scope(
            [r for r in raw_user_results if r.score >= pkb_vec_min],
            "personal",
        )
        result_lists.append(user_results)

        self._build_bm25_if_needed(curated_stores)

        sparse_results = []
        if self._bm25_built:
            bm25_hits = self.bm25_retriever.search(query, top_k * 2)
            for chunk_id, score in bm25_hits:
                record = self._bm25_records.get(chunk_id)
                if record is not None and is_domain_record(record):
                    sparse_results.append(
                        RetrievalResult(chunk=record, score=score, source="bm25")
                    )
        result_lists.append(_with_scope(sparse_results, "domain"))

        # Combine with query-relevant structured PKB facts (pre-filtered by role & user_id).
        pkb_fact_results = retrieve_pkb_facts(query, graph_store, "patient", user_id)

        fused_results = self._reciprocal_rank_fusion(result_lists)
        combined = fused_results[:top_k * 2] + pkb_fact_results

        logger.info(
            f"Patient retrieval completed (domain_candidates={sum(1 for r in combined if r.chunk.metadata.get('context_scope') == 'domain')}, "
            f"personal_candidates={sum(1 for r in combined if r.chunk.metadata.get('context_scope') == 'personal')}, "
            f"embedding_mode={'sbert+medcpt' if self.use_dual_embeddings else 'sbert'})"
        )
        return combined

    def _reciprocal_rank_fusion(self, result_lists: List[List[RetrievalResult]], k: int = None) -> List[RetrievalResult]:
        k = k or config.get("retrieval.rrf_k", 60)
        scores = {}
        for results in result_lists:
            for rank, result in enumerate(results):
                key = result.chunk.chunk_id
                if key not in scores:
                    scores[key] = {"score": 0.0, "result": result}
                scores[key]["score"] += 1.0 / (k + rank + 1)

        fused = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["result"] for item in fused]


class ClinicianRetriever:

    def __init__(
        self,
        vector_store_manager,
        use_dual_embeddings=True,
        use_graph=True,
    ):

        self.vector_store_manager = vector_store_manager

        self.use_graph = use_graph

        self.use_dual_embeddings = use_dual_embeddings

        if self.use_dual_embeddings:
            embedder = "medcpt"
        else:
            embedder = "sbert"

        self.dense_retriever = DenseRetriever(embedder)

        self.kg_expander = KnowledgeGraphExpander()

    def retrieve(
        self,
        query: str,
        clinician_id: str,
        top_k: int = None,
        graph_store=None,
    ) -> List[RetrievalResult]:
        top_k = top_k or config.get("retrieval.final_top_k", 5)
        pkb_vec_min = config.get("retrieval.pkb_vector_min_score", 0.25)
        logger.info(f"Clinician retrieval started (query_len={len(query)})")

        curated_store = self.vector_store_manager.get_store(
            "curated_kb_medcpt"
            if self.dense_retriever.embedder_type == "medcpt"
            else "curated_kb_sbert"
        )
        clinician_store = self.vector_store_manager.get_clinician_store(clinician_id)

        if self.use_graph:
            expanded_queries = self.kg_expander.expand_query(query)
        else:
            expanded_queries = [query]

        all_results = []
        for eq in expanded_queries:
            dense_results = _with_scope(
                self.dense_retriever.search(
                    curated_store, eq, top_k, filter_fn=is_domain_record
                ),
                "domain",
            )
            all_results.extend(dense_results)

        # Apply role + clinician_id filter BEFORE vector ranking.
        raw_clinician_results = self.dense_retriever.search(
            clinician_store,
            query,
            top_k,
            filter_fn=lambda rec: is_allowed_for_user(rec, "clinician", clinician_id),
        )
        clinician_results = _with_scope(
            [r for r in raw_clinician_results if r.score >= pkb_vec_min],
            "personal",
        )
        all_results.extend(clinician_results)

        unique_results = {}
        for r in all_results:
            key = r.chunk.chunk_id
            if key not in unique_results or r.score > unique_results[key].score:
                unique_results[key] = r

        expanded_results = self.kg_expander.expand_results(list(unique_results.values()))
        pkb_fact_results = retrieve_pkb_facts(query, graph_store, "clinician", clinician_id)
        combined = expanded_results[:top_k * 2] + pkb_fact_results

        logger.info(
            f"Clinician retrieval completed (domain_candidates={sum(1 for r in combined if r.chunk.metadata.get('context_scope') == 'domain')}, "
            f"personal_candidates={sum(1 for r in combined if r.chunk.metadata.get('context_scope') == 'personal')}, "
            f"graph_expansion={self.use_graph}, embedding_mode={self.dense_retriever.embedder_type})"
        )
        return combined