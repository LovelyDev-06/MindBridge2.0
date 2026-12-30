import os
import threading
import faiss
import numpy as np
import pickle
import json
from pathlib import Path
from typing import Callable, List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from loguru import logger

from src.utils.config import config
from src.chunking.chunker import Chunk


@dataclass
class VectorRecord:
    chunk_id: str
    parent_id: Optional[str]
    text: str
    metadata: dict
    embedding: np.ndarray


class FAISSVectorStore:
    def __init__(self, index_name: str, index_path: str = None, dimension: int = 384):
        self.index_name = index_name
        self.index_path = Path(index_path or config.get("vectorstore.index_path", "./indexes"))
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self.index: Optional[faiss.Index] = None
        self.records: Dict[int, VectorRecord] = {}
        self._id_counter = 0
        self._lock = threading.RLock()
        self._load_or_create()

        if self.index is not None:
            assert self.index.d == self.dimension, \
                f"Loaded index dim {self.index.d} != expected {self.dimension}"

    def _get_index_file(self) -> Path:
        return self.index_path / f"{self.index_name}.index"

    def _get_metadata_file(self) -> Path:
        return self.index_path / f"{self.index_name}_metadata.pkl"

    def _get_mapping_file(self) -> Path:
        return self.index_path / f"{self.index_name}_mapping.json"

    def _load_or_create(self):
        with self._lock:
            index_file = self._get_index_file()
            metadata_file = self._get_metadata_file()

            if index_file.exists() and metadata_file.exists():
                logger.info(f"Loading existing index: {self.index_name}")
                self.index = faiss.read_index(str(index_file))
                with open(metadata_file, "rb") as f:
                    self.records = pickle.load(f)
                self._id_counter = len(self.records)
                logger.info(f"Loaded {self._id_counter} vectors from {self.index_name}")
            else:
                logger.info(f"Creating new index: {self.index_name}")
                self.index = faiss.IndexFlatIP(self.dimension)
                self.records = {}
                self._id_counter = 0

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray):
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        with self._lock:
            logger.info(f"Adding {len(chunks)} chunks to {self.index_name}")

            for chunk, embedding in zip(chunks, embeddings):
                if embedding.shape[0] != self.dimension:
                    raise ValueError(f"Embedding dimension {embedding.shape[0]} != index dimension {self.dimension}")

                emb = np.asarray(embedding, dtype=np.float32)
                record = VectorRecord(
                    chunk_id=chunk.chunk_id,
                    parent_id=chunk.parent_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    embedding=emb,
                )
                self.index.add(emb.reshape(1, -1))
                self.records[self._id_counter] = record
                self._id_counter += 1

            self._save()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filter_fn: Optional[Callable[[VectorRecord], bool]] = None,
    ) -> List[Tuple[VectorRecord, float]]:
        with self._lock:
            if self.index.ntotal == 0:
                return []

            query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query_embedding)

            # Apply filter BEFORE ranking/top-k selection so disallowed records
            # cannot compete for or displace legitimate top-k slots.
            if filter_fn is not None:
                allowed = [
                    record for record in self.records.values() if filter_fn(record)
                ]
                if not allowed:
                    return []
                q = query_embedding[0]
                scored = []
                for record in allowed:
                    emb = np.asarray(record.embedding, dtype=np.float32)
                    norm = float(np.linalg.norm(emb))
                    if norm > 0:
                        emb = emb / norm
                    score = float(np.dot(q, emb))
                    scored.append((record, score))
                scored.sort(key=lambda item: item[1], reverse=True)
                return scored[:top_k]

            scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))

            return [
                (self.records[idx], float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0 and idx in self.records
            ]

    def delete_by_metadata(self, key: str, value) -> int:
        with self._lock:
            kept: List[VectorRecord] = []
            removed = 0
            for record in self.records.values():
                if record.metadata.get(key) == value:
                    removed += 1
                else:
                    kept.append(record)

            if removed == 0:
                return 0

            new_index = faiss.IndexFlatIP(self.dimension)
            new_records: Dict[int, VectorRecord] = {}
            for idx, record in enumerate(kept):
                emb = np.asarray(record.embedding, dtype=np.float32)
                new_index.add(emb.reshape(1, -1))
                new_records[idx] = record

            self.index = new_index
            self.records = new_records
            self._id_counter = len(new_records)
            self._save()
            logger.info(f"Removed {removed} vectors from {self.index_name}")
            return removed

    def delete_by_doc_id(self, doc_id: str) -> int:
        return self.delete_by_metadata("doc_id", doc_id)

    def delete_store(self) -> None:
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.records = {}
            self._id_counter = 0

            for path in (
                self._get_index_file(),
                self._get_metadata_file(),
                self._get_mapping_file(),
            ):
                if path.exists():
                    path.unlink()
            logger.info(f"Deleted index files for {self.index_name}")

    def get_parent_chunks(self, parent_ids: List[str]) -> List[VectorRecord]:
        with self._lock:
            parents = []
            for record in self.records.values():
                if record.chunk_id in parent_ids and record.metadata.get("chunk_type") == "parent":
                    parents.append(record)
            return parents

    def _save(self):
        with self._lock:
            index_file = self._get_index_file()
            metadata_file = self._get_metadata_file()

            tmp_index = index_file.with_suffix(".index.tmp")
            tmp_metadata = metadata_file.with_suffix(".pkl.tmp")

            faiss.write_index(self.index, str(tmp_index))
            with open(tmp_metadata, "wb") as f:
                pickle.dump(self.records, f)

            os.replace(tmp_index, index_file)
            os.replace(tmp_metadata, metadata_file)

            logger.info(f"Saved {self.index_name}: {self.index.ntotal} vectors")

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "index_name": self.index_name,
                "total_vectors": self.index.ntotal,
                "dimension": self.dimension,
                "unique_parents": len(set(r.parent_id for r in self.records.values() if r.parent_id)),
            }


class VectorStoreManager:
    def __init__(self, index_path: str = None):
        self.index_path = Path(index_path or config.get("vectorstore.index_path", "./indexes"))
        self.stores: Dict[str, FAISSVectorStore] = {}
        self._lock = threading.RLock()
        
    def get_store(self, collection_name: str, dimension: int = None) -> FAISSVectorStore:
        with self._lock:
            if collection_name not in self.stores:
                # Explicit routing (NO string hacks)
                if dimension is not None:
                    dim = dimension
                elif collection_name.startswith("clinician_") or "medcpt" in collection_name:
                    dim = 768
                else:
                    dim = 384

                self.stores[collection_name] = FAISSVectorStore(
                    collection_name,
                    str(self.index_path),
                    dim
                )
            return self.stores[collection_name]

    def get_patient_stores(self) -> Tuple[FAISSVectorStore, FAISSVectorStore]:
        curated_sbert = self.get_store("curated_kb_sbert")
        return curated_sbert, None

    def get_clinician_stores(self) -> Tuple[FAISSVectorStore, FAISSVectorStore]:
        curated_medcpt = self.get_store("curated_kb_medcpt")
        return curated_medcpt, None

    def get_user_store(self, user_id: str) -> FAISSVectorStore:
        return self.get_store(f"user_{user_id}_private")

    def get_clinician_store(self, clinician_id: str) -> FAISSVectorStore:
        return self.get_store(f"clinician_{clinician_id}_private")

    def delete_user_store(self, user_id: str) -> None:
        collection_name = f"user_{user_id}_private"
        with self._lock:
            store = self.get_store(collection_name)
            store.delete_store()
            self.stores.pop(collection_name, None)

    def delete_clinician_store(self, clinician_id: str) -> None:
        collection_name = f"clinician_{clinician_id}_private"
        with self._lock:
            store = self.get_store(collection_name)
            store.delete_store()
            self.stores.pop(collection_name, None)

    def save_all(self):
        with self._lock:
            for store in self.stores.values():
                store._save()