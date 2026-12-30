import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from loguru import logger

from src.chunking.chunker import ParentChildChunker
from src.graph.graph_builder import GraphBuilder
from src.graph.graph_manager import GraphManager
from src.ingestion.base import (
    Document,
    DoclingStyleParser,
    DocxFileParser,
    PyMuPDFParser,
    TextFileParser,
)
from src.vectorstore.store import VectorStoreManager

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}
PKB_BASE_DIR = Path("data") / "user_content" / "pkb"
LEGACY_USER_CONTENT_DIR = Path("data") / "user_content"


def _compute_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


_PREFER_NOT_TO_SAY = "prefer not to say"


def _is_answered(val) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        stripped = val.strip()
        return bool(stripped) and stripped.lower() != _PREFER_NOT_TO_SAY
    if isinstance(val, list):
        return any(_is_answered(item) for item in val)
    return True


def _clean_list(val) -> List[str]:
    if not isinstance(val, list):
        return []
    return [
        str(item).strip()
        for item in val
        if isinstance(item, str) and item.strip() and item.strip().lower() != _PREFER_NOT_TO_SAY
    ]


def _parse_onboarding_json(raw) -> dict:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _derive_patterns(check_in: dict) -> List[str]:
    """Derive non-diagnostic pattern flags from high-frequency check-in responses."""
    high = {"often", "almost always"}
    patterns: List[str] = []

    def _low(key: str) -> str:
        val = check_in.get(key)
        return val.strip().lower() if isinstance(val, str) else ""

    if _low("sad") in high or _low("current_state") == "low":
        patterns.append("Low mood")
    if _low("anxious") in high or _low("worrying") in high or _low("current_state") == "anxious":
        patterns.append("Frequent worry")
    if _low("overwhelmed") in high:
        patterns.append("Feeling overwhelmed")
    if _low("relax_difficulty") in {"quite hard", "very hard"}:
        patterns.append("Hard to relax")
    if _low("irregular_sleep") in high:
        patterns.append("Irregular sleep")
    if _low("sleep_hours") == "under 5":
        patterns.append("Short sleep")
    if _low("energy") == "low":
        patterns.append("Low energy")
    if _low("overthink") in high or _low("plan_reaction") == "overthink it":
        patterns.append("Overthinking")
    if _low("concentrate") in high:
        patterns.append("Trouble concentrating")
    if _low("support") == "no":
        patterns.append("Limited support")
    if _low("connected") in {"not really", "no"}:
        patterns.append("Feeling disconnected")
    if _low("communicate_emotions") in {"not really", "no"}:
        patterns.append("Hard to share feelings")

    return patterns[:6]


def format_onboarding_profile(profile) -> str:
    """Build plain-text summary of optional onboarding fields without empty or declined entries."""
    lines = ["User Onboarding Profile"]
    if profile.age is not None:
        lines.append(f"Age: {profile.age}")
    if _is_answered(profile.profession):
        lines.append(f"Profession: {profile.profession}")
    if _is_answered(profile.interests):
        lines.append(f"Interests: {profile.interests}")
    if _is_answered(profile.relationship_status):
        lines.append(f"Relationship status: {profile.relationship_status}")
    if _is_answered(profile.preferences):
        lines.append(f"Preferences: {profile.preferences}")
    if _is_answered(getattr(profile, "preferred_tone", None)):
        lines.append(f"Preferred tone: {profile.preferred_tone}")

    extra = _parse_onboarding_json(getattr(profile, "onboarding_json", None))
    about = extra.get("about_you") if isinstance(extra.get("about_you"), dict) else {}
    for key, label in (
        ("gender", "Gender"),
        ("education", "Education"),
        ("location", "Location"),
        ("schedule", "Schedule"),
        ("typical_day", "Typical day"),
    ):
        val = about.get(key)
        if _is_answered(val):
            lines.append(f"{label}: {str(val).strip()}")

    check_in = extra.get("check_in") if isinstance(extra.get("check_in"), dict) else {}
    stress_sources = _clean_list(check_in.get("stress_sources"))
    if stress_sources:
        lines.append(f"Stressors: {', '.join(stress_sources)}")
    cope = _clean_list(check_in.get("cope"))
    if cope:
        lines.append(f"Coping strategies: {', '.join(cope)}")
    patterns = _derive_patterns(check_in)
    if patterns:
        lines.append(f"Observed patterns: {', '.join(patterns)}")
    if _is_answered(check_in.get("goals_text")):
        lines.append(f"Well-being goal: {str(check_in['goals_text']).strip()}")

    prefs = extra.get("preferences") if isinstance(extra.get("preferences"), dict) else {}
    if _is_answered(prefs.get("primary_reason")):
        lines.append(f"Primary reason: {prefs['primary_reason']}")
    focus_areas = _clean_list(prefs.get("focus_areas"))
    if focus_areas:
        lines.append(f"Focus areas: {', '.join(focus_areas)}")
    if _is_answered(prefs.get("style")):
        lines.append(f"Conversation style: {prefs['style']}")
    if _is_answered(prefs.get("mood_tracking")) and str(prefs["mood_tracking"]).strip().lower() != "not now":
        lines.append(f"Mood tracking cadence: {prefs['mood_tracking']}")
    support_types = _clean_list(prefs.get("support_types"))
    if support_types:
        lines.append(f"Helpful support: {', '.join(support_types)}")

    return "\n".join(lines) if len(lines) > 1 else ""


class PKBService:
    """Role-aware Personal Knowledge Base service reusing existing FAISS and NetworkX stores."""

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        graph_manager: GraphManager,
        chunker: ParentChildChunker,
        sbert_embedder,
        medcpt_embedder,
        patient_retriever=None,
        base_dir: Optional[Path] = None,
    ):
        self.vector_store_manager = vector_store_manager
        self.graph_manager = graph_manager
        self.chunker = chunker
        self.sbert_embedder = sbert_embedder
        self.medcpt_embedder = medcpt_embedder
        self.patient_retriever = patient_retriever
        self.base_dir = Path(base_dir) if base_dir is not None else PKB_BASE_DIR

        self.text_parser = TextFileParser()
        self.pdf_primary_parser = DoclingStyleParser()
        self.pdf_fallback_parser = PyMuPDFParser()
        self.docx_parser = DocxFileParser()

    def _get_store_and_embedder(self, user_id: str, role: str):
        uid = str(user_id)
        if role == "clinician":
            return (
                self.vector_store_manager.get_clinician_store(uid),
                self.medcpt_embedder,
                self.graph_manager.get_clinician_graph(uid),
            )
        return (
            self.vector_store_manager.get_user_store(uid),
            self.sbert_embedder,
            self.graph_manager.get_patient_graph(uid),
        )

    def get_user_storage_dir(self, user_id: str, role: str) -> Path:
        folder = "clinicians" if role == "clinician" else "users"
        target = self.base_dir / folder / str(user_id)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def save_uploaded_bytes(
        self,
        user_id: str,
        role: str,
        doc_key: str,
        safe_filename: str,
        content: bytes,
    ) -> tuple[str, str]:
        target_dir = self.get_user_storage_dir(user_id, role).resolve()
        dest = (target_dir / f"{doc_key}_{safe_filename}").resolve()
        if not str(dest).startswith(str(target_dir)):
            raise ValueError("Invalid target file path.")
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(content)
        os.replace(tmp, dest)
        return str(dest), _compute_sha256(content)

    def parse_file(self, file_path: Path) -> List[Document]:
        ext = file_path.suffix.lower()
        if ext == ".txt":
            return self.text_parser.parse(file_path)
        if ext == ".docx":
            return self.docx_parser.parse(file_path)
        if ext == ".pdf":
            try:
                return self.pdf_primary_parser.parse(file_path)
            except Exception:
                return self.pdf_fallback_parser.parse(file_path)
        raise ValueError(f"Unsupported file type: {ext}")

    def index_documents(
        self,
        user_id: str,
        role: str,
        doc_key: str,
        documents: List[Document],
        source_type: str,
    ) -> int:
        if not documents:
            return 0

        # Ensure idempotent re-indexing by clearing any prior entries for doc_key.
        self.remove_document(user_id, role, doc_key)

        normalized_docs: List[Document] = []
        for idx, doc in enumerate(documents):
            if not doc.content or not doc.content.strip():
                continue
            # Use opaque doc_key as source so logs and graph provenance never hold personal titles/filenames.
            metadata = {
                "source": doc_key,
                "doc_id": doc_key,
                "source_type": source_type,
                "data_type": "clinician_private" if role == "clinician" else "user_private",
                "user_id": str(user_id),
            }
            if role == "clinician":
                metadata["clinician_id"] = str(user_id)
            if "page" in doc.metadata:
                metadata["page"] = doc.metadata["page"]
            normalized_docs.append(
                Document(
                    content=doc.content.strip(),
                    metadata=metadata,
                    source_path=doc_key,
                    doc_id=f"{doc_key}_{idx}",
                )
            )

        if not normalized_docs:
            return 0

        store, embedder, graph_store = self._get_store_and_embedder(user_id, role)
        chunks = self.chunker.chunk_documents(normalized_docs)

        graph_builder = GraphBuilder(graph_store)
        graph_builder.build_from_chunks(chunks)

        child_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        if child_chunks:
            embeddings = embedder.embed([c.text for c in child_chunks])
            store.add_chunks(child_chunks, embeddings)

        if self.patient_retriever is not None and role != "clinician":
            self.patient_retriever._bm25_built = False

        logger.info(
            f"Indexed PKB document (role={role}, source_type={source_type}, chunks={len(child_chunks)})"
        )
        return len(child_chunks)

    def index_text(
        self,
        user_id: str,
        role: str,
        doc_key: str,
        text: str,
        source_type: str,
    ) -> int:
        if not text or not text.strip():
            self.remove_document(user_id, role, doc_key)
            return 0
        doc = Document(
            content=text.strip(),
            metadata={"source": doc_key, "doc_id": doc_key, "source_type": source_type},
            source_path=doc_key,
            doc_id=doc_key,
        )
        return self.index_documents(user_id, role, doc_key, [doc], source_type=source_type)

    def index_file(
        self,
        user_id: str,
        role: str,
        doc_key: str,
        file_path: Path,
        source_type: str = "upload",
    ) -> int:
        documents = self.parse_file(Path(file_path))
        return self.index_documents(user_id, role, doc_key, documents, source_type=source_type)

    def upsert_onboarding_graph(
        self,
        user_id: str,
        role: str,
        doc_key: str,
        profile,
        source: str = "onboarding",
        confidence: float = 1.0,
    ) -> int:
        """Store onboarding questionnaire answers as typed nodes & relations with provenance."""
        uid = str(user_id)
        _, _, graph_store = self._get_store_and_embedder(uid, role)
        graph_store.remove_document(doc_key)

        # Direct attributes (confidence=1.0) and derived check-in patterns (confidence=0.8)
        attributes = []
        if profile.age is not None:
            attributes.append(("life_context", f"age:{uid}:{profile.age}", f"Age {profile.age}", "has_age", confidence))
        if _is_answered(profile.profession):
            val = profile.profession.strip()
            attributes.append(("life_context", f"profession:{uid}:{val.lower()}", val, "has_profession", confidence))
        if _is_answered(profile.interests):
            for item in [p.strip() for p in profile.interests.split(",") if _is_answered(p)]:
                attributes.append(("life_context", f"interest:{uid}:{item.lower()}", item, "has_interest", confidence))
        if _is_answered(profile.relationship_status):
            val = profile.relationship_status.strip()
            attributes.append(
                ("life_context", f"relationship_status:{uid}:{val.lower()}", val, "has_relationship_status", confidence)
            )
        if _is_answered(profile.preferences):
            val = profile.preferences.strip()
            attributes.append(
                ("preference", f"preference:{uid}:{hashlib.sha1(val.encode('utf-8')).hexdigest()[:8]}", val, "has_preference", confidence)
            )
        tone = getattr(profile, "preferred_tone", None)
        if _is_answered(tone):
            val = tone.strip()
            attributes.append(("preference", f"tone:{uid}:{val.lower()}", val, "prefers_tone", confidence))

        # Structured 5-category graph entries from onboarding_json (prototype design)
        extra = _parse_onboarding_json(getattr(profile, "onboarding_json", None))
        check_in = extra.get("check_in") if isinstance(extra.get("check_in"), dict) else {}
        for item in _clean_list(check_in.get("stress_sources"))[:4]:
            attributes.append(("stressor", f"stressor:{uid}:{item.lower()}", item, "has_stressor", confidence))
        for item in _derive_patterns(check_in):
            attributes.append(("pattern", f"pattern:{uid}:{item.lower()}", item, "shows_pattern", 0.8))
        for item in _clean_list(check_in.get("cope"))[:3]:
            attributes.append(("coping", f"coping:{uid}:{item.lower()}", item, "uses_coping", confidence))

        prefs = extra.get("preferences") if isinstance(extra.get("preferences"), dict) else {}
        if _is_answered(prefs.get("style")):
            val = str(prefs["style"]).strip()
            attributes.append(("preference", f"style:{uid}:{val.lower()}", val, "prefers_style", confidence))
        if _is_answered(prefs.get("mood_tracking")) and str(prefs["mood_tracking"]).strip().lower() != "not now":
            val = str(prefs["mood_tracking"]).strip()
            attributes.append(
                ("preference", f"mood_check:{uid}:{val.lower()}", f"Mood check: {val}", "prefers_mood_check", confidence)
            )
        for item in _clean_list(prefs.get("focus_areas"))[:2]:
            attributes.append(
                ("preference", f"goal:{uid}:{item.lower()}", f"Goal: {item}", "has_goal", confidence)
            )

        if not attributes:
            return 0

        # Deduplicate node_ids while preserving order
        seen_nodes = set()
        deduped = []
        for entry in attributes:
            if entry[1] in seen_nodes:
                continue
            seen_nodes.add(entry[1])
            deduped.append(entry)

        ts = datetime.now(timezone.utc).isoformat()
        center_id = f"user:{uid}"
        graph_store.add_node(
            node_id=center_id,
            label=f"user:{uid}",
            entity_type="user",
            document_id=doc_key,
            chunk_id=doc_key,
            user_id=uid,
            source=source,
            timestamp=ts,
            confidence=confidence,
        )

        for entity_type, node_id, label, relation, conf in deduped:
            graph_store.add_node(
                node_id=node_id,
                label=label,
                entity_type=entity_type,
                document_id=doc_key,
                chunk_id=doc_key,
                user_id=uid,
                source=source,
                timestamp=ts,
                confidence=conf,
            )
            graph_store.add_edge(
                source=center_id,
                target=node_id,
                relation=relation,
                document_id=doc_key,
                chunk_id=doc_key,
                weight=conf,
                user_id=uid,
                edge_source=source,
                timestamp=ts,
                confidence=conf,
            )

        graph_store.save()
        return len(deduped)

    def get_user_graph_data(self, user_id: str, role: str) -> dict:
        uid = str(user_id)
        _, _, graph_store = self._get_store_and_embedder(uid, role)
        return graph_store.get_structured_data(user_id=uid)

    def remove_document(self, user_id: str, role: str, doc_key: str) -> Dict[str, int]:
        store, _, graph_store = self._get_store_and_embedder(user_id, role)
        vectors_removed = store.delete_by_doc_id(doc_key)
        graph_stats = graph_store.remove_document(doc_key)
        if self.patient_retriever is not None and role != "clinician":
            self.patient_retriever._bm25_built = False
        return {
            "vectors_removed": vectors_removed,
            "nodes_removed": graph_stats["removed_nodes"],
            "edges_removed": graph_stats["removed_edges"],
        }

    def remove_all_indexed_data(self, user_id: str, role: str) -> Dict:
        """Remove all PKB vectors and graph entries for a user (used on consent withdrawal and full delete)."""
        uid = str(user_id)
        completed: List[str] = []
        failed: Dict[str, str] = {}

        try:
            if role == "clinician":
                self.vector_store_manager.delete_clinician_store(uid)
            else:
                self.vector_store_manager.delete_user_store(uid)
                if self.patient_retriever is not None:
                    self.patient_retriever._bm25_built = False
            completed.append("faiss_store")
        except Exception as e:
            failed["faiss_store"] = type(e).__name__

        try:
            if role == "clinician":
                self.graph_manager.delete_clinician_graph(uid)
            else:
                self.graph_manager.delete_patient_graph(uid)
            completed.append("graph_store")
        except Exception as e:
            failed["graph_store"] = type(e).__name__

        return {"completed": completed, "failed": failed, "ok": len(failed) == 0}

    def purge_user_files(
        self,
        user_id: str,
        role: str,
        extra_file_paths: Iterable[str] = (),
    ) -> Dict:
        uid = str(user_id)
        completed: List[str] = []
        failed: Dict[str, str] = {}

        for raw_path in extra_file_paths:
            if not raw_path:
                continue
            try:
                p = Path(raw_path)
                if p.exists():
                    p.unlink()
            except Exception as e:
                failed[f"file:{Path(raw_path).name}"] = type(e).__name__

        folder = "clinicians" if role == "clinician" else "users"
        for root_dir in (self.base_dir / folder / uid, LEGACY_USER_CONTENT_DIR / folder / uid):
            try:
                if root_dir.exists():
                    shutil.rmtree(root_dir)
            except Exception as e:
                failed[f"dir:{root_dir.name}"] = type(e).__name__

        if not failed:
            completed.append("files")

        return {"completed": completed, "failed": failed, "ok": len(failed) == 0}

    def purge_user_artifacts(
        self,
        user_id: str,
        role: str,
        extra_file_paths: Iterable[str] = (),
    ) -> Dict:
        """Idempotently remove vectors, graph entries, and stored files, reporting partial failures."""
        idx_res = self.remove_all_indexed_data(user_id, role)
        file_res = self.purge_user_files(user_id, role, extra_file_paths=extra_file_paths)
        completed = idx_res["completed"] + file_res["completed"]
        failed = {**idx_res["failed"], **file_res["failed"]}
        return {"completed": completed, "failed": failed, "ok": len(failed) == 0}
