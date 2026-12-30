import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from sqlalchemy.orm import Session

from app.models import ConversationSummary, MemoryItem, MemoryPreference, Message, Mood
from src.chunking.chunker import Chunk
from src.retrieval.retriever import RetrievalResult, is_allowed_for_user
from src.utils.config import config
from src.vectorstore.store import VectorRecord, VectorStoreManager

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Canonical single-value topic slots where newer information contradicts & supersedes old.
_SLOT_PATTERNS = [
    ("job_status", "conversation_fact", 0.90, 0.85, False, re.compile(r"\b(i (?:got|started|found) a new job|i am (?:now )?employed|working as [^.,;!?]+|i (?:lost my job|am unemployed|quit my job|got laid off))\b", re.I)),
    ("sleep_quality", "conversation_fact", 0.88, 0.80, False, re.compile(r"\b(i (?:am sleeping well|sleep well|finally sleep well)|my sleep (?:improved|is better)|i (?:can'?t sleep|have insomnia|sleep poorly|barely sleep))\b", re.I)),
    ("relationship_status", "conversation_fact", 0.92, 0.80, False, re.compile(r"\b(i (?:got married|am married|am single|got divorced|went through a breakup|broke up with [^.,;!?]+|started dating [^.,;!?]+))\b", re.I)),
    ("living_location", "conversation_fact", 0.90, 0.70, False, re.compile(r"\b(i (?:moved to|now live in|live in) [A-Za-z][A-Za-z\s]{1,30})\b", re.I)),
    ("support_availability", "conversation_fact", 0.85, 0.80, False, re.compile(r"\b(i have (?:a therapist|good support|someone to talk to)|i have (?:no one to talk to|nobody to talk to|no support))\b", re.I)),
    ("mood_state", "mood_pattern", 0.68, 0.75, True, re.compile(r"\b(i feel(?:ing)? (?:really |very |so )?(?:happy|calm|hopeful|grateful|better|sad|anxious|worried|overwhelmed|low|depressed|hopeless|numb|stressed|exhausted))\b", re.I)),
]

_EVENT_PATTERNS = [
    ("event_breakup", re.compile(r"\b(breakup|broke up|divorce|separated)\b", re.I)),
    ("event_job_change", re.compile(r"\b(new job|lost my job|laid off|quit my job|fired|promotion)\b", re.I)),
    ("event_exam", re.compile(r"\b(exam|exams|finals|interview|big presentation|deadline)\b", re.I)),
    ("event_loss", re.compile(r"\b(passed away|lost my (?:mom|dad|mother|father|friend|partner)|bereavement|grief|funeral)\b", re.I)),
    ("event_move", re.compile(r"\b(moved to|moving to|relocated)\b", re.I)),
    ("event_health", re.compile(r"\b(diagnosed|hospital|surgery|accident)\b", re.I)),
]

_CONCERN_KEYWORDS = {
    "concern_anxiety": ("anxiety", "anxious", "panic", "worried", "worry"),
    "concern_sleep": ("insomnia", "can't sleep", "cant sleep", "sleepless", "nightmares", "irregular sleep"),
    "concern_stress": ("overwhelmed", "burned out", "burnout", "too much pressure", "stressed out"),
    "concern_work": ("boss", "workload", "coworker", "career", "unemployed", "job loss"),
    "concern_loneliness": ("lonely", "loneliness", "isolated", "alone"),
    "concern_academics": ("exam", "exams", "grades", "thesis", "assignments", "college"),
}

_LOW_MOODS = {"sad", "anxious", "stressed", "angry", "low", "depressed", "overwhelmed", "bad", "down"}
_HIGH_MOODS = {"happy", "calm", "good", "great", "hopeful", "relaxed", "grateful", "okay", "peaceful"}


def _as_utc(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a / na, b / nb))


class MemoryManager:
    """User-isolated long-term memory with contradiction superseding, decay ranking, and safe deletion."""

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        sbert_embedder,
        medcpt_embedder,
    ):
        self.vector_store_manager = vector_store_manager
        self.sbert_embedder = sbert_embedder
        self.medcpt_embedder = medcpt_embedder

    def _get_store_and_embedder(self, user_id: str, role: str):
        uid = str(user_id)
        if role == "clinician":
            return (
                self.vector_store_manager.get_store(f"memory_clinician_{uid}_private", dimension=768),
                self.medcpt_embedder,
            )
        return (
            self.vector_store_manager.get_store(f"memory_{uid}_private", dimension=384),
            self.sbert_embedder,
        )

    def _store_name(self, user_id: str, role: str) -> str:
        uid = str(user_id)
        return f"memory_clinician_{uid}_private" if role == "clinician" else f"memory_{uid}_private"

    def is_memory_enabled(self, db: Session, user_id: int) -> bool:
        pref = db.query(MemoryPreference).filter(MemoryPreference.user_id == user_id).first()
        if pref is None:
            return True
        return bool(pref.memory_enabled)

    def set_memory_enabled(self, db: Session, user_id: int, enabled: bool) -> MemoryPreference:
        pref = db.query(MemoryPreference).filter(MemoryPreference.user_id == user_id).first()
        if pref is None:
            pref = MemoryPreference(user_id=user_id, memory_enabled=bool(enabled))
            db.add(pref)
        else:
            pref.memory_enabled = bool(enabled)
        db.commit()
        db.refresh(pref)
        return pref

    def _embed_and_store(
        self,
        user_id: int,
        role: str,
        doc_key: str,
        text: str,
        metadata: dict,
    ) -> None:
        store, embedder = self._get_store_and_embedder(str(user_id), role)
        store.delete_by_doc_id(doc_key)
        emb = embedder.embed([text])
        meta = dict(metadata)
        meta["doc_id"] = doc_key
        meta["chunk_type"] = "memory"
        meta["context_scope"] = "personal"
        meta["data_type"] = "clinician_private" if role == "clinician" else "user_private"
        meta["user_id"] = str(user_id)
        if role == "clinician":
            meta["clinician_id"] = str(user_id)
        chunk = Chunk(text=text, chunk_id=doc_key, parent_id=None, metadata=meta)
        store.add_chunks([chunk], emb)

    def _remove_embedding(self, user_id: int, role: str, doc_key: str) -> None:
        store, _ = self._get_store_and_embedder(str(user_id), role)
        store.delete_by_doc_id(doc_key)

    def upsert_memory(
        self,
        db: Session,
        user_id: int,
        role: str,
        memory_type: str,
        topic_key: str,
        content: str,
        source: str,
        source_ref_id: Optional[int] = None,
        is_inferred: bool = False,
        confidence: float = 0.9,
        importance: float = 0.6,
        event_at: Optional[datetime] = None,
        supersede_topic: bool = True,
    ) -> MemoryItem:
        clean_content = (content or "").strip()
        norm_new = _normalize_text(clean_content)
        ts = _as_utc(event_at)

        existing = None
        if supersede_topic:
            existing = (
                db.query(MemoryItem)
                .filter(
                    MemoryItem.user_id == user_id,
                    MemoryItem.topic_key == topic_key,
                    MemoryItem.status == "active",
                )
                .order_by(MemoryItem.updated_at.desc())
                .first()
            )
            if existing and _normalize_text(existing.content) == norm_new:
                existing.event_at = ts
                existing.updated_at = datetime.now(timezone.utc)
                db.flush()
                return existing

        new_item = MemoryItem(
            user_id=user_id,
            memory_key=f"mem_{user_id}_{uuid.uuid4().hex[:10]}",
            memory_type=memory_type,
            topic_key=topic_key,
            content=clean_content,
            source=source,
            source_ref_id=source_ref_id,
            is_inferred=bool(is_inferred),
            confidence=f"{max(0.0, min(1.0, float(confidence))):.4f}",
            importance=f"{max(0.0, min(1.0, float(importance))):.4f}",
            status="active",
            supersedes_id=existing.id if existing else None,
            event_at=ts,
        )
        db.add(new_item)
        db.flush()

        if existing is not None:
            existing.status = "superseded"
            existing.superseded_by_id = new_item.id
            existing.updated_at = datetime.now(timezone.utc)
            self._remove_embedding(user_id, role, existing.memory_key)

        self._embed_and_store(
            user_id=user_id,
            role=role,
            doc_key=new_item.memory_key,
            text=new_item.content,
            metadata={
                "source": "memory",
                "source_type": source,
                "memory_key": new_item.memory_key,
                "memory_id": new_item.id,
                "memory_type": memory_type,
                "topic_key": topic_key,
                "is_inferred": bool(is_inferred),
                "confidence": float(new_item.confidence),
                "importance": float(new_item.importance),
                "event_at": ts.isoformat(),
            },
        )
        return new_item

    def extract_candidates(self, text: str, default_source: str = "chat") -> List[dict]:
        """Deterministically extract explicit facts, significant events, recurring concerns, and inferred mood cues."""
        raw = (text or "").strip()
        if not raw:
            return []

        lower = raw.lower()
        candidates: List[dict] = []
        seen_topics = set()

        # 1. Single-value contradiction slots
        for topic_key, mem_type, conf, imp, inferred, pattern in _SLOT_PATTERNS:
            match = pattern.search(raw)
            if match:
                snippet = match.group(0).strip()
                candidates.append(
                    {
                        "memory_type": mem_type,
                        "topic_key": topic_key,
                        "content": snippet[0].upper() + snippet[1:],
                        "is_inferred": inferred,
                        "confidence": conf,
                        "importance": imp,
                        "supersede_topic": True,
                    }
                )
                seen_topics.add(topic_key)

        # 2. Significant life events
        for topic_key, pattern in _EVENT_PATTERNS:
            if pattern.search(raw):
                sentence = raw.strip()
                if len(sentence) > 220:
                    sentence = sentence[:217] + "..."
                candidates.append(
                    {
                        "memory_type": "significant_event",
                        "topic_key": topic_key,
                        "content": sentence,
                        "is_inferred": False,
                        "confidence": 0.88,
                        "importance": 0.90,
                        "supersede_topic": True,
                    }
                )
                seen_topics.add(topic_key)

        # 3. Recurring concerns (marked as inferred!)
        for topic_key, keywords in _CONCERN_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                label = topic_key.replace("concern_", "").replace("_", " ")
                candidates.append(
                    {
                        "memory_type": "recurring_concern",
                        "topic_key": topic_key,
                        "content": f"User mentioned concern related to {label}.",
                        "is_inferred": True,
                        "confidence": 0.70,
                        "importance": 0.82,
                        "supersede_topic": True,
                    }
                )
                seen_topics.add(topic_key)

        # 4. Journal fallback: store concise journal memory if nothing specific matched
        if default_source == "journal" and not candidates:
            trimmed = raw[:240]
            candidates.append(
                {
                    "memory_type": "journal_memory",
                    "topic_key": f"journal_{uuid.uuid4().hex[:8]}",
                    "content": trimmed,
                    "is_inferred": False,
                    "confidence": 0.90,
                    "importance": 0.65,
                    "supersede_topic": False,
                }
            )

        return candidates

    def extract_from_conversation(
        self,
        db: Session,
        user_id: int,
        role: str,
        session_id: int,
        user_message: str,
        message_id: Optional[int] = None,
    ) -> List[MemoryItem]:
        if not self.is_memory_enabled(db, user_id):
            return []

        created: List[MemoryItem] = []
        for cand in self.extract_candidates(user_message, default_source="chat"):
            item = self.upsert_memory(
                db=db,
                user_id=user_id,
                role=role,
                memory_type=cand["memory_type"],
                topic_key=cand["topic_key"],
                content=cand["content"],
                source="chat",
                source_ref_id=message_id,
                is_inferred=cand["is_inferred"],
                confidence=cand["confidence"],
                importance=cand["importance"],
                supersede_topic=cand["supersede_topic"],
            )
            created.append(item)

        self.update_conversation_summary(db, user_id, role, session_id)
        db.commit()
        logger.info(f"Extracted {len(created)} conversation memory item(s)")
        return created

    def extract_from_journal(
        self,
        db: Session,
        user_id: int,
        role: str,
        journal_id: int,
        title: str,
        content: str,
    ) -> List[MemoryItem]:
        if not self.is_memory_enabled(db, user_id):
            return []

        combined = f"{title or ''}. {content or ''}".strip(". ").strip()
        created: List[MemoryItem] = []
        for cand in self.extract_candidates(combined, default_source="journal"):
            item = self.upsert_memory(
                db=db,
                user_id=user_id,
                role=role,
                memory_type=cand["memory_type"],
                topic_key=cand["topic_key"],
                content=cand["content"],
                source="journal",
                source_ref_id=journal_id,
                is_inferred=cand["is_inferred"],
                confidence=cand["confidence"],
                importance=cand["importance"],
                supersede_topic=cand["supersede_topic"],
            )
            created.append(item)
        db.commit()
        logger.info(f"Extracted {len(created)} journal memory item(s)")
        return created

    def extract_from_mood(
        self,
        db: Session,
        user_id: int,
        role: str,
        mood_id: int,
        mood_value: str,
        note: str = "",
    ) -> Optional[MemoryItem]:
        if not self.is_memory_enabled(db, user_id):
            return None

        recent = (
            db.query(Mood)
            .filter(Mood.user_id == user_id)
            .order_by(Mood.created_at.desc())
            .limit(7)
            .all()
        )
        low_count = sum(1 for m in recent if (m.mood or "").strip().lower() in _LOW_MOODS)
        high_count = sum(1 for m in recent if (m.mood or "").strip().lower() in _HIGH_MOODS)

        if len(recent) >= 3 and low_count >= math.ceil(len(recent) * 0.6):
            summary = f"Recent mood trend appears mostly low ({low_count} of last {len(recent)} check-ins)."
            conf = 0.72
        elif len(recent) >= 3 and high_count >= math.ceil(len(recent) * 0.6):
            summary = f"Recent mood trend appears mostly positive ({high_count} of last {len(recent)} check-ins)."
            conf = 0.72
        else:
            summary = f"Latest mood check-in was '{mood_value}'."
            conf = 0.65

        # Always mark mood trend/inference explicitly as inferred, NOT fact.
        item = self.upsert_memory(
            db=db,
            user_id=user_id,
            role=role,
            memory_type="mood_pattern",
            topic_key="mood_trend",
            content=summary,
            source="mood",
            source_ref_id=mood_id,
            is_inferred=True,
            confidence=conf,
            importance=0.75,
            supersede_topic=True,
        )
        if note and note.strip():
            for cand in self.extract_candidates(note, default_source="mood"):
                self.upsert_memory(
                    db=db,
                    user_id=user_id,
                    role=role,
                    memory_type=cand["memory_type"],
                    topic_key=cand["topic_key"],
                    content=cand["content"],
                    source="mood",
                    source_ref_id=mood_id,
                    is_inferred=cand["is_inferred"],
                    confidence=cand["confidence"],
                    importance=cand["importance"],
                    supersede_topic=cand["supersede_topic"],
                )
        db.commit()
        return item

    def update_conversation_summary(
        self,
        db: Session,
        user_id: int,
        role: str,
        session_id: int,
    ) -> Optional[ConversationSummary]:
        messages = (
            db.query(Message)
            .filter(Message.session_id == session_id, Message.sender == "user")
            .order_by(Message.created_at.asc())
            .all()
        )
        if not messages:
            return None

        snippets = []
        for m in messages[-4:]:
            t = re.sub(r"\s+", " ", (m.message or "").strip())
            if t:
                snippets.append(t[:120])
        if not snippets:
            return None

        summary_text = "Recent conversation topics: " + " | ".join(snippets)
        summary = (
            db.query(ConversationSummary)
            .filter(ConversationSummary.session_id == session_id)
            .first()
        )
        if summary is None:
            summary = ConversationSummary(
                user_id=user_id,
                session_id=session_id,
                summary_key=f"sum_{user_id}_{session_id}",
                summary_text=summary_text,
                is_inferred=True,
                confidence="0.7500",
                importance="0.7000",
            )
            db.add(summary)
            db.flush()
        else:
            summary.summary_text = summary_text
            summary.updated_at = datetime.now(timezone.utc)
            db.flush()

        self._embed_and_store(
            user_id=user_id,
            role=role,
            doc_key=summary.summary_key,
            text=summary.summary_text,
            metadata={
                "source": "conversation_summary",
                "source_type": "conversation_summary",
                "memory_key": summary.summary_key,
                "summary_id": summary.id,
                "memory_type": "conversation_summary",
                "topic_key": f"session_{session_id}",
                "is_inferred": True,
                "confidence": 0.75,
                "importance": 0.70,
                "event_at": _as_utc(summary.updated_at).isoformat(),
            },
        )
        return summary

    def correct_memory(
        self,
        db: Session,
        memory_item: MemoryItem,
        role: str,
        new_content: str,
        new_type: Optional[str] = None,
        new_importance: Optional[float] = None,
    ) -> MemoryItem:
        """User correction supersedes old item (keeping history) and marks corrected item as fact."""
        return self.upsert_memory(
            db=db,
            user_id=memory_item.user_id,
            role=role,
            memory_type=new_type or memory_item.memory_type,
            topic_key=memory_item.topic_key,
            content=new_content,
            source="user_edit",
            source_ref_id=memory_item.id,
            is_inferred=False,
            confidence=1.0,
            importance=new_importance if new_importance is not None else float(memory_item.importance),
            supersede_topic=True,
        )

    def retrieve_memories(
        self,
        db: Session,
        query: str,
        user_id: int,
        role: str,
        top_k: Optional[int] = None,
        min_relevance: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> List[RetrievalResult]:
        if not self.is_memory_enabled(db, user_id):
            return []

        top_k = config.get("memory.max_items", 3) if top_k is None else top_k
        min_rel = config.get("memory.min_relevance", 0.25) if min_relevance is None else min_relevance
        half_life_days = float(config.get("memory.recency_half_life_days", 30.0))
        w_rel = float(config.get("memory.weight_relevance", 0.55))
        w_rec = float(config.get("memory.weight_recency", 0.25))
        w_imp = float(config.get("memory.weight_importance", 0.20))

        # Pre-ranking DB filter: owner + active status ONLY.
        active_items = (
            db.query(MemoryItem)
            .filter(
                MemoryItem.user_id == user_id,
                MemoryItem.status == "active",
            )
            .all()
        )
        summaries = (
            db.query(ConversationSummary)
            .filter(ConversationSummary.user_id == user_id)
            .all()
        )
        active_keys = {m.memory_key: m for m in active_items}
        summary_keys = {s.summary_key: s for s in summaries}
        if not active_keys and not summary_keys:
            return []

        store, embedder = self._get_store_and_embedder(str(user_id), role)
        query_emb = embedder.embed_query(query)
        raw_hits = store.search(
            query_emb,
            top_k=max(10, top_k * 4),
            filter_fn=lambda rec: (
                is_allowed_for_user(rec, role, str(user_id))
                and (
                    rec.metadata.get("memory_key") in active_keys
                    or rec.metadata.get("memory_key") in summary_keys
                )
            ),
        )

        ref_now = _as_utc(now)
        ranked: List[tuple[float, RetrievalResult]] = []

        for rec, similarity in raw_hits:
            if similarity < min_rel:
                continue

            mkey = rec.metadata.get("memory_key")
            if mkey in active_keys:
                item = active_keys[mkey]
                event_at = _as_utc(item.event_at)
                importance = float(item.importance)
                confidence = float(item.confidence)
                is_inferred = bool(item.is_inferred)
                mtype = item.memory_type
                source = item.source
            else:
                summ = summary_keys[mkey]
                event_at = _as_utc(summ.updated_at)
                importance = float(summ.importance)
                confidence = float(summ.confidence)
                is_inferred = True
                mtype = "conversation_summary"
                source = "conversation_summary"

            age_days = max(0.0, (ref_now - event_at).total_seconds() / 86400.0)
            recency = max(0.15, math.exp(-age_days / max(1.0, half_life_days)))
            combined_score = (w_rel * float(similarity)) + (w_rec * recency) + (w_imp * importance)

            meta = dict(rec.metadata or {})
            meta.update(
                {
                    "context_scope": "personal",
                    "source": "memory",
                    "source_type": source,
                    "memory_key": mkey,
                    "memory_type": mtype,
                    "is_inferred": is_inferred,
                    "confidence": confidence,
                    "importance": importance,
                    "recency_score": round(recency, 4),
                    "relevance_score": round(float(similarity), 4),
                    "combined_score": round(combined_score, 4),
                }
            )
            enriched_rec = VectorRecord(
                chunk_id=mkey,
                parent_id=None,
                text=rec.text,
                metadata=meta,
                embedding=rec.embedding,
            )
            ranked.append(
                (combined_score, RetrievalResult(chunk=enriched_rec, score=combined_score, source="memory"))
            )

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in ranked[:top_k]]

    def delete_memory_item(self, db: Session, item: MemoryItem, role: str) -> Dict:
        completed: List[str] = []
        failed: Dict[str, str] = {}
        try:
            self._remove_embedding(item.user_id, role, item.memory_key)
            completed.append("memory_embedding")
        except Exception as e:
            failed["memory_embedding"] = type(e).__name__

        if failed:
            return {"completed": completed, "failed": failed, "ok": False}

        # Safely unlink self-FK references so deletion never violates FK constraints.
        db.query(MemoryItem).filter(MemoryItem.supersedes_id == item.id).update(
            {"supersedes_id": None}
        )
        db.query(MemoryItem).filter(MemoryItem.superseded_by_id == item.id).update(
            {"superseded_by_id": None}
        )
        db.delete(item)
        db.commit()
        completed.append("postgres")
        return {"completed": completed, "failed": failed, "ok": True}

    def delete_summary(self, db: Session, summary: ConversationSummary, role: str) -> Dict:
        completed: List[str] = []
        failed: Dict[str, str] = {}
        try:
            self._remove_embedding(summary.user_id, role, summary.summary_key)
            completed.append("summary_embedding")
        except Exception as e:
            failed["summary_embedding"] = type(e).__name__

        if failed:
            return {"completed": completed, "failed": failed, "ok": False}

        db.delete(summary)
        db.commit()
        completed.append("postgres")
        return {"completed": completed, "failed": failed, "ok": True}

    def purge_user_memory_store(self, user_id: int, role: str) -> Dict:
        completed: List[str] = []
        failed: Dict[str, str] = {}
        store_name = self._store_name(str(user_id), role)
        try:
            store, _ = self._get_store_and_embedder(str(user_id), role)
            store.delete_store()
            self.vector_store_manager.stores.pop(store_name, None)
            completed.append("memory_store")
        except Exception as e:
            failed["memory_store"] = type(e).__name__
        return {"completed": completed, "failed": failed, "ok": len(failed) == 0}

    def delete_session_summary(self, db: Session, user_id: int, role: str, session_id: int) -> Dict:
        summary = (
            db.query(ConversationSummary)
            .filter(
                ConversationSummary.user_id == user_id,
                ConversationSummary.session_id == session_id,
            )
            .first()
        )
        if not summary:
            return {"completed": [], "failed": {}, "ok": True}
        return self.delete_summary(db, summary, role)
