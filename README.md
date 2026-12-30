# 🧠 MindBridge: Role-Aware Graph-Enhanced Retrieval-Augmented Generation for Mental Health Assistance

> **EMNLP Reproducibility & Application Repository**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![Tests](https://img.shields.io/badge/Offline%20Tests-38%20passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

MindBridge is a privacy-first, modular Retrieval-Augmented Generation (RAG) system and web application for mental-health assistance. It combines role-aware hybrid Graph RAG, dual embedding models, pre-ranking privacy isolation, a consent-first Personal Knowledge Base (PKB), contradiction-aware long-term memory, and a personalized, boundary-safe conversation workflow with per-response feedback.

## Key Features

- **Role-aware hybrid retrieval (Patient / Clinician)** with separate dimension-matched FAISS indexes for SBERT (384-dim) and MedCPT (768-dim), BM25 fusion (RRF), graph expansion, and Cross-Encoder reranking.
- **Pre-ranking access control** enforcing role and `user_id` ownership predicates *before* top-k ranking across FAISS vector search, BM25, and graph traversal.
- **Consent-first Personal Knowledge Base (PKB)** supporting `.txt`, `.pdf`, and `.docx` uploads, journal indexing (only with explicit consent), consent withdrawal removal across SQL/FAISS/graph, JSON export, and retryable partial-failure deletion (`HTTP 207`).
- **Structured Onboarding & Auth** featuring HS256 JWT authentication (`JWT_SECRET_KEY` from environment), an 18+ self-attestation gate, patient-initiated clinician assignment (sharing off by default), and a 5-step onboarding wizard generating a typed 5-category personal graph (`life_context`, `stressor`, `pattern`, `coping`, `preference`).
- **Combined Domain + PKB Context with Epistemic Separation** — prompt context is split into `[DOMAIN EVIDENCE]` and `[PERSONAL CONTEXT]` with `| Fact` vs `| Inferred` provenance labels, and PKB facts are injected only when relevant to the query.
- **Contradiction-Aware Long-Term Memory** covering conversations, journals, significant events, recurring concerns, and rolling mood trends over time — with superseding + bidirectional history links, FAISS vector removal for superseded/deleted entries, relevance–recency–importance ranking, and full user controls (`My Memory` page).
- **Personalized Conversation Workflow & Safety Boundaries** — tone/persona adaptation (`empathetic`, `practical`, `calm`, neutral, clinician), deterministic intent recognition and follow-up gating (at most one optional follow-up when helpful), natural past-conversation callbacks only when relevant, tentative emotion attunement (never claiming to know how the user feels), per-response feedback buttons (`up`/`down` + reason tags) that adapt subsequent replies, and strict non-human / anti-dependence guardrails with crisis helpline surfacing (`1800-599-0019`).
- **Text-Free Audit Logging** — retrieval, dialogue, and feedback logs record only opaque IDs, scopes, retriever names, scores, intent, tone, and enum ratings (never raw queries, journals, mood notes, memory text, or raw `user_id`).
- **Multilingual support** (Lingua language detection + `facebook/nllb-200-distilled-600M` translation) and English / Hindi / Telugu UI locales.
- **Offline unit test suite** (38 tests) plus evaluation and ablation scripts.

## Repository Structure

```text
app/                    # FastAPI app, SQLAlchemy models, schemas, JWT security, routers
  routers/              # auth, chat, history, moods, journals, onboarding, kb,
                        # memory, assignments, suggestions, upload, settings_routes
configs/config.yaml     # Models, chunking, retrieval, PKB, and memory parameters
data/                   # Curated KB and local user content storage
evaluation/             # Evaluation & ablation runners
frontend/               # React + Tailwind web application
scripts/                # CLI ingestion & query scripts
src/
  api/                  # FastAPI entrypoint (main.py), /api/* RAG routes & schemas
  chunking/             # Parent-child chunker
  dialogue/             # DialogueManager (tone, intent, follow-up, cues, guardrails)
  embeddings/           # SBERT (384) and MedCPT (768) embedders
  generation/           # Ollama / Local LLM / Mock generators + labeled context assembly
  graph/                # Global & private GraphStore, builder, expander, retriever
  ingestion/            # Curated KB, DOCX/PDF/TXT parsers, PKBService
  memory/               # MemoryManager (extraction, superseding, decay ranking, deletion)
  pipeline/             # End-to-end RAGPipeline
  query_processing/     # Language detection & translation
  reranker/             # Cross-Encoder / Lightweight rerankers
  retrieval/            # PatientRetriever, ClinicianRetriever, pre-ranking filters
  vectorstore/          # Thread-safe FAISS VectorStoreManager with atomic saves
tests/unit/             # Isolated offline pytest suite (38 tests)
pytest.ini
requirements.txt
requirements-dev.txt
```

---

## System Architecture

```mermaid
flowchart TD
    U["User / Clinician Message"] --> Auth["JWT Auth + Role & Owner Gate"]
    Auth --> MM["MemoryManager<br/>(active, enabled, owner-isolated)"]
    Auth --> DM["DialogueManager<br/>(tone, intent, follow-up, cues, feedback)"]
    MM --> RP["RAGPipeline.query()"]
    DM --> RP
    RP --> GR["Graph Expansion<br/>(global + private graph, user_id filter)"]
    RP --> Ret["Dual-Embedding Retrieval<br/>(SBERT 384 + MedCPT 768 + BM25 + pre-ranking filter)"]
    Ret --> PKB["Relevance-Gated PKB Facts<br/>(max 3, min 0.25)"]
    RP --> Rerank["Reranker (domain + private vectors)"]
    Rerank --> Ctx["Labeled Context Assembly<br/>[DOMAIN EVIDENCE] | [PERSONAL CONTEXT] (Fact vs Inferred)"]
    PKB --> Ctx
    MM --> Ctx
    DM --> Prompt["[DIALOGUE GUIDANCE] + AI Boundary Rules"]
    Ctx --> Gen["LLM Generator (Ollama / Local / Mock)"]
    Prompt --> Gen
    Gen --> Guard["enforce_non_human_boundaries()<br/>+ crisis helpline note"]
    Guard --> Reply["Bot Reply + Per-Response Feedback UI"]
    Reply --> Post["Post-turn Memory Extraction<br/>(contradiction superseding + summary)"]
    Reply --> Log["Text-Free Audit Logs<br/>(IDs, scopes, scores, intent, tone)"]
```

---

## Privacy Isolation & Data Governance

Separate FAISS indexes and personal graphs prevent cross-user and cross-role leakage:

```text
Curated Knowledge Base (shared domain evidence)
├── curated_kb_sbert.index      # 384-dim (CBT / DBT / self-help)
└── curated_kb_medcpt.index     # 768-dim (clinical / biomedical)

Patient Data (owner-isolated)
├── user_{id}_private.index     # 384-dim PKB chunks (consent-gated)
├── memory_{id}_private.index   # 384-dim long-term memories & summaries
└── patient_{id} graph          # Typed nodes & edges with provenance

Clinician Data (owner-isolated)
├── clinician_{id}_private.index         # 768-dim clinician notes
├── memory_clinician_{id}_private.index  # 768-dim clinician memories
└── clinician_{id} graph
```

- Every vector search applies a pre-ranking `filter_fn` (`is_domain_record` / `is_allowed_for_user`) before top-k selection.
- Clinicians can view **only** items a patient has explicitly marked `share_with_clinician=True` **and** only for patients who have assigned them via `ClinicianPatientAssignment`.
- Deleting a document, memory, summary, chat history, or all user data removes SQL rows, FAISS vectors, graph entries, and uploaded files. If any step fails, the API returns `HTTP 207` (`partial_failure`) and keeps database records intact for safe retry.

---

## Long-Term Memory Scoring

Active, owner-isolated memories and rolling session summaries are gated by relevance (`min_relevance: 0.25`, `max_items: 3`) and ranked using:

```text
score = 0.55 * similarity
      + 0.25 * max(0.15, exp(-age_days / 30.0))
      + 0.20 * importance
```

All weights and thresholds are configurable under `memory:` and `retrieval:` in `configs/config.yaml`.

- **Fact vs Inferred:** User-stated facts and user-edited corrections are marked `Fact` (`is_inferred=False`); mood trends, recurring concerns, and rolling chat summaries are marked `Inferred` (`is_inferred=True`).
- **Contradiction handling:** Single-value slots (`job_status`, `sleep_quality`, `relationship_status`, `living_location`, `support_availability`, `mood_state`) supersede older entries, keep the full history chain, and remove superseded vectors from FAISS.

---

## Core Components & Models

| Component | Implementation |
|---|---|
| Chunking | Parent-Child Chunking (`512` / `128`, overlap `2`) |
| Dense Retrieval | FAISS (separate 384-dim & 768-dim indexes) |
| Sparse Retrieval | BM25 + Reciprocal Rank Fusion (`rrf_k: 60`) |
| Graph Retrieval | Global + Private Knowledge Graphs (NetworkX) |
| Patient Embedding | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Clinical Embedding | `ncbi/MedCPT-Article-Encoder` (768-dim) |
| Reranker | `BAAI/bge-reranker-base` (Cross-Encoder) / Lightweight |
| Translation | Lingua + `facebook/nllb-200-distilled-600M` |
| Generator | Ollama (`llama3`) / Local (`microsoft/phi-2`) / Mock |
| Backend / DB | FastAPI + SQLAlchemy + PostgreSQL (SQLite in tests) |
| Frontend | React + Tailwind CSS + Vite |

Pull the Ollama generator model separately:

```bash
ollama pull llama3
```

---

## Installation

Python **3.12** is recommended for the pinned dependencies in `requirements.txt`.

```bash
git clone https://github.com/LovelyDev-06/MindBridge2.0.git
cd MindBridge2.0
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: pytest & httpx for offline tests
```

---

## Web Application Setup

### 1. Environment Variables

Create a `.env` file in the repository root (never commit it):

```env
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/mindbridge
JWT_SECRET_KEY=REPLACE_WITH_A_STRONG_RANDOM_SECRET
```

### 2. Run the Backend

PostgreSQL must be running before starting FastAPI. Tables (including `user_profiles`, `personal_documents`, `clinician_patient_assignments`, `deletion_jobs`, `memory_preferences`, `memory_items`, `conversation_summaries`, and `message_feedback`) are created automatically on startup via `Base.metadata.create_all(bind=engine)`.

```bash
uvicorn src.api.main:app --reload
```

- API base: `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### 3. Run the Frontend

```bash
cd frontend
npm install
npm run dev
```

- Frontend URL: `http://localhost:5173`

---

## Key API Endpoints

| Area | Endpoints |
|---|---|
| Health & RAG | `GET /api/health`, `POST /api/query`, `POST /api/feedback` |
| Auth & Profile | `POST /signup`, `POST /login`, `GET/PUT /onboarding/{user_id}` |
| Clinician Assignments | `GET /assignments/clinicians`, `GET /assignments`, `POST/DELETE /assignments/{clinician_id}` |
| Personal KB | `POST /kb/upload/{user_id}`, `GET /kb/{user_id}`, `GET /kb/{user_id}/graph`, `GET /kb/{user_id}/export`, `PATCH /kb/{doc_id}`, `PATCH /kb/{doc_id}/sharing`, `DELETE /kb/{doc_id}`, `POST /kb/reindex/{user_id}`, `GET /kb/{patient_id}/shared` |
| Long-Term Memory | `GET /memory/{user_id}?include_history=false`, `GET /memory/{user_id}/{memory_id}/history`, `PUT /memory/{user_id}/settings`, `PATCH /memory/{memory_id}`, `DELETE /memory/item/{memory_id}`, `DELETE /memory/summary/{summary_id}`, `DELETE /memory/{user_id}` |
| Chat & Feedback | `POST /chat-session`, `GET /chat-sessions/{user_id}`, `POST /message`, `POST /message/{message_id}/feedback`, `GET /messages/{session_id}`, `DELETE /chat-session/{session_id}` |
| Journals, Moods & Data | `/journal`, `/journals/{user_id}`, `/mood`, `/moods/{user_id}`, `/streak/{user_id}`, `GET /deletion-status/{user_id}`, `DELETE /clear-chat-history/{user_id}`, `DELETE /clear-data/{user_id}` |

---

## Web Application Features

- JWT authentication & role-based dashboards (Patients and Clinicians)
- 5-step scrollable onboarding wizard with explicit consent and radial personal graph preview
- Multilingual AI chatbot with **Helpful / Not helpful** feedback buttons and quick reason tags (*Too long*, *Too short*, *Too many questions*, *Wrong tone*, *Not relevant*)
- **My Notes** page (upload `.txt`/`.pdf`/`.docx`, sharing toggles, JSON export, deletion)
- **My Memory** page (Memory On/Paused toggle, Active / History / Chat summaries tabs, Stated vs Inferred badges, inline edit, delete / delete all)
- **My Profile** page (editable profile, consent controls, assigned clinician management)
- Mood tracking, wellness streak, journaling, self-care tools, chat history, clinician patient view, attachments, dark mode, and English / Hindi / Telugu locales

---

## Running Offline Tests

All unit tests run offline using temporary SQLite databases, temp folders, deterministic fake embeddings, and `MockGenerator` — they never touch your live PostgreSQL database, `indexes/`, `graphs/`, `uploads/`, or `logs/`.

```bash
pytest
```

Current suite: **38 passing tests** covering API contracts, dual-embedding retrieval, pre-ranking role/`user_id` isolation, consent-gated PKB & deletion retries, 5-category onboarding graphs, long-term memory (extraction, superseding, decay/importance ranking, controls), dialogue adaptation, non-human/anti-dependence guardrails, per-message feedback persistence, and text-free log hygiene.

---

## CLI, Evaluation & Ablation

Build curated KB indexes:

```bash
python scripts/ingest.py
```

Run queries:

```bash
python scripts/query.py --role patient --user-id patient_001 --query "I feel anxious."
python scripts/query.py --role clinician --user-id clinician_001 --query "DSM-5 criteria for MDD"
```

Run evaluation & ablation experiments (outputs written to `evaluation/results/`):

```bash
python -m evaluation.run_evaluation
python -m evaluation.run_ablation
```

Datasets (Place under `evaluation/data/`): CounselChat (patient evaluation) and curated clinician benchmark (corpus-aligned evaluation).

---

## Troubleshooting

- Verify CUDA:
  ```bash
  python -c "import torch; print(torch.cuda.is_available())"
  ```
- Verify Ollama:
  ```bash
  ollama ps
  ```
- Verify API readiness:
  ```bash
  curl http://127.0.0.1:8000/api/health
  ```

## Notes

- Hardware: CUDA-enabled NVIDIA GPUs were used for original experiments; CPU execution is supported for testing and smaller workloads.
- Clinical disclaimer: MindBridge provides AI-powered wellness support and decision-support tooling only. It is not a substitute for professional medical, psychological, or psychiatric advice, diagnosis, or treatment.

## License

MIT
