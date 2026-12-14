# FrameProof

**Evidence-grounded Video Agent for long-video understanding.**

Upload a video or paste a link, choose an analysis mode (General, Learning, Review, Creation, or Auto), and get structured conclusions where every claim is anchored to verifiable video timestamps—complete with click-to-seek playback, hybrid long-video search, and multi-turn follow-up Q&A.

## Tech Stack

- **Web**: Next.js 15 (App Router) + TypeScript + Tailwind CSS
- **API & Worker**: Python 3.12 + FastAPI + `uv` + SQLAlchemy 2.0 + Pydantic v2
- **Data Plane**: PostgreSQL 17 + `pgvector` (business data, Checkpoints, `SKIP LOCKED` job queue, `LISTEN/NOTIFY` SSE, HNSW vector search)
- **Multimodal**: FFmpeg + 64-bit dHash frame deduplication + RapidOCR + OpenAI-compatible ASR & LLM

## Build Progress

- [x] **Step 0**: Project initialization & PostgreSQL 17 + `pgvector` schema ([`db/schema.sql`](./db/schema.sql))
- [ ] **Step 1**: Docker Compose (`pgvector/pgvector:pg17`) + FastAPI skeleton + Auth
- [ ] **Step 2**: Video upload + FFmpeg/ASR/dHash/RapidOCR `VideoContext` pipeline
- [ ] **Step 3**: Single-pass Video Agent + deterministic `EvidenceVerifier` + SSE
- [ ] **Step 4**: Next.js workbench + clickable timestamp video player
- [ ] **Step 5**: 2-round `Planner -> Executor -> Critic` + 4 modes + `pgvector` hybrid retrieval + follow-up Q&A
- [ ] **Step 6**: Resumable chunked upload + `yt-dlp` import + E2E tests

