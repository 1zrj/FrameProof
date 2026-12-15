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
- [x] **Step 1**: Docker Compose (`pgvector/pgvector:pg17`) + FastAPI skeleton + Alembic migration + Argon2id Auth & `pytest`
- [x] **Step 2**: Video upload + HTTP Range streaming + FFmpeg/ASR/dHash/RapidOCR `VideoContext` pipeline
- [x] **Step 3**: Single-pass Video Agent + deterministic `EvidenceVerifier` + `SKIP LOCKED` queue + PG `LISTEN/NOTIFY` SSE
- [x] **Step 4**: Next.js 15 workbench + Studio Slate/Amber design tokens (WCAG AA/AAA) + clickable `[mm:ss]` video player + SSE progress
- [x] **Step 5**: 2-round `Planner -> Executor -> Critic` + `AUTO` mode routing + `pgvector` HNSW hybrid retrieval + plan editor + follow-up Q&A (`searchEvidence` tool) + feedback & rate limiting
- [x] **Step 6**: 5MB resumable chunked upload + SSRF-safe `yt-dlp` URL import + standalone ASR transcript & streaming MP3 audio + offline `/?demo` mode + admin failed-job replay

## Quickstart (Full Stack)

```bash
# 1. Start PostgreSQL 17 + pgvector
cp .env.example .env
docker compose up -d --wait

# 2. Start FastAPI backend (Terminal 1)
cd apps/api
uv sync
uv run alembic upgrade head
uv run uvicorn frameproof_api.main:app --reload

# 3. Start Next.js workbench (Terminal 2)
cd apps/web
npm install
npm run dev
```

- Web Workbench: `http://localhost:3000`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

