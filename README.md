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
- [x] **Step 7** Worker crash recovery, scheduled temporary-file cleanup, resumable ASR and analysis history

## Recovery and retention

Step 7 uses the existing Step 6 schema. Restart the API and web app to load the changes. At least one API process must have `WORKER_ENABLED=true`. Workers sharing a database should also share the same storage directory.

| Setting | Default | Behavior |
| --- | ---: | --- |
| `WORKER_LEASE_SECONDS` | 180 | Running jobs renew their lease every third of this interval. |
| `WORKER_REAPER_INTERVAL_SECONDS` | 60 | Check for expired leases at startup and on this interval. Requeue with existing checkpoints or move exhausted jobs to the failed-job ledger. |
| `UPLOAD_GC_INTERVAL_SECONDS` | 300 | Remove expired unfinished uploads and sweep abandoned local chunk, `.part` and `.merge` files older than 24 hours. Also clear expired ASR checkpoints. |
| `ASR_CACHE_TTL_SECONDS` | 7200 | Reuse local per-video ASR chunks across analysis and standalone transcription. The key includes the endpoint, model, start time and audio digest. |

ASR checkpoints contain plain text under `STORAGE_DIR/asr-cache`. Deleting a video also clears its checkpoints. A retry can repeat an external request if the process exits before saving the response.

After a refresh the workbench reconnects to the newest active analysis for each video. The open drawer is remembered per user and browser tab. The history menu shows successful reports from the latest 20 analysis and revision jobs for that video. Opening a historical report leaves the live task running.

**Testing** — Use a dedicated PostgreSQL database with pgvector. Set `DATABASE_URL` to that database before running `uv run alembic upgrade head` and `uv run pytest` from `apps/api`. The test fixture truncates application tables before every test.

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

