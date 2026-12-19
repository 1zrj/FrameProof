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
- [x] **Step 8.1** Adaptive video indexing with versioned five-minute summaries, recursive outlines and chapter navigation
- [x] **Step 8.2** Multi-query evidence search with BM25, pgvector, reciprocal rank fusion, reranking and diversity selection
- [x] **Step 8.7** Multi-turn questions with reference resolution, seven video tools and clickable evidence sources
- [x] **Step 8.8** Quality diagnostics for current and archived reports, per-round evidence and follow-up tool activity
- [ ] **Step 9** [Agent benchmark plan and handoff (中文)](./docs/step-9-benchmark.md) · Start with dataset adapters and retrieval evaluation.

## Adaptive video index

Run `uv run alembic upgrade head` in `apps/api` before starting the updated API. Migration `0006_video_index` adds the `video_index_nodes` cache. Existing reports remain accessible. Start a new analysis goal or revise the plan to build an index for older media.

| Layer | Contents and use |
| --- | --- |
| L1 | Original time-aligned ASR and OCR. The executor, critic, verifier and evidence viewer work from original excerpts. |
| L2 | Five-minute windows with topics, summaries, keywords and key facts linked to L1 by segment start time. Dense windows are split and summarized in bounded batches. |
| L3 | Global overview and chapters built from child summaries. Large inputs are recursively reduced. The server validates chapter boundaries and supplies the underlying L2 and L1 time ranges. |

For a new goal, the worker uses local intent rules and an estimated input budget. A focused lookup or short input that fits the planner skips summary generation. For broader tasks, the worker builds L2 as needed. It adds L3 for multiple windows spanning past 30 minutes or exceeding the aggregation budget. The planner uses this navigation context. Raw evidence selection spreads across chapters and keeps a direct ASR/OCR retrieval path. The report drawer links chapters to playback. The job's `trace_json.video_index` records depth, coverage, degradation, cache hits and model usage.

The initial build can incur extra model charges. Cache entries are scoped to one media record and keyed by source content, provider endpoint, model and prompt version. Changes rebuild affected branches on demand. Deleting media cascades to the cache. If summarization fails, the worker retains original excerpts or completed lower layers. Failed generations are retried on the next eligible build.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `INDEX_ENABLED` | true | Enable new summary generation for analysis jobs. Evidence search alone never triggers it. |
| `INDEX_PROMPT_VERSION` | v1 | Bump when changing summarization instructions. |
| `INDEX_INPUT_TOKENS` | 6000 | Estimated content budget per summary request and for selected raw evidence. Excludes prompt overhead and output. |
| `INDEX_MAX_CHILDREN` | 10 | Maximum items merged per request. |
| `INDEX_CONCURRENCY` | 3 | Maximum concurrent local windows per build. |
| `INDEX_TIMEOUT_SECONDS` | 180 | Shared time budget for summary generation, separate from the agent loop. |

## Evidence retrieval

Step 8.2 uses the existing schema. Analysis, evidence search and follow-up tools share the same retrieval code. A short analysis that fits the context budget can use the complete transcript directly.

The retriever keeps the original question and can add complementary searches. Each search ranks raw ASR/OCR and window summaries with BM25 and looks up similar windows with pgvector when embeddings are available. Reciprocal rank fusion combines these lists by segment start time. The reranker sees numbered excerpts of original evidence. Maximal marginal relevance (MMR) then favors distinct evidence over repeated text. Search scores indicate relative relevance within a query and may appear out of order after MMR. An empty candidate set returns no search hits.

Focused analysis adds adjacent segments within the context budget. Overview tasks retain chapter coverage. The worker records query, route and candidate counts, reranking mode, degradation and estimated chat token usage in `trace_json.retrieval`.

The default `adaptive` strategy uses the stored media duration, falling back to the latest segment end time when duration is missing or zero. At 15 minutes or longer it preserves the full rewrite and LLM reranking path. Shorter videos use the following steps.

1. Search once for simple questions. Request extra queries for comparisons, compound questions, multiple question marks or at least 25 whitespace-separated words. The rules recognize English and Chinese comparison and question cues.
2. Rank the fused shortlist with BGE through `POST /rerank` at the configured LLM endpoint. Skip reranking when fewer than two candidates remain.
3. Ask the LLM to review the BGE-ordered shortlist when the question meets the expansion criteria, BGE disagrees with the first fused hit, or the top two scores are close. For scores p ≥ q, a close result satisfies p(1−q) ≤ 3q(1−p). Run MMR on the final ranking.

Each analysis run, evidence search request or follow-up turn shares a budget of one rewrite and one reranking pass across repeated calls. A short-video pass can include one BGE request and one LLM request, in addition to embedding costs. A failed BGE call falls back to LLM reranking of the fused candidates. A failed LLM review keeps the BGE order when available, otherwise the fused order. Failed rewrites use local splitting. Missing window vectors are retried on a later request.

Analysis and follow-up traces include `retrieval.strategy` (`direct`, `local`, `cascade` or `full`), `bge_calls`, `bge_tokens`, `llm_rerank_calls` and the final `reranker`. For BGE calls, `gate` records `complex`, `disagree`, `close`, `skip` or `bge_failed`. BGE usage is separate from the chat token count.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `RETRIEVAL_USE_LLM` | true | Allow retrieval chat calls. Set to false to keep BM25, local query splitting, embeddings and MMR only. |
| `RETRIEVAL_STRATEGY` | adaptive | Set to `full` to use the original flow at every duration, including providers without the rerank endpoint. |
| `RETRIEVAL_LONG_VIDEO_MINUTES` | 15 | Positive duration threshold for full retrieval. |
| `RETRIEVAL_BGE_MODEL` | BAAI/bge-reranker-v2-m3 | Dedicated short-video reranker using the existing `LLM_BASE_URL` and `LLM_API_KEY`. |
| `RETRIEVAL_QUERY_LIMIT` | 3 | Maximum searches including the original. Use 1 to disable expansion. |
| `RETRIEVAL_CANDIDATE_LIMIT` | 32 | Maximum segments per ranking and after fusion. |
| `RETRIEVAL_RERANK_LIMIT` | 10 | Maximum raw excerpts sent together for reranking. |
| `RETRIEVAL_MODEL_TIMEOUT_SECONDS` | 6 | Timeout per rewrite, rerank or embedding request. |
| `RETRIEVAL_MMR_WEIGHT` | 0.7 | Relevance weight. Use 1 for relevance alone. |
| `RETRIEVAL_NEIGHBORS` | 1 | Contiguous segments to include on each side of focused analysis hits. Use 0 to disable. |

## Multi-turn questions

Step 8.7 works directly on Step 8.2 and uses the existing schema. In the report drawer, ask about a detail, then try a follow-up such as “What advantage does the second model have?” The agent uses the most recent ten turns for the same user, video, goal and mode. With history, it makes one additional text-model request to resolve references and searches the video again. If rewriting fails, retrieval uses the original question. The history preserves the user's wording.

| Tool | Scope |
| --- | --- |
| `searchEvidence` | Search original transcript and on-screen text with the Step 8.2 retriever. |
| `getSegmentDetail` | Read a segment at a given time. Long segments support pagination. |
| `getChapterSummary` | Navigate by chapter or a five-minute window using cached summaries or local excerpts. Summaries cannot supply citations. |
| `inspectFrame` | Locate the nearest saved keyframe in the requested segment and return segment-level OCR. Optional image inspection is described below. |
| `searchVisualEvidence` | Search OCR only. Objects without recognized text are outside this search. |
| `compareSegments` | Supply two time-aligned excerpts for a side-by-side comparison. |
| `verifyClaim` | Check for verbatim mentions in ASR or OCR. Otherwise return related passages marked as insufficient. A mention alone cannot establish factual truth. |

The agent has three tool rounds and six tool calls per turn, including the initial history-based lookup. The server checks cited times against evidence returned in that turn. A final response without any valid citation falls back to a request for more detail. Click an evidence source under an answer to jump to its timestamp. Timestamp validation does not establish that every statement follows from its cited source.

`FOLLOWUP_VISION_MODEL` defaults to empty. To enable image inspection, set it to a vision-capable chat model available at the configured `LLM_BASE_URL` and restart the API. Only an `inspectFrame` call can send images, up to two distinct resized JPEGs per turn, using `LLM_API_KEY`. This may incur extra charges. Image descriptions are labeled separately from OCR. Missing frames and unavailable image models fall back to segment OCR when available. The agent never uploads the entire video for a question.

## Report citations and retries

The executor selects IDs from the current round's original ASR and OCR excerpts. The server copies the exact text, source and segment start time from those IDs, then runs the existing verifier against the full video segments. IDs are local to one prompt. Unknown IDs fail validation. Saved reports and the Chrome extension keep the existing evidence array and zero-based references.

An exact match confirms that an excerpt exists at the selected segment. Check claim support and the critic's assessment separately. A timestamp identifies a segment start, usually at one-minute granularity.

For missing or weak evidence alone, the agent can request replacement IDs just for the affected claims. It keeps the original draft if that request fails or the new bindings fail verification. Contradictions or missing requirements can trigger another full round when time and token budgets permit. A failed review with no actionable issue leaves a warning. Inspect `trace_json.round_details` for `execution` and `retry_outcome`. Previously cached reports remain accessible. Start a new goal or revise the plan to generate a fresh report.

## Quality diagnostics

Run `uv run alembic upgrade head` from `apps/api` before starting the updated API and worker. Migration `0007_followup_trace` adds a nullable JSONB column to follow-up history. Existing rows are preserved. New analyses write diagnostics to the existing job trace, available through status, SSE and history. Open `/?demo` for a sample with a partially completed task.

| Metric | Calculation |
| --- | --- |
| Citation match | Share of quotes matching the source and timestamp under the existing verifier's normalization and number checks. |
| Claim support | Share of conclusions classified as `DIRECT` by the rule-based verifier. A valid citation can still contradict the conclusion. This is a heuristic check. |
| Task completion | Share of plan tasks assessed as completed by the final critic. A missing or duplicate assessment leaves the aggregate unavailable. The existing critic request collects these assessments without a separate model call. |
| Timeline coverage | Union of the original segments containing matched citations, clipped to video duration, divided by that duration. A focused question can have low coverage. Unknown duration leaves the rate unavailable. |

The panel shows the final claims, citation matches, invalid references, task reviews and links to evidence. Tasks share a single executor. Retrieval, model calls and timings are reported at run or round level. Each round shows up to 24 selected segment previews and its verification outcome. Elapsed time starts with video context preparation and excludes queue time. Token counts are estimates for this attempt. Older reports display only recorded values.

Each follow-up has its own trace with tool names, outcomes, referenced times, query count, vision calls and elapsed time. The trace omits tool arguments, images and model prompts. Follow-up activity never changes the report's costs or quality metrics.

## Recovery and retention

Step 7 uses the existing Step 6 schema. Restart the API and web app to load the changes. At least one API process must have `WORKER_ENABLED=true`. Workers sharing a database should also share the same storage directory.

| Setting | Default | Behavior |
| --- | ---: | --- |
| `WORKER_LEASE_SECONDS` | 180 | Running jobs renew their lease every third of this interval. |
| `WORKER_REAPER_INTERVAL_SECONDS` | 60 | Check for expired leases at startup and on this interval. Requeue with existing checkpoints or move exhausted jobs to the failed-job ledger. |
| `UPLOAD_GC_INTERVAL_SECONDS` | 300 | Remove expired unfinished uploads and sweep abandoned local chunk, `.part` and `.merge` files older than 24 hours. Also clear expired ASR checkpoints. |
| `ASR_CACHE_TTL_SECONDS` | 7200 | Reuse local per-video ASR chunks across analysis and standalone transcription. The key includes the endpoint, model, start time and audio digest. |
| `ASR_CONCURRENCY` | 4 | Concurrent transcription requests per video, from 1 to 12. Use 1 for sequential requests. Additional workers multiply provider load. |
| `ASR_CHUNK_TIMEOUT_SECONDS` | 60 | Wall time per attempt for each audio chunk. The existing `ASR_TIMEOUT_SECONDS` also applies to HTTP operations. Timeouts and transient errors retry only the affected chunk, up to three attempts in total. |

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

## Chrome 侧边栏扩展

在 Chrome 116 及以上版本中，可以边看视频边使用 FrameProof。扩展直接连接本机 FastAPI（`http://127.0.0.1:8000`）。按上面的 Quickstart 启动 PostgreSQL、API 和 Worker 并配置模型。只有使用“网页工作台”链接才需要启动 Next.js。

1. 在 `apps/web` 下运行 `npm ci` 和 `npm run build:chrome`。已经有构建产物时可跳过。
2. 打开 `chrome://extensions/`，开启“开发者模式”，点击“加载已解压的扩展程序”，选择 `apps/web/dist/chrome`。更新代码后重新构建，并在扩展管理页点击重新加载。
3. 在 YouTube 或 B 站视频页点击工具栏中的 FrameProof 图标。首次在侧边栏单独登录，使用已有账号即可。检查自动填入的链接，或粘贴允许下载的公开链接。B 站链接会保留分 P 参数。
4. 点击“导入视频”，入库后选择模式、填写目标，点击“开始分析”。可以关闭侧边栏，重新打开时会恢复该账号最近选中的任务。“换视频”会清除当前任务的快捷入口，已提交的后台任务仍会运行。
5. 在报告下方继续提问。点击时间戳时，请让原视频标签页处于前台。切换页面后如无法读取或定位，请在目标标签页再次点击工具栏图标。跳转适用于顶层页面中已加载的 HTML5 视频，跨域内嵌播放器可能无法定位。

扩展源码位于 [apps/web/extension](./apps/web/extension)。扩展使用 `activeTab` 临时读取当前标签页，点时间戳时通过 `scripting` 检查页面并设置播放位置。它不会向后端发送视频站点的登录 Cookie。导入使用服务端 yt-dlp，受平台访问限制和网络环境影响。扩展在自己的本地存储中保留登录会话和任务 ID。视频处理、模型调用和相关费用与网页端相同。

