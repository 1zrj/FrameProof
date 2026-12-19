-- FrameProof PostgreSQL 17 + pgvector Initial Schema
-- Single-database design replacing MySQL + Qdrant + Redis + RocketMQ.
-- All timestamps are UTC timestamptz; authorization is enforced per query via user_id.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- Reusable updated_at trigger
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- 1. Users & RBAC
CREATE TABLE users (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  username text NOT NULL UNIQUE CHECK (username ~ '^[A-Za-z0-9_]{3,32}$'),
  password_hash text NOT NULL,
  nickname text NOT NULL DEFAULT '',
  role text NOT NULL DEFAULT 'USER' CHECK (role IN ('USER', 'ADMIN')),
  failed_login_count integer NOT NULL DEFAULT 0,
  locked_until timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_users_updated_at
  BEFORE UPDATE ON users FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 2. Opaque Bearer Sessions (replaces Redis auth:session:*)
CREATE TABLE sessions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  token_hash text NOT NULL UNIQUE,
  expires_at timestamptz NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX idx_sessions_user_id ON sessions (user_id);
CREATE INDEX idx_sessions_expires_at ON sessions (expires_at);

-- 3. Uploaded / Imported Media Files
CREATE TABLE media_files (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  filename text NOT NULL,
  storage_key text NOT NULL,
  content_hash text, -- MD5 hex for content-level VideoContext reuse
  size_bytes bigint NOT NULL DEFAULT 0 CHECK (size_bytes >= 0),
  duration_ms integer CHECK (duration_ms IS NULL OR duration_ms >= 0),
  status text NOT NULL DEFAULT 'READY'
    CHECK (status IN ('UPLOADING', 'READY', 'PROCESSING', 'FAILED')),
  source_url text,
  transcript_text text,
  cover_key text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX idx_media_files_user_created ON media_files (user_id, created_at DESC, id DESC);
CREATE INDEX idx_media_files_content_hash ON media_files (content_hash) WHERE content_hash IS NOT NULL;
CREATE TRIGGER trg_media_files_updated_at
  BEFORE UPDATE ON media_files FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 4. Durable Resumable Chunked Upload Sessions (5MB parts)
CREATE TABLE upload_sessions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  filename text NOT NULL,
  total_chunks integer NOT NULL CHECK (total_chunks BETWEEN 1 AND 410),
  size_bytes bigint CHECK (size_bytes IS NULL OR (size_bytes > 0 AND size_bytes <= 2147483648)),
  fingerprint text, -- 64-hex SHA-256 of chunk SHA-256 digests
  uploaded_parts jsonb NOT NULL DEFAULT '{}'::jsonb, -- {"0": "<sha256>", ...}
  media_id uuid REFERENCES media_files(id) ON DELETE SET NULL,
  expires_at timestamptz NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX idx_upload_sessions_user ON upload_sessions (user_id);
CREATE INDEX idx_upload_sessions_expires ON upload_sessions (expires_at) WHERE media_id IS NULL;
CREATE TRIGGER trg_upload_sessions_updated_at
  BEFORE UPDATE ON upload_sessions FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 5. Time-Aligned Multimodal Video Segments (60s windows: ASR + OCR + Evidence Frames)
CREATE TABLE video_segments (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
  start_ms integer NOT NULL CHECK (start_ms >= 0),
  end_ms integer NOT NULL CHECK (end_ms > start_ms),
  transcript text NOT NULL DEFAULT '',
  ocr_texts jsonb NOT NULL DEFAULT '[]'::jsonb,
  evidence_frames jsonb NOT NULL DEFAULT '[]'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (media_id, start_ms)
);

CREATE INDEX idx_video_segments_media_time ON video_segments (media_id, start_ms);

-- 6. 5-Minute Long-Video Chunks + pgvector Embeddings (replaces Qdrant + VectorRepair)
CREATE TABLE video_chunks (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
  start_ms integer NOT NULL CHECK (start_ms >= 0),
  end_ms integer NOT NULL CHECK (end_ms > start_ms),
  summary text NOT NULL DEFAULT '',
  keywords jsonb NOT NULL DEFAULT '[]'::jsonb,
  embedding_model text NOT NULL DEFAULT '',
  embedding vector(1024), -- BGE-M3 default dimension; nullable when embedding degrades
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (media_id, start_ms, embedding_model)
);

CREATE INDEX idx_video_chunks_media_time ON video_chunks (media_id, start_ms);
CREATE INDEX idx_video_chunks_embedding_hnsw
  ON video_chunks USING hnsw (embedding vector_cosine_ops)
  WHERE embedding IS NOT NULL;

-- Versioned summaries for navigation and planning, linked to L1 by segment start times.
CREATE TABLE video_index_nodes (
  media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
  cache_key text NOT NULL,
  level text NOT NULL CHECK (level IN ('L2', 'REDUCE', 'L3')),
  model text NOT NULL,
  prompt_version text NOT NULL,
  payload jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (media_id, cache_key)
);

-- 7. Unified Analysis Jobs (Transactional Outbox + SKIP LOCKED Queue + Checkpoint + DLQ)
CREATE TABLE analysis_jobs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
  job_type text NOT NULL DEFAULT 'ANALYSIS'
    CHECK (job_type IN ('ANALYSIS', 'REVISE', 'TRANSCRIBE', 'URL_IMPORT')),
  mode text NOT NULL DEFAULT 'GENERAL'
    CHECK (mode IN ('GENERAL', 'LEARNING', 'REVIEW', 'CREATION')),
  goal text NOT NULL DEFAULT '',
  goal_digest text NOT NULL, -- sha256(mode + \x1f + goal)
  status text NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued', 'running', 'completed', 'completed_with_warnings', 'failed', 'dead_lettered')),
  stage text NOT NULL DEFAULT 'QUEUED',
  sequence bigint NOT NULL DEFAULT 1,
  -- Multi-stage Checkpoint payloads (resumable across worker restarts/retries)
  plan_json jsonb,
  draft_json jsonb,
  critique_json jsonb,
  result_json jsonb,
  previous_result_json jsonb, -- preserved when a plan revision fails
  evaluation_json jsonb,
  trace_json jsonb,
  -- Queue scheduling, retry & failure ledger fields
  attempts integer NOT NULL DEFAULT 0,
  max_attempts integer NOT NULL DEFAULT 3,
  next_run_at timestamptz NOT NULL DEFAULT now(),
  deadline_at timestamptz NOT NULL DEFAULT (now() + interval '75 minutes'),
  error_type text,
  error_message text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Single-in-flight fence: at most 1 queued/running job per (media_id, job_type, goal_digest)
CREATE UNIQUE INDEX ux_analysis_jobs_active
  ON analysis_jobs (media_id, job_type, goal_digest)
  WHERE status IN ('queued', 'running');

-- Fast worker polling with FOR UPDATE SKIP LOCKED
CREATE INDEX idx_analysis_jobs_poll
  ON analysis_jobs (next_run_at, created_at)
  WHERE status = 'queued';

CREATE INDEX idx_analysis_jobs_lookup
  ON analysis_jobs (media_id, goal_digest, created_at DESC);

CREATE INDEX idx_analysis_jobs_failed
  ON analysis_jobs (created_at DESC)
  WHERE status IN ('failed', 'dead_lettered');

CREATE TRIGGER trg_analysis_jobs_updated_at
  BEFORE UPDATE ON analysis_jobs FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 8. Multi-Turn Follow-Up Q&A History (replaces Redis list)
CREATE TABLE follow_up_messages (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
  goal_digest text NOT NULL,
  question text NOT NULL,
  answer text NOT NULL,
  citations_json jsonb NOT NULL DEFAULT '[]'::jsonb,
  trace_json jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX idx_follow_up_lookup
  ON follow_up_messages (media_id, goal_digest, created_at DESC);

-- 9. User Feedback on Analysis Results
CREATE TABLE agent_feedback (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
  goal_digest text NOT NULL,
  rating smallint NOT NULL CHECK (rating IN (-1, 1)),
  comment text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX idx_agent_feedback_media ON agent_feedback (media_id, created_at DESC);
