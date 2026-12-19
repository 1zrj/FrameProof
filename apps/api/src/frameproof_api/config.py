from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveFloat
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repo root .env whether invoked from repo root or apps/api
_REPO_ROOT = Path(__file__).resolve().parents[4]
_ENV_FILE = _REPO_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = (
        "postgresql+asyncpg://frameproof:frameproof_dev_password@127.0.0.1:5433/frameproof"
    )
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    session_ttl_hours: int = 24
    login_max_failures: int = 8
    login_lock_minutes: int = 10

    # Media storage & FFmpeg (Step 2)
    storage_dir: str = "./storage"
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB
    stream_sign_secret: str = "frameproof-dev-stream-secret-change-in-prod"
    stream_url_ttl_seconds: int = 3600
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    media_max_frames: int = 5000
    media_process_concurrency: int = 2
    ocr_enabled: bool = True

    # OpenAI-compatible ASR (SiliconFlow TeleSpeechASR / Whisper)
    asr_base_url: str = "https://api.siliconflow.cn/v1/audio/transcriptions"
    asr_api_key: str = ""
    asr_model: str = "TeleAI/TeleSpeechASR"
    asr_timeout_seconds: int = 180
    asr_concurrency: int = Field(default=4, ge=1, le=12)
    asr_chunk_timeout_seconds: PositiveFloat = 60
    asr_cache_ttl_seconds: PositiveFloat = 7200

    # OpenAI-compatible LLM & Agent (Step 3 & Step 5)
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-ai/DeepSeek-V3.2"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    index_prompt_version: str = Field(default="v1", min_length=1)
    index_concurrency: int = Field(default=3, ge=1, le=12)
    index_input_tokens: int = Field(default=6000, ge=1536)
    index_max_children: int = Field(default=10, ge=2, le=32)
    index_timeout_seconds: PositiveFloat = 180
    index_enabled: bool = True
    retrieval_use_llm: bool = True
    retrieval_strategy: Literal["adaptive", "full"] = "adaptive"
    retrieval_long_video_minutes: PositiveFloat = 15
    retrieval_bge_model: str = Field(default="BAAI/bge-reranker-v2-m3", min_length=1)
    retrieval_query_limit: int = Field(default=3, ge=1, le=5)
    retrieval_candidate_limit: int = Field(default=32, ge=20, le=80)
    retrieval_rerank_limit: int = Field(default=10, ge=2, le=16)
    retrieval_model_timeout_seconds: PositiveFloat = 6
    retrieval_mmr_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    retrieval_neighbors: int = Field(default=1, ge=0, le=2)
    followup_vision_model: str = ""
    llm_timeout_seconds: int = 180
    agent_max_rounds: int = 2
    agent_max_duration_seconds: int = 180
    agent_max_estimated_tokens: int = 50000
    ai_rate_limit_user_per_min: int = 10
    ai_rate_limit_global_per_min: int = 60
    worker_enabled: bool = True
    worker_poll_interval_seconds: float = 1.0
    worker_lease_seconds: PositiveFloat = 180.0
    worker_reaper_interval_seconds: PositiveFloat = 60.0
    upload_gc_interval_seconds: PositiveFloat = 300.0
    sse_heartbeat_seconds: float = 15.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_storage_dir(self) -> Path:
        raw = Path(self.storage_dir)
        return raw if raw.is_absolute() else (_REPO_ROOT / raw).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
