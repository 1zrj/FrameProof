from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Protocol

import httpx

from frameproof_api.config import Settings, get_settings

logger = logging.getLogger(__name__)


class AsrClient(Protocol):
    async def transcribe(self, audio_path: Path) -> str: ...


class AsrPermanentError(RuntimeError):
    """Non-retriable ASR client error (e.g. missing API key or 4xx other than 429)."""


class OpenAICompatibleAsrClient:
    """Async multipart ASR client compatible with SiliconFlow TeleSpeechASR & OpenAI Whisper."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        base_backoff_seconds: float = 1.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.transport = transport
        self.max_attempts = max(1, max_attempts)
        self.base_backoff_seconds = base_backoff_seconds

    async def transcribe(self, audio_path: Path) -> str:
        if not self.settings.asr_api_key:
            raise AsrPermanentError("ASR_API_KEY is not configured.")

        audio_bytes = audio_path.read_bytes()
        headers = {"Authorization": f"Bearer {self.settings.asr_api_key}"}

        last_error: Exception | None = None
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.asr_timeout_seconds),
            transport=self.transport,
        ) as client:
            for attempt in range(1, self.max_attempts + 1):
                try:
                    # Limit each attempt including time spent streaming the response.
                    async with asyncio.timeout(self.settings.asr_chunk_timeout_seconds):
                        resp = await client.post(
                            self.settings.asr_base_url,
                            headers=headers,
                            data={"model": self.settings.asr_model},
                            files={"file": (audio_path.name, audio_bytes, "audio/mpeg")},
                        )
                    if resp.status_code == 200:
                        payload = resp.json()
                        return str(payload.get("text", "")).strip()

                    if resp.status_code in (408, 429) or resp.status_code >= 500:
                        last_error = RuntimeError(
                            f"Transient ASR HTTP {resp.status_code}: {resp.text[:200]}"
                        )
                    else:
                        raise AsrPermanentError(
                            f"ASR request rejected (HTTP {resp.status_code}): {resp.text[:200]}"
                        )
                except AsrPermanentError:
                    raise
                except (TimeoutError, httpx.HTTPError) as exc:
                    last_error = exc

                if attempt < self.max_attempts:
                    logger.warning(
                        "ASR %s attempt %d failed (%s), retrying",
                        audio_path.name, attempt, type(last_error).__name__,
                    )
                    await asyncio.sleep(self.base_backoff_seconds * (2 ** (attempt - 1)))

        raise RuntimeError(
            f"ASR failed after {self.max_attempts} attempts for {audio_path.name}: {last_error}"
        )
