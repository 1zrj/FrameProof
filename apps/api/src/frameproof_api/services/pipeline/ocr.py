from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol


class OcrEngine(Protocol):
    async def extract_text(self, image_path: Path) -> str: ...


class RapidOcrEngine:
    """Pure-Python ONNX Chinese+English OCR via rapidocr-onnxruntime.

    Lazy-initialized on first call and executed in a worker thread so it never
    slows down FastAPI startup or blocks the asyncio event loop.
    """

    def __init__(self) -> None:
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def _extract_sync(self, image_path: Path) -> str:
        engine = self._get_engine()
        result, _ = engine(str(image_path))
        if not result:
            return ""
        lines: list[str] = []
        for item in result:
            # Each item is [box, text, confidence]
            if len(item) >= 2 and isinstance(item[1], str):
                text = item[1].strip()
                if text:
                    lines.append(text)
        return "\n".join(lines)

    async def extract_text(self, image_path: Path) -> str:
        return await asyncio.to_thread(self._extract_sync, image_path)
