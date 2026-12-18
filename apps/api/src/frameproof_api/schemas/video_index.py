"""Navigation metadata. Time ranges and lineage are always assigned by the server."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class KeyFact(BaseModel):
    text: str = Field(min_length=1, max_length=240)
    segment_start_ms: int = Field(ge=0)


class ChapterStart(BaseModel):
    title: Label
    start_ms: int = Field(ge=0)


class Chapter(ChapterStart):
    end_ms: int
    chunk_starts: list[int]
    segment_starts: list[int]


class Summary(BaseModel):
    title: Label
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
    keywords: list[Label] = Field(default_factory=list, max_length=16)
    key_facts: list[KeyFact] = Field(default_factory=list, max_length=8)
    chapters: list[ChapterStart] = Field(default_factory=list, max_length=32)


class IndexNode(Summary):
    cache_key: str = ""
    start_ms: int
    end_ms: int
    chunk_starts: list[int]
    segment_starts: list[int]
    fallback: bool = False


class VideoIndex(BaseModel):
    level: str = "L1"
    windows: list[IndexNode] = Field(default_factory=list)
    overview: IndexNode | None = None
    chapters: list[Chapter] = Field(default_factory=list)
    depth: int = 0
    degraded: bool = False
