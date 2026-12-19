from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Split = Literal["train", "dev", "test"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Interval(Record):
    """Half-open interval in milliseconds."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.start_ms >= self.end_ms:
            raise ValueError("empty or reversed interval")
        return self


class Segment(Interval):
    video_id: Text
    transcript: Text
    ocr_texts: list[Text] = Field(default_factory=list)


class Evidence(Interval):
    source: Literal["transcript", "ASR", "OCR"]


class Fact(Record):
    id: Text
    text: Text | None = None
    # Each list is a complete set of required spans. Alternatives are OR-ed.
    evidence: list[Evidence] = Field(min_length=1)
    alternatives: list[Annotated[list[Evidence], Field(min_length=1)]] = Field(default_factory=list)


class Case(Record):
    case_id: Text
    video_id: Text
    split: Split
    task_type: Literal["localization", "text", "multi-hop", "unanswerable"]
    question: Text
    answerable: bool
    reference_answer: Text | None = None
    required_facts: list[Fact] = Field(default_factory=list)
    forbidden_facts: list[Text] = Field(default_factory=list)
    annotation: Literal["human", "model"]
    reviewed_by: Text | None = None
    human_reviewed: bool | None = None

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.answerable != (self.task_type != "unanswerable"):
            raise ValueError("conflicting answerability")
        if self.answerable != bool(self.required_facts):
            raise ValueError("inconsistent evidence")
        if len({f.id for f in self.required_facts}) != len(self.required_facts):
            raise ValueError("duplicate fact id")
        if self.task_type in {"text", "multi-hop"} and self.reference_answer is None:
            raise ValueError("missing reference")
        return self
