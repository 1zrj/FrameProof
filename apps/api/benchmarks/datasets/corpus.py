from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from itertools import zip_longest

from .schema import Case, Segment
from .source import digest


def milliseconds(value: object) -> int:
    try:
        seconds = Decimal(str(value))
        if not seconds.is_finite() or seconds < 0:
            raise ValueError("invalid timestamp")
        return int((seconds * 1000).to_integral_value(rounding=ROUND_HALF_UP))
    except InvalidOperation as error:
        raise ValueError("invalid timestamp") from error


def identifier(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not value.replace("_", "").replace("-", "").isalnum()
    ):
        raise ValueError("invalid identifier")
    return value


def rank(seed: int, key: str) -> str:
    return digest(f"{seed}:{key}".encode())


@dataclass
class Corpus:
    segments: dict[str, list[Segment]] = field(default_factory=dict)
    cases: dict[str, Case] = field(default_factory=dict)
    issues: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def issue(self, item: str, reason: str, *, kind: str = "case") -> None:
        self.issues.append({"kind": kind, "item": item, "reason": reason})

    def add(self, case: Case, item: str) -> None:
        if case.case_id in self.cases:
            self.issue(item, "duplicate_case_id")
            return
        segments = self.segments.get(case.video_id)
        if not segments:
            self.issue(item, "missing_transcript")
            return
        end = max(s.end_ms for s in segments)
        for fact in case.required_facts:
            for group in [fact.evidence, *fact.alternatives]:
                for span in group:
                    if span.end_ms > end:
                        self.issue(item, "evidence_out_of_bounds")
                        return
                    if not any(
                        s.start_ms < span.end_ms and span.start_ms < s.end_ms for s in segments
                    ):
                        self.issue(item, "no_matching_segment")
                        return
        self.cases[case.case_id] = case

    def sample(self, seed: int, videos: int, per_video: int) -> list[Case]:
        """Sample within dev, cycling through distinct spans or question types first."""
        groups = defaultdict(list)
        for case in self.cases.values():
            if case.split == "dev":
                groups[case.video_id].append(case)

        def priority(video: str) -> tuple[bool, str]:
            # Top-5 is trivial on very small candidate sets. Prefer varied examples.
            rows = groups[video]
            enough = len(rows) >= per_video
            if rows[0].task_type == "localization":
                spans = {c.required_facts[0].evidence[0].model_dump_json() for c in rows}
                enough = len(self.segments[video]) > 5 and len(spans) >= per_video
            return not enough, rank(seed, video)

        selected = []
        for video in sorted(groups, key=priority)[:videos]:
            buckets = defaultdict(list)
            for case in sorted(groups[video], key=lambda c: rank(seed, c.case_id)):
                key = case.task_type
                if key == "localization":
                    key = case.required_facts[0].evidence[0].model_dump_json()
                buckets[key].append(case)
            ordered = [case for turn in zip_longest(*buckets.values()) for case in turn if case]
            selected.extend(ordered[:per_video])
        return selected

    def counts(self) -> dict:
        return {
            "eligible": len(self.cases),
            "eligible_by_split": Counter(c.split for c in self.cases.values()),
            "skipped": Counter(i["reason"] for i in self.issues if i["kind"] == "case"),
            "warnings": Counter(i["reason"] for i in self.issues if i["kind"] != "case"),
        }
