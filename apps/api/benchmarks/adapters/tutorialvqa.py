from collections import Counter, defaultdict

from benchmarks.datasets.corpus import Corpus, identifier, milliseconds, rank
from benchmarks.datasets.schema import Case, Evidence, Fact, Segment
from benchmarks.datasets.source import Source, digest

SPLITS = ("train", "dev", "test")


def _indices(start: object, end: object) -> tuple[int, int]:
    if type(start) is not int or type(end) is not int or not 0 <= start <= end:
        raise ValueError("invalid sentence indices")
    return start, end


def _segments(video: dict, vid: str, result: Corpus) -> dict:
    sentences = video.get("transcript")
    if not isinstance(sentences, list) or not sentences:
        result.issue(vid, "missing_transcript", kind="video")
        return {}
    by_index = defaultdict(list)
    segments = []
    for i, row in enumerate(video["segments"]):
        try:
            indices = row["sentence_indexes"]
            start, end = _indices(indices["start"], indices["end"])
            if end >= len(sentences):
                raise ValueError("index out of range")
            text = sentences[start : end + 1]
            if any(not isinstance(s, str) or not s.strip() for s in text):
                raise ValueError("missing text")
            times = row["timestamps"]
            span = Evidence(
                start_ms=milliseconds(times["start"]),
                end_ms=milliseconds(times["end"]),
                source="transcript",
            )
            if span in by_index[start, end]:
                result.issue(f"{vid}#{i}", "duplicate_candidate", kind="segment")
                continue
            segments.append(
                Segment(
                    video_id=vid,
                    start_ms=span.start_ms,
                    end_ms=span.end_ms,
                    transcript=" ".join(text),
                )
            )
            by_index[start, end].append(span)
        except (ValueError, TypeError, KeyError):
            result.issue(f"{vid}#{i}", "invalid_segment", kind="segment")
    if segments:
        result.segments[vid] = sorted(segments, key=lambda s: (s.start_ms, s.end_ms))
    return by_index


def load(source: Source) -> Corpus:
    result = Corpus(
        metadata={
            "corpus": "annotated_candidates_only",
            "split_rule": "official rows only, one owner per video (fixed 3:1:1 train/dev/test)",
            "time_basis": "segment timestamps in seconds, zero-based inclusive sentence indices",
        }
    )
    candidates = {}
    for i, video in enumerate(source.rows("videos.json")):
        try:
            vid = "tutorialvqa:" + identifier(video["video_id"])
            if vid in candidates:
                result.issue(vid, "duplicate_video_id", kind="video")
                continue
            candidates[vid] = _segments(video, vid, result)
        except (ValueError, TypeError, KeyError):
            result.issue(f"videos#{i}", "invalid_video", kind="video")

    # There are no upstream question IDs. Repeated text with conflicting ranges is
    # ambiguous, so don't merge unrelated instructions into alternative answers.
    rows = defaultdict(list)
    partitions = defaultdict(set)
    for split in SPLITS:
        for i, row in enumerate(source.rows(f"{split}.json")):
            item = f"{split}#{i}"
            try:
                vid = "tutorialvqa:" + identifier(row["video_id"])
                question = row["question"]
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("missing question")
                indices = _indices(row["answer_start"], row["answer_end"])
                partitions[vid].add(split)
                rows[vid, split, question.strip()].append((item, indices))
            except (ValueError, TypeError, KeyError):
                result.issue(item, "invalid_question_or_indices")

    owners = {}
    for vid, available in partitions.items():
        choices = [s for s in ("train", "train", "train", "dev", "test") if s in available]
        owners[vid] = choices[int(rank(0, vid), 16) % len(choices)]
    result.metadata["video_owners"] = owners
    result.metadata["official_video_counts"] = Counter(
        split for available in partitions.values() for split in available
    )
    for (vid, split, question), group in rows.items():
        if len({indices for _, indices in group}) > 1:
            for item, _ in group:
                result.issue(item, "conflicting_ranges")
            continue
        for item, _ in group[1:]:
            result.issue(item, "duplicate_case_id")
        item, indices = group[0]
        if vid not in result.segments:
            result.issue(item, "missing_transcript")
            continue
        spans = candidates[vid].get(indices)
        if not spans:
            result.issue(item, "no_matching_segment")
            continue
        if owners[vid] != split:
            result.issue(item, "video_split_conflict")
            continue
        fact = Fact(id="span", evidence=spans[:1], alternatives=[[s] for s in spans[1:]])
        case = Case(
            case_id=f"{vid}:{split}:{digest(question.encode())[:20]}",
            video_id=vid,
            split=split,
            task_type="localization",
            question=question,
            answerable=True,
            required_facts=[fact],
            annotation="human",
        )
        result.add(case, item)
    return result
