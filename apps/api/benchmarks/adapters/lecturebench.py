from collections import Counter

from benchmarks.datasets.corpus import Corpus, identifier, milliseconds, rank
from benchmarks.datasets.schema import Case, Evidence, Fact, Segment
from benchmarks.datasets.source import Source


def _transcripts(source: Source, result: Corpus) -> None:
    licenses = {}
    for i, row in enumerate(source.rows("data/raw/metadata.json")):
        try:
            key = identifier(row["video_id"])
            vid = "lecturebench:" + key
            if vid in result.segments:
                result.issue(vid, "duplicate_video_id", kind="video")
                continue
            try:
                transcript = source.read(f"data/transcripts/{key}.json")
            except FileNotFoundError:
                result.issue(vid, "missing_transcript_file", kind="video")
                continue
            if transcript["video_id"] != key:
                raise ValueError("mismatched transcript")
            parts = []
            for j, s in enumerate(transcript["segments"]):
                try:
                    parts.append(
                        Segment(
                            video_id=vid,
                            transcript=s["text"],
                            start_ms=milliseconds(s["start"]),
                            end_ms=milliseconds(s["end"]),
                        )
                    )
                except (TypeError, ValueError, KeyError):
                    result.issue(f"{vid}#{j}", "invalid_segment", kind="segment")
            if not parts:
                raise ValueError("empty transcript")
            if max(s.end_ms for s in parts) > milliseconds(row["duration_seconds"]):
                result.issue(vid, "captions_exceed_metadata_duration", kind="video")
            result.segments[vid] = sorted(parts, key=lambda s: (s.start_ms, s.end_ms))
            licenses[vid] = row.get("license")
        except (KeyError, TypeError, ValueError):
            result.issue(f"metadata#{i}", "invalid_video", kind="video")
    result.metadata["reported_licenses"] = licenses


def _facts(row: dict) -> list[Fact]:
    spans = row["ground_truth_spans"]
    if not isinstance(spans, list) or type(row["answerable"]) is not bool:
        raise ValueError("missing annotation")
    if not row["answerable"]:
        if spans:
            raise ValueError("unexpected evidence")
        return []
    hops = row["num_hops"]
    if (
        type(hops) is not int
        or hops < 1
        or len(spans) != hops
        or (row["question_type"] == "multi-hop") != (hops > 1)
    ):
        raise ValueError("missing hop")
    facts = []
    for i, s in enumerate(spans, 1):
        if type(s["hop"]) is not int or s["hop"] != i:
            raise ValueError("unexpected hop")
        facts.append(
            Fact(
                id=f"hop{i}",
                text=s.get("description"),
                evidence=[
                    Evidence(
                        start_ms=milliseconds(s["start"]),
                        end_ms=milliseconds(s["end"]),
                        source="ASR",
                    )
                ],
            )
        )
    return facts


def load(source: Source) -> Corpus:
    data = source.read("data/benchmark/benchmark_v1.json")
    pairs = data["qa_pairs"]
    if not isinstance(pairs, list):
        raise ValueError("expected a qa_pairs array")
    manifest = data["manifest"]
    result = Corpus(
        metadata={
            "corpus": "youtube_auto_captions",
            "version": manifest["version"],
            "declared_pairs": manifest["total_pairs"],
            "actual_pairs": len(pairs),
            "split_rule": "no official split, fixed video hash 4:1 dev/test",
            "time_basis": "seconds, bounded by last caption end",
        }
    )
    if len(pairs) != manifest["total_pairs"]:
        result.issue("manifest", "pair_count_mismatch", kind="source")
    _transcripts(source, result)
    ids = Counter(
        x.get("qa_id") for x in pairs if isinstance(x, dict) and isinstance(x.get("qa_id"), str)
    )
    for i, row in enumerate(pairs):
        item = f"qa_pairs#{i}"
        try:
            key = identifier(row["qa_id"])
            item += f":{key}"
            if ids[key] > 1:
                result.issue(item, "duplicate_case_id")
                continue
            vid = "lecturebench:" + identifier(row["video_id"])
            if row["question_type"] in ("visual", "multi-hop-visual"):
                result.issue(item, "requires_visual")
                continue
            if row.get("answerable") is True and (
                not row.get("ground_truth_spans") or not str(row.get("answer") or "").strip()
            ):
                result.issue(item, "missing_annotation")
                continue
            split = "test" if int(rank(0, vid), 16) % 5 == 0 else "dev"
            case = Case(
                case_id=f"{vid}:{split}:{key}",
                video_id=vid,
                split=split,
                task_type=row["question_type"],
                question=row["question"],
                answerable=row["answerable"],
                reference_answer=row.get("answer") or None,
                required_facts=_facts(row),
                annotation="model",
                reviewed_by=row.get("reviewed_by"),
            )
            result.add(case, item)
        except (TypeError, KeyError, ValueError):
            result.issue(item, "invalid_annotation")
    return result
