"""Self-contained fixtures. Do not move under apps/api/tests (database cleanup)."""

import json
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from benchmarks.adapters import lecturebench, tutorialvqa
from benchmarks.cli import main, prepare
from benchmarks.datasets.corpus import milliseconds
from benchmarks.datasets.schema import Case, Segment
from benchmarks.datasets.source import SOURCES, Source, digest, download


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def tutorial(root, questions, *, test=None):
    segment = {
        "sentence_indexes": {"start": 0, "end": 1},
        "timestamps": {"start": "1.0005", "end": "2.999999"},
        "title": "secret title",
    }
    video = {
        "video_id": "a",
        "transcript": ["A", "B", "C"],
        "segments": [
            segment,
            segment,
            {**segment, "timestamps": {"start": 5, "end": 6}},
            {**segment, "sentence_indexes": {"start": 3, "end": 3}},
            {**segment, "timestamps": {"start": 3, "end": 2}},
        ],
    }
    write(root / "videos.json", [video, {**video, "video_id": "b", "transcript": []}])
    for split, rows in [("train", []), ("dev", questions), ("test", test or [])]:
        write(root / f"{split}.json", rows)
    return Source("tutorialvqa", root, local=True)


def question(**kwargs):
    return {"video_id": "a", "question": "Which?", "answer_start": 0, "answer_end": 1, **kwargs}


def lecture(root, rows):
    write(
        root / "data/raw/metadata.json",
        [
            {"video_id": "v", "duration_seconds": 3},
            {"video_id": "missing", "duration_seconds": 4},
        ],
    )
    write(
        root / "data/transcripts/v.json",
        {
            "video_id": "v",
            "segments": [
                {"start": 0, "end": 1, "text": "first"},
                {"start": 1, "end": 2, "text": "  "},
                {"start": 2.25, "end": 4, "text": "next"},
            ],
        },
    )
    write(
        root / "data/benchmark/benchmark_v1.json",
        {"manifest": {"version": "1.0", "total_pairs": len(rows) + 1}, "qa_pairs": rows},
    )
    return Source("lecturebench", root, local=True)


def pair(key, **kwargs):
    return {
        "video_id": "v",
        "qa_id": key,
        "question_type": "text",
        "answerable": True,
        "answer": "ref",
        "question": "Where?",
        "num_hops": 1,
        "ground_truth_spans": [{"start": 0, "end": 1, "hop": 1}],
        **kwargs,
    }


@pytest.mark.parametrize("value", [-0.0001, "NaN", True, None, "Infinity", "bad"])
def test_bad_seconds(value):
    with pytest.raises(ValueError):
        milliseconds(value)


def test_inclusive_range_alternatives_duplicates_and_invalid_rows(tmp_path):
    source = tutorial(
        tmp_path,
        [
            question(),
            question(question=" Which? "),
            question(question=" "),
            question(question="missing", answer_end=2),
            question(video_id="b"),
            question(answer_start=-1),
            question(answer_end=True),
            None,
            question(question="conflict"),
            question(question="conflict", answer_end=2),
        ],
    )
    corpus = tutorialvqa.load(source)
    assert [s.transcript for s in corpus.segments["tutorialvqa:a"]] == ["A B", "A B"]
    (case,) = corpus.cases.values()
    assert case.reference_answer is None and case.answerable
    (fact,) = case.required_facts
    assert fact.evidence[0].start_ms == 1001
    assert fact.evidence[0].end_ms == 3000
    assert fact.alternatives[0][0].start_ms == 5000
    assert corpus.counts()["skipped"] == {
        "duplicate_case_id": 1,
        "invalid_question_or_indices": 4,
        "missing_transcript": 1,
        "no_matching_segment": 1,
        "conflicting_ranges": 2,
    }
    assert corpus.counts()["warnings"] == {
        "duplicate_candidate": 1,
        "invalid_segment": 2,
        "missing_transcript": 1,
    }


def test_official_split_isolation_and_stable_ids(tmp_path):
    dev = [question(), question(question="Where?")]
    test = [question(question="When?")]
    first = tutorialvqa.load(tutorial(tmp_path, dev, test=test))
    second = tutorialvqa.load(tutorial(tmp_path, dev[::-1], test=test))
    assert first.cases == second.cases
    assert len({c.split for c in first.cases.values()}) == 1
    for c in first.cases.values():
        assert c.split == ("test" if c.question == "When?" else "dev")
    assert first.counts()["skipped"]["video_split_conflict"] == 3 - len(first.cases)


def test_lecture_hops_and_explicit_refusal(tmp_path):
    source = lecture(
        tmp_path,
        [
            pair(
                "a",
                question_type="multi-hop",
                num_hops=2,
                reviewed_by="llm_draft",
                ground_truth_spans=[
                    {"start": 0, "end": 1, "hop": 1, "description": "fact"},
                    {"start": 2.25, "end": 4, "hop": 2},
                ],
            ),
            pair(
                "b",
                question_type="unanswerable",
                answer="",
                answerable=False,
                ground_truth_spans=[],
            ),
            pair("c", answer=""),
            pair("d", ground_truth_spans=[]),
            pair("e", answerable=False),
            pair("f", answerable=None),
            pair("g", question_type="multi-hop", num_hops=2),
        ],
    )
    corpus = lecturebench.load(source)
    a, b = corpus.cases.values()
    assert a.annotation == "model" and a.reviewed_by == "llm_draft" and a.human_reviewed is None
    assert [f.id for f in a.required_facts] == ["hop1", "hop2"]
    assert a.required_facts[1].evidence[0].start_ms == 2250
    assert a.required_facts[0].text == "fact"
    assert not b.answerable and b.reference_answer is None and not b.required_facts
    assert corpus.counts()["skipped"] == {"missing_annotation": 2, "invalid_annotation": 3}
    with pytest.raises(ValidationError):
        Case.model_validate({**a.model_dump(), "answerable": False})


def test_half_open_gap_bounds_and_missing_files(tmp_path):
    corpus = lecturebench.load(
        lecture(
            tmp_path,
            [
                pair("a", ground_truth_spans=[{"start": 1, "end": 2.25, "hop": 1}]),
                pair("b", ground_truth_spans=[{"start": 3, "end": 4.001, "hop": 1}]),
                pair("c", video_id="missing"),
                pair("d", question_type="multi-hop-visual"),
                pair("dup"),
                pair("dup"),
                pair("invalid", video_id="../file"),
            ],
        )
    )
    assert not corpus.cases
    assert corpus.counts()["skipped"] == {
        "no_matching_segment": 1,
        "evidence_out_of_bounds": 1,
        "missing_transcript": 1,
        "requires_visual": 1,
        "duplicate_case_id": 2,
        "invalid_annotation": 1,
    }
    assert corpus.counts()["warnings"] == {
        "pair_count_mismatch": 1,
        "captions_exceed_metadata_duration": 1,
        "missing_transcript_file": 1,
        "invalid_segment": 1,
    }


def test_cli_idempotent_sampling_and_separate_files(tmp_path, monkeypatch):
    source = tutorial(tmp_path, [question(question=f"Where {i}?") for i in range(12)])
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmarks.cli",
            "prepare",
            "--dataset",
            "tutorialvqa",
            "--source",
            str(tmp_path),
            "--output",
            str(out),
        ],
    )
    main()
    files = {p.name: p.read_bytes() for p in out.iterdir()}
    main()
    assert files == {p.name: p.read_bytes() for p in out.iterdir()}
    manifest = json.loads(files["manifest.json"])
    assert manifest["counts"]["selected"] == 5
    assert manifest["counts"]["not_sampled"] == 7
    assert manifest["source"]["revision"] == "local"
    assert manifest["source"]["sha256"]["dev.json"] == digest((tmp_path / "dev.json").read_bytes())
    for filename, checksum in manifest["sha256"].items():
        assert checksum == digest(files[filename])
    for line in files["segments.jsonl"].splitlines():
        assert Segment.model_validate_json(line).transcript == "A B"
    assert b"secret title" not in files["segments.jsonl"]
    ids = [Case.model_validate_json(line).case_id for line in files["cases.jsonl"].splitlines()]
    assert manifest["case_ids"] == ids
    assert prepare("tutorialvqa", source, out, seed=1)["case_ids"] != ids
    assert prepare("tutorialvqa", source, out, full=True)["counts"]["selected"] == 12


def test_checksum_mismatch_and_cache_hit(tmp_path, monkeypatch):
    monkeypatch.setitem(SOURCES["tutorialvqa"], "sha256", {"dev.json": digest(b"[]")})
    source = Source("tutorialvqa", tmp_path, local=False)
    write(tmp_path / "dev.json", [1])
    with pytest.raises(OSError, match="checksum mismatch"):
        source.read("dev.json")
    write(tmp_path / "dev.json", [])
    monkeypatch.setattr("httpx.Client.get", lambda *args: pytest.fail("unexpected network"))
    download("tutorialvqa", tmp_path)
    assert source.read("dev.json") == []


def test_missing_optional_download_does_not_mask_bad_checksum(tmp_path, monkeypatch):
    missing = "data/transcripts/missing.json"
    pinned = {"data/raw/metadata.json": digest(b"[]"), missing: digest(b"{}")}
    monkeypatch.setitem(SOURCES["lecturebench"], "sha256", pinned)

    def fake_get(client, url):
        status = 404 if url.endswith(missing) else 200
        return httpx.Response(status, content=b"[]", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    download("lecturebench", tmp_path)
    assert not (tmp_path / missing).exists()
    assert (tmp_path / "data/raw/metadata.json").read_bytes() == b"[]"
    pinned["data/raw/metadata.json"] = digest(b"other")
    with pytest.raises(OSError, match="checksum mismatch"):
        download("lecturebench", tmp_path)


def test_malformed_split_cannot_silently_erase_results(tmp_path):
    source = tutorial(tmp_path, [question()])
    write(tmp_path / "dev.json", {"rows": []})
    with pytest.raises(ValueError, match="dev.json"):
        tutorialvqa.load(source)
