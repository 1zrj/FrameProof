"""Opt-in integration checks against the cached, pinned data. No network or DB."""

import json

import pytest

from benchmarks.cli import prepare
from benchmarks.datasets.schema import Case, Segment
from benchmarks.datasets.source import ROOT, Source, digest


@pytest.mark.parametrize("dataset", ["tutorialvqa", "lecturebench"])
def test_pinned_pilot(dataset, tmp_path):
    expected = json.loads((ROOT / "pilot.json").read_bytes())[dataset]
    source = Source(dataset, ROOT / "data/raw" / dataset, local=False)

    pilot = prepare(dataset, source, tmp_path)
    assert pilot["source"]["revision"] == expected["revision"]
    for key in ("sampling", "counts", "video_ids", "case_ids", "sha256"):
        assert pilot[key] == expected[key]
    before = {p.name: digest(p.read_bytes()) for p in tmp_path.iterdir()}
    prepare(dataset, source, tmp_path)
    assert before == {p.name: digest(p.read_bytes()) for p in tmp_path.iterdir()}

    full = prepare(dataset, source, tmp_path, full=True)
    assert set(pilot["case_ids"]) <= set(full["case_ids"])
    for filename, checksum in full["sha256"].items():
        assert digest((tmp_path / filename).read_bytes()) == checksum
    with (tmp_path / "segments.jsonl").open("rb") as segments:
        videos = {Segment.model_validate_json(line).video_id for line in segments}
    splits = {}
    with (tmp_path / "cases.jsonl").open("rb") as cases:
        for line in cases:
            case = Case.model_validate_json(line)
            assert case.video_id in videos
            assert splits.setdefault(case.video_id, case.split) == case.split
    assert len(set(full["case_ids"])) == full["counts"]["eligible"]


async def test_retrieval_pilot(tmp_path):
    from benchmarks.runners.local import METHODS
    from benchmarks.runners.retrieval import run

    summary = await run(tmp_path)
    pilot = json.loads((ROOT / "pilot.json").read_bytes())
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_bytes().splitlines()]
    failures = [
        json.loads(line) for line in (tmp_path / "failures.jsonl").read_bytes().splitlines()
    ]
    assert failures == [r for r in rows if r["failures"]]
    assert len(rows) == 23 * len(METHODS)
    for dataset, expected in pilot.items():
        for method in METHODS:
            selected = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            assert [r["case_id"] for r in selected] == expected["case_ids"]
            result = summary["datasets"][dataset]["methods"][method]
            assert result["degraded"] == 0
            for row in selected:
                assert row["trace"]["model_calls"] == 0
                assert len(row["hits"]) <= 5
                assert bool(row["thresholds"]) == row["answerable"]
                for label in row["thresholds"].values():
                    m = label["metrics"]
                    assert m["recall@1"] <= m["recall@5"] <= m["oracle_recall@5"]
