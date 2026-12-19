"""Worker lifecycle checks, using no Docker, external model or application database."""

import json

import pytest
from pydantic import ValidationError

from benchmarks import online

DEFAULTS = {
    "dataset": "lecturebench",
    "sample": 23,
    "methods": ["bm25", "frameproof_local"],
    "confirmed": False,
    "timeout": 6,
    "queryLimit": 3,
    "rerankLimit": 10,
    "llm": "deepseek-ai/DeepSeek-V3.2",
    "embedding": "BAAI/bge-m3",
}


def make_job(folder, **values):
    online.write_json(
        folder / "status.json",
        {"config": {**DEFAULTS, **values}, "state": "queued", "size": 8, "done": 0},
    )
    return online.Job(folder)


@pytest.mark.parametrize(
    "invalid",
    [
        {"dataset": "other"},
        {"methods": []},
        {"methods": ["bm25", "bm25"]},
        {"methods": ["adaptive"]},
        {"timeout": "12"},
        {"rerankLimit": 17},
        {"llm": "unsupported"},
        {"api_key": "not-allowed"},
    ],
)
def test_worker_validates_input(invalid):
    with pytest.raises(ValidationError):
        online.Config.model_validate({**DEFAULTS, **invalid})


@pytest.mark.parametrize(
    "sample,dataset,count",
    [
        (23, "tutorialvqa", 15),
        (23, "lecturebench", 8),
        (150, "tutorialvqa", 100),
        (150, "lecturebench", 50),
    ],
)
def test_selection(sample, dataset, count):
    folder = "pilot" if sample == 23 else "all"
    if not (online.ROOT / "data" / folder / dataset / "cases.jsonl").exists():
        pytest.skip("no local dev data")
    videos, cases = online.inputs(
        online.Config.model_validate({**DEFAULTS, "sample": sample, "dataset": dataset})
    )
    assert len(cases) == count
    assert all(k.startswith(dataset + ":") for k in videos)
    assert all(c.video_id in videos and c.split == "dev" for c in cases.values())


async def test_pilot_progress_and_summary(tmp_path, monkeypatch):
    if not (online.ROOT / "data/pilot/lecturebench/cases.jsonl").exists():
        pytest.skip("no local pilot")

    def disallow_provider():
        pytest.fail("provider not needed")

    monkeypatch.setattr(online, "get_settings", disallow_provider)
    job = make_job(tmp_path)
    observed = []
    publish = job.publish

    def record(**fields):
        publish(**fields)
        if "done" in fields:
            observed.append(json.loads((tmp_path / "status.json").read_bytes())["done"])

    monkeypatch.setattr(job, "publish", record)
    await job.run()
    assert job.status["state"] == "completed"
    assert observed == list(range(1, 17))
    summary = json.loads((tmp_path / "summary.json").read_bytes())
    assert set(summary["datasets"]) == {"lecturebench"}
    for method, stats in job.metrics.items():
        assert stats["count"] == 8 and stats["answerable"] == 5 and stats["cost"] == 0
        scores = summary["datasets"]["lecturebench"]["methods"][method]["thresholds"]
        assert stats["scores"]["0.5"]["r5"] == scores["0.5"]["recall@5"]
    assert len((tmp_path / "results.jsonl").read_bytes().splitlines()) == 16


async def test_cancel_before_indexing(tmp_path, monkeypatch):
    job = make_job(tmp_path, methods=["full"], confirmed=True)
    (tmp_path / "cancel").touch()
    monkeypatch.setattr(online, "inputs", lambda c: pytest.fail("no work after cancel"))
    await job.run()
    assert job.status["state"] == "cancelled" and job.status["done"] == 0
    assert not (tmp_path / "summary.json").exists()


async def test_cancel_during_scoring_keeps_partial_progress(tmp_path, monkeypatch):
    if not (online.ROOT / "data/pilot/lecturebench/cases.jsonl").exists():
        pytest.skip("no local pilot")
    job = make_job(tmp_path)
    evaluate = online.evaluate

    async def cancel_after_first(*args):
        row = await evaluate(*args)
        (tmp_path / "cancel").touch()
        return row

    monkeypatch.setattr(online, "evaluate", cancel_after_first)
    await job.run()
    assert job.status["state"] == "cancelled" and job.status["done"] == 1
    assert len((tmp_path / "results.jsonl").read_bytes().splitlines()) == 1
    assert not (tmp_path / "summary.json").exists()


async def test_failure_sanitizes_messages(tmp_path, monkeypatch):
    job = make_job(tmp_path)

    def fail(config):
        raise RuntimeError("private credentials")

    monkeypatch.setattr(online, "inputs", fail)
    await job.run()
    assert job.status["state"] == "failed" and "private" not in job.status["error"]
    assert not (tmp_path / "summary.json").exists()
