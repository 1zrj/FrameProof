"""Compare two retrieval methods on exactly the checked-in dev pilot."""

import asyncio
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from benchmarks.datasets.schema import Case, Interval, Segment
from benchmarks.datasets.source import ROOT, digest
from benchmarks.metrics.retrieval import THRESHOLDS, K, score
from benchmarks.runners.local import METHODS, SETTINGS, Video, build_video, search
from frameproof_api.services.pipeline.video_context import WINDOW_MS
from frameproof_api.services.video_index import CHUNK_WINDOW_MS


def load_pilot(folder: Path, expected: dict) -> tuple[dict[str, Video], list[Case]]:
    def checked(name):
        data = (folder / name).read_bytes()
        if digest(data) != expected["sha256"][name]:
            raise ValueError(f"pilot mismatch: {folder / name}. Re-run prepare with seed 42")
        return data.splitlines()

    rows = defaultdict(list)
    for line in checked("segments.jsonl"):
        seg = Segment.model_validate_json(line)
        rows[seg.video_id].append(seg)
    cases = [Case.model_validate_json(line) for line in checked("cases.jsonl")]
    if (
        sorted(rows) != expected["video_ids"]
        or [c.case_id for c in cases] != expected["case_ids"]
        or any(c.split != "dev" or c.video_id not in rows for c in cases)
    ):
        raise ValueError(f"unexpected pilot IDs or splits: {folder}")
    return {vid: build_video(vid, segments) for vid, segments in rows.items()}, cases


async def evaluate(dataset: str, method: str, video: Video, case: Case, *, live=None) -> dict:
    start = perf_counter()
    if live is None:
        hits, trace = await search(video, case.question, method)
    else:
        hits, trace = await live.search(video, case.question)
        print(case.case_id, "full" if trace["full_path"] else "INCOMPLETE", flush=True)
    elapsed = (perf_counter() - start) * 1000
    return scored_row(dataset, method, video, case, hits, trace, elapsed)


def scored_row(dataset, method, video, case, hits, trace, elapsed):
    row = {
        "dataset": dataset,
        "case_id": case.case_id,
        "video_id": case.video_id,
        "method": method,
        "task": case.task_type,
        "answerable": case.answerable,
        "question": case.question,
        "latency_ms": round(elapsed, 4),
        "trace": trace,
        "hits": hits,
        "thresholds": {},
        "failures": ["incomplete_path"] if trace.get("full_path") is False else [],
    }
    if not case.answerable:
        if hits:
            row["failures"].append("nonempty_on_unanswerable")
        return row
    ranked = [Interval(start_ms=h["start_ms"], end_ms=h["end_ms"]) for h in hits]
    for threshold in THRESHOLDS:
        result = score(case, ranked, list(video.intervals.values()), threshold)
        row["thresholds"][str(threshold)] = result
        metrics = result["metrics"]
        if metrics["oracle_recall@5"] < 1:
            row["failures"].append(f"window_limit@{threshold}")
        if metrics["recall@5"] < metrics["oracle_recall@5"]:
            row["failures"].append(f"retrieval_miss@{threshold}")
        if not metrics["recall@1"] and metrics["recall@5"]:
            row["failures"].append(f"late_hit@{threshold}")
    return row


def aggregate(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    result = {
        "count": len(rows),
        "answerable": len(positives),
        "unanswerable": len(negatives),
        "empty_on_unanswerable": sum(not r["hits"] for r in negatives),
        "empty_on_answerable": sum(not r["hits"] for r in positives),
        "refusal_proxy": fmean(not r["hits"] for r in negatives) if negatives else None,
        "false_refusal_proxy": fmean(not r["hits"] for r in positives) if positives else None,
        "mean_latency_ms": round(fmean(r["latency_ms"] for r in rows), 4),
        "degraded": sum(r["trace"]["degraded"] for r in rows),
        "incomplete": sum(r["trace"].get("full_path") is False for r in rows),
        "retries": sum(len(r["trace"].get("retried", [])) for r in rows),
        "thresholds": {},
    }
    if positives:
        for threshold in map(str, THRESHOLDS):
            scores = [r["thresholds"][threshold]["metrics"] for r in positives]
            result["thresholds"][threshold] = {
                k: round(fmean(s[k] for s in scores), 6) for k in scores[0]
            }
    return result


def provenance() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    # The pilot may run on uncommitted code. Fingerprint the scoring and ranking sources.
    api = ROOT.parent
    services = api / "src/frameproof_api/services"
    files = [
        *ROOT.glob("metrics/*.py"),
        *ROOT.glob("runners/*.py"),
        ROOT / "datasets/schema.py",
        services / "retrieval.py",
        services / "reranking.py",
        services / "agent/llm.py",
        services / "ranking.py",
        services / "video_index.py",
        services / "pipeline/video_context.py",
        api / "src/frameproof_api/config.py",
    ]
    return {
        "git_commit": commit,
        "code_sha256": {f.relative_to(api).as_posix(): digest(f.read_bytes()) for f in files},
        "pilot_sha256": digest((ROOT / "pilot.json").read_bytes()),
        "top_k": K,
        "thresholds": THRESHOLDS,
        "lecture_window_ms": WINDOW_MS,
        "summary_window_ms": CHUNK_WINDOW_MS,
        "query_limit": SETTINGS.retrieval_query_limit,
        "candidate_limit": SETTINGS.retrieval_candidate_limit,
        "mmr_weight": SETTINGS.retrieval_mmr_weight,
        "cache": "in-memory segments and extractive summaries, per-query ranking",
        "embedding": None,
        "llm": None,
        "tokens": 0,
        "cost_usd": 0,
        "refusal_proxy": "empty retrieval only",
    }


async def run(output: Path, *, live=None) -> dict:
    pilot = json.loads((ROOT / "pilot.json").read_bytes())
    results = []
    report = {"config": provenance(), "datasets": {}}
    inputs = {name: load_pilot(ROOT / "data/pilot" / name, spec) for name, spec in pilot.items()}
    if live is not None:
        async with asyncio.TaskGroup() as group:
            for videos, _ in inputs.values():
                for vid, video in videos.items():
                    group.create_task(live.index(vid, video))

    for dataset, expected in pilot.items():
        videos, cases = inputs[dataset]
        summary = {
            "revision": expected["revision"],
            "sha256": expected["sha256"],
            "segments_per_video": {vid: len(v.segments) for vid, v in videos.items()},
            "methods": {},
        }
        for method in METHODS if live is None else ("bm25", "frameproof_full"):
            if method == "frameproof_full":

                async def query(case, dataset=dataset, videos=videos):
                    async with live.limit:
                        return await evaluate(
                            dataset, "frameproof_full", videos[case.video_id], case, live=live
                        )

                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(query(case)) for case in cases]
                rows = [task.result() for task in tasks]
            else:
                rows = [await evaluate(dataset, method, videos[c.video_id], c) for c in cases]
            results.extend(rows)
            summary["methods"][method] = {
                **aggregate(rows),
                "by_task": {
                    task: aggregate([r for r in rows if r["task"] == task])
                    for task in sorted({r["task"] for r in rows})
                },
            }
        report["datasets"][dataset] = summary
    if live is not None:
        report["config"].update(live.config())
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in [("results", results), ("failures", [r for r in results if r["failures"]])]:
        (output / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf8",
            newline="\n",
        )
    (output / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    return report
