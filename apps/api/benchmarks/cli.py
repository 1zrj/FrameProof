"""Prepare and evaluate benchmark samples. Live model calls require --full."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import httpx

from benchmarks.adapters import lecturebench, tutorialvqa
from benchmarks.datasets.source import ROOT, SOURCES, Source, digest, download

ADAPTERS = {"tutorialvqa": tutorialvqa, "lecturebench": lecturebench}
PILOT = {"tutorialvqa": (3, 5), "lecturebench": (2, 4)}


def _lines(records) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records
    ).encode()


def prepare(
    dataset: str, source: Source, output: Path, *, seed: int = 42, full: bool = False
) -> dict:
    corpus = ADAPTERS[dataset].load(source)
    if not source.local:
        exclusions = json.loads((ROOT / "exclusions.json").read_bytes())[dataset]
        for case_id, reason in exclusions.items():
            if corpus.cases.pop(case_id, None):
                corpus.issue(case_id, reason)
        corpus.metadata["spot_check_exclusions"] = exclusions
    videos, per_video = PILOT[dataset]
    selected = list(corpus.cases.values()) if full else corpus.sample(seed, videos, per_video)
    selected.sort(key=lambda case: case.case_id)
    video_ids = sorted({case.video_id for case in selected})
    segments = [s for vid in video_ids for s in corpus.segments[vid]]
    files = {
        "segments.jsonl": _lines(s.model_dump() for s in segments),
        "cases.jsonl": _lines(c.model_dump() for c in selected),
        "issues.jsonl": _lines(corpus.issues),
    }
    counts = corpus.counts()
    manifest = {
        "schema_version": 1,
        "dataset": dataset,
        "source": source.provenance(),
        "metadata": corpus.metadata,
        "sampling": {"mode": "all"}
        if full
        else {
            "mode": "pilot",
            "seed": seed,
            "split": "dev",
            "max_videos": videos,
            "max_per_video": per_video,
            "order": "prefer full quota, localization >5 candidates and distinct targets, "
            "seeded sha256, round robin by span/type",
        },
        "counts": {
            **counts,
            "input_cases": counts["eligible"] + sum(counts["skipped"].values()),
            "not_sampled": len(corpus.cases) - len(selected),
            "selected": len(selected),
            "videos": len(video_ids),
            "segments": len(segments),
            "by_split": Counter(c.split for c in selected),
            "by_task": Counter(c.task_type for c in selected),
        },
        "video_ids": video_ids,
        "case_ids": [c.case_id for c in selected],
        "sha256": {name: digest(data) for name, data in files.items()},
    }
    output.mkdir(exist_ok=True, parents=True)
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument(
        "--suite", choices=["retrieval", "ablation", "dynamic", "cascade"], required=True
    )
    run_parser.add_argument("--output", type=Path)
    run_parser.add_argument(
        "--standalone",
        action="store_true",
        help="also time the last dynamic or cascade variant independently on 150 questions",
    )
    run_parser.add_argument(
        "--full", action="store_true", help="use live models and temporary pgvector"
    )
    sub = commands.add_parser("prepare")
    sub.add_argument("--dataset", choices=SOURCES, required=True)
    sources = sub.add_mutually_exclusive_group()
    sources.add_argument("--download", action="store_true", help="fetch pinned text files")
    sources.add_argument("--source", type=Path, help="custom local root (unverified)")
    sub.add_argument("--output", type=Path)
    mode = sub.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, default=42)
    mode.add_argument("--all", action="store_true", help="export all eligible splits")
    args = parser.parse_args()
    if args.command == "run":
        if args.standalone and args.suite not in ("dynamic", "cascade"):
            parser.error("--standalone requires --suite dynamic or cascade")
        if args.suite in ("ablation", "dynamic", "cascade"):
            from benchmarks.reports.ablation import report
            from benchmarks.runners import ablation, dynamic

            methods = {
                "dynamic": dynamic.METHODS,
                "cascade": dynamic.CASCADE,
                "ablation": ablation.METHODS,
            }[args.suite]
            folder = args.output or ROOT / "data/runs" / f"{args.suite}150"
            try:
                if args.full:
                    asyncio.run(ablation.collect(folder, methods))
                    if args.standalone:
                        asyncio.run(ablation.collect(folder / "standalone", (methods[-1],)))
                summary = report(folder, methods, standalone=args.standalone)
            except (OSError, ValueError) as error:
                parser.error(f"{error}. Use --full to collect missing samples.")
            print(folder / "summary.json")
            print(f"Cases with incomplete stages: {len(summary['incomplete_cases'])}")
            return

        from benchmarks.runners.retrieval import run

        output = args.output or ROOT / "data/runs" / (
            "retrieval-full" if args.full else "retrieval"
        )

        async def compare():
            if not args.full:
                return await run(output)
            from benchmarks.runners.full import live_retrieval

            async with live_retrieval() as live:
                return await run(output, live=live)

        try:
            report = asyncio.run(compare())
        except (OSError, ValueError) as error:
            parser.error(str(error))
        for dataset, detail in report["datasets"].items():
            for method, result in detail["methods"].items():
                print(dataset, method, json.dumps(result["thresholds"]))
        print(output / "summary.json")
        if any(m["incomplete"] for d in report["datasets"].values() for m in d["methods"].values()):
            parser.exit(1, "Incomplete live retrieval. Inspect failures.jsonl before comparing.\n")
        return
    dataset = args.dataset
    root = args.source or ROOT / "data" / "raw" / dataset
    output = args.output or ROOT / "data" / ("all" if args.all else "pilot") / dataset
    try:
        if args.download:
            download(dataset, root)
        source = Source(dataset, root, local=args.source is not None)
        manifest = prepare(dataset, source, output, seed=args.seed, full=args.all)
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as error:
        parser.error(f"{error}. Check --source or use --download for pinned files")
    print(json.dumps(manifest["counts"], sort_keys=True))
    print(output / "manifest.json")
    if not manifest["counts"]["selected"]:
        parser.exit(1, "No eligible samples selected. See issues.jsonl.\n")


if __name__ == "__main__":
    main()
