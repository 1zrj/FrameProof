"""Paired live retrieval ablations. Identical provider inputs share one measured response."""

import asyncio
import json
from collections import Counter, defaultdict
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

import httpx
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from benchmarks.datasets.schema import Case, Segment
from benchmarks.datasets.source import ROOT, digest
from benchmarks.metrics.retrieval import K
from benchmarks.runners import dynamic
from benchmarks.runners.full import live_retrieval
from benchmarks.runners.local import build_video, search
from benchmarks.runners.retrieval import provenance, scored_row
from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient
from frameproof_api.services.retrieval import HybridRetrievalService, OpenAIEmbeddingClient

PLAN = ROOT / "ablation150.json"
METHODS = ("full", "no_vector", "no_multi", "no_rerank", "no_mmr", "bm25")
CONCURRENCY = 8
ACTIVE = ContextVar("request_usage")


def load_inputs(datasets=None):
    plan = json.loads(PLAN.read_bytes())
    videos, cases = {}, {}
    for dataset, spec in plan.items():
        if datasets is not None and dataset not in datasets:
            continue
        folder = ROOT / "data/all" / dataset
        wanted = set(spec["case_ids"])
        for name, model in [("cases.jsonl", Case), ("segments.jsonl", Segment)]:
            data = (folder / name).read_bytes()
            if digest(data) != spec["sha256"][name]:
                raise ValueError(f"Unexpected {dataset}/{name}. Prepare --all from pinned data.")
            groups = defaultdict(list)
            for line in data.splitlines():
                raw = json.loads(line)
                if raw["video_id"] not in spec["video_ids"]:
                    continue
                if model is Case:
                    if raw["case_id"] in wanted:
                        case = Case.model_validate(raw)
                        if case.split != "dev" or case.case_id in cases:
                            raise ValueError("invalid split or duplicate ID")
                        cases[case.case_id] = case
                else:
                    groups[raw["video_id"]].append(Segment.model_validate(raw))
            for vid, rows in groups.items():
                videos[vid] = build_video(vid, rows)
        if not wanted <= cases.keys() or not set(spec["video_ids"]) <= videos.keys():
            raise ValueError("incomplete dev inputs")
    if datasets is None and len(cases) != 150:
        raise ValueError("expected 150 cases")
    return videos, cases


async def account(response: httpx.Response):
    await response.aread()
    usage = ACTIVE.get()
    usage["requests"] += 1
    if not response.is_success:
        usage[f"http_{response.status_code}"] += 1
        return
    if response.request.url.path.endswith("/rerank"):
        tokens = dynamic.rerank_tokens(response.json())
        usage["rerank_tokens"] += tokens
        if not tokens:
            usage["unknown_usage"] += 1
        return
    data = response.json().get("usage") or {}
    if not data.get("total_tokens"):
        usage["unknown_usage"] += 1
    if response.request.url.path.endswith("/embeddings"):
        usage["embedding_tokens"] += data.get("total_tokens", 0)
    else:
        usage["input_tokens"] += data.get("prompt_tokens", 0)
        usage["output_tokens"] += data.get("completion_tokens", 0)
        details = data.get("prompt_tokens_details") or {}
        usage["cached_tokens"] += details.get(
            "cached_tokens", data.get("prompt_cache_hit_tokens", 0)
        )


class Calls:
    """One case only. Share rewrites, embeddings and exact ordered rerank inputs."""

    def __init__(self, settings, client):
        self.model = OpenAICompatibleLlmClient(settings, client=client)
        self.embedder = OpenAIEmbeddingClient(settings, client=client)
        self.memo = {}
        self.events = []
        self.start_method()

    def start_method(self):
        self.used = []

    async def invoke(self, stage, args, fn, valid):
        key = (stage, args)
        reused = key in self.memo
        if not reused:
            usage = Counter()
            token = ACTIVE.set(usage)
            start = perf_counter()
            value = None
            try:
                for attempt in range(4):
                    try:
                        value = await fn(*args)
                        if valid(value):
                            break
                    except (RuntimeError, ValueError, httpx.HTTPError):
                        pass
                    value = None
                    if attempt < 3:
                        await asyncio.sleep(0.5 * 2**attempt)
            finally:
                ACTIVE.reset(token)
            event = {
                "stage": stage,
                "ms": round((perf_counter() - start) * 1000, 4),
                "usage": dict(usage),
                "attempts": attempt + 1,
                "ok": value is not None,
            }
            self.events.append(event)
            self.memo[key] = (value, len(self.events) - 1)
        value, index = self.memo[key]
        self.used.append((index, reused))
        if value is None:
            raise RuntimeError(f"unavailable {stage}")
        return value

    async def rewrite_queries(self, query, count):
        return await self.invoke(
            "rewrite", (query, count), self.model.rewrite_queries, lambda x: bool(x[0])
        )

    async def embed(self, text):
        return await self.invoke("vector", (text,), self.embedder.embed, lambda v: v is not None)

    async def rerank_evidence(self, query, excerpts):
        return await self.invoke(
            "rerank",
            (query, tuple(excerpts)),
            self.model.rerank_evidence,
            lambda x: sorted(x[0]) == list(range(len(excerpts))),
        )

    def measurements(self):
        # Query embeddings run concurrently. Only their critical path adds latency.
        stages = Counter()
        usage = Counter()
        extra = 0
        for i, reused in self.used:
            event = self.events[i]
            stage = event["stage"]
            usage.update(event["usage"])
            stages[stage] = max(stages[stage], event["ms"])
            if reused and stage != "vector":
                extra += event["ms"]
        fresh = max(
            (
                self.events[i]["ms"]
                for i, old in self.used
                if not old and self.events[i]["stage"] == "vector"
            ),
            default=0,
        )
        extra += stages["vector"] - fresh
        return {
            "events": [i for i, _ in self.used],
            "usage": dict(usage),
            "stage_ms": dict(stages),
            "restored_ms": round(extra, 4),
        }


class Variant(HybridRetrievalService):
    def __init__(self, db, settings, calls, method, video, *, dedicated=None, query=""):
        changes = {}
        if method == "no_multi" or (
            method in ("dynamic", "cascade") and not dynamic.needs_multi(query)
        ):
            changes["retrieval_query_limit"] = 1
        if method == "no_mmr":
            changes["retrieval_mmr_weight"] = 1.0
        model = dedicated if method in ("bge", "dynamic", "cascade") else calls
        super().__init__(
            db, settings=settings.model_copy(update=changes), model=model, embedder=calls
        )
        self.method = method
        self.video = video

    async def ensure_chunks(self, media_id, segments, windows=()):
        if self.method == "no_vector":
            # Same extractive summary and keywords, without vectors or vector lookups.
            return self.video.chunks
        return await super().ensure_chunks(media_id, segments, windows)

    async def _rerank(self, query, scores, by_time):
        if self.method == "no_rerank":
            self.trace["reranker"] = "local"
            return
        await super()._rerank(query, scores, by_time)


async def paired_case(live, client, video, case, methods=METHODS):
    calls = Calls(live.settings, client)
    rows = []
    for method in methods:
        calls.start_method()
        dedicated = (dynamic.Cascade if method == "cascade" else dynamic.Dedicated)(calls, client)
        start = perf_counter()
        if method == "bm25":
            hits, trace = await search(video, case.question, method)
        else:
            async with AsyncSession(live.engine, expire_on_commit=False) as db:
                service = Variant(
                    db,
                    live.settings,
                    calls,
                    method,
                    video,
                    dedicated=dedicated,
                    query=case.question,
                )
                found = await service.search_evidence(
                    video.segments[0].media_id, case.question, limit=K
                )
                trace = service.trace
                trace["multi_enabled"] = service.settings.retrieval_query_limit > 1
                trace["rerank_model"] = (
                    (dynamic.RERANKER if service.model is dedicated else live.settings.llm_model)
                    if trace["reranker"] == "model"
                    else None
                )
                if method == "cascade":
                    decision = dedicated.decision
                    trace["gate"] = decision
                    if decision["llm_requested"]:
                        trace["model_calls"] += 1
                        if decision["llm_applied"]:
                            trace["rerank_model"] = live.settings.llm_model
                        else:
                            trace["degraded"] = True
                hits = [
                    {
                        "rank": i,
                        **video.intervals[h.start_ms].model_dump(),
                        "score": h.score,
                        "source": video.source,
                    }
                    for i, h in enumerate(found, 1)
                ]
        wall = (perf_counter() - start) * 1000
        trace.update(calls.measurements())
        trace["wall_ms"] = round(wall, 4)
        trace["full_path"] = not trace["degraded"]
        rows.append(
            scored_row(
                case.video_id.split(":")[0],
                method,
                video,
                case,
                hits,
                trace,
                wall + trace["restored_ms"],
            )
        )
    return {"case_id": case.case_id, "events": calls.events, "rows": rows}


async def collect(output: Path, methods=METHODS):
    videos, cases = load_inputs()
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "cases"
    checkpoints.mkdir(exist_ok=True)

    def file(cid):
        return checkpoints / (digest(cid.encode()) + ".json")

    pending = [c for cid, c in cases.items() if not file(cid).exists()]
    meta = output / "config.json"
    if meta.exists() and json.loads(meta.read_bytes())["methods"] != list(methods):
        raise ValueError("output directory belongs to a different suite")
    if not pending:
        return
    async with live_retrieval() as live:
        settings = live.settings.model_copy(update={"retrieval_model_timeout_seconds": 180})
        live.settings = settings
        config = live.config()
        if "dynamic" in methods or "cascade" in methods:
            config.update(
                reranker=dynamic.RERANKER,
                min_words=dynamic.MIN_WORDS,
                compound=dynamic.COMPOUND.pattern,
            )
        if "cascade" in methods:
            config["gate_odds_ratio"] = dynamic.ODDS_RATIO
        signature = {
            **provenance(),
            "plan": digest(PLAN.read_bytes()),
            "settings": config,
            "concurrency": CONCURRENCY,
            "methods": methods,
        }
        if meta.exists() and json.loads(meta.read_bytes()) != json.loads(json.dumps(signature)):
            raise ValueError("run configuration changed, use another output directory")
        meta.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        async with asyncio.TaskGroup() as group:
            for vid in sorted({c.video_id for c in pending}):
                group.create_task(live.index(vid, videos[vid]))
        with (output / "index.jsonl").open("a", encoding="utf8") as log:
            log.write(json.dumps(live.indexes) + "\n")
        limit = asyncio.Semaphore(CONCURRENCY)
        count = 0
        async with AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            http_client=httpx.AsyncClient(event_hooks={"response": [account]}),
            timeout=45,
            max_retries=0,
        ) as client:

            async def task(case):
                nonlocal count
                async with limit:
                    result = await paired_case(live, client, videos[case.video_id], case, methods)
                    path = file(case.case_id)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(json.dumps(result, ensure_ascii=False).encode())
                    tmp.replace(path)
                    count += 1
                    bad = sum(not e["ok"] for e in result["events"])
                    print(f"{count}/{len(pending)} {case.video_id} failed_calls={bad}", flush=True)

            async with asyncio.TaskGroup() as group:
                for case in pending:
                    group.create_task(task(case))
