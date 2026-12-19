"""Local Benchmark Center worker. Only accepts a server-generated job ID."""

import asyncio
import json
import re
import sys
import time
from collections import Counter
from contextlib import AsyncExitStack
from pathlib import Path
from statistics import median
from typing import Literal

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from benchmarks.datasets.source import ROOT, digest
from benchmarks.metrics.retrieval import K
from benchmarks.reports.ablation import PRICE, cost
from benchmarks.runners.ablation import ACTIVE, account, load_inputs
from benchmarks.runners.full import FullRetrieval, temporary_database
from benchmarks.runners.retrieval import aggregate, evaluate, load_pilot, provenance, scored_row
from frameproof_api.config import get_settings
from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient
from frameproof_api.services.reranking import needs_multi
from frameproof_api.services.retrieval import HybridRetrievalService, OpenAIEmbeddingClient

LOCAL = {"bm25", "frameproof_local"}
Method = Literal["bm25", "frameproof_local", "adaptive", "full", "bge", "dynamic", "cascade"]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dataset: Literal["both", "tutorialvqa", "lecturebench"]
    sample: Literal[23, 150]
    methods: list[Method] = Field(min_length=1, max_length=7)
    llm: Literal["deepseek-ai/DeepSeek-V3.2", "Qwen/Qwen3-8B"]
    embedding: Literal["BAAI/bge-m3", "BAAI/bge-large-zh-v1.5"]
    timeout: int = Field(ge=2, le=60)
    queryLimit: int = Field(ge=1, le=5)
    rerankLimit: int = Field(ge=2, le=16)
    confirmed: bool

    @property
    def live(self):
        return bool(set(self.methods) - LOCAL)

    @model_validator(mode="after")
    def check(self):
        if len(set(self.methods)) != len(self.methods) or (self.live and not self.confirmed):
            raise ValueError("Invalid selection or missing provider consent")
        return self


def inputs(config: Config):
    datasets = ["tutorialvqa", "lecturebench"] if config.dataset == "both" else [config.dataset]
    if config.sample == 150:
        return load_inputs(datasets)
    plan = json.loads((ROOT / "pilot.json").read_bytes())
    videos, cases = {}, {}
    for dataset in datasets:
        vs, cs = load_pilot(ROOT / "data/pilot" / dataset, plan[dataset])
        videos.update(vs)
        cases.update({c.case_id: c for c in cs})
    return videos, cases


class BgeOnly(OpenAICompatibleLlmClient):
    async def rerank_evidence(self, query, excerpts):
        order, tokens, _ = await self.rank_with_scores(query, excerpts)
        return order, tokens


class ForcedCascade(HybridRetrievalService):
    async def _use_cascade(self, media_id, segments):
        return True


async def online_row(live, client, video, case, method):
    settings = live.settings.model_copy(
        update={"retrieval_strategy": "adaptive" if method == "adaptive" else "full"}
    )
    if method == "dynamic" and not needs_multi(case.question):
        settings.retrieval_query_limit = 1
    model = BgeOnly if method in ("dynamic", "bge") else OpenAICompatibleLlmClient
    service = ForcedCascade if method == "cascade" else HybridRetrievalService
    usage = Counter()
    token = ACTIVE.set(usage)
    start = time.perf_counter()
    try:
        async with AsyncSession(live.engine, expire_on_commit=False) as db:
            retriever = service(
                db,
                settings=settings,
                model=model(settings, client=client),
                embedder=OpenAIEmbeddingClient(settings, client=client),
            )
            found = await retriever.search_evidence(
                video.segments[0].media_id, case.question, limit=K
            )
    finally:
        ACTIVE.reset(token)
    if any(usage.get(f"http_{code}") for code in (400, 401, 402, 403, 404, 422)):
        raise WorkerError("模型接口拒绝了请求，请核对模型 ID、账户权限及余额。")
    trace = retriever.trace
    if trace["degraded"]:
        # A timed-out request can be billed without returning provider usage.
        usage["unknown_usage"] += 1
    trace.update(usage=dict(usage), full_path=not trace["degraded"])
    if model is BgeOnly:
        trace["strategy"] = method
        trace["bge_calls"] = trace["llm_rerank_calls"]
        trace["model_calls"] -= trace["llm_rerank_calls"]
        trace["llm_rerank_calls"] = 0
        if trace["reranker"] == "model":
            trace["reranker"] = "bge"
    hits = [
        {
            "rank": i,
            **video.intervals[h.start_ms].model_dump(),
            "score": h.score,
            "source": video.source,
        }
        for i, h in enumerate(found, 1)
    ]
    return scored_row(
        case.video_id.split(":")[0],
        method,
        video,
        case,
        hits,
        trace,
        (time.perf_counter() - start) * 1000,
    )


def write_json(path: Path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
    # Readers on Windows may briefly hold the old version open.
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02)


class WorkerError(Exception):
    pass


class Cancelled(Exception):
    pass


def snapshot(rows, priced):
    metrics = aggregate(rows)
    tokens = Counter()
    for row in rows:
        tokens.update(row["trace"].get("usage", {}))
    return {
        "count": len(rows),
        "answerable": metrics["answerable"],
        "degraded": metrics["degraded"],
        "median": median(r["latency_ms"] for r in rows),
        "cost": cost(tokens) if priced and not tokens["unknown_usage"] else None,
        "scores": {
            t: {"r1": m["recall@1"], "r5": m["recall@5"]} for t, m in metrics["thresholds"].items()
        },
    }


class Job:
    def __init__(self, directory):
        self.path = directory
        self.status = json.loads((directory / "status.json").read_bytes())
        self.rows = []
        self.metrics = {}

    def publish(self, **fields):
        self.status.update(fields, updated=int(time.time() * 1000))
        write_json(self.path / "status.json", self.status)

    def check_cancel(self):
        if (self.path / "cancel").exists():
            raise Cancelled

    async def run(self):
        # A single large video or high timeout can take minutes between progress events.
        async def heartbeat():
            while True:
                await asyncio.sleep(20)
                self.publish()

        async with asyncio.TaskGroup() as group:
            pulse = group.create_task(heartbeat())
            try:
                await self.execute()
            finally:
                pulse.cancel()

    async def execute(self):
        error = None
        try:
            config = Config.model_validate(self.status["config"])
            self.publish(state="running", stage="校验开发集")
            self.check_cancel()
            videos, cases = inputs(config)
            if len(cases) != self.status["size"]:
                raise WorkerError("题目数量与所选清单不符，请重新准备数据集。")
            async with AsyncExitStack() as stack:
                live = client = None
                priced = False
                summary = {"datasets": {}}
                if config.live:
                    settings = get_settings().model_copy(
                        update={
                            "llm_model": config.llm,
                            "embedding_model": config.embedding,
                            "retrieval_bge_model": "BAAI/bge-reranker-v2-m3",
                            "retrieval_use_llm": True,
                            "retrieval_model_timeout_seconds": config.timeout,
                            "retrieval_query_limit": config.queryLimit,
                            "retrieval_rerank_limit": config.rerankLimit,
                        }
                    )
                    if not settings.llm_api_key or settings.embedding_dim != 1024:
                        raise WorkerError("请检查服务端 LLM_API_KEY 和 1024 维向量配置。")
                    priced = (
                        config.llm == "deepseek-ai/DeepSeek-V3.2"
                        and config.embedding == "BAAI/bge-m3"
                        and settings.llm_base_url.rstrip("/") == "https://api.siliconflow.cn/v1"
                    )
                    summary.update(
                        timeout_s=config.timeout,
                        config={
                            "llm": config.llm,
                            "embedding": config.embedding,
                            "bge": settings.retrieval_bge_model,
                            "query_limit": config.queryLimit,
                            "rerank_limit": config.rerankLimit,
                            "mmr_weight": settings.retrieval_mmr_weight,
                            "candidate_limit": settings.retrieval_candidate_limit,
                        },
                    )
                    if "adaptive" in config.methods:
                        summary["threshold_minutes"] = settings.retrieval_long_video_minutes
                    if priced:
                        summary["price_cny_per_million"] = PRICE
                    self.publish(stage="启动独立 pgvector")
                    engine = await stack.enter_async_context(temporary_database())
                    live = FullRetrieval(engine, settings)
                    client = await stack.enter_async_context(
                        AsyncOpenAI(
                            api_key=settings.llm_api_key,
                            base_url=settings.llm_base_url,
                            http_client=httpx.AsyncClient(event_hooks={"response": [account]}),
                            timeout=config.timeout,
                            max_retries=0,
                        )
                    )
                    for i, (vid, video) in enumerate(videos.items()):
                        self.check_cancel()
                        self.publish(stage=f"构建索引 · {i + 1} / {len(videos)}")
                        await live.index(vid, video)
                    summary["index_usage"] = dict(live.usage)
                self.check_cancel()
                self.publish(stage="检索与评分")
                grouped = {m: [] for m in config.methods}
                with (self.path / "results.jsonl").open("x", encoding="utf8") as output:

                    async def one(case):
                        video = videos[case.video_id]
                        for method in config.methods:
                            self.check_cancel()
                            if method in LOCAL:
                                row = await evaluate(
                                    case.video_id.split(":")[0], method, video, case
                                )
                            else:
                                row = await online_row(live, client, video, case, method)
                            output.write(
                                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                            )
                            output.flush()
                            grouped[method].append(row)
                            self.rows.append(row)
                            self.metrics[method] = snapshot(
                                grouped[method], priced or method in LOCAL
                            )
                            self.publish(
                                done=len(self.rows),
                                metrics=self.metrics,
                                last={
                                    "id": case.case_id,
                                    "method": method,
                                    "ms": row["latency_ms"],
                                    "degraded": row["trace"]["degraded"],
                                },
                            )
                            await asyncio.sleep(0)

                    # Bound outstanding provider calls and finish cleanup before publishing success.
                    queue = iter(cases.values())

                    async def consume():
                        for case in queue:
                            await one(case)

                    async with asyncio.TaskGroup() as group:
                        for _ in range(4 if live else 1):
                            group.create_task(consume())
                self.check_cancel()
                self.publish(stage="保存评测报告")
                for dataset in {r["dataset"] for r in self.rows}:
                    summary["datasets"][dataset] = {
                        "methods": {
                            m: aggregate([r for r in rows if r["dataset"] == dataset])
                            for m, rows in grouped.items()
                        }
                    }
                sources = provenance()
                summary["git_commit"] = sources["git_commit"]
                summary["manifest_sha256"] = digest(
                    (
                        ROOT / ("pilot.json" if config.sample == 23 else "ablation150.json")
                    ).read_bytes()
                )
                summary["code_sha256"] = sources["code_sha256"]
                summary["code_sha256"]["benchmarks/online.py"] = digest(Path(__file__).read_bytes())
                write_json(self.path / "summary.json", summary)
            self.check_cancel()
            self.publish(state="completed", stage="评测完成")
            return
        except Exception as exc:
            while isinstance(exc, ExceptionGroup):
                exc = exc.exceptions[0]
            if isinstance(exc, Cancelled):
                self.publish(state="cancelled", stage="已取消")
                return
            if isinstance(exc, WorkerError):
                error = str(exc)
            elif self.status["stage"] == "校验开发集" and isinstance(exc, (OSError, ValueError)):
                error = "本地数据缺失或与固定清单不一致，请按文档准备所选数据集。"
            elif self.status["stage"] == "启动独立 pgvector":
                error = "无法启动临时数据库，请确认 Docker 已运行并已安装 pgvector/pgvector:pg17。"
            elif self.status["stage"].startswith("构建索引"):
                error = "索引创建失败，请检查向量模型、服务端密钥和网络。"
            else:
                error = f"评测中断（{type(exc).__name__}），请检查开发集文件及运行环境。"
        self.publish(state="failed", stage="评测失败", error=error)


if __name__ == "__main__":
    key = sys.argv[1]
    if not re.fullmatch(r"job-[a-f0-9]{32}", key):
        raise SystemExit(2)
    asyncio.run(Job(ROOT / "data/runs" / key).run())
