"""Paired per-video analysis. Rebuild offline from the measured case checkpoints."""

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmarks.datasets.source import digest
from benchmarks.runners import dynamic
from benchmarks.runners.ablation import METHODS, PLAN
from benchmarks.runners.retrieval import aggregate

PRICE = {"input": 4.0, "cached": 0.4, "output": 6.0, "embedding": 0.0}
NAMES = {
    "full": "完整配置",
    "no_vector": "关闭向量",
    "no_multi": "关闭多查询",
    "no_rerank": "关闭精排",
    "no_mmr": "关闭 MMR",
    "bm25": "BM25",
}


def cost(usage):
    u = Counter(usage)
    return round(
        (
            (u["input_tokens"] - u["cached_tokens"]) * PRICE["input"]
            + u["cached_tokens"] * PRICE["cached"]
            + u["output_tokens"] * PRICE["output"]
            + u["embedding_tokens"] * PRICE["embedding"]
        )
        / 1_000_000,
        8,
    )


def stats(rows):
    latencies = sorted(r["latency_ms"] for r in rows)
    tokens = Counter()
    for row in rows:
        tokens.update(row["trace"]["usage"])
    return {
        **aggregate(rows),
        "median_ms": median(latencies),
        "p95_ms": latencies[math.ceil(0.95 * len(rows)) - 1],
        "stage_median_ms": {
            stage: median(r["trace"]["stage_ms"].get(stage, 0) for r in rows)
            for stage in ("vector", "rewrite", "bge", "rerank")
            if any(stage in r["trace"]["stage_ms"] for r in rows)
        },
        "usage": dict(tokens),
        "cny": cost(tokens),
        "by_task": {
            task: aggregate([r for r in rows if r["task"] == task])
            for task in sorted({r["task"] for r in rows})
        },
    }


def paired(full, without, threshold, key):
    # Resample whole videos so repeated questions from one tutorial stay together.
    by_video = defaultdict(list)
    for a, b in zip(full, without, strict=True):
        if a["case_id"] != b["case_id"]:
            raise ValueError("misaligned cases")
        if a["answerable"]:
            by_video[a["video_id"]].append(
                a["thresholds"][threshold]["metrics"][key]
                - b["thresholds"][threshold]["metrics"][key]
            )
    delta = [v for values in by_video.values() for v in values]
    rng = random.Random(42)
    groups = [(sum(values), len(values)) for values in by_video.values()]
    resamples = []
    for _ in range(2000):
        sums, counts = zip(*rng.choices(groups, k=len(groups)), strict=True)
        resamples.append(sum(sums) / sum(counts))
    resamples.sort()
    return {
        "delta": round(fmean(delta), 6),
        "wins": sum(x > 0 for x in delta),
        "losses": sum(x < 0 for x in delta),
        "ties": delta.count(0),
        "video_bootstrap_95": [round(resamples[49], 6), round(resamples[1949], 6)],
    }


def summarize(rows, methods=METHODS):
    groups = {method: [r for r in rows if r["method"] == method] for method in methods}
    result = {}
    for method, items in groups.items():
        result[method] = stats(items)
        if method == "full" or not result[method]["answerable"]:
            continue
        if methods in (dynamic.METHODS, dynamic.CASCADE):
            for name in methods[: methods.index(method)]:
                result[method]["this_minus_" + name] = {
                    key: paired(items, groups[name], "0.5", key)
                    for key in ("recall@1", "recall@5", "complete@5", "ndcg@5")
                }
        else:
            result[method]["full_minus_this"] = {
                key: paired(groups["full"], items, "0.5", key)
                for key in ("recall@1", "recall@5", "ndcg@5")
            }
    return result


def stage_checks(row):
    t = row["trace"]
    method = row["method"]
    if method == "bm25":
        return not t["events"]
    dense = method != "no_vector"
    multi = method != "no_multi" and (
        method not in ("dynamic", "cascade") or dynamic.needs_multi(row["question"])
    )
    rerank = method != "no_rerank" and t["candidate_count"] >= 2
    if method in ("bge", "dynamic"):
        if t["multi_enabled"] != multi or (rerank and t["rerank_model"] != dynamic.RERANKER):
            return False
    if method == "cascade":
        gate = t["gate"]
        reason = "too_few"
        if rerank:
            if "bge" not in t["stage_ms"] or "top_scores" not in gate:
                return False
            reason = dynamic.gate(row["question"], gate["first_index"], *gate["top_scores"])
        llm = reason not in ("too_few", "skip")
        expected = "deepseek-ai/DeepSeek-V3.2" if llm else dynamic.RERANKER
        if (
            t["multi_enabled"] != multi
            or gate["reason"] != reason
            or gate["llm_requested"] != llm
            or gate["llm_applied"] != llm
            or ("rerank" in t["stage_ms"]) != llm
            or (rerank and t["rerank_model"] != expected)
        ):
            return False
    return (
        not t["degraded"]
        and (
            t["dense_queries"] == t["query_count"] and t["dense_hits"] > 0
            if dense
            else t["dense_queries"] == 0
        )
        and (
            t["query_count"] > 1 and t["rewrite_count"] > 0
            if multi
            else t["query_count"] == 1 and t["rewrite_count"] == 0
        )
        and (t["reranker"] == "model") == rerank
    )


def read_run(folder: Path, methods):
    config = json.loads((folder / "config.json").read_bytes())
    if config["methods"] != list(methods):
        raise ValueError("suite mismatch")
    if config["plan"] != digest(PLAN.read_bytes()):
        raise ValueError("sample manifest changed")
    settings = config["settings"]
    is_dynamic = methods in (dynamic.METHODS, dynamic.CASCADE) or "cascade" in methods
    if is_dynamic and settings["reranker"] != dynamic.RERANKER:
        raise ValueError("check dedicated reranker price")
    if "cascade" in methods and (
        settings["gate_odds_ratio"] != dynamic.ODDS_RATIO
        or settings["min_words"] != dynamic.MIN_WORDS
        or settings["compound"] != dynamic.COMPOUND.pattern
    ):
        raise ValueError("cascade routing rule changed")
    if (settings["llm"], settings["embedding"]) != ("deepseek-ai/DeepSeek-V3.2", "BAAI/bge-m3"):
        raise ValueError("check provider prices for this model before computing CNY costs")
    plan = json.loads(PLAN.read_bytes())
    rows = []
    dirty = set()
    actual = Counter()
    stages = defaultdict(Counter)
    attempts = Counter()
    for dataset, spec in plan.items():
        for cid in spec["case_ids"]:
            case = json.loads((folder / "cases" / (digest(cid.encode()) + ".json")).read_bytes())
            if case["case_id"] != cid or [r["method"] for r in case["rows"]] != list(methods):
                raise ValueError(f"missing or misaligned case {cid}")
            for e in case["events"]:
                actual.update(e["usage"])
                stages[e["stage"]].update(e["usage"])
                attempts["retries"] += e["attempts"] - 1
                attempts["failed"] += not e["ok"]
            for r in case["rows"]:
                if r["case_id"] != cid or r["dataset"] != dataset:
                    raise ValueError("case mismatch")
                t = r["trace"]
                t["full_path"] = stage_checks(r)
                if not t["full_path"]:
                    dirty.add(cid)
                    if "incomplete_path" not in r["failures"]:
                        r["failures"].append("incomplete_path")
                t["retried"] = [i for i in t["events"] if case["events"][i]["attempts"] > 1]
                rows.append(r)
    indexes = [json.loads(line) for line in (folder / "index.jsonl").read_bytes().splitlines()]
    for batch in indexes:
        for item in batch.values():
            usage = dict(item["usage"])
            usage["requests"] = usage.pop("embedding_requests")
            stages["index"].update(usage)
            actual.update(usage)
    usage_summary = {
        "incomplete_cases": sorted(dirty),
        "attempts": attempts,
        "actual_usage": actual,
        "stages": stages,
        "estimated_spend_cny": cost(actual),
        "index_windows": sum(i["windows"] for b in indexes for i in b.values()),
    }
    return config, rows, usage_summary


def report(folder: Path, methods=METHODS, *, standalone=False):
    config, rows, usage_summary = read_run(folder, methods)
    settings = config["settings"]
    dirty = set(usage_summary["incomplete_cases"])
    is_dynamic = methods in (dynamic.METHODS, dynamic.CASCADE)
    groups = {}
    for name in json.loads(PLAN.read_bytes()):
        data = [r for r in rows if r["dataset"] == name]
        clean = [r for r in data if r["case_id"] not in dirty]
        groups[name] = {"all": summarize(data, methods)}
        if clean:
            groups[name]["clean"] = summarize(clean, methods)
    totals = {m: stats([r for r in rows if r["method"] == m]) for m in methods}
    summary = {
        "datasets": groups,
        "efficiency": totals,
        **usage_summary,
        "price_cny_per_million": PRICE,
        "manifest_sha256": config["plan"],
        "provider_settings": {
            k: settings[k]
            for k in ("llm", "embedding", "query_limit", "mmr_weight", "rerank_limit")
        },
    }
    if is_dynamic:
        if methods == dynamic.CASCADE:
            from benchmarks.reports.cascade import gate_summary
            from benchmarks.reports.cascade import render as render_report

            summary["gate"] = gate_summary(rows)
            summary["provider_settings"]["gate_odds_ratio"] = settings["gate_odds_ratio"]
        else:
            from benchmarks.reports.dynamic import render as render_report

        summary["price_cny_per_million"] = {**PRICE, "reranker": 0.0}
        summary["provider_settings"]["reranker"] = settings["reranker"]
        summary["routes"] = {
            name: Counter(
                r["task"]
                for r in rows
                if r["method"] == "dynamic" and r["trace"]["multi_enabled"] == enabled
            )
            for name, enabled in [("single", False), ("multi", True)]
        }
        summary["tasks"] = {
            task: summarize([r for r in rows if r["task"] == task], methods)
            for task in sorted({r["task"] for r in rows})
        }
        if standalone or (folder / "standalone/results.jsonl").exists():
            separate, measured, usage = read_run(folder / "standalone", (methods[-1],))
            if any(separate[k] != config[k] for k in ("code_sha256", "concurrency", "plan")) or any(
                settings[k] != v for k, v in separate["settings"].items()
            ):
                raise ValueError("incompatible standalone timing run")
            if any(r["trace"]["restored_ms"] for r in measured):
                raise ValueError("unexpected reuse in standalone timing")
            summary["standalone"] = {
                **usage,
                "efficiency": stats(measured),
                "datasets": {d: stats([r for r in measured if r["dataset"] == d]) for d in groups},
            }
            if methods == dynamic.CASCADE:
                summary["standalone"]["gate"] = gate_summary(measured)
            (folder / "standalone/results.jsonl").write_bytes(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in measured).encode()
            )
    else:
        render_report = render
    for name, items in [("results", rows), ("failures", [r for r in rows if r["failures"]])]:
        (folder / f"{name}.jsonl").write_bytes(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items).encode()
        )
    (folder / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "subset",
                "method",
                "n",
                "answerable",
                "tIoU",
                "recall@1",
                "recall@5",
                "complete@5",
                "mrr@5",
                "ndcg@5",
                "precision@5",
                "median_ms",
                "mean_ms",
                "p95_ms",
                "estimated_cny",
                "incomplete",
            ]
        )
        for name, subsets in groups.items():
            for subset, methods in subsets.items():
                for method, s in methods.items():
                    for threshold, m in s["thresholds"].items():
                        writer.writerow(
                            [
                                name,
                                subset,
                                method,
                                s["count"],
                                s["answerable"],
                                threshold,
                                *[
                                    m[k]
                                    for k in (
                                        "recall@1",
                                        "recall@5",
                                        "complete@5",
                                        "mrr@5",
                                        "ndcg@5",
                                        "precision@5",
                                    )
                                ],
                                s["median_ms"],
                                s["mean_latency_ms"],
                                s["p95_ms"],
                                s["cny"],
                                s["incomplete"],
                            ]
                        )
    (folder / "report.md").write_text(render_report(summary), encoding="utf8", newline="\n")
    return summary


def render(summary):
    lines = [
        "# FrameProof 检索消融实验",
        "",
        "开发集共 25 个视频、150 题。每题在所属视频中检索。主表包含运行时回退，"
        "质量指标只统计可回答题，成本和延迟统计全部题。下方另列六组均正常的配对结果。",
        "",
        "## 查询效率与模型用量",
        "",
        "| 配置 | 中位数 ms | 平均 ms | P95 ms | 输入 Token | 输出 Token | 向量 Token | "
        "150 题估算费用 | 未完整执行题数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in summary["efficiency"].items():
        u = Counter(s["usage"])
        lines.append(
            f"| {NAMES[key]} | {s['median_ms']:.2f} | {s['mean_latency_ms']:.2f} | "
            f"{s['p95_ms']:.2f} | {u['input_tokens']:,} | {u['output_tokens']:,} | "
            f"{u['embedding_tokens']:,} | ¥{s['cny']:.4f} | {s['incomplete']} |"
        )
    u = summary["actual_usage"]
    stages = summary["efficiency"]["full"]["stage_median_ms"]
    lines.extend(
        [
            "",
            "各组按独立执行计量。复用相同请求时加回已测耗时，并行向量请求取最长耗时。"
            "不含建库与排队。完整配置最先运行，其耗时为实测，其余消融配置含复用估算。"
            "网络与数据库波动可能超过模块本身的耗时。",
            "",
            f"完整配置中，改写、查询向量化和模型精排的请求耗时中位数分别为 "
            f"{stages['rewrite']:.0f}、{stages['vector']:.0f}、{stages['rerank']:.0f} 毫秒。"
            "关闭向量或改写也会改变下游精排输入，端到端耗时之差包含这部分变化。",
            "",
            f"去重后含 {summary['index_windows']} 个索引窗口，总计 "
            f"{u['requests']:,} 次 API 响应、{u['input_tokens']:,} 输入 Token、"
            f"{u['output_tokens']:,} 输出 Token 和 {u['embedding_tokens']:,} 向量 Token。"
            f"按[硅基流动公开定价](https://www.siliconflow.cn/pricing)估算共 "
            f"¥{summary['estimated_spend_cny']:.4f}。每百万 Token 输入 4 元、缓存命中 0.4 元、"
            "输出 6 元，BGE-M3 免费。仅按接口返回用量估算，未核对账单。",
        ]
    )
    for dataset, subsets in summary["datasets"].items():
        methods = subsets["all"]
        full = methods["full"]
        lines.extend(
            [
                "",
                f"## {dataset} · {full['answerable']} 道可答题，{full['unanswerable']} 道不可答题",
                "",
            ]
        )
        for threshold in ("0.5", "0.3"):
            lines.extend(
                [
                    f"### tIoU ≥ {threshold}",
                    "",
                    "| 配置 | Recall@1 | Recall@5 | 全部证据命中@5 | MRR@5 | nDCG@5 | "
                    "Precision@5 | 中位数 ms | 估算费用 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for key, s in methods.items():
                m = s["thresholds"][threshold]
                lines.append(
                    f"| {NAMES[key]} | {m['recall@1']:.2%} | {m['recall@5']:.2%} | "
                    f"{m['complete@5']:.1%} | {m['mrr@5']:.3f} | {m['ndcg@5']:.3f} | "
                    f"{m['precision@5']:.1%} | {s['median_ms']:.2f} | ¥{s['cny']:.4f} |"
                )
            lines.append("")
        lines.extend(
            [
                "### 加入单个模块的影响",
                "",
                "按完整配置减去关闭该模块的配置计算。正值表示召回提高或开销增加。"
                "方括号为按视频重采样 2,000 次的 95% 区间。仅反映当前样本的波动，"
                "未覆盖多次模型运行的不确定性。时间阈值为 0.5。",
                "",
                "| 模块 | Recall@1 差值 pp | Recall@5 差值 pp | "
                "Recall@5 提高 / 持平 / 降低题数 | 平均延迟差 ms | 费用差 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for key in METHODS[1:-1]:
            s = methods[key]
            values = []
            for metric in ("recall@1", "recall@5"):
                delta = s["full_minus_this"][metric]
                lo, hi = delta["video_bootstrap_95"]
                values.append(f"{delta['delta'] * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]")
            lines.append(
                f"| {NAMES[key].removeprefix('关闭').strip()} | {' | '.join(values)} | "
                f"{delta['wins']} / {delta['ties']} / {delta['losses']} | "
                f"{full['mean_latency_ms'] - s['mean_latency_ms']:+.2f} | "
                f"¥{full['cny'] - s['cny']:+.4f} |"
            )
        if full["unanswerable"]:
            lines.extend(
                [
                    "",
                    "### 分题型分析 · tIoU ≥ 0.5",
                    "",
                    "| 配置 | 单段 Recall@5 | 多跳 Recall@5 | 多跳全部命中@5 | 不可答题空检索数 |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for key, s in methods.items():
                single = s["by_task"]["text"]["thresholds"]["0.5"]
                multi = s["by_task"]["multi-hop"]["thresholds"]["0.5"]
                lines.append(
                    f"| {NAMES[key]} | {single['recall@5']:.1%} | {multi['recall@5']:.1%} | "
                    f"{multi['complete@5']:.1%} | {s['empty_on_unanswerable']} / "
                    f"{s['unanswerable']} |"
                )
        if "clean" not in subsets or not subsets["clean"]["full"]["answerable"]:
            continue
        clean = subsets["clean"]
        lines.extend(
            [
                "",
                f"### 六组均正常的 {clean['full']['answerable']} 道可答题",
                "",
                "仅保留各配置均按预期执行的题目，tIoU ≥ 0.5。",
                "",
                "| 配置 | Recall@1 | Recall@5 | nDCG@5 |",
                "|---|---:|---:|---:|",
            ]
        )
        for key, s in clean.items():
            m = s["thresholds"]["0.5"]
            lines.append(
                f"| {NAMES[key]} | {m['recall@1']:.1%} | {m['recall@5']:.1%} | {m['ndcg@5']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## 执行记录",
            "",
            f"共 {len(summary['incomplete_cases'])} 道题在至少一个配置下未完整执行。"
            "候选少于两条时，生产逻辑自动跳过精排。不可答题只观察是否返回空集，"
            "未运行回答生成或评估最终拒答。",
            "",
        ]
    )
    lines.extend(f"- `{cid}`" for cid in summary["incomplete_cases"])
    return "\n".join(lines) + "\n"
