"""Paired comparison of the conditional BGE-to-LLM reranking experiment."""

from collections import Counter, defaultdict

from benchmarks.reports.ablation import cost

NAMES = {"full": "完整流程", "dynamic": "动态改写 + BGE", "cascade": "增加按需 LLM"}
REASONS = {
    "complex": "符合动态改写条件",
    "disagree": "BGE 与融合排序首位不同",
    "close": "前两位分数接近",
    "skip": "首位一致且分差足够",
    "too_few": "候选不足两条",
    "bge_failed": "BGE 回退",
}


def gate_summary(rows):
    baseline = {r["case_id"]: r for r in rows if r["method"] == "dynamic"}
    by_reason = defaultdict(Counter)
    by_dataset = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        if row["method"] != "cascade":
            continue
        t = row["trace"]
        decision = t["gate"]
        counts = Counter(
            n=1,
            requested=int(decision["llm_requested"]),
            applied=int(decision["llm_applied"]),
            answerable=int(row["answerable"]),
        )
        if baseline:
            other = baseline[row["case_id"]]
            if other["question"] != row["question"] or other["video_id"] != row["video_id"]:
                raise ValueError("mismatched BGE comparison")
            if not decision["llm_applied"] and row["hits"] != other["hits"]:
                raise ValueError("ranking changed without LLM verification")
            if t["events"][: len(other["trace"]["events"])] != other["trace"]["events"]:
                raise ValueError("dynamic and cascade used different upstream requests")
            counts["extra_cny"] = cost(t["usage"]) - cost(other["trace"]["usage"])
            if row["answerable"]:
                key = "recall@1" if row["dataset"] == "tutorialvqa" else "recall@5"
                a = row["thresholds"]["0.5"]["metrics"][key]
                b = other["thresholds"]["0.5"]["metrics"][key]
                counts["wins" if a > b else "losses" if a < b else "ties"] += 1
        by_reason[decision["reason"]].update(counts)
        by_dataset[row["dataset"]].update(counts)
        totals.update(counts)
    return {"totals": totals, "by_reason": dict(by_reason), "by_dataset": dict(by_dataset)}


def render(summary):
    standalone = summary.get("standalone")
    counts = summary["gate"]["totals"]
    lines = [
        "# 按需 LLM 精排 · 150 道题配对实验",
        "",
        "25 个视频，每道题只检索所属视频。完整流程用 DeepSeek-V3.2 改写与精排。"
        "后两组使用相同的动态改写和 BAAI/bge-reranker-v2-m3 精排。"
        "均保留 BGE-M3 向量、词法召回、RRF、最多 10 条精排候选及 MMR（0.7）。",
        "",
        "动态改写仅看英文题干，按空白切分至少 25 词、有两个问号或匹配指定比较和复合提问词时触发。"
        "候选至少两条时，先检查是否符合改写条件，再检查 BGE 与融合首位是否不同，"
        "最后检查前两条 BGE 分数 p、q 是否满足 p(1−q) ≤ 3q(1−p)。"
        "任一条件成立即按 BGE 顺序提交全部精排候选给 LLM，失败时保留 BGE 排序。"
        "分数只作排序信号，未做概率校准。",
        "",
        f"动态改写触发 {sum(summary['routes']['multi'].values())} 题。"
        f"按需 LLM 精排触发 {counts['requested']} 题，成功 {counts['applied']} 题。"
        f"相对动态 BGE，短教程 R@1 或长课 R@5 提升 {counts['wins']} 题，"
        f"不变 {counts['ties']} 题，下降 {counts['losses']} 题。",
        "",
        "## 查询耗时与 150 题估算费用",
        "",
        "| 配置 | 中位 ms | 平均 ms | P95 ms | LLM 输入 / 输出 Token | 模型费用 | 未完整执行 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def compare(methods, independent):
        for method, result in methods.items():
            yield NAMES[method], result
        if standalone:
            yield "按需组合独立复跑", independent

    for name, s in compare(summary["efficiency"], standalone and standalone["efficiency"]):
        u = Counter(s["usage"])
        lines.append(
            f"| {name} | {s['median_ms']:.0f} | {s['mean_latency_ms']:.0f} | {s['p95_ms']:.0f} | "
            f"{u['input_tokens']:,} / {u['output_tokens']:,} | "
            f"¥{s['cny']:.4f} | {s['incomplete']} |"
        )
    lines += [
        "",
        "并发 8 题，计入重试，排除建库与排队。完整流程先跑，同题相同模型请求复用，"
        "后两组加回共享请求耗时，并行向量取最长。"
        "按[硅基流动价格](https://www.siliconflow.cn/pricing)及接口用量估算，"
        "每百万 Token 的输入、缓存命中、输出分别为 4、0.4、6 元，两种非 Pro BGE 免费。"
        "未核对账单，未计计算资源。"
        f"配对实验去重后含索引共 {summary['actual_usage']['requests']} 次 API 响应，"
        f"估算 ¥{summary['estimated_spend_cny']:.4f}。",
    ]
    if standalone:
        g = standalone["gate"]["totals"]
        lines += [
            "",
            "独立复跑重新建库和请求所有模型，直接计时。"
            f"触发 {g['requested']} 题，成功 {g['applied']} 题，"
            f"另计 ¥{standalone['estimated_spend_cny']:.4f}。",
        ]
    lines += [
        "",
        "### 按需组合相对基线的变化",
        "",
        "| 基线 | 中位耗时差 | 平均耗时差 | P95 差 | 费用差 |",
        "|---|---:|---:|---:|---:|",
    ]
    candidate = summary["efficiency"]["cascade"]
    for key in ("full", "dynamic"):
        base = summary["efficiency"][key]
        lines.append(
            f"| {NAMES[key]} | {(candidate['median_ms'] - base['median_ms']) / 1000:+.2f} s | "
            f"{(candidate['mean_latency_ms'] - base['mean_latency_ms']) / 1000:+.2f} s | "
            f"{(candidate['p95_ms'] - base['p95_ms']) / 1000:+.2f} s | "
            f"¥{candidate['cny'] - base['cny']:+.4f} |"
        )
    lines += [
        "",
        "## 触发原因与收益",
        "",
        "按首个符合条件的原因计数。提升和下降只统计可答题，比较按需组合和动态 BGE，"
        "短教程看 R@1，长课看 R@5，tIoU ≥ 0.5。",
        "",
        "| 原因 | 题数 | 触发 / 成功 | 提升 / 不变 / 下降 | 增量费用 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, title in REASONS.items():
        s = summary["gate"]["by_reason"].get(key)
        if s:
            lines.append(
                f"| {title} | {s['n']} | {s['requested']} / {s['applied']} | "
                f"{s['wins']} / {s['ties']} / {s['losses']} | ¥{s['extra_cny']:.4f} |"
            )
    for dataset, title, key in [
        ("tutorialvqa", "短教程", "recall@1"),
        ("lecturebench", "长课", "recall@5"),
    ]:
        group = summary["datasets"][dataset]
        base = group["all"]["full"]
        calls = summary["gate"]["by_dataset"][dataset]
        lines += [
            "",
            f"## {title} · {base['answerable']} 道可答题",
            "",
            f"按需精排触发 {calls['requested']} / {calls['n']} 题，成功 {calls['applied']} 题。"
            "按题平均，保留回退结果。耗时和费用包含不可答题。",
            "",
            "| 配置 | tIoU | R@1 | R@5 | 全部命中@5 | MRR@5 | nDCG@5 | 中位 ms | 费用 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in ("0.5", "0.3"):
            for name, s in compare(group["all"], standalone and standalone["datasets"][dataset]):
                m = s["thresholds"][t]
                lines.append(
                    f"| {name} | {t} | {m['recall@1']:.2%} | {m['recall@5']:.2%} | "
                    f"{m['complete@5']:.2%} | {m['mrr@5']:.3f} | {m['ndcg@5']:.3f} | "
                    f"{s['median_ms']:.0f} | ¥{s['cny']:.4f} |"
                )
        clean = group.get("clean")
        if clean and clean["full"]["answerable"]:
            lines += [
                "",
                f"三组均正常的 {clean['full']['answerable']} 道可答题，"
                f"tIoU ≥ 0.5 时 {key} 为 "
                + "、".join(
                    f"{NAMES[k]} {s['thresholds']['0.5'][key]:.2%}" for k, s in clean.items()
                )
                + "。",
            ]
    lines += [
        "",
        "### 长课分题型 · tIoU ≥ 0.5",
        "",
        "| 配置 | 单段 R@5 | 多跳 R@5 | 多跳全部命中@5 | 不可答题空检索 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in compare(summary["efficiency"], standalone and standalone["efficiency"]):
        by = s["by_task"]
        m = by["multi-hop"]["thresholds"]["0.5"]
        lines.append(
            f"| {name} | {by['text']['thresholds']['0.5']['recall@5']:.1%} | "
            f"{m['recall@5']:.1%} | {m['complete@5']:.1%} | "
            f"{s['empty_on_unanswerable']} / {s['unanswerable']} |"
        )
    lines += [
        "",
        "## 按需组合与两组基线的配对差值",
        "",
        "tIoU ≥ 0.5。按视频整体有放回重采样 2,000 次。区间只反映开发集样本波动，"
        "未涵盖模型跨轮变化。不可答题只看是否返回空结果，未测最终拒答。",
        "",
        "| 指标 | 对照 | 差值（百分点） | 95% 区间 | 提升 / 不变 / 下降题数 |",
        "|---|---|---:|---:|---:|",
    ]
    for label, methods, key in [
        ("短教程 R@1", summary["datasets"]["tutorialvqa"]["all"], "recall@1"),
        ("短教程 R@5", summary["datasets"]["tutorialvqa"]["all"], "recall@5"),
        ("长课 R@5", summary["datasets"]["lecturebench"]["all"], "recall@5"),
        ("多跳 R@5", summary["tasks"]["multi-hop"], "recall@5"),
        ("多跳全部@5", summary["tasks"]["multi-hop"], "complete@5"),
    ]:
        for ref in ("full", "dynamic"):
            effect = methods["cascade"]["this_minus_" + ref][key]
            lo, hi = effect["video_bootstrap_95"]
            lines.append(
                f"| {label} | {NAMES[ref]} | {effect['delta'] * 100:+.2f} | "
                f"[{lo * 100:+.2f}, {hi * 100:+.2f}] | "
                f"{effect['wins']} / {effect['ties']} / {effect['losses']} |"
            )
    lines += ["", "### 未完整执行的配对样本", ""]
    lines.extend("- " + cid for cid in summary["incomplete_cases"])
    if not summary["incomplete_cases"]:
        lines.append("无。")
    return "\n".join(lines) + "\n"
