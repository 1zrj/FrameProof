"""Render the paired reranker comparison and optional independent timing run."""

from collections import Counter

NAMES = {"full": "完整流程", "bge": "始终改写 + BGE", "dynamic": "动态改写 + BGE"}


def render(summary):
    routes = summary["routes"]
    multi = routes["multi"]
    lines = [
        "# 动态 Multi-Query 与专用精排 · 150 题",
        "",
        "同一份开发集、25 个视频，固定视频内检索。完整流程用 DeepSeek-V3.2 改写及精排，"
        "第二组只替换为 BAAI/bge-reranker-v2-m3，第三组再按问题决定是否改写。"
        "三组共享 BGE-M3 向量、词法召回、RRF、最多 10 个精排候选与 MMR（0.7）。",
        "",
        "仅根据英文问题路由。空白分词至少 25 词、出现两个问号、匹配指定比较短语或复合疑问词时，"
        "请求最多两条额外改写，其余仅用原问题。"
        f"共 {sum(multi.values())} 题触发，{sum(routes['single'].values())} 题跳过。"
        f"触发的题型分布为 {multi.get('localization', 0)} 道定位、{multi.get('text', 0)} 道单段、"
        f"{multi.get('multi-hop', 0)} 道多跳、{multi.get('unanswerable', 0)} 道不可答。",
        "",
        "## 耗时和成本",
        "",
        "| 配置 | 中位 ms | 均值 ms | P95 ms | 精排阶段中位 ms | LLM 输入 / 输出 Token | "
        "向量 / BGE 精排 Token | 估算费用 | 未完整题数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    standalone = summary.get("standalone")
    timings = [(NAMES[k], s) for k, s in summary["efficiency"].items()]
    if standalone:
        timings.append(("动态组合独立复跑", standalone["efficiency"]))
    for name, s in timings:
        u = Counter(s["usage"])
        stage = s["stage_median_ms"]
        lines.append(
            f"| {name} | {s['median_ms']:.0f} | {s['mean_latency_ms']:.0f} | {s['p95_ms']:.0f} | "
            f"{stage.get('bge', stage.get('rerank')):.0f} | "
            f"{u['input_tokens']:,} / {u['output_tokens']:,} | "
            f"{u['embedding_tokens']:,} / {u['rerank_tokens']:,} | "
            f"¥{s['cny']:.4f} | {s['incomplete']} |"
        )
    lines.extend(
        [
            "",
            "全部 150 题计时，8 题并发，含重试和本地处理，不含排队或索引。完整流程先跑。"
            "配对实验复用同题相同请求，按实测请求耗时还原两组 BGE 的延迟，并行向量取最长。"
            "独立复跑若列出，则单独建库、全部重新请求，未复用任何配对响应。网络和模型输出会波动。",
            "",
            "按[硅基流动价格](https://www.siliconflow.cn/pricing)及接口用量估算。"
            "每百万 Token 输入 4 元、缓存命中 0.4 元、输出 6 元，两种非 Pro BGE 模型免费。"
            "未计机器费用，未核对账单。"
            f"三组去重后含 {summary['index_windows']} 个索引窗口，"
            f"共 {summary['actual_usage']['requests']} 次响应，"
            f"估算 ¥{summary['estimated_spend_cny']:.4f}。"
            + (f"独立复跑另计 ¥{standalone['estimated_spend_cny']:.4f}。" if standalone else ""),
            "",
            "## 可回答题的证据召回",
            "",
            "按题平均。多跳 Recall@5 允许部分命中，「全部」要求前五找齐该题的所有证据。"
            "主表保留运行时回退，耗时与费用包括相应数据集的不可答题。",
        ]
    )

    def comparisons(dataset):
        methods = summary["datasets"][dataset]["all"]
        data = [(NAMES[k], s) for k, s in methods.items()]
        if standalone:
            data.append(("动态组合独立复跑", standalone["datasets"][dataset]))
        return data

    for d, title in [("tutorialvqa", "短教程"), ("lecturebench", "长课")]:
        group = summary["datasets"][d]
        methods = group["all"]
        base = methods["full"]
        lines.extend(
            [
                "",
                f"### {title} · {base['answerable']} 道可答题",
                "",
                "| 配置 | tIoU | R@1 | R@5 | 全部@5 | MRR@5 | nDCG@5 | 中位 ms | 费用 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for t in ("0.5", "0.3"):
            for name, s in comparisons(d):
                m = s["thresholds"][t]
                lines.append(
                    f"| {name} | {t} | {m['recall@1']:.2%} | {m['recall@5']:.2%} | "
                    f"{m['complete@5']:.2%} | {m['mrr@5']:.3f} | {m['ndcg@5']:.3f} | "
                    f"{s['median_ms']:.0f} | ¥{s['cny']:.4f} |"
                )
        key = "recall@1" if d == "tutorialvqa" else "recall@5"
        clean = group.get("clean")
        if clean and clean["full"]["answerable"]:
            lines.extend(
                [
                    "",
                    f"三组均正常的 {clean['full']['answerable']} 道可答题，tIoU ≥ 0.5 时 {key} 为 "
                    + "、".join(
                        f"{NAMES[k]} {s['thresholds']['0.5'][key]:.2%}" for k, s in clean.items()
                    )
                    + "。",
                ]
            )
    lines.extend(
        [
            "",
            "### 长课分题型 · tIoU ≥ 0.5",
            "",
            "| 配置 | 单段 R@5 | 多跳 R@5 | 多跳全部@5 | 不可答题空检索 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, s in comparisons("lecturebench"):
        by = s["by_task"]
        m = by["multi-hop"]["thresholds"]["0.5"]
        lines.append(
            f"| {name} | {by['text']['thresholds']['0.5']['recall@5']:.1%} | "
            f"{m['recall@5']:.1%} | {m['complete@5']:.1%} | "
            f"{s['empty_on_unanswerable']} / {s['unanswerable']} |"
        )
    lines.extend(
        [
            "",
            "## 配对变化 · tIoU ≥ 0.5",
            "",
            "按视频整体有放回重采样 2,000 次，给出 95% 区间。仅反映开发集样本波动。"
            "不含独立复跑，未评估回答生成与拒答。",
            "",
            "| 指标 | 改动 | 差值（百分点） | 95% 区间 | 提升 / 不变 / 下降题数 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for label, methods, key in [
        ("短教程 R@1", summary["datasets"]["tutorialvqa"]["all"], "recall@1"),
        ("长课 R@5", summary["datasets"]["lecturebench"]["all"], "recall@5"),
        ("多跳 R@5", summary["tasks"]["multi-hop"], "recall@5"),
        ("多跳全部@5", summary["tasks"]["multi-hop"], "complete@5"),
    ]:
        for target, ref, change in [
            ("bge", "full", "只换精排"),
            ("dynamic", "bge", "在 BGE 上动态改写"),
            ("dynamic", "full", "两项合计"),
        ]:
            effect = methods[target]["this_minus_" + ref][key]
            lo, hi = effect["video_bootstrap_95"]
            lines.append(
                f"| {label} | {change} | {effect['delta'] * 100:+.2f} | "
                f"[{lo * 100:+.2f}, {hi * 100:+.2f}] | "
                f"{effect['wins']} / {effect['ties']} / {effect['losses']} |"
            )
    lines.extend(["", "### 未完整执行的配对样本", ""])
    lines.extend(f"- `{cid}`" for cid in summary["incomplete_cases"])
    if not summary["incomplete_cases"]:
        lines.append("无。")
    return "\n".join(lines) + "\n"
