import { Activity, Play } from "lucide-react";
import type { AnalysisTrace, FollowUpMessageOut, QualityReport, VerificationReport } from "@/lib/types";
import { claimCounts, percent, qualityMetrics } from "@/lib/quality";

type Seek = (seconds: number) => void;
const stageNames: Record<string, string> = {
  VIDEO_CONTEXT: "视频解析", VIDEO_INDEX: "分层索引", RETRIEVAL: "首次检索",
  REFRESH: "补充检索", PLANNER: "规划", EXECUTOR: "生成", CRITIC: "评审与核验",
};
const statuses = {
  DIRECT: "已支持", CONTRADICTED: "冲突", UNVERIFIED: "支持不足", MISSING: "缺少证据",
};
const taskNames = { completed: "已完成", partial: "部分完成", missing: "未完成", unknown: "未评估" };
const disclosure = "cursor-pointer py-2.5 font-medium text-text hover:text-accent";
const duration = (ms?: number) => ms == null ? "—" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} 秒`;

function TimeLink({ ms, seek }: { ms: number; seek: Seek }) {
  const label = [Math.floor(ms / 60000), Math.floor(ms / 1000) % 60]
    .map((v) => String(v).padStart(2, "0")).join(":");
  return (
    <button type="button" onClick={() => seek(ms / 1000)} aria-label={`跳转到 ${label}`}
      className="mr-1.5 inline-flex items-center gap-1 font-mono text-accent-secondary hover:underline">
      <Play aria-hidden className="h-3 w-3" />{label}
    </button>
  );
}

function Evidence({ item, seek }: { item: QualityReport["evidence"][number]; seek: Seek }) {
  return (
    <li className="break-words border-l-2 border-border-input pl-2 text-text-muted">
      {item.matched && <TimeLink ms={item.timestamp_ms} seek={seek} />}
      <span className={item.matched ? "text-success" : "text-danger"}>
        {item.source} · {item.matched ? "匹配" : `未匹配（${item.timestamp_ms / 1000} 秒）`}
      </span>{" "}{item.quote}
    </li>
  );
}

function Findings({ data, seek }: { data: QualityReport; seek: Seek }) {
  const counts = claimCounts(data.claims);
  const used = new Set(data.claims.flatMap((c) => c.evidence_indexes));
  const unused = data.evidence.filter((_, i) => !used.has(i));
  return (
    <>
      <div className="flex flex-wrap gap-x-4 gap-y-1 pb-3 text-text-muted">
        {(Object.keys(statuses) as Array<keyof typeof statuses>).map(key => (
          <span key={key}>{statuses[key]} <b className={key !== "DIRECT" && counts[key] ? "text-warning" : "text-text"}>{counts[key]}</b></span>
        ))}
      </div>
      <details className="border-t border-border">
        <summary className={disclosure}>任务评审 · {data.tasks.length} 项</summary>
        <ol className="space-y-3 pb-3">
          {data.tasks.map((t, i) => (
            <li className="break-words" key={i}>
              <span className={t.status === "completed" ? "text-success" : "text-warning"}>{taskNames[t.status]}</span>
              <span className="ml-2">{i + 1}. {t.title}</span>
              {t.reason && <p className="mt-1 text-text-muted">{t.reason}</p>}
              {t.claim_indexes.map(index => {
                const c = data.claims[index];
                if (!c) return null;
                return (
                  <div className="mt-1 text-text-muted" key={index}>
                    结论 {index + 1} · {statuses[c.status]}　{c.evidence_indexes.map(j => {
                      const e = data.evidence[j];
                      return e?.matched && <TimeLink ms={e.timestamp_ms} seek={seek} key={j} />;
                    })}
                  </div>
                );
              })}
            </li>
          ))}
        </ol>
      </details>
      <details className="border-t border-border">
        <summary className={disclosure}>结论与引文 · {data.claims.length} 条结论，{data.evidence.length} 条引文</summary>
        <ol className="space-y-4 pb-3">
          {data.claims.map((c, i) => (
            <li className="break-words" key={i}>
              <span className={c.status === "DIRECT" ? "text-success" : c.status === "CONTRADICTED" ? "text-danger" : "text-warning"}>{statuses[c.status]}</span>
              <span className="ml-2">{i + 1}. {c.claim}</span>
              <p className="my-1 text-text-muted">{c.reason}</p>
              {c.invalid_references > 0 && <p className="text-danger">{c.invalid_references} 个引文编号无效</p>}
              <ul className="space-y-1.5">
                {c.evidence_indexes.map(j => data.evidence[j] && <Evidence item={data.evidence[j]} seek={seek} key={j} />)}
              </ul>
            </li>
          ))}
        </ol>
        {unused.length > 0 && <><p>未关联结论的引文</p><ul className="my-2 space-y-1.5">
          {unused.map((e, i) => <Evidence item={e} seek={seek} key={i} />)}
        </ul></>}
      </details>
    </>
  );
}

function Execution({ trace, seek }: { trace: AnalysisTrace; seek: Seek }) {
  const r = trace.retrieval;
  const index = trace.video_index;
  return (
    <details className="border-t border-border">
      <summary className={disclosure}>执行轮次与工具</summary>
      <div className="space-y-2 pb-3 text-text-muted">
        <p className="break-all">{trace.model}　JSON 重试 {trace.json_retries ?? "—"} 次</p>
        {trace.planner_source && <p>计划来源　{{ model: "模型生成", reused: "复用已有计划", fallback: "规划失败，使用原始目标" }[trace.planner_source]}</p>}
        {index && <p>{index.level} 索引　模型调用 {index.model_calls} 次 · 缓存命中 {index.cache_hits} 次 {index.degraded && "· 已降级"}</p>}
        {r && <p>检索　{r.query_count} 条查询 · {r.route_count} 路召回 · 累计 {r.candidate_count} 个候选 · 模型调用 {r.model_calls} 次 · {{ none: "未精排", model: "模型精排", local: "本地排序" }[r.reranker]} {r.degraded && "· 已降级"}</p>}
        <div className="flex flex-wrap gap-2">
          {Object.entries(trace.stage_duration_ms ?? {}).map(([key, ms]) => (
            <span className="rounded bg-surface-2 px-2 py-1" key={key}>{stageNames[key] ?? key} {duration(ms)}</span>
          ))}
        </div>
        {trace.round_details?.map((round, i) => (
          <div key={i} className="space-y-1 rounded-lg bg-surface p-3">
            <p className="font-medium text-text">第 {i + 1} 轮 · {round.resumed ? "恢复草稿" : round.refreshed ? "补充检索" : i ? "复用上下文" : "首次生成"}
              <span className={round.passed ? "ml-2 text-success" : "ml-2 text-warning"}>{round.passed ? "通过" : "未通过"}</span>
            </p>
            <p>规则核验{round.verified ? "通过" : "未通过"} · 无效引文 {round.invalid_citations} · 结论冲突 {round.conflicts}</p>
            {!round.critic_available && <p className="text-warning">模型评审不可用，本轮仅执行规则核验。</p>}
            {round.feedback && <p className="break-words">{round.feedback}</p>}
            {round.missing_requirements.map((m, j) => <p key={j} className="break-words text-warning">待补充　{m}</p>)}
            <details>
              <summary className="cursor-pointer text-accent-secondary">查看本轮选取的 {round.segment_count} 个片段{round.segment_count > round.segments.length && `（展示前 ${round.segments.length} 个）`}</summary>
              {round.segments.map(s => <p className="mt-1 break-words" key={s.start_ms}>
                <TimeLink ms={s.start_ms} seek={seek} />{s.snippet}
              </p>)}
            </details>
          </div>
        ))}
      </div>
    </details>
  );
}

export function QualityPanel({ evaluation, trace, seek, demo }: {
  evaluation?: VerificationReport | null; trace?: AnalysisTrace | null; seek: Seek; demo?: boolean;
}) {
  if (!evaluation && !trace) return null;
  const metrics = qualityMetrics(evaluation, trace);
  const q = trace?.quality;
  return (
    <section aria-label="Agent 质量诊断" className="rounded-xl border border-border bg-bg px-4 py-2 text-xs leading-relaxed">
      <div className="flex flex-wrap items-center justify-between gap-2 py-1.5">
        <h3 className="flex items-center gap-2 text-sm font-semibold"><Activity className="h-4 w-4 text-accent" />Agent 质量诊断{demo && " · 示例"}</h3>
        <span className="text-text-muted">{trace?.rounds ?? "—"} 轮 · 约 {trace?.estimated_tokens?.toLocaleString("zh-CN") ?? "—"} tokens · {duration(trace?.elapsed_ms)}</span>
      </div>
      <div className="grid grid-cols-2 gap-x-5 gap-y-3 py-3 sm:grid-cols-4">
        {metrics.map(({ label, value, help }) => (
          <div key={label} title={help}>
            <div className="flex items-center justify-between gap-1 text-text-muted">
              {label}<b className="font-mono text-text">{percent(value)}</b>
            </div>
            <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-2">
              {percent(value) !== "—" && <div className="h-full rounded-full bg-accent-secondary" style={{ width: percent(value) }} />}
            </div>
          </div>
        ))}
      </div>
      {q && <Findings data={q} seek={seek} />}
      {trace && <Execution trace={trace} seek={seek} />}
      <details className="border-t border-border">
        <summary className="cursor-pointer py-2 text-text-muted">指标说明{!q && " · 此报告没有逐项诊断记录"}</summary>
        <div className="space-y-1 pb-2 text-text-muted">
          {metrics.map(m => <p key={m.label}>{m.label}　{m.help}。</p>)}
          {!!q?.duration_ms && <p>覆盖 {duration(q.covered_ms)} / {duration(q.duration_ms)}。</p>}
          <p>各任务共享本轮工具和片段。用量与耗时仅统计本次分析，追问单独记录。横线表示数据不足。</p>
        </div>
      </details>
    </section>
  );
}

const toolStatuses: Record<string,string> = {
  ok: "成功", empty: "未命中", cached: "复用结果", error: "调用失败", verbatim: "原文匹配", insufficient: "支持不足",
};

export function FollowUpTrace({ trace, seek }: { trace: FollowUpMessageOut["trace_json"]; seek: Seek }) {
  if (!trace) return null;
  return (
    <details className="text-xs leading-relaxed text-text-muted">
      <summary className="cursor-pointer hover:text-text">工具调用 {trace.calls.length} 次 · 检索查询 {trace.query_count} 条 · 视觉模型 {trace.vision_calls} 次 · {duration(trace.elapsed_ms)}</summary>
      {trace.calls.map((call, i) => (
        <p className="mt-1" key={i}>{call.name} · {toolStatuses[call.status] ?? call.status}　{call.timestamps.map(ms => <TimeLink key={ms} ms={ms} seek={seek} />)}</p>
      ))}
    </details>
  );
}
