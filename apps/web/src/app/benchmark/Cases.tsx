"use client";

import { useEffect, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import {
  caseMatches,
  degraded,
  methods,
  percent,
  seconds,
  status,
  statuses,
  tasks,
  timestamp,
  tiou,
  type Row,
  type Run,
  type Span,
  type Threshold,
} from "@/lib/benchmark";
import { Select } from "./Select";

const reasons: Record<string, string> = {
  complex: "复杂问题",
  disagree: "首位排序不一致",
  close: "前两名分数接近",
  skip: "首位一致且分差足够",
  too_few: "候选不足",
  bge_failed: "BGE 请求失败",
};
const interval = (s: Span) => timestamp(s.start_ms) + " – " + timestamp(s.end_ms);
const keyOf = (s: Span) => s.start_ms + "-" + s.end_ms;

export function Cases({
  run,
  t,
  method,
  changeMethod,
  initial,
}: {
  run: Run;
  t: Threshold;
  method: string;
  changeMethod: (s: string) => void;
  initial: { task: string; result: string };
}) {
  const [task, setTask] = useState(initial.task);
  const [filter, setFilter] = useState(initial.result);
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState("");
  const all = run.rows.filter((r) => r.method === method);
  const matches = all.filter((r) => caseMatches(r, t, task, filter, search));
  const index = Math.max(
    0,
    matches.findIndex((r) => r.case_id === selected),
  );
  const row = matches[index];
  function go(i: number) {
    const id = matches[i].case_id;
    setSelected(id);
    document.getElementById("q-" + id)?.scrollIntoView({ block: "nearest" });
  }
  function switchMethod(m: string) {
    setSelected(row.case_id);
    setFilter("");
    changeMethod(m);
  }
  return (
    <>
      <div className="b-searchbar">
        <label>
          <Search size={17} />
          <input
            type="search"
            placeholder="搜索问题、视频或题目 ID"
            aria-label="搜索题目"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </label>
        <Select
          label="题型"
          value={task}
          change={setTask}
          options={{
            "": "全部题型",
            ...(all.some((r) => r.dataset === "lecturebench") ? { lecturebench: "全部长课" } : {}),
            ...Object.fromEntries(
              Object.entries(tasks).filter(([id]) => all.some((r) => r.task === id)),
            ),
          }}
        />
        <Select
          label="检索结果"
          value={filter}
          change={setFilter}
          options={{ "": "全部结果", ...statuses, late: "首位未命中但前五命中", degraded: "发生降级" }}
        />
        {(task || filter || search) && (
          <button
            className="b-action"
            onClick={() => {
              setTask("");
              setFilter("");
              setSearch("");
            }}
          >
            <X size={14} />
            重置
          </button>
        )}
      </div>
      {!row ? (
        <div className="b-panel b-empty">没有符合筛选条件的题目，请调整筛选条件。</div>
      ) : (
        <div className="b-master">
          <section className="b-panel b-list">
            <div className="b-panel-title">
              <h2>题目列表</h2>
              <small>
                {matches.length} / {all.length} 题
              </small>
            </div>
            <div className="b-items" key={task + filter + search}>
              {matches.map((r, i) => (
                <button
                  key={r.case_id}
                  id={"q-" + r.case_id}
                  aria-current={row === r}
                  onClick={() => go(i)}
                >
                  <div>
                    <small>
                      {tasks[r.task]} · {r.video_id.split(":")[1]}
                    </small>
                    <span className={"b-tag " + status(r, t)}>{statuses[status(r, t)]}</span>
                  </div>
                  <p>{r.question}</p>
                </button>
              ))}
            </div>
          </section>
          <section className="b-panel b-detail">
            <div className="b-panel-title">
              <h2>
                {tasks[row.task]}
                <small>{row.video_id.split(":")[1]}</small>
              </h2>
              <div className="b-tools">
                <button aria-label="上一题" disabled={!index} onClick={() => go(index - 1)}>
                  <ChevronLeft size={17} />
                </button>
                {index + 1} / {matches.length}
                <button
                  aria-label="下一题"
                  disabled={index === matches.length - 1}
                  onClick={() => go(index + 1)}
                >
                  <ChevronRight size={17} />
                </button>
              </div>
            </div>
            <h3>{row.question}</h3>
            {run.variants.length > 1 && (
              <div className="b-variants">
                {run.variants.map((m) => {
                  const other = run.rows.find((r) => r.method === m && r.case_id === row.case_id)!;
                  return (
                    <button key={m} onClick={() => switchMethod(m)} aria-pressed={m === method}>
                      {methods[m]} ·{" "}
                      {other.answerable
                        ? "R@5 " + percent(other.thresholds[t]!.metrics["recall@5"])
                        : other.hits.length + " 条"}
                    </button>
                  );
                })}
              </div>
            )}
            <Evidence key={run.id + row.case_id} run={run} row={row} t={t} />
          </section>
        </div>
      )}
    </>
  );
}

function Evidence({ row, run, t }: { row: Row; run: Run; t: Threshold }) {
  const [captions, setCaptions] = useState<Record<string, string> | null>();
  useEffect(() => {
    const controller = new AbortController();
    const url = "/benchmark/evidence?" + new URLSearchParams({ run: run.id, case: row.case_id });
    fetch(url, { signal: controller.signal })
      .then(async (res) => (res.ok ? res.json() : null))
      .then(setCaptions)
      .catch(() => {
        if (!controller.signal.aborted) setCaptions(null);
      });
    return () => controller.abort();
  }, [run.id, row.case_id]);
  const score = row.thresholds[t];
  const targets = score?.targets ?? [];
  const tr = row.trace;
  const gate = typeof tr.gate === "object" ? tr.gate.reason : tr.gate;
  const top = typeof tr.gate === "object" && tr.gate.top_scores;
  const max = Math.max(1, ...[...row.hits, ...targets].map((s) => s.end_ms));
  const matching = score?.matched_ranks ?? [];
  const verdict = !score
    ? "不可答题只记录候选数量，未运行最终拒答评测。"
    : score.metrics["oracle_recall@5"] < 1
      ? "现有分段无法覆盖全部标准证据。"
      : score.metrics["recall@5"] < 1
        ? "存在可命中的候选，但前五未找齐标准证据。"
        : !score.metrics["recall@1"]
          ? "首位未命中，后续候选找齐了证据。"
          : "";
  const rerank =
    tr.reranker === "bge" || tr.rerank_model?.includes("bge")
      ? "BGE"
      : tr.reranker === "model"
        ? "LLM"
        : tr.reranker === "local"
          ? "本地"
          : "未执行";
  const mark = (s: Span) => ({
    left: (s.start_ms / max) * 100 + "%",
    width: ((s.end_ms - s.start_ms) / max) * 100 + "%",
  });
  return (
    <>
      <div className="b-tags">
        <span className={"b-tag " + status(row, t)}>{statuses[status(row, t)]}</span>
        {degraded(row) && <span className="b-tag miss">发生降级</span>}
        {score && <span>R@5　{percent(score.metrics["recall@5"])}</span>}
        <span>{seconds(row.latency_ms)}</span>
        <span>{tr.query_count} 路查询</span>
        <span>{tr.candidate_count} 条候选</span>
      </div>
      {verdict && <p className="b-note">{verdict}</p>}
      <div className="b-trace">
        <span>
          {tr.strategy === "cascade" ? "按需精排 · " : tr.strategy === "full" ? "完整流程 · " : ""}
          {tr.rewrite_count != null && "改写 " + tr.rewrite_count + " 条 · "}最终精排 {rerank}
        </span>
        {gate && <span> · {reasons[gate] ?? gate}</span>}
        {top && <span> · BGE 前两名 {top.map((n) => n.toFixed(4)).join(" / ")}</span>}
        {tr.estimated_tokens != null && <span> · {tr.estimated_tokens} 估算 Token</span>}
      </div>
      <div className="b-timeline">
        <div>
          <strong>证据时间轴</strong>
          <small>00:00 — {timestamp(max)}</small>
        </div>
        {targets.map((span, i) => (
          <div className="b-track" key={i}>
            <span>标准 {i + 1}</span>
            <div>
              <i className="gold" style={mark(span)} />
            </div>
            <time>{interval(span)}</time>
          </div>
        ))}
        {row.hits.map((h) => (
          <div className="b-track" key={h.rank}>
            <span>Top {h.rank}</span>
            <div>
              {targets.map((span, i) => (
                <i key={i} className="ghost" style={mark(span)} />
              ))}
              <i className={matching.includes(h.rank) ? "matched" : ""} style={mark(h)} />
            </div>
            <time>{interval(h)}</time>
          </div>
        ))}
      </div>
      {targets.length > 0 && <h4>标准证据 · {targets.length}</h4>}
      {targets.map((span, i) => (
        <details key={keyOf(span) + i} className="b-hit">
          <summary>
            <span>标准 {i + 1}</span>
            <time>{interval(span)}</time>
            <small>{matching[i] ? "匹配 Top " + matching[i] : "未命中"}</small>
            <ChevronDown size={15} />
          </summary>
          <p>
            {captions === undefined
              ? "正在读取字幕…"
              : captions?.["gold:" + keyOf(span)] || "本地没有该时间段的字幕。"}
          </p>
        </details>
      ))}
      <h4>候选片段 · {row.hits.length}</h4>
      <div key={row.method}>
        {row.hits.map((h) => {
          const match = matching.indexOf(h.rank);
          return (
            <details key={h.rank} open={h.rank === 1} className="b-hit">
              <summary>
                <span>#{h.rank}</span>
                <time>{interval(h)}</time>
                {match >= 0 && <span className="b-tag complete">命中标准 {match + 1}</span>}
                <small>
                  {score && "tIoU " + Math.max(...targets.map((s) => tiou(s, h))).toFixed(3) + " · "}得分{" "}
                  {h.score.toFixed(3)}
                </small>
                <ChevronDown size={15} />
              </summary>
              <p>
                {captions === undefined
                  ? "正在读取字幕…"
                  : captions?.[keyOf(h)] || "本地没有该时间段的字幕。"}
              </p>
            </details>
          );
        })}
      </div>
      <p className="b-note">
        候选显示与标准区间的最大
        tIoU，命中标记按评测器的一对一匹配结果。时间轴截至所示片段的最晚结束时间。
      </p>
      <small className="b-id">{row.case_id}</small>
    </>
  );
}
