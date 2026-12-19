"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowUpRight, History, Plus, RotateCcw, Activity, Square } from "lucide-react";
import { methods, percent, seconds, money, type Batch, type Threshold } from "@/lib/benchmark";
import { active, defaults, needsProvider, jobLabel, type Job, type Config } from "@/lib/benchmarkJobs";
import { Launch } from "./Launch";
import { Select } from "../Select";

const states = {
  queued: "等待中",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};
const total = (j: Job) => j.size * j.config.methods.length;
const time = (ms: number) =>
  new Date(ms).toLocaleString("zh-CN", {
    hour12: false,
    month: "2-digit",
    day: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
function result(id: string, view = "overview") {
  return "/benchmark?" + new URLSearchParams({ run: id, view });
}
async function request<T>(data?: Config | { cancel: string }): Promise<T> {
  const res = await fetch("/api/benchmark-jobs", {
    cache: "no-store",
    ...(data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "x-frameproof-benchmark": "1" },
          body: JSON.stringify(data),
        }
      : {}),
  });
  const body = await res.json().catch(() => null);
  if (!res.ok || !body) throw new Error(body?.error || "无法访问本机评测服务。");
  return body;
}

export function Jobs({
  archive,
  create,
  initial,
}: {
  archive: Batch[];
  create: boolean;
  initial?: string;
}) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState(initial);
  const [error, setError] = useState("");
  const [offline, setOffline] = useState("");
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState<Config | null>(create ? defaults : null);
  const [filter, setFilter] = useState("");
  const [method, choose] = useState("");
  const current = jobs.find(active);
  const job = jobs.find((j) => j.id === selected) ?? current ?? jobs[0];

  useEffect(() => {
    if (busy) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      let delay = 5000;
      try {
        const latest = await request<Job[]>();
        if (stopped) return;
        setJobs(latest);
        setOffline("");
        if (latest.some(active)) delay = 900;
      } catch (e) {
        if (!stopped) setOffline((e as Error).message + " 正在重试…");
      }
      if (!stopped) timer = setTimeout(refresh, delay);
    }
    void refresh();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [busy]);
  function focus(id?: string) {
    setSelected(id);
    window.history.replaceState(null, "", id ? "?id=" + id : "/benchmark/jobs");
    window.scrollTo({ top: 0 });
  }
  function edit(c: Config | null) {
    setError("");
    setDraft(c);
    if (!c) focus(job?.id);
  }
  async function submit(input: Config | { cancel: string }) {
    setBusy(true);
    setError("");
    try {
      const saved = await request<Job>(input);
      setJobs((list) => [saved, ...list.filter((j) => j.id !== saved.id)]);
      setDraft(null);
      setFilter("");
      choose("");
      focus(saved.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const rows = [
    ...jobs.map((j) => ({
      id: j.id,
      name: jobLabel(j),
      variants: j.config.methods,
      size: j.size,
      created: j.created,
      state: j.state,
      job: j,
    })),
    ...archive.map((b) => ({
      id: b.id,
      name: b.label,
      variants: b.variants,
      size: b.size,
      created: b.created!,
      state: "completed" as const,
      job: null,
    })),
  ]
    .filter((r) => (!filter || filter === r.state) && (!method || r.variants.includes(method)))
    .sort((a, b) => b.created - a.created);
  const variants = Array.from(
    new Set([...archive.flatMap((b) => b.variants), ...jobs.flatMap((j) => j.config.methods)]),
  );
  return (
    <>
      <div className="b-heading">
        <div>
          <h1>运行与历史</h1>
          <p className="b-meta">
            <Activity size={15} />
            本机评测
            <span />
            {jobs.length} 次运行
            <span />
            {archive.length} 个历史实验
          </p>
        </div>
        {current ? (
          <button className="b-primary" onClick={() => focus(current.id)}>
            查看进行中的评测 · {current.done}/{total(current)}
          </button>
        ) : (
          <button className="b-primary" onClick={() => edit(defaults)}>
            <Plus size={16} />
            新建评测
          </button>
        )}
      </div>
      {(offline || (!draft && error)) && (
        <p className="j-error" role="alert">
          {offline || error}
        </p>
      )}
      {job && (
        <Detail
          job={job}
          busy={busy || (!!current && current.id !== job.id)}
          cancel={() => submit({ cancel: job.id })}
          edit={() => edit(job.config)}
        />
      )}
      <section className="b-panel b-table j-history">
        <div className="b-panel-title">
          <h2>
            <History size={17} />
            历史记录 <small>{rows.length}</small>
          </h2>
          <div className="b-tools">
            <Select
              label="筛选检索方案"
              options={{
                "": "全部方案",
                ...Object.fromEntries(
                  variants.map((m) => [m, methods[m] + (m === "frameproof_full" ? "（试点）" : "")]),
                ),
              }}
              value={method}
              change={choose}
            />
            <Select
              label="筛选状态"
              options={{ "": "全部状态", ...states }}
              value={filter}
              change={setFilter}
            />
          </div>
        </div>
        <div className="b-scroll">
          <table>
            <thead>
              <tr>
                {["评测批次", "检索方案", "题数", "状态", "时间", "操作"].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className={r.id === job?.id ? "j-selected" : ""}>
                  <td>
                    {r.name}
                    <small>{r.job ? "在线任务" : "历史实验"}</small>
                  </td>
                  <td>
                    {methods[r.variants[0]]}
                    {r.variants.length > 1 && " 等 " + r.variants.length + " 个方案"}
                    {r.variants.length > 1 && (
                      <small>
                        {r.variants
                          .slice(1)
                          .map((m) => methods[m])
                          .join("、")}
                      </small>
                    )}
                  </td>
                  <td>{r.size} 题</td>
                  <td>
                    <span className={"j-state " + r.state}>{states[r.state]}</span>
                  </td>
                  <td>{time(r.created)}</td>
                  <td>
                    <div className="j-actions">
                      {r.job && (
                        <button className="b-action" onClick={() => focus(r.id)}>
                          详情
                        </button>
                      )}
                      {r.state === "completed" && (
                        <Link prefetch={false} className="b-action" href={result(r.id)}>
                          查看结果
                          <ArrowUpRight size={14} />
                        </Link>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!rows.length && <p className="j-empty">暂无符合条件的记录</p>}
      </section>
      <footer>
        仅在本机运行，关闭页面后任务会继续。历史实验显示结果文件的修改时间，在线任务显示提交时间。
      </footer>
      {draft && (
        <Launch
          initial={draft}
          busy={busy}
          running={!!current}
          close={() => edit(null)}
          start={submit}
          error={error || offline}
        />
      )}
    </>
  );
}

function Detail({
  job: j,
  cancel,
  edit,
  busy,
}: {
  job: Job;
  cancel: () => void;
  edit: () => void;
  busy: boolean;
}) {
  const [t, setT] = useState<Threshold>("0.5");
  const c = j.config;
  const running = active(j);
  return (
    <section className="b-panel b-table j-detail">
      <div className="b-panel-title">
        <h2>
          <span className={"j-state " + j.state}>{states[j.state]}</span>
          {jobLabel(j)}
        </h2>
        <div className="j-actions">
          {running ? (
            <button className="b-action" disabled={busy || j.cancelling} onClick={cancel}>
              <Square size={13} />
              {j.cancelling ? "正在停止" : "取消评测"}
            </button>
          ) : (
            <button className="b-action" disabled={busy} onClick={edit}>
              <RotateCcw size={14} />
              复用配置
            </button>
          )}
          {j.state === "completed" && (
            <>
              <Link className="b-action" href={result(j.id, "cases")} prefetch={false}>
                逐题分析
              </Link>
              <Link
                className="b-action"
                href={result(j.id, c.methods.length > 1 ? "compare" : "overview")}
                prefetch={false}
              >
                {c.methods.length > 1 ? "实验对比" : "评测总览"}
                <ArrowUpRight size={14} />
              </Link>
            </>
          )}
        </div>
      </div>
      <div className="j-progress">
        <div className="j-line">
          <span aria-live="polite">
            {running && j.cancelling ? "等待当前请求结束" : j.stage} · {j.done} / {total(j)} 次检索
          </span>
          <b>{Math.floor((j.done * 100) / total(j))}%</b>
        </div>
        <progress value={j.done} max={total(j)} aria-label="评测进度" />
        {j.error && <p className="j-error">{j.error}</p>}
        <div className="j-line">
          <small>
            {needsProvider(c)
              ? c.llm +
                " · " +
                c.embedding +
                " · 查询上限 " +
                c.queryLimit +
                " · 精排 " +
                c.rerankLimit +
                " · 超时 " +
                c.timeout +
                " s"
              : "本地检索 · 无模型调用"}
            <br />
            {j.last
              ? "最近完成 · " +
                j.last.id +
                " · " +
                methods[j.last.method] +
                " · " +
                seconds(j.last.ms) +
                (j.last.degraded ? " · 降级" : "")
              : "提交于 " + time(j.created)}
          </small>
          <div className="b-threshold">
            tIoU{" "}
            {(["0.3", "0.5"] as const).map((v) => (
              <button key={v} aria-pressed={v === t} onClick={() => setT(v)}>
                {v}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="b-scroll">
        <table>
          <thead>
            <tr>
              {[
                "检索方案",
                "已完成",
                "可答题",
                "Recall@1",
                "Recall@5",
                "耗时中位数",
                "降级",
                "估算费用",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {c.methods.map((m) => {
              const stats = j.metrics[m],
                scores = stats?.scores[t];
              return (
                <tr key={m}>
                  <td>{methods[m]}</td>
                  <td>
                    {stats?.count ?? 0} / {j.size}
                  </td>
                  <td>{stats?.answerable ?? 0}</td>
                  <td>{percent(scores?.r1 ?? null)}</td>
                  <td>{percent(scores?.r5 ?? null)}</td>
                  <td>{seconds(stats?.median ?? null)}</td>
                  <td>{stats?.degraded ?? 0}</td>
                  <td>{stats ? money(stats.cost) : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="b-note">
        召回率仅统计已完成的可答题。费用仅估算检索调用，不含索引构建，缺少单价或用量时显示未记录。
      </p>
    </section>
  );
}
