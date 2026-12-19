"use client";

import { useEffect, useState, useTransition } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  ChartColumn,
  ChevronRight,
  Clock3,
  Database,
  GitCompareArrows,
  Layers,
  LayoutDashboard,
  ListFilter,
  LoaderCircle,
  ScanSearch,
  Target,
  TriangleAlert,
} from "lucide-react";
import {
  aggregate,
  datasets,
  methods,
  money,
  percent,
  seconds,
  status,
  statuses,
  tasks,
  type Batch,
  type Row,
  type Run,
  type Threshold,
} from "@/lib/benchmark";
import { Cases } from "./Cases";
import { Select } from "./Select";

const tabs = [
  ["overview", "评测总览", LayoutDashboard],
  ["compare", "实验对比", GitCompareArrows],
  ["cases", "逐题分析", ScanSearch],
] as const;
const kinds = {
  service: "服务实测",
  paired: "同批配对",
  repeat: "独立复跑",
  pilot: "试点实验",
  online: "在线评测",
};
type Jump = (task?: string, result?: string, method?: string) => void;

export function Benchmark({
  run,
  batches,
  view,
  threshold,
}: {
  run: Run;
  batches: Batch[];
  view?: string;
  threshold?: string;
}) {
  const router = useRouter();
  const [pending, start] = useTransition();
  const [t, setT] = useState<Threshold>(threshold === "0.3" ? "0.3" : "0.5");
  const [tab, setTab] = useState(tabs.find(([id]) => id === view)?.[0] ?? "overview");
  const [method, setMethod] = useState(run.variants[0]);
  useEffect(() => {
    const url = new URL(window.location.href);
    url.searchParams.set("view", tab);
    url.searchParams.set("t", t);
    window.history.replaceState(null, "", url);
  }, [tab, t]);
  const [filters, setFilters] = useState({ task: "", result: "" });
  const rows = run.rows.filter((r) => r.method === method);
  const stats = aggregate(rows, t);
  const show = (id: string, next: string) => {
    const params = new URLSearchParams({ run: id, view: next, t });
    start(() => router.replace("/benchmark?" + params, { scroll: false }));
  };
  const changeTab = (next: typeof tab) => {
    if (next === "compare" && run.variants.length === 1) {
      const paired = batches.find((b) => b.variants.length > 1);
      if (paired) {
        show(paired.id, next);
        return;
      }
    }
    setTab(next);
    if (next === "cases") setFilters({ task: "", result: "" });
  };
  const jump: Jump = (task = "", result = "", variant = method) => {
    setMethod(variant);
    setFilters({ task, result });
    setTab("cases");
    window.scrollTo({ top: 0 });
  };
  const available = batches.filter((b) => tab !== "compare" || b.variants.length > 1);
  return (
    <>
      <div className="b-heading">
        <div>
          <h1>评测中心</h1>
          <p className="b-meta">
            <Database size={14} />
            {(run.sample ?? run.size) === 23 ? "试点集" : "开发集"}
            <span /> {stats.videos} 个视频
            <span />
            {stats.n} 道题
            <span />
            {stats.positives} 道可答
          </p>
        </div>
        <div className="b-tools">
          <div
            className="b-threshold"
            aria-label="时间交并比阈值"
            title="预测与标准时间段的交集时长除以并集时长"
          >
            tIoU{" "}
            {(["0.3", "0.5"] as const).map((v) => (
              <button key={v} aria-pressed={t === v} onClick={() => setT(v)}>
                {v}
              </button>
            ))}
          </div>
          <div className="b-run">
            {pending ? <LoaderCircle size={16} className="animate-spin" /> : <Layers size={16} />}
            <Select
              label="评测批次"
              value={run.id}
              change={(id) => show(id, tab)}
              options={Object.fromEntries(
                available.map((b) => [b.id, b.label + " · " + b.size + " 题"]),
              )}
            />
          </div>
        </div>
      </div>
      <nav className="b-tabs" aria-label="评测视图">
        {tabs.map(([id, title, Icon]) => (
          <button key={id} aria-current={tab === id ? "page" : undefined} onClick={() => changeTab(id)}>
            <Icon size={17} />
            {title}
          </button>
        ))}
        <span className="b-spacer" />
        {run.variants.length > 1 && tab !== "compare" && (
          <Select
            label="查看检索方案"
            value={method}
            change={setMethod}
            options={Object.fromEntries(run.variants.map((m) => [m, methods[m]]))}
          />
        )}
        {run.variants.length === 1 && (
          <small>
            <i />
            {methods[method]}
          </small>
        )}
      </nav>
      <div aria-busy={pending} className="b-content">
        {tab === "overview" && <Overview rows={rows} t={t} jump={jump} />}
        {tab === "compare" &&
          (run.variants.length > 1 ? (
            <Compare run={run} t={t} jump={jump} />
          ) : (
            <div className="b-empty">本地暂无可对比的多方案批次。</div>
          ))}
        {tab === "cases" && (
          <Cases run={run} t={t} method={method} changeMethod={setMethod} initial={filters} />
        )}
      </div>
      <footer>
        <p>
          <b>{kinds[run.kind]}</b> · {run.id} {run.timeout && " · 单次模型超时 " + run.timeout + " s"}
          {run.boundary && " · 长视频分界 " + run.boundary + " 分钟"} {run.model && " · " + run.model}
        </p>
        <p>
          质量指标仅统计可答题，延迟包含所有题。不可答题仅观察是否返回候选。
          {run.kind === "paired" && "配对实验按独立执行还原共享请求耗时，费用按记录的单价估算。"}
          {run.kind === "online" && "各方案分别调用，估算费用仅含已知单价的检索请求，不含建索引。"}
          {run.kind === "service" && "服务验收未记录费用。"} 课程题由模型标注，尚待人工复核。
        </p>
        <p>
          数据来源　
          <a href="https://github.com/acolas1/TutorialVQAData" target="_blank" rel="noreferrer">
            TutorialVQA · CC BY-NC 4.0
          </a>
          　/　
          <a href="https://github.com/NassimF/VQA-Benchmark" target="_blank" rel="noreferrer">
            LectureBench · CC BY-NC-SA 4.0
          </a>
        </p>
      </footer>
    </>
  );
}

function Overview({ rows, t, jump }: { rows: Row[]; t: Threshold; jump: Jump }) {
  const stats = aggregate(rows, t);
  const [short, long] = Object.keys(datasets).map((id) =>
    aggregate(
      rows.filter((r) => r.dataset === id),
      t,
    ),
  );
  const first = short.n ? short : long;
  const second = long.n ? long : short;
  const cards = [
    {
      title: (short.n ? "短教程" : "长课") + " Recall@1",
      value: percent(first.r1),
      detail: (short.n ? "TutorialVQA" : "LectureBench") + " · " + first.positives + " 题",
      icon: Target,
      color: "var(--amber)",
    },
    {
      title: (long.n ? "长课" : "短教程") + " Recall@5",
      value: percent(second.r5),
      detail: (long.n ? "LectureBench" : "TutorialVQA") + " · " + second.positives + " 题",
      icon: ChartColumn,
      color: "var(--blue)",
    },
    {
      title: "检索耗时中位数",
      value: seconds(stats.p50),
      detail: "P95　" + seconds(stats.p95),
      icon: Clock3,
      color: "var(--mint)",
    },
    {
      title: "降级题数",
      value: stats.degraded,
      detail: "占全部题目 " + percent(stats.degraded / stats.n),
      icon: TriangleAlert,
      color: "var(--rose)",
    },
  ];
  const groups = [
    ["Recall@1", short.r1, long.r1],
    ["Recall@5", short.r5, long.r5],
    ["MRR@5", short.mrr, long.mrr],
    ["nDCG@5", short.ndcg, long.ndcg],
  ] as const;
  const counts = Object.keys(statuses).map((id) => rows.filter((r) => status(r, t) === id).length);
  const colors = ["var(--mint)", "var(--amber)", "var(--rose)", "#64748b"];
  return (
    <>
      <div className="b-cards">
        {cards.map(({ title, value, detail, icon: Icon, color }, i) => (
          <button
            className="b-panel b-stat"
            key={title}
            onClick={() =>
              jump(
                [
                  short.n ? "localization" : "lecturebench",
                  long.n ? "lecturebench" : "localization",
                  "",
                  "",
                ][i],
                i === 3 ? "degraded" : "",
              )
            }
            title={i === 3 ? "查看降级题目" : "查看逐题分析"}
          >
            <span style={{ color, background: "color-mix(in srgb, " + color + " 11%, transparent)" }}>
              <Icon size={19} />
            </span>
            <div>{title}</div>
            <strong>{value}</strong>
            <small>{detail}</small>
          </button>
        ))}
      </div>
      <div className="b-charts">
        <section className="b-panel">
          <div className="b-panel-title">
            <h2>检索质量</h2>
            <div className="b-legend">
              <span hidden={!short.n}>
                <i />
                短教程
              </span>
              <span hidden={!long.n}>
                <i />
                长课
              </span>
            </div>
          </div>
          <div className="b-plot">
            {[100, 75, 50, 25, 0].map((v) => (
              <div className="b-gridline" key={v} style={{ bottom: v + "%" }}>
                <span>{v}%</span>
              </div>
            ))}
            {groups.map(([label, a, b]) => (
              <div key={label} className="b-cluster">
                {[a, b].map((v, i) => (
                  <div
                    hidden={!(i ? long : short).n}
                    className="b-bar"
                    key={i}
                    style={{ height: (v ?? 0) * 100 + "%" }}
                  >
                    <span>{percent(v)}</span>
                  </div>
                ))}
                <b>{label}</b>
              </div>
            ))}
          </div>
        </section>
        <section className="b-panel">
          <div className="b-panel-title">
            <h2>Top-5 命中分布</h2>
            <button className="b-action" onClick={() => jump()}>
              逐题查看
              <ArrowUpRight size={14} />
            </button>
          </div>
          <div className="b-breakdown">
            <div className="b-donut">
              <svg viewBox="0 0 120 120" role="img" aria-label="全部题目的前五命中分布">
                {counts.map((v, i) => {
                  const length = (v / stats.n) * 100;
                  const offset = (counts.slice(0, i).reduce((s, n) => s + n, 0) / stats.n) * 100;
                  return (
                    v > 0 && (
                      <circle
                        key={i}
                        cx="60"
                        cy="60"
                        r="50"
                        fill="none"
                        stroke={colors[i]}
                        strokeWidth="13"
                        pathLength="100"
                        strokeDasharray={Math.max(length - 0.65, length * 0.8) + " 100"}
                        strokeDashoffset={-offset}
                      />
                    )
                  );
                })}
              </svg>
              <div>
                <strong>{stats.n}</strong>
                <small>总题数</small>
              </div>
            </div>
            <div className="b-key">
              {Object.entries(statuses).map(([id, label], i) => (
                <button key={id} onClick={() => jump("", id)}>
                  <i style={{ background: colors[i] }} />
                  {label}
                  <b>{counts[i]}</b>
                  <ChevronRight size={14} />
                </button>
              ))}
            </div>
          </div>
        </section>
      </div>
      <section className="b-panel b-table">
        <div className="b-panel-title">
          <h2>分题型表现 {stats.cost !== null && <small> · 合计估算费用 {money(stats.cost)}</small>}</h2>
          <button className="b-action" onClick={() => jump("", "miss")}>
            查看未命中题目
            <ArrowUpRight size={14} />
          </button>
        </div>
        <div className="b-scroll">
          <table>
            <thead>
              <tr>
                {["题型", "题数", "Recall@1", "Recall@5", "全部命中@5", "P50 耗时", "降级", ""].map(
                  (label) => (
                    <th key={label}>{label}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {Object.entries(tasks).map(([task, label]) => {
                const s = aggregate(
                  rows.filter((r) => r.task === task),
                  t,
                );
                if (!s.n) return null;
                return (
                  <tr key={task} onClick={() => jump(task)}>
                    <td>
                      <button onClick={() => jump(task)}>
                        <i
                          style={{
                            background: task === "localization" ? "var(--amber)" : "var(--blue)",
                          }}
                        />
                        {label}
                      </button>
                    </td>
                    <td>{s.n}</td>
                    <td>{percent(s.r1)}</td>
                    <td>{percent(s.r5)}</td>
                    <td>{percent(s.complete)}</td>
                    <td>{seconds(s.p50)}</td>
                    <td>{s.degraded}</td>
                    <td>
                      <ChevronRight size={15} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

function Compare({ run, t, jump }: { run: Run; t: Threshold; jump: Jump }) {
  const [dataset, setDataset] = useState("");
  const [baseline, setBaseline] = useState(run.variants.includes("full") ? "full" : run.variants[0]);
  const [metric, setMetric] = useState("r5");
  const [resource, setResource] = useState("p50");
  const items = run.variants.map((id) => ({
    id,
    ...aggregate(
      run.rows.filter((r) => r.method === id && (!dataset || r.dataset === dataset)),
      t,
    ),
  }));
  const base = items.find((r) => r.id === baseline)!;
  const score = (row: typeof base) => (metric === "r1" ? row.r1 : metric === "ndcg" ? row.ndcg : row.r5);
  const delta = (n: number) => (
    <small className={n > 0 ? "positive" : n < 0 ? "negative" : ""}>
      {n > 0 ? "+" : ""}
      {Number((n * 100).toFixed(2))} pp
    </small>
  );
  const expense = (row: typeof base) =>
    resource === "cost" ? row.cost! : resource === "p95" ? row.p95! : row.p50!;
  const maxExpense = Math.max(...items.map(expense));
  const costs = items.every((r) => r.cost !== null) && items.some((r) => r.cost);
  const resources: Record<string, string> = { p50: "中位耗时", p95: "P95 耗时" };
  if (costs) resources.cost = "估算费用";
  return (
    <>
      <div className="b-panel b-compare">
        <div className="b-panel-title">
          <h2>
            <GitCompareArrows size={18} />
            同批次对比
          </h2>
          <div className="b-tools">
            {(!run.dataset || run.dataset === "both") && (
              <Select
                label="对比数据集"
                options={{
                  "": "全部数据集",
                  tutorialvqa: "短教程 · TutorialVQA",
                  lecturebench: "长课 · LectureBench",
                }}
                value={dataset}
                change={setDataset}
              />
            )}
            <Select
              label="对比指标"
              options={{ r5: "Recall@5", r1: "Recall@1", ndcg: "nDCG@5" }}
              value={metric}
              change={setMetric}
            />
            <Select label="开销指标" options={resources} value={resource} change={setResource} />
          </div>
        </div>
        <p className="b-note">
          每组 {base.n} 题，含 {base.positives} 道可答题。差值按当前方案减去基线计算，单位为百分点。
        </p>
        <div className="b-columns">
          <b>检索方案</b>
          <b>{{ r5: "Recall@5", r1: "Recall@1", ndcg: "nDCG@5" }[metric]} · 越高越好</b>
          <b>{resources[resource]} · 越低越好</b>
          {items.map((r) => (
            <div className="b-pair" key={r.id}>
              <span>
                {methods[r.id]} {r === base && <em>基线</em>}
              </span>
              <div>
                <div className="b-meter">
                  <i style={{ width: percent(score(r)) }} />
                </div>
                {percent(score(r))}
              </div>
              <div>
                <div className="b-meter">
                  <i style={{ width: percent(expense(r) / (maxExpense || 1)) }} />
                </div>
                {resource === "cost" ? money(r.cost) : seconds(expense(r))}
              </div>
            </div>
          ))}
        </div>
      </div>
      <section className="b-panel b-table">
        <div className="b-panel-title">
          <h2>指标明细</h2>
          <div className="b-tools">
            <ListFilter size={15} />
            对比基线
            <Select
              label="对比基线"
              options={Object.fromEntries(items.map((r) => [r.id, methods[r.id]]))}
              value={baseline}
              change={setBaseline}
            />
          </div>
        </div>
        <div className="b-scroll">
          <table>
            <thead>
              <tr>
                {[
                  "检索方案",
                  "Recall@1",
                  "Recall@5",
                  "nDCG@5",
                  "P50",
                  "P95",
                  "估算费用",
                  "降级",
                  "",
                ].map((label) => (
                  <th key={label}>{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
                <tr
                  key={r.id}
                  onClick={() => jump(dataset === "tutorialvqa" ? "localization" : dataset, "", r.id)}
                >
                  <td>
                    <button>
                      {methods[r.id]}
                      {r === base && <em>基线</em>}
                    </button>
                  </td>
                  <td>
                    {percent(r.r1)}
                    {r !== base && delta(r.r1! - base.r1!)}
                  </td>
                  <td>
                    {percent(r.r5)}
                    {r !== base && delta(r.r5! - base.r5!)}
                  </td>
                  <td>{r.ndcg?.toFixed(3)}</td>
                  <td>{seconds(r.p50)}</td>
                  <td>{seconds(r.p95)}</td>
                  <td>{money(r.cost)}</td>
                  <td>{r.degraded}</td>
                  <td>
                    <ChevronRight size={15} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
