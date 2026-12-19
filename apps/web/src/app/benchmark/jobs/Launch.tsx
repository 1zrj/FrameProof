import { useEffect, useRef, useState } from "react";
import { Play, X, Cloud, HardDrive } from "lucide-react";
import { methods } from "@/lib/benchmark";
import {
  type Config,
  defaults,
  chatModels,
  embeddingModels,
  runMethods,
  localMethods,
  needsProvider,
  sizeOf,
  validConfig,
} from "@/lib/benchmarkJobs";
import { Select } from "../Select";
const descriptions: Record<string, string> = {
  bm25: "关键词匹配",
  frameproof_local: "本地多路召回与 MMR",
  adaptive: "短视频按需精排，长视频完整流程",
  full: "固定多查询与 LLM 精排",
  bge: "固定多查询与 BGE 精排",
  dynamic: "动态多查询与 BGE 精排",
  cascade: "动态多查询、BGE 与按需 LLM",
};
const options = (values: string[]) => Object.fromEntries(values.map((v) => [v, v]));
export function Launch({
  initial,
  close,
  start,
  busy,
  running,
  error,
}: {
  initial: Config;
  close: () => void;
  start: (c: Config) => void;
  busy: boolean;
  running: boolean;
  error: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [c, set] = useState({ ...initial, confirmed: false });
  const change = (patch: Partial<Config>) => set({ ...c, confirmed: false, ...patch });
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  const remote = needsProvider(c);
  const submission = remote
    ? c
    : { ...defaults, methods: c.methods, sample: c.sample, dataset: c.dataset };
  const count = sizeOf(c);
  const numeric = (
    key: "queryLimit" | "rerankLimit" | "timeout",
    label: string,
    min: number,
    max: number,
  ) => (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        required
        value={c[key] || ""}
        onChange={(e) => change({ [key]: Number(e.target.value) })}
      />
    </label>
  );
  return (
    <dialog
      ref={ref}
      className="j-modal"
      aria-labelledby="launch-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) close();
      }}
    >
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (validConfig(submission) && !busy && !running) start(submission);
        }}
      >
        <div className="j-line">
          <h2 id="launch-title">新建评测</h2>
          <button type="button" aria-label="关闭" disabled={busy} onClick={close}>
            <X size={20} />
          </button>
        </div>
        <div className="j-fields">
          <div>
            题目清单
            <Select
              label="题目清单"
              value={String(c.sample)}
              options={{ "23": "试点集 · 23 题", "150": "开发集 · 150 题" }}
              change={(v) => change({ sample: Number(v) as Config["sample"] })}
            />
          </div>
          <div>
            数据集
            <Select
              label="数据集"
              value={c.dataset}
              options={{
                both: "全部数据集",
                tutorialvqa: "TutorialVQA · 短教程",
                lecturebench: "LectureBench · 长课",
              }}
              change={(v) => change({ dataset: v as Config["dataset"] })}
            />
          </div>
        </div>
        <fieldset>
          <legend>
            检索方案 <small>可多选，使用同一批题目</small>
          </legend>
          <div className="j-options">
            {runMethods.map((m) => {
              const checked = c.methods.includes(m);
              const Icon = localMethods.includes(m) ? HardDrive : Cloud;
              return (
                <label key={m} className={checked ? "chosen" : ""}>
                  <input
                    type="checkbox"
                    checked={checked}
                    aria-label={methods[m]}
                    onChange={() =>
                      change({ methods: checked ? c.methods.filter((v) => v !== m) : [...c.methods, m] })
                    }
                  />
                  <span>
                    {methods[m]}
                    <small>{descriptions[m]}</small>
                  </span>
                  <Icon size={15} />
                </label>
              );
            })}
          </div>
        </fieldset>
        {remote ? (
          <>
            <div className="j-fields">
              <div>
                语言模型
                <Select
                  label="语言模型"
                  value={c.llm}
                  options={options(chatModels)}
                  change={(llm) => change({ llm })}
                />
              </div>
              <div>
                向量模型
                <Select
                  label="向量模型"
                  value={c.embedding}
                  options={options(embeddingModels)}
                  change={(embedding) => change({ embedding })}
                />
              </div>
            </div>
            <div className="j-fields triple">
              {numeric("queryLimit", "查询上限（1–5）", 1, 5)}
              {numeric("rerankLimit", "精排候选（2–16）", 2, 16)}
              {numeric("timeout", "超时秒数（2–60）", 2, 60)}
            </div>
            <small>
              查询上限为 1 时关闭改写。BGE 方案使用 BAAI/bge-reranker-v2-m3。需本机 Docker
              和服务端模型密钥。
            </small>
            <label className="j-consent">
              <input
                type="checkbox"
                checked={c.confirmed}
                onChange={(e) => change({ confirmed: e.target.checked })}
              />
              允许将题目与字幕发给已配置的模型服务，可能产生费用。
            </label>
          </>
        ) : (
          <p className="j-local">
            <HardDrive size={15} />
            仅使用本地数据，无外部模型调用。
          </p>
        )}
        {(error || running) && (
          <p className="j-error" role="alert">
            {error || "已有评测正在运行，请等待完成。"}
          </p>
        )}
        <div className="j-line j-submit">
          <span>
            {count} 题 × {c.methods.length} 个方案 · 共 {count * c.methods.length} 次检索
          </span>
          <button className="b-primary" disabled={!validConfig(submission) || busy || running}>
            <Play size={15} />
            {busy ? "提交中" : "开始评测"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
