import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { ArrowUpRight, Link2, Loader2, LogOut, ScanLine, ShieldCheck } from "lucide-react";
import { AuthModal } from "@/components/AuthModal";
import {
  api, ApiError, AUTH_EXPIRED_EVENT, clearAuthSession, getStoredToken, getStoredUser,
} from "@/lib/api";
import {
  MODE_OPTIONS, TERMINAL_JOB_STATUSES, type AnalysisJobOut, type ModeSelection,
  type UrlImportJobOut, type UserOut,
} from "@/lib/types";
import { activeVideo, videoSource } from "./source";
import { message, useTask } from "./tasks";
import { Report } from "./Report";

const primary = "flex w-full items-center justify-center gap-2 rounded-xl bg-accent py-3 font-semibold text-on-accent hover:brightness-110 disabled:opacity-50";
const field = "w-full rounded-xl border border-border-input bg-bg p-3 text-sm";
const card = "space-y-4 rounded-2xl border border-border bg-surface p-4";

type LinkInput = {
  url: string;
  setUrl: React.Dispatch<React.SetStateAction<string>>;
};

function ImportForm({ signedIn, login, onImport, link }: {
  link: LinkInput;
  signedIn: boolean;
  login: () => void;
  onImport: (job: UrlImportJobOut) => void;
}) {
  const { url, setUrl } = link;
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let stopped = false;
    void activeVideo().then((value) => {
      if (!stopped && value) setUrl((prev) => prev || value);
    }).catch(() => {});
    return () => { stopped = true; };
  }, [setUrl]);

  async function readTab() {
    const value = await activeVideo().catch(() => null);
    setError(value ? "" : "请在视频页点击工具栏中的扩展图标，或手动粘贴公开链接。");
    setUrl(value ?? "");
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!signedIn) return login();
    const source = videoSource(url.trim(), true);
    if (!source) return setError("请检查链接，需为不含账号密码的 HTTP(S) 地址，最多 2000 字符。");
    setError("");
    setBusy(true);
    try {
      const imported = await api.startUrlImport(source);
      setUrl("");
      onImport(imported);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className={card} onSubmit={submit}>
      <div className="flex items-center justify-between">
        <h1 className="flex items-center gap-2 font-semibold"><Link2 size={16} />视频链接</h1>
        <button type="button" disabled={busy} onClick={readTab}
          className="flex items-center gap-1 text-xs text-accent-secondary">
          <ScanLine size={15} />读取当前页
        </button>
      </div>
      <textarea aria-label="视频链接" className={field} rows={3} placeholder="粘贴 B 站、YouTube 或公开视频直链"
        value={url} disabled={busy} onChange={(e) => { setUrl(e.target.value); setError(""); }} />
      <p className="text-xs leading-5 text-text-muted">
        确认导入后，本机服务会下载视频。请仅使用有权处理的公开链接，避免分享带有私密参数的地址。
      </p>
      {error && <p role="alert" className="text-danger">{error}</p>}
      <button className={primary} disabled={busy || (signedIn && !url.trim())}>
        {!signedIn ? "登录 / 注册" : busy ? "正在提交…" : "导入视频"}
      </button>
    </form>
  );
}

function GoalForm({ mediaId, onStart }: { mediaId: string; onStart: (job: AnalysisJobOut) => void }) {
  const [mode, setMode] = useState<ModeSelection>("GENERAL");
  const [goal, setGoal] = useState("总结视频的核心观点，并标注对应的时间戳证据。");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const selected = mode === "AUTO" ? (await api.routeMode(goal.trim())).mode : mode;
      const job = await api.createAnalysisJob(mediaId, goal.trim(), selected).catch((e) => {
        if (e instanceof ApiError && e.status === 409) return api.getAnalysisStatus(mediaId, goal.trim(), selected);
        throw e;
      });
      onStart(job);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className={card} onSubmit={submit}>
      <label className="block space-y-2">
        <span>分析模式</span>
        <select className={field} value={mode} disabled={busy} onChange={(e) => setMode(e.target.value as ModeSelection)}>
          {MODE_OPTIONS.map(({ label, value }) => <option key={value} value={value}>{label}</option>)}
        </select>
      </label>
      <label className="block space-y-2">
        <span>分析目标</span>
        <textarea className={field} value={goal} maxLength={500} rows={3}
          disabled={busy} onChange={(e) => setGoal(e.target.value)} />
      </label>
      {error && <p role="alert" className="text-danger">{error}</p>}
      <button className={primary} disabled={busy || !goal.trim()}>{busy ? "提交中…" : "开始分析"}</button>
    </form>
  );
}

function Workspace({ user, login, link }: {
  user: UserOut | null; login: () => void; link: LinkInput;
}) {
  const task = useTask(user?.id ?? "guest");
  if (!user || !task.hasTask) {
    return <ImportForm link={link} signedIn={!!user} login={login} onImport={(imported) => task.select({ imported })} />;
  }
  const { imported, analysis } = task.snapshot ?? {};
  const current = analysis ?? imported;
  const finished = current && TERMINAL_JOB_STATUSES.has(current.status);
  const failed = current?.status === "failed" || current?.status === "dead_lettered";
  return (
    <div className="space-y-4">
      <div className="flex items-start justify-between gap-3">
        <h1 className="min-w-0 break-all font-semibold">{imported?.media?.filename ?? "视频任务"}</h1>
        <button className="shrink-0 text-xs text-accent-secondary" onClick={() => task.select()}>换视频</button>
      </div>
      {task.error ? (
        <div role="alert" className="text-danger">
          {task.error} <button className="underline" onClick={task.refresh}>重试</button>
        </div>
      ) : !finished ? (
        <div className={card} role="status">
          <p className="flex items-center gap-2 text-accent">
            <Loader2 size={16} className="animate-spin" />
            {!current ? "正在恢复进度…" : analysis ? "正在分析视频…" : "正在导入视频…"}
          </p>
          <p className="text-xs text-text-muted">{current?.stage} · 关闭侧边栏后，已提交的任务仍会继续。</p>
        </div>
      ) : failed ? (
        <p role="alert" className="text-danger">{current.error_message || "任务失败，请重试。"}</p>
      ) : imported && !analysis ? (
        <GoalForm mediaId={imported.media_id} onStart={(job) => task.select({ imported, analysis: job })} />
      ) : analysis && (
        <Report key={analysis.id} job={analysis} source={imported?.media?.source_url ?? ""} />
      )}
      {finished && imported && analysis && (
        <button className="text-accent-secondary" onClick={() => task.select({ imported })}>更改分析目标</button>
      )}
    </div>
  );
}

function Panel() {
  const [url, setUrl] = useState("");
  const [user, setUser] = useState(() => getStoredToken() ? getStoredUser() : null);
  const [authOpen, setAuthOpen] = useState(false);
  useEffect(() => {
    function expired() { setUser(null); setAuthOpen(true); }
    function sync() { setUser(getStoredToken() ? getStoredUser() : null); }
    window.addEventListener(AUTH_EXPIRED_EVENT, expired);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(AUTH_EXPIRED_EVENT, expired);
      window.removeEventListener("storage", sync);
    };
  }, []);

  function logout() {
    setUrl("");
    void api.logout().catch(() => {});
    clearAuthSession();
    setUser(null);
  }

  return (
    <main className="mx-auto max-w-lg space-y-5 p-4 text-sm text-text">
      <header className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-base font-bold">
          <ShieldCheck size={24} className="text-accent" />FrameProof
        </div>
        {user && (
          <button onClick={logout} className="flex min-w-0 items-center gap-1 text-xs text-text-muted" title="退出登录">
            <span className="truncate">{user.username}</span><LogOut size={14} className="shrink-0" />
          </button>
        )}
      </header>
      <Workspace key={user?.id ?? "guest"} user={user} link={{ url, setUrl }} login={() => setAuthOpen(true)} />
      <footer className="flex flex-wrap justify-between gap-2 text-xs text-text-muted">
        <span>本机服务 · 127.0.0.1:8000</span>
        <a className="inline-flex items-center gap-1 hover:text-accent" href="http://localhost:3000/" target="_blank" rel="noreferrer">
          网页工作台<ArrowUpRight size={14} />
        </a>
      </footer>
      {authOpen && <AuthModal open onClose={() => setAuthOpen(false)} onAuthenticated={setUser} />}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<Panel />);
