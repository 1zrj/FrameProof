"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ChartColumn,
  Film,
  Loader2,
  LogIn,
  LogOut,
  Search,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";

import {
  AUTH_EXPIRED_EVENT,
  ApiError,
  api,
  clearAuthSession,
  getStoredToken,
  getStoredUser,
} from "@/lib/api";
import {
  DEMO_EVALUATION,
  DEMO_MARKDOWN,
  DEMO_MEDIA,
  DEMO_PLAN,
  DEMO_TRACE,
  DEMO_USER,
} from "@/lib/demoData";
import { taskSnapshot } from "@/lib/recovery";
import { subscribeAnalysisEvents } from "@/lib/sse";
import {
  TERMINAL_JOB_STATUSES,
  type AnalysisJobOut,
  type AnalysisMode,
  type MediaOut,
  type UserOut,
} from "@/lib/types";
import { AgentDrawer, type ActiveTaskState } from "./AgentDrawer";
import { AuthModal } from "./AuthModal";
import { MediaCard } from "./MediaCard";
import { TranscriptDrawer } from "./TranscriptDrawer";
import { UploadDropzone } from "./UploadDropzone";

interface ToastState {
  kind: "info" | "success" | "error";
  text: string;
}

export function Workbench() {
  const [user, setUser] = useState<UserOut | null>(null);
  const [demoMode, setDemoMode] = useState(false);
  const [authOpen, setAuthOpen] = useState(false);

  const [mediaList, setMediaList] = useState<MediaOut[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [listLoading, setListLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [downloadingAudioId, setDownloadingAudioId] = useState<string | null>(null);

  const [selectedMedia, setSelectedMedia] = useState<MediaOut | null>(null);
  const [transcriptMedia, setTranscriptMedia] = useState<MediaOut | null>(null);
  const [tasksByMedia, setTasksByMedia] = useState<Record<string, ActiveTaskState>>({});
  const [toast, setToast] = useState<ToastState | null>(null);

  const listVersionRef = useRef(0);
  const restoredRef = useRef(new Set<string>());
  const drawerVersion = useRef(0);
  const sseStreamsRef = useRef<Map<string, AbortController>>(new Map());

  function openAgent(media: MediaOut | null) {
    drawerVersion.current++;
    if (user && !demoMode) {
      const key = `frameproof:drawer:${user.id}`;
      if (media) sessionStorage.setItem(key, media.id);
      else sessionStorage.removeItem(key);
    }
    setSelectedMedia(media);
  }

  const showToast = useCallback((kind: ToastState["kind"], text: string) => {
    setToast({ kind, text });
  }, []);

  useEffect(() => {
    if (!toast || toast.kind === "error") return;
    const t = setTimeout(() => setToast(null), 3500);
    return () => clearTimeout(t);
  }, [toast]);

  const stopAllStreams = useCallback(() => {
    listVersionRef.current++;
    drawerVersion.current++;
    restoredRef.current.clear();
    for (const ac of sseStreamsRef.current.values()) {
      ac.abort();
    }
    sseStreamsRef.current.clear();
  }, []);

  const fetchMedia = useCallback(
    async (opts: { query?: string; before?: string | null; append?: boolean } = {}) => {
      const version = ++listVersionRef.current;
      if (opts.append) setLoadingMore(true);
      else setListLoading(true);

      try {
        const res = await api.listMedia({
          query: opts.query,
          before: opts.before,
          limit: 24,
        });
        if (version !== listVersionRef.current) return;
        setMediaList((prev) => (opts.append ? [...prev, ...res.items] : res.items));
        setNextCursor(res.next_cursor);
      } catch (err) {
        if (version !== listVersionRef.current) return;
        showToast("error", err instanceof ApiError ? err.message : "加载视频列表失败");
      } finally {
        if (version === listVersionRef.current) {
          setListLoading(false);
          setLoadingMore(false);
        }
      }
    },
    [showToast],
  );

  const activateDemoMode = useCallback(() => {
    stopAllStreams();
    setDemoMode(true);
    setUser(DEMO_USER);
    setMediaList([DEMO_MEDIA]);
    setNextCursor(null);
    setTasksByMedia({
      [DEMO_MEDIA.id]: {
        mediaId: DEMO_MEDIA.id,
        goal: "整理本视频的知识框架、核心概念、易错点与 3 道自测题",
        mode: "LEARNING",
        routeReason: "目标包含学习/笔记关键词",
        status: "completed",
        stage: "ANALYSIS_COMPLETED",
        message: "Demo 示例分析已完成",
        reconnectingAttempt: 0,
        plan: DEMO_PLAN,
        resultMarkdown: DEMO_MARKDOWN,
        evaluation: DEMO_EVALUATION,
        trace: DEMO_TRACE,
        errorMessage: null,
        startedAt: Date.now(),
      },
    });
    setSelectedMedia(DEMO_MEDIA);
    showToast("info", "已进入离线 Demo 模式（零后端即可体验完整工作台交互）");
  }, [stopAllStreams, showToast]);

  // Hydrate auth session or ?demo on mount & listen for 401 expiry
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.has("demo")) {
      activateDemoMode();
      return;
    }

    const stored = getStoredUser();
    const token = getStoredToken();
    if (stored && token) {
      setUser(stored);
      api
        .me()
        .then((fresh) => setUser(fresh))
        .catch(() => {
          clearAuthSession();
          setUser(null);
        });
    }

    const onExpired = () => {
      stopAllStreams();
      setUser(null);
      setMediaList([]);
      setSelectedMedia(null);
      setTranscriptMedia(null);
      setTasksByMedia({});
      setAuthOpen(true);
      showToast("error", "登录状态已过期，请重新登录。");
    };

    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired);
    return () => {
      window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired);
      stopAllStreams();
    };
  }, [activateDemoMode, stopAllStreams, showToast]);

  // Debounced search fetch when authenticated (skip in offline Demo mode)
  useEffect(() => {
    if (!user || demoMode) return;
    const t = setTimeout(() => {
      void fetchMedia({ query: searchQuery });
    }, 250);
    return () => clearTimeout(t);
  }, [user, demoMode, searchQuery, fetchMedia]);

  async function handleLogout() {
    openAgent(null);
    stopAllStreams();
    if (!demoMode) {
      await api.logout().catch(() => {});
      clearAuthSession();
    }
    setDemoMode(false);
    setUser(null);
    setMediaList([]);
    setSelectedMedia(null);
    setTranscriptMedia(null);
    setTasksByMedia({});
    showToast("info", demoMode ? "已退出 Demo 模式" : "已退出登录");
  }

  async function handleDownloadAudio(media: MediaOut) {
    if (demoMode) {
      showToast("info", "离线 Demo 模式无法导出真实 MP3，登录后可一键流式提取音频。");
      return;
    }
    setDownloadingAudioId(media.id);
    try {
      await api.downloadAudioMp3(media.id, media.filename);
      showToast("success", `已开始下载 ${media.filename} 的 MP3 音频`);
    } catch (err) {
      showToast("error", err instanceof ApiError ? err.message : "音频提取失败");
    } finally {
      setDownloadingAudioId(null);
    }
  }

  async function handleDelete(media: MediaOut) {
    if (demoMode) {
      showToast("info", "离线 Demo 模式不支持删除示例视频。");
      return;
    }
    const running = tasksByMedia[media.id] && !TERMINAL_JOB_STATUSES.has(tasksByMedia[media.id].status);
    const prompt = running
      ? `视频「${media.filename}」正在后台分析中，确定终止并删除吗？`
      : `确定删除视频「${media.filename}」及其所有解析片段吗？`;
    if (!window.confirm(prompt)) return;

    sseStreamsRef.current.get(media.id)?.abort();
    sseStreamsRef.current.delete(media.id);
    setDeletingId(media.id);
    try {
      await api.deleteMedia(media.id);
      setMediaList((prev) => prev.filter((item) => item.id !== media.id));
      if (selectedMedia?.id === media.id) openAgent(null);
      setTasksByMedia((prev) => {
        const next = { ...prev };
        delete next[media.id];
        return next;
      });
      showToast("success", `已删除 ${media.filename}`);
    } catch (err) {
      showToast("error", err instanceof ApiError ? err.message : "删除失败");
    } finally {
      setDeletingId(null);
    }
  }

  const attachJobStream = useCallback(
    (job: AnalysisJobOut, routeReason?: string) => {
      const { media_id: mediaId, goal, mode } = job;
      restoredRef.current.add(mediaId);
      sseStreamsRef.current.get(mediaId)?.abort();
      sseStreamsRef.current.delete(mediaId);
      setTasksByMedia((prev) => ({
        ...prev,
        [mediaId]: taskSnapshot(job, routeReason),
      }));

      if (TERMINAL_JOB_STATUSES.has(job.status)) {
        return;
      }

      const controller = new AbortController();
      sseStreamsRef.current.set(mediaId, controller);

      void subscribeAnalysisEvents({
        mediaId,
        goal,
        mode,
        signal: controller.signal,
        onEvent: (ev) => {
          if (controller.signal.aborted) return;
          setTasksByMedia((prev) => {
            const cur = prev[mediaId];
            return {
              ...prev,
              [mediaId]: {
                mediaId,
                jobId: ev.job_id,
                goal,
                mode,
                routeReason: cur?.routeReason ?? routeReason,
                status: ev.status,
                stage: ev.stage,
                message: ev.message,
                reconnectingAttempt: 0,
                plan: ev.plan ?? cur?.plan ?? null,
                resultMarkdown: ev.result_markdown ?? cur?.resultMarkdown ?? null,
                evaluation: ev.evaluation ?? cur?.evaluation ?? null,
                trace: ev.trace ?? cur?.trace ?? null,
                errorMessage: ev.error_message ?? null,
                startedAt: cur?.startedAt ?? Date.now(),
              },
            };
          });
          if (TERMINAL_JOB_STATUSES.has(ev.status)) {
            sseStreamsRef.current.delete(mediaId);
          }
        },
        onReconnecting: (attempt) => {
          if (controller.signal.aborted) return;
          setTasksByMedia((prev) => {
            const cur = prev[mediaId];
            if (!cur) return prev;
            return { ...prev, [mediaId]: { ...cur, reconnectingAttempt: attempt } };
          });
        },
        onTerminalError: (message) => {
          if (controller.signal.aborted) return;
          sseStreamsRef.current.delete(mediaId);
          setTasksByMedia((prev) => {
            const cur = prev[mediaId];
            if (!cur) return prev;
            return {
              ...prev,
              [mediaId]: { ...cur, status: "failed", stage: "FAILED", errorMessage: message },
            };
          });
        },
      });
    },
    [],
  );

  const restoreAnalysis = useCallback((job: AnalysisJobOut) => {
    // A late snapshot must never replace a newer submission or a dismissed report.
    if (!restoredRef.current.has(job.media_id)) attachJobStream(job);
  }, [attachJobStream]);

  const userId = user?.id;
  useEffect(() => {
    if (!userId || demoMode) return;
    let cancelled = false;
    const version = drawerVersion.current;
    const key = `frameproof:drawer:${userId}`;
    const saved = sessionStorage.getItem(key);
    if (saved) {
      api.getMedia(saved).then((media) => {
        if (!cancelled && version === drawerVersion.current) setSelectedMedia(media);
      }).catch((error) => {
        if (cancelled || version !== drawerVersion.current) return;
        if (error instanceof ApiError && error.status === 404) sessionStorage.removeItem(key);
        else showToast("error", "未能恢复上次打开的视频，请从视频库重新打开。");
      });
    }
    api.activeAnalyses().then((jobs) => {
      if (!cancelled) jobs.forEach(restoreAnalysis);
    }).catch(() => {
      if (!cancelled) showToast("error", "后台任务恢复失败，请打开视频查看最新进度。");
    });
    return () => { cancelled = true; };
  }, [userId, demoMode, restoreAnalysis, showToast]);

  const handleStartTask = useCallback(
    async (media: MediaOut, goal: string, mode: AnalysisMode, routeReason?: string) => {
      if (demoMode) {
        setTasksByMedia((prev) => ({
          ...prev,
          [media.id]: {
            mediaId: media.id,
            goal,
            mode,
            routeReason,
            status: "completed",
            stage: "ANALYSIS_COMPLETED",
            message: "Demo 分析已完成",
            reconnectingAttempt: 0,
            plan: DEMO_PLAN,
            resultMarkdown: DEMO_MARKDOWN,
            evaluation: DEMO_EVALUATION,
            trace: DEMO_TRACE,
            errorMessage: null,
            startedAt: Date.now(),
          },
        }));
        return;
      }
      let job;
      try {
        job = await api.createAnalysisJob(media.id, goal, mode);
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) {
          job = await api.getAnalysisStatus(media.id, goal, mode);
        } else {
          throw err;
        }
      }
      attachJobStream(job, routeReason);
    },
    [attachJobStream, demoMode],
  );

  const handleRevisePlan = useCallback(
    async (
      media: MediaOut,
      goal: string,
      mode: AnalysisMode,
      tasks: string[],
      comment: string,
    ) => {
      if (demoMode) {
        setTasksByMedia((prev) => {
          const cur = prev[media.id];
          if (!cur) return prev;
          return {
            ...prev,
            [media.id]: {
              ...cur,
              plan: { tasks, rationale: comment || "Demo 计划修订" },
            },
          };
        });
        showToast("success", "Demo 模式下已更新执行计划预览");
        return;
      }
      const job = await api.revisePlan(media.id, goal, mode, tasks, comment);
      attachJobStream(job);
    },
    [attachJobStream, demoMode, showToast],
  );

  const runningTasksCount = Object.values(tasksByMedia).filter(
    (t) => !TERMINAL_JOB_STATUSES.has(t.status),
  ).length;

  return (
    <div className="min-h-screen bg-bg text-text">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-border bg-bg/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-2 px-4 py-3.5 sm:gap-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent text-on-accent shadow-sm">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <span className="text-base font-bold tracking-tight text-text">FrameProof</span>
              <span className="ml-2 hidden rounded-md bg-surface-2 px-2 py-0.5 font-mono text-[11px] text-text-muted lg:inline">
                Evidence-Grounded Video Agent
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <Link href="/benchmark" prefetch={false} aria-label="评测中心" title="Benchmark 评测中心"
              className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text-muted transition hover:border-accent/60 hover:text-accent">
              <ChartColumn className="h-4 w-4 text-accent" />
              <span className="hidden sm:inline">评测中心</span>
            </Link>
            {runningTasksCount > 0 && (
              <span title="后台任务" className="inline-flex items-center gap-1.5 rounded-full border border-accent/40 bg-accent/15 px-2 py-1 font-mono text-xs font-medium text-accent sm:px-3">
                <Activity className="h-3.5 w-3.5 animate-pulse" />
                <span className="hidden sm:inline">后台任务</span>{runningTasksCount}
              </span>
            )}

            {user ? (
              <div className="flex items-center gap-2.5">
                <span className="hidden text-xs text-text-muted sm:inline">
                  {user.nickname || user.username}
                </span>
                <button
                  type="button"
                  onClick={() => void handleLogout()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text-muted transition hover:border-border-input hover:text-text"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  退出
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setAuthOpen(true)}
                className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-accent px-2 py-1.5 text-xs font-semibold text-on-accent transition hover:brightness-110 sm:px-4"
              >
                <LogIn className="h-3.5 w-3.5" />
                登录 / 注册
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Toast Notification Bar */}
      {toast && (
        <div className="mx-auto mt-4 max-w-6xl px-4 sm:px-6">
          <div
            role={toast.kind === "error" ? "alert" : "status"}
            className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-2.5 text-xs ${
              toast.kind === "error"
                ? "border-danger/40 bg-danger/10 text-danger"
                : toast.kind === "success"
                  ? "border-success/40 bg-success/10 text-success"
                  : "border-accent/40 bg-accent/10 text-accent"
            }`}
          >
            <span>{toast.text}</span>
            <button
              type="button"
              onClick={() => setToast(null)}
              aria-label="关闭通知"
              className="rounded p-0.5 hover:bg-white/10"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="mx-auto max-w-6xl space-y-8 px-4 py-8 sm:px-6">
        <UploadDropzone
          userId={user?.id ?? null}
          demoMode={demoMode}
          onRequireAuth={() => setAuthOpen(true)}
          onUploaded={(media) => {
            setMediaList((prev) => [media, ...prev]);
            openAgent(media);
            showToast("success", `已入库 ${media.filename}，可以开始分析啦`);
          }}
          onError={(msg) => showToast("error", msg)}
        />

        {/* Media Library Section */}
        <section aria-label="视频库" className="space-y-4">
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div>
              <h1 className="text-lg font-semibold text-text">视频工作台</h1>
              <p className="text-xs text-text-muted">
                点击任意视频打开 Video Agent，每条结论绑定可核验的{" "}
                <code className="rounded bg-surface-2 px-1 py-0.5 font-mono text-accent-secondary">
                  [mm:ss]
                </code>{" "}
                时间戳证据
              </p>
            </div>

            {user && (
              <div className="relative w-full sm:w-64">
                <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-text-muted" />
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="搜索视频文件名…"
                  className="w-full rounded-xl border border-border-input bg-surface py-2 pr-3 pl-9 text-xs text-text placeholder:text-text-muted/60 focus:border-accent"
                />
              </div>
            )}
          </div>

          {!user ? (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-border bg-surface py-16 text-center">
              <Film className="mb-3 h-10 w-10 text-text-muted/60" />
              <p className="text-sm font-medium text-text">登录后开始上传并分析你的长视频</p>
              <p className="mt-1 text-xs text-text-muted">
                支持本地视频流式播放、确定性时间戳证据校验与多模式结构化报告
              </p>
              <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  onClick={() => setAuthOpen(true)}
                  className="rounded-xl bg-accent px-5 py-2.5 text-sm font-semibold text-on-accent transition hover:brightness-110"
                >
                  立即登录 / 注册
                </button>
                <button
                  type="button"
                  onClick={activateDemoMode}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-border-input bg-surface-2 px-5 py-2.5 text-sm font-medium text-text transition hover:border-accent hover:text-accent"
                >
                  <Sparkles className="h-4 w-4 text-accent" />
                  离线 Demo 体验
                </button>
              </div>
            </div>
          ) : listLoading ? (
            <div className="flex items-center justify-center py-16 text-sm text-text-muted">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-accent" />
              正在加载视频库…
            </div>
          ) : mediaList.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-border bg-surface py-14 text-center">
              <Film className="mb-2.5 h-8 w-8 text-text-muted/60" />
              <p className="text-sm text-text-muted">
                {searchQuery.trim() ? "没有匹配的视频文件" : "还没有视频，拖一个 MP4 上去试试吧"}
              </p>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {mediaList.map((item) => {
                  const task = tasksByMedia[item.id];
                  const analyzingStage =
                    task && !TERMINAL_JOB_STATUSES.has(task.status) ? task.stage : undefined;
                  return (
                    <MediaCard
                      key={item.id}
                      media={item}
                      analyzingStage={analyzingStage}
                      deleting={deletingId === item.id}
                      downloadingAudio={downloadingAudioId === item.id}
                      onOpenAgent={openAgent}
                      onOpenTranscript={(m) => setTranscriptMedia(m)}
                      onDownloadAudio={(m) => void handleDownloadAudio(m)}
                      onDelete={(m) => void handleDelete(m)}
                    />
                  );
                })}
              </div>

              {nextCursor && (
                <div className="flex justify-center pt-2">
                  <button
                    type="button"
                    disabled={loadingMore}
                    onClick={() =>
                      void fetchMedia({
                        query: searchQuery,
                        before: nextCursor,
                        append: true,
                      })
                    }
                    className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface px-5 py-2 text-xs font-medium text-text transition hover:border-accent hover:text-accent disabled:opacity-60"
                  >
                    {loadingMore && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    加载更多视频
                  </button>
                </div>
              )}
            </>
          )}
        </section>
      </main>

      <AuthModal
        open={authOpen}
        onClose={() => setAuthOpen(false)}
        onAuthenticated={(u) => {
          setUser(u);
          showToast("success", `欢迎回来，${u.nickname || u.username}`);
        }}
      />

      <AgentDrawer
        key={selectedMedia?.id ?? "closed"}
        media={selectedMedia}
        activeTask={selectedMedia ? tasksByMedia[selectedMedia.id] ?? null : null}
        demoMode={demoMode}
        onClose={() => openAgent(null)}
        onRestore={restoreAnalysis}
        onStartTask={handleStartTask}
        onRevisePlan={handleRevisePlan}
        onResetTaskView={(mediaId) => {
          restoredRef.current.add(mediaId);
          setTasksByMedia((prev) => {
            const next = { ...prev };
            delete next[mediaId];
            return next;
          });
        }}
      />

      <TranscriptDrawer
        media={transcriptMedia}
        demoMode={demoMode}
        onClose={() => setTranscriptMedia(null)}
      />
    </div>
  );
}
