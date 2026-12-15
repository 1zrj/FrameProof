"use client";

import { useRef, useState } from "react";
import { Film, Globe, Loader2, RotateCcw, UploadCloud, X } from "lucide-react";

import { ApiError, api } from "@/lib/api";
import {
  loadSavedResume,
  uploadFileResumable,
  type ChunkUploadProgress,
} from "@/lib/chunkUpload";
import { TERMINAL_JOB_STATUSES, type MediaOut } from "@/lib/types";

const ALLOWED_EXTS = [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"];
const MAX_BYTES = 2 * 1024 * 1024 * 1024;

interface UploadDropzoneProps {
  userId: string | null;
  demoMode?: boolean;
  onRequireAuth: () => void;
  onUploaded: (media: MediaOut) => void;
  onError: (msg: string) => void;
}

function formatSpeed(bps: number): string {
  if (bps <= 0) return "";
  if (bps < 1024 * 1024) return `${(bps / 1024).toFixed(0)} KB/s`;
  return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`;
}

export function UploadDropzone({
  userId,
  demoMode = false,
  onRequireAuth,
  onUploaded,
  onError,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [dragging, setDragging] = useState(false);
  const [uploadingFile, setUploadingFile] = useState<File | null>(null);
  const [resumableFile, setResumableFile] = useState<File | null>(null);
  const [progress, setProgress] = useState<ChunkUploadProgress | null>(null);

  const [urlInput, setUrlInput] = useState("");
  const [importingUrl, setImportingUrl] = useState(false);
  const [importStage, setImportStage] = useState("");

  async function startUpload(file: File, forceRestart = false) {
    if (demoMode) {
      onError("当前为离线 Demo 模式，登录后可上传本地大视频并启用 5MB 断点续传。");
      return;
    }
    if (!userId) {
      onRequireAuth();
      return;
    }

    const lower = file.name.toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
      onError(`不支持的文件格式，请上传：${ALLOWED_EXTS.join(" / ")}`);
      return;
    }
    if (file.size <= 0) {
      onError("文件为空，无法上传。");
      return;
    }
    if (file.size > MAX_BYTES) {
      onError("文件超过 2 GiB 上限。");
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setUploadingFile(file);
    setResumableFile(null);

    try {
      const media = await uploadFileResumable({
        userId,
        file,
        signal: controller.signal,
        forceRestart,
        onProgress: (p) => setProgress(p),
      });
      onUploaded(media);
    } catch (err) {
      if (err instanceof ApiError && err.code === "ABORTED") {
        if (loadSavedResume(userId, file)) {
          setResumableFile(file);
        }
        onError("已暂停上传，进度已保存在本地可断点续传。");
      } else {
        if (loadSavedResume(userId, file)) {
          setResumableFile(file);
        }
        onError(err instanceof ApiError ? err.message : "上传失败，可点击继续上传重试。");
      }
    } finally {
      abortRef.current = null;
      setUploadingFile(null);
      setProgress(null);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  async function handleUrlImport(e: React.FormEvent) {
    e.preventDefault();
    const raw = urlInput.trim();
    if (!raw) return;
    if (demoMode) {
      onError("当前为离线 Demo 模式，登录后可通过 yt-dlp 异步导入 B站 / YouTube 链接。");
      return;
    }
    if (!userId) {
      onRequireAuth();
      return;
    }

    setImportingUrl(true);
    setImportStage("正在提交链接导入任务…");
    try {
      const created = await api.startUrlImport(raw);
      const deadline = Date.now() + 20 * 60_000;

      while (Date.now() < deadline) {
        const cur = await api.getUrlImportStatus(created.job_id);
        setImportStage(
          cur.stage === "URL_DOWNLOADING" ? "yt-dlp 正在下载并转码为 MP4…" : `排队中 (${cur.stage})…`,
        );
        if (cur.status === "completed" && cur.media) {
          setUrlInput("");
          onUploaded(cur.media);
          return;
        }
        if (TERMINAL_JOB_STATUSES.has(cur.status)) {
          throw new ApiError(500, "IMPORT_FAILED", cur.error_message || "在线视频导入失败。");
        }
        await new Promise((r) => setTimeout(r, 1500));
      }
      throw new ApiError(408, "IMPORT_TIMEOUT", "导入超时，请稍后刷新视频库查看。");
    } catch (err) {
      onError(err instanceof ApiError ? err.message : "链接导入失败。");
    } finally {
      setImportingUrl(false);
      setImportStage("");
    }
  }

  const phaseLabel =
    progress?.phase === "hashing"
      ? "正在计算分片 SHA-256 指纹…"
      : progress?.phase === "completing"
        ? "正在合并分片并校检 MD5…"
        : progress?.retrying
          ? "网络抖动，正在指数退避重试分片…"
          : progress
            ? `已上传 ${progress.uploadedChunks}/${progress.totalChunks} 分片 ${formatSpeed(progress.bytesPerSec)}`
            : "";

  return (
    <section aria-label="视频上传与链接导入" className="grid grid-cols-1 gap-4 lg:grid-cols-5">
      {/* Left 3 cols: Resumable Local 5MB Chunk Upload */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void startUpload(f);
        }}
        className={`flex flex-col justify-between rounded-2xl border-2 border-dashed p-5 transition lg:col-span-3 ${
          dragging
            ? "border-accent bg-accent/10"
            : "border-border bg-surface/80 hover:border-border-input"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ALLOWED_EXTS.join(",")}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void startUpload(f);
          }}
        />

        {uploadingFile && progress ? (
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-3">
              <div className="flex min-w-0 items-center gap-2.5">
                <Film className="h-5 w-5 shrink-0 text-accent" />
                <span className="truncate text-sm font-medium text-text">{uploadingFile.name}</span>
              </div>
              <div className="flex items-center gap-3">
                <span className="font-mono text-xs text-accent">{progress.percent}%</span>
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1 text-xs text-text-muted transition hover:border-danger hover:text-danger"
                >
                  <X className="h-3.5 w-3.5" />
                  暂停
                </button>
              </div>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-surface-2">
              <div
                className="h-full rounded-full bg-accent transition-all duration-150"
                style={{ width: `${progress.percent}%` }}
              />
            </div>
            <p className="font-mono text-xs text-text-muted">{phaseLabel}</p>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div className="flex items-center gap-3.5">
                <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-accent/15 text-accent">
                  <UploadCloud className="h-5 w-5" />
                </div>
                <div>
                  <h2 className="text-sm font-semibold text-text">
                    拖拽或选择本地视频（5MB 分片断点续传）
                  </h2>
                  <p className="mt-0.5 text-xs text-text-muted">
                    MP4 / MOV / MKV / AVI / WEBM（最大 2 GiB）· 3 并发分片 + SHA-256 指纹校验
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  if (!userId && !demoMode) {
                    onRequireAuth();
                    return;
                  }
                  inputRef.current?.click();
                }}
                className="shrink-0 rounded-xl bg-accent px-4 py-2 text-xs font-semibold text-on-accent transition hover:brightness-110"
              >
                选择视频文件
              </button>
            </div>

            {resumableFile && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning">
                <span className="truncate">检测到未完成的上传：{resumableFile.name}</span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void startUpload(resumableFile, false)}
                    className="rounded-lg bg-warning px-2.5 py-1 font-semibold text-on-accent"
                  >
                    继续上传
                  </button>
                  <button
                    type="button"
                    onClick={() => void startUpload(resumableFile, true)}
                    className="inline-flex items-center gap-1 rounded-lg border border-warning/50 px-2.5 py-1"
                  >
                    <RotateCcw className="h-3 w-3" />
                    重新开始
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right 2 cols: Async Online URL Import (yt-dlp + SSRF Guard) */}
      <form
        onSubmit={handleUrlImport}
        className="flex flex-col justify-between gap-3 rounded-2xl border border-border bg-surface p-5 lg:col-span-2"
      >
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-accent-secondary/15 text-accent-secondary">
            <Globe className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-text">在线视频链接导入</h2>
            <p className="text-xs text-text-muted">yt-dlp 异步抓取 · DNS 级 SSRF 安全校验</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <input
            type="url"
            value={urlInput}
            disabled={importingUrl}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="粘贴 Bilibili / YouTube / MP4 链接…"
            className="min-w-0 flex-1 rounded-xl border border-border-input bg-bg px-3 py-2 text-xs text-text placeholder:text-text-muted/60 focus:border-accent-secondary"
          />
          <button
            type="submit"
            disabled={importingUrl || !urlInput.trim()}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-accent-secondary/40 bg-accent-secondary/15 px-3.5 py-2 text-xs font-semibold text-accent-secondary transition hover:bg-accent-secondary hover:text-on-accent disabled:opacity-50"
          >
            {importingUrl && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            导入
          </button>
        </div>

        {importingUrl && (
          <p className="font-mono text-[11px] text-accent-secondary">{importStage}</p>
        )}
      </form>
    </section>
  );
}
