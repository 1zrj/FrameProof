"use client";

import { useRef, useState } from "react";
import { Film, UploadCloud, X } from "lucide-react";

import { ApiError, api } from "@/lib/api";
import type { MediaOut } from "@/lib/types";

const ALLOWED_EXTS = [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"];
const MAX_BYTES = 2 * 1024 * 1024 * 1024;

interface UploadDropzoneProps {
  authenticated: boolean;
  onRequireAuth: () => void;
  onUploaded: (media: MediaOut) => void;
  onError: (msg: string) => void;
}

export function UploadDropzone({
  authenticated,
  onRequireAuth,
  onUploaded,
  onError,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploadingName, setUploadingName] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);

  async function handleFile(file: File | undefined) {
    if (!file) return;
    if (!authenticated) {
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
    setUploadingName(file.name);
    setProgress(0);

    try {
      const media = await api.uploadMedia(file, (pct) => setProgress(pct), controller.signal);
      onUploaded(media);
    } catch (err) {
      if (err instanceof ApiError && err.code === "ABORTED") {
        onError("已取消上传。");
      } else if (err instanceof ApiError) {
        onError(err.message);
      } else {
        onError("上传失败，请稍后重试。");
      }
    } finally {
      abortRef.current = null;
      setUploadingName(null);
      setProgress(0);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  return (
    <section
      aria-label="视频上传区"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        void handleFile(e.dataTransfer.files?.[0]);
      }}
      className={`rounded-2xl border-2 border-dashed p-6 transition ${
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
        onChange={(e) => void handleFile(e.target.files?.[0])}
      />

      {uploadingName ? (
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-2.5">
              <Film className="h-5 w-5 shrink-0 text-accent" />
              <span className="truncate text-sm font-medium text-text">{uploadingName}</span>
            </div>
            <div className="flex items-center gap-3">
              <span className="font-mono text-xs text-accent">{progress}%</span>
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1 text-xs text-text-muted transition hover:border-danger hover:text-danger"
              >
                <X className="h-3.5 w-3.5" />
                取消
              </button>
            </div>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-surface-2">
            <div
              className="h-full rounded-full bg-accent transition-all duration-150"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-center justify-between gap-4 sm:flex-row">
          <div className="flex items-center gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-accent/15 text-accent">
              <UploadCloud className="h-6 w-6" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-text">
                拖拽视频到此处，或点击上传本地视频
              </h2>
              <p className="mt-0.5 text-xs text-text-muted">
                支持 MP4 / MOV / MKV / AVI / WEBM / M4V（最大 2 GiB）· 自动计算 MD5 指纹复用解析上下文
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => {
              if (!authenticated) {
                onRequireAuth();
                return;
              }
              inputRef.current?.click();
            }}
            className="shrink-0 rounded-xl bg-accent px-5 py-2.5 text-sm font-semibold text-on-accent transition hover:brightness-110"
          >
            选择视频文件
          </button>
        </div>
      )}
    </section>
  );
}
