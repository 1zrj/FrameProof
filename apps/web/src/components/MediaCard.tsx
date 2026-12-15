"use client";

import { Clock, FileText, Film, HardDrive, Loader2, Music, Sparkles, Trash2 } from "lucide-react";

import type { MediaOut } from "@/lib/types";

interface MediaCardProps {
  media: MediaOut;
  analyzingStage?: string;
  deleting?: boolean;
  downloadingAudio?: boolean;
  onOpenAgent: (media: MediaOut) => void;
  onOpenTranscript: (media: MediaOut) => void;
  onDownloadAudio: (media: MediaOut) => void;
  onDelete: (media: MediaOut) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let val = bytes / 1024;
  let u = 0;
  while (val >= 1024 && u < units.length - 1) {
    val /= 1024;
    u++;
  }
  return `${val.toFixed(1)} ${units[u]}`;
}

function formatDuration(ms: number | null): string {
  if (!ms || ms <= 0) return "时长未知";
  const totalSec = Math.floor(ms / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function MediaCard({
  media,
  analyzingStage,
  deleting,
  downloadingAudio,
  onOpenAgent,
  onOpenTranscript,
  onDownloadAudio,
  onDelete,
}: MediaCardProps) {
  const createdLabel = new Date(media.created_at).toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });

  return (
    <article className="group flex flex-col justify-between rounded-2xl border border-border bg-surface p-4 shadow-sm transition hover:border-border-input hover:bg-surface-2/60">
      <div>
        <div className="mb-3 flex items-start justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-surface-2 text-accent">
              <Film className="h-4 w-4" />
            </div>
            <div className="min-w-0">
              <h3 title={media.filename} className="truncate text-sm font-semibold text-text">
                {media.filename}
              </h3>
              <p className="text-xs text-text-muted">{createdLabel}</p>
            </div>
          </div>

          <button
            type="button"
            disabled={deleting}
            onClick={() => onDelete(media)}
            aria-label={`删除 ${media.filename}`}
            className="rounded-lg p-1.5 text-text-muted opacity-100 transition hover:bg-danger/15 hover:text-danger sm:opacity-0 sm:group-hover:opacity-100 focus:opacity-100"
          >
            {deleting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Trash2 className="h-4 w-4" />
            )}
          </button>
        </div>

        <div className="mb-4 flex flex-wrap items-center gap-2 text-xs text-text-muted">
          <span className="inline-flex items-center gap-1 rounded-md bg-bg px-2 py-0.5 font-mono">
            <HardDrive className="h-3 w-3" />
            {formatBytes(media.size_bytes)}
          </span>
          <span className="inline-flex items-center gap-1 rounded-md bg-bg px-2 py-0.5 font-mono">
            <Clock className="h-3 w-3" />
            {formatDuration(media.duration_ms)}
          </span>
          {analyzingStage ? (
            <span className="inline-flex items-center gap-1 rounded-md bg-accent/15 px-2 py-0.5 font-mono text-accent">
              <Loader2 className="h-3 w-3 animate-spin" />
              ANALYZING
            </span>
          ) : (
            <span className="rounded-md bg-success/15 px-2 py-0.5 font-mono text-success">
              {media.status}
            </span>
          )}
        </div>
      </div>

      {/* 3-Button Action Dock */}
      <div className="grid grid-cols-3 gap-2">
        <button
          type="button"
          disabled={downloadingAudio}
          onClick={() => onDownloadAudio(media)}
          className="inline-flex items-center justify-center gap-1 rounded-xl border border-border bg-bg px-2 py-2 text-xs text-text-muted transition hover:border-border-input hover:text-text disabled:opacity-50"
        >
          {downloadingAudio ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Music className="h-3.5 w-3.5" />
          )}
          音频
        </button>

        <button
          type="button"
          onClick={() => onOpenTranscript(media)}
          className="inline-flex items-center justify-center gap-1 rounded-xl border border-border bg-bg px-2 py-2 text-xs text-text-muted transition hover:border-accent-secondary hover:text-accent-secondary"
        >
          <FileText className="h-3.5 w-3.5" />
          逐字稿
        </button>

        <button
          type="button"
          onClick={() => onOpenAgent(media)}
          className="inline-flex items-center justify-center gap-1 rounded-xl border border-accent/40 bg-accent/10 px-2 py-2 text-xs font-semibold text-accent transition hover:bg-accent hover:text-on-accent"
        >
          <Sparkles className="h-3.5 w-3.5" />
          Agent
        </button>
      </div>
    </article>
  );
}
