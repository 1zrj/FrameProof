import { ApiError, getStoredToken } from "./api";
import type { MediaOut } from "./types";

export const CHUNK_SIZE = 5 * 1024 * 1024; // 5 MiB
const CONCURRENCY = 3;
const MAX_ATTEMPTS = 4;

interface SavedResumeState {
  uploadId: string;
  fingerprint: string;
  totalChunks: number;
}

export interface ChunkUploadProgress {
  phase: "hashing" | "uploading" | "completing";
  percent: number;
  uploadedChunks: number;
  totalChunks: number;
  bytesPerSec: number;
  retrying?: boolean;
}

function resumeKey(userId: string, file: File): string {
  return `frameproof:resume:${userId}:${file.name}:${file.size}:${file.lastModified}`;
}

export function loadSavedResume(userId: string, file: File): SavedResumeState | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(resumeKey(userId, file));
  if (!raw) return null;
  try {
    return JSON.parse(raw) as SavedResumeState;
  } catch {
    return null;
  }
}

export function clearSavedResume(userId: string, file: File): void {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(resumeKey(userId, file));
}

function saveResume(userId: string, file: File, state: SavedResumeState): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(resumeKey(userId, file), JSON.stringify(state));
}

function toHex(buf: ArrayBuffer): string {
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/**
 * Computes SHA-256 over the concatenated 32-byte SHA-256 digests of every 5 MiB chunk.
 * Matches backend `compute_manifest_fingerprint` byte-for-byte.
 */
export async function computeFileFingerprint(
  file: File,
  onProgress?: (pct: number) => void,
): Promise<string> {
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
  const combined = new Uint8Array(totalChunks * 32);

  for (let i = 0; i < totalChunks; i++) {
    const start = i * CHUNK_SIZE;
    const end = Math.min(file.size, start + CHUNK_SIZE);
    const buf = await file.slice(start, end).arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buf);
    combined.set(new Uint8Array(digest), i * 32);
    onProgress?.(Math.round(((i + 1) / totalChunks) * 100));
  }

  const finalDigest = await crypto.subtle.digest("SHA-256", combined);
  return toHex(finalDigest);
}

function authHeaders(): HeadersInit {
  const token = getStoredToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function fetchJson<T>(url: string, init: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: { ...authHeaders(), ...(init.headers || {}) },
  });
  const isJson = res.headers.get("content-type")?.includes("application/json");
  const body = isJson ? await res.json().catch(() => null) : await res.text().catch(() => "");
  if (!res.ok) {
    const detail =
      typeof body === "object" && body !== null && "detail" in body
        ? String((body as { detail: unknown }).detail)
        : `HTTP ${res.status}`;
    const code =
      typeof body === "object" && body !== null && "code" in body
        ? String((body as { code: unknown }).code)
        : `HTTP_${res.status}`;
    throw new ApiError(res.status, code, detail);
  }
  return body as T;
}

export async function uploadFileResumable(opts: {
  userId: string;
  file: File;
  signal: AbortSignal;
  forceRestart?: boolean;
  onProgress: (p: ChunkUploadProgress) => void;
}): Promise<MediaOut> {
  const { userId, file, signal, forceRestart = false, onProgress } = opts;
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));

  if (forceRestart) {
    const old = loadSavedResume(userId, file);
    if (old) {
      await fetch(`/api/media/uploads/${old.uploadId}`, {
        method: "DELETE",
        headers: authHeaders(),
      }).catch(() => {});
      clearSavedResume(userId, file);
    }
  }

  onProgress({
    phase: "hashing",
    percent: 0,
    uploadedChunks: 0,
    totalChunks,
    bytesPerSec: 0,
  });
  const fingerprint = await computeFileFingerprint(file, (pct) => {
    onProgress({
      phase: "hashing",
      percent: pct,
      uploadedChunks: 0,
      totalChunks,
      bytesPerSec: 0,
    });
  });

  if (signal.aborted) throw new ApiError(499, "ABORTED", "已取消上传。");

  let uploadId: string | null = null;
  const uploadedSet = new Set<number>();

  const saved = loadSavedResume(userId, file);
  if (saved && saved.fingerprint === fingerprint && saved.totalChunks === totalChunks) {
    try {
      const status = await fetchJson<{
        upload_id: string;
        uploaded_chunks: number[];
        media_id?: string | null;
      }>(`/api/media/uploads/${saved.uploadId}?fingerprint=${fingerprint}`, {
        method: "GET",
        signal,
      });
      uploadId = status.upload_id;
      for (const idx of status.uploaded_chunks) uploadedSet.add(idx);
    } catch (err) {
      // Only discard saved session on explicit HTTP 410 dead-session
      if (err instanceof ApiError && err.status === 410) {
        clearSavedResume(userId, file);
      } else {
        throw err;
      }
    }
  }

  if (!uploadId) {
    const created = await fetchJson<{ upload_id: string }>("/api/media/uploads/init", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: file.name,
        total_chunks: totalChunks,
        size_bytes: file.size,
        fingerprint,
      }),
      signal,
    });
    uploadId = created.upload_id;
    saveResume(userId, file, { uploadId, fingerprint, totalChunks });
  }

  const pending: number[] = [];
  for (let i = 0; i < totalChunks; i++) {
    if (!uploadedSet.has(i)) pending.push(i);
  }

  const startedAt = Date.now();
  let sessionBytesUploaded = 0;

  async function sendSingleChunk(idx: number): Promise<void> {
    const start = idx * CHUNK_SIZE;
    const end = Math.min(file.size, start + CHUNK_SIZE);
    const slice = file.slice(start, end);

    for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
      if (signal.aborted) throw new ApiError(499, "ABORTED", "已取消上传。");
      try {
        const res = await fetch(`/api/media/uploads/${uploadId}/chunks/${idx}`, {
          method: "PUT",
          headers: authHeaders(),
          body: slice,
          signal,
        });
        if (res.ok || res.status === 204) {
          uploadedSet.add(idx);
          sessionBytesUploaded += slice.size;
          const elapsedSec = Math.max(0.2, (Date.now() - startedAt) / 1000);
          onProgress({
            phase: "uploading",
            percent: Math.min(99, Math.round((uploadedSet.size / totalChunks) * 100)),
            uploadedChunks: uploadedSet.size,
            totalChunks,
            bytesPerSec: Math.round(sessionBytesUploaded / elapsedSec),
          });
          return;
        }
        if (res.status !== 408 && res.status !== 429 && res.status < 500) {
          throw new ApiError(res.status, `HTTP_${res.status}`, `分片 #${idx} 上传被拒绝 (HTTP ${res.status})`);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status !== 408 && err.status !== 429 && err.status < 500) {
          throw err;
        }
        if (signal.aborted) throw new ApiError(499, "ABORTED", "已取消上传。");
      }

      if (attempt < MAX_ATTEMPTS) {
        onProgress({
          phase: "uploading",
          percent: Math.min(99, Math.round((uploadedSet.size / totalChunks) * 100)),
          uploadedChunks: uploadedSet.size,
          totalChunks,
          bytesPerSec: 0,
          retrying: true,
        });
        const jitter = Math.floor(Math.random() * 250);
        await new Promise((r) => setTimeout(r, Math.min(8_000, 800 * 2 ** (attempt - 1)) + jitter));
      }
    }
    throw new ApiError(503, "CHUNK_FAILED", `分片 #${idx} 多次重试仍失败，进度已保留可续传。`);
  }

  let cursor = 0;
  const workers = Array.from({ length: Math.min(CONCURRENCY, pending.length) }, async () => {
    while (cursor < pending.length) {
      const nextIdx = pending[cursor++];
      await sendSingleChunk(nextIdx);
    }
  });
  await Promise.all(workers);

  onProgress({
    phase: "completing",
    percent: 99,
    uploadedChunks: totalChunks,
    totalChunks,
    bytesPerSec: 0,
  });

  const media = await fetchJson<MediaOut>(`/api/media/uploads/${uploadId}/complete`, {
    method: "POST",
    signal,
  });
  clearSavedResume(userId, file);
  onProgress({
    phase: "completing",
    percent: 100,
    uploadedChunks: totalChunks,
    totalChunks,
    bytesPerSec: 0,
  });
  return media;
}
