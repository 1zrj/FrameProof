import type {
  AnalysisJobOut,
  AnalysisMode,
  AuthResponse,
  EvidenceDetailOut,
  EvidenceHitOut,
  FeedbackOut,
  FollowUpMessageOut,
  JobSummary,
  MediaListResponse,
  MediaOut,
  PlaybackUrlOut,
  RouteModeResponse,
  UrlImportJobOut,
  UserOut,
} from "./types";

const TOKEN_KEY = "frameproof:authToken";
const USER_KEY = "frameproof:user";
// Defined only by extension/build.mjs. The website uses Next.js's same-origin /api rewrite.
declare const FRAMEPROOF_EXTENSION_API: string;
const API_ORIGIN = typeof FRAMEPROOF_EXTENSION_API === "undefined" ? "" : FRAMEPROOF_EXTENSION_API;
export const AUTH_EXPIRED_EVENT = "frameproof:auth-expired";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export function getStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser(): UserOut | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as UserOut;
  } catch {
    return null;
  }
}

export function saveAuthSession(token: string, user: UserOut): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(TOKEN_KEY, token);
  window.localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuthSession(): void {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(TOKEN_KEY);
  window.localStorage.removeItem(USER_KEY);
}

async function requestJson<T>(
  path: string,
  init: RequestInit & { timeoutMs?: number; skipAuthExpired?: boolean } = {},
): Promise<T> {
  const { timeoutMs = 30_000, skipAuthExpired = false, headers: rawHeaders, ...rest } = init;
  const token = getStoredToken();
  const headers = new Headers(rawHeaders);

  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (rest.body && !(rest.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const signal = rest.signal ? AbortSignal.any([rest.signal, controller.signal]) : controller.signal;

  let res: Response;
  try {
    res = await fetch(API_ORIGIN + path, { ...rest, headers, signal });
  } catch (err) {
    clearTimeout(timer);
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(408, "TIMEOUT", "请求超时或已取消，请稍后重试。");
    }
    throw new ApiError(0, "NETWORK_ERROR", "无法连接到后端服务，请确认 API 已启动。");
  } finally {
    clearTimeout(timer);
  }

  if (res.status === 401 && !skipAuthExpired && !path.startsWith("/api/auth/")) {
    clearAuthSession();
    if (typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent(AUTH_EXPIRED_EVENT));
    }
  }

  if (res.status === 204) {
    return undefined as T;
  }

  const isJson = res.headers.get("content-type")?.includes("application/json");
  const payload = isJson ? await res.json().catch(() => null) : await res.text().catch(() => "");

  if (!res.ok) {
    const detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? typeof payload.detail === "string"
          ? payload.detail
          : JSON.stringify(payload.detail)
        : typeof payload === "string" && payload.trim()
          ? payload
          : `HTTP ${res.status}`;
    const code =
      typeof payload === "object" && payload !== null && "code" in payload && typeof payload.code === "string"
        ? payload.code
        : `HTTP_${res.status}`;
    throw new ApiError(res.status, code, detail);
  }

  return payload as T;
}

export const api = {
  register(username: string, password: string, nickname = ""): Promise<UserOut> {
    return requestJson<UserOut>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ username, password, nickname }),
      skipAuthExpired: true,
    });
  },

  login(username: string, password: string): Promise<AuthResponse> {
    return requestJson<AuthResponse>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
      skipAuthExpired: true,
    });
  },

  logout(): Promise<void> {
    return requestJson<void>("/api/auth/logout", { method: "POST", skipAuthExpired: true });
  },

  me(): Promise<UserOut> {
    return requestJson<UserOut>("/api/auth/me");
  },

  listMedia(params: { before?: string | null; limit?: number; query?: string } = {}): Promise<MediaListResponse> {
    const sp = new URLSearchParams();
    sp.set("limit", String(params.limit ?? 24));
    if (params.before) sp.set("before", params.before);
    if (params.query?.trim()) sp.set("query", params.query.trim());
    return requestJson<MediaListResponse>(`/api/media?${sp.toString()}`);
  },

  uploadMedia(file: File, onProgress?: (pct: number) => void, signal?: AbortSignal): Promise<MediaOut> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/media/upload");
      const token = getStoredToken();
      if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);

      const onAbort = () => xhr.abort();
      signal?.addEventListener("abort", onAbort, { once: true });

      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.min(99, Math.round((ev.loaded / ev.total) * 100)));
        }
      };

      xhr.onload = () => {
        signal?.removeEventListener("abort", onAbort);
        let body: unknown = null;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          body = xhr.responseText;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          onProgress?.(100);
          resolve(body as MediaOut);
          return;
        }
        if (xhr.status === 401 && typeof window !== "undefined") {
          clearAuthSession();
          window.dispatchEvent(new CustomEvent(AUTH_EXPIRED_EVENT));
        }
        const detail =
          typeof body === "object" && body !== null && "detail" in body
            ? String((body as { detail: unknown }).detail)
            : `上传失败 (HTTP ${xhr.status})`;
        const code =
          typeof body === "object" && body !== null && "code" in body
            ? String((body as { code: unknown }).code)
            : `HTTP_${xhr.status}`;
        reject(new ApiError(xhr.status, code, detail));
      };

      xhr.onerror = () => {
        signal?.removeEventListener("abort", onAbort);
        reject(new ApiError(0, "NETWORK_ERROR", "网络异常，上传中断。"));
      };
      xhr.onabort = () => {
        reject(new ApiError(499, "ABORTED", "已取消上传。"));
      };

      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    });
  },

  getPlaybackUrl(mediaId: string): Promise<PlaybackUrlOut> {
    return requestJson<PlaybackUrlOut>(`/api/media/${mediaId}/playback`);
  },

  deleteMedia(mediaId: string): Promise<void> {
    return requestJson<void>(`/api/media/${mediaId}`, { method: "DELETE" });
  },

  startUrlImport(url: string): Promise<UrlImportJobOut> {
    return requestJson<UrlImportJobOut>("/api/media/import-url", {
      method: "POST",
      body: JSON.stringify({ url }),
    });
  },

  getUrlImportStatus(jobId: string): Promise<UrlImportJobOut> {
    return requestJson<UrlImportJobOut>(`/api/media/import-url/${jobId}`);
  },

  startTranscription(mediaId: string): Promise<AnalysisJobOut> {
    return requestJson<AnalysisJobOut>(`/api/media/${mediaId}/transcribe`, {
      method: "POST",
    });
  },

  getTranscriptionStatus(mediaId: string): Promise<AnalysisJobOut> {
    return requestJson<AnalysisJobOut>(`/api/media/${mediaId}/transcribe/status`);
  },

  async downloadAudioMp3(mediaId: string, filename: string): Promise<void> {
    const token = getStoredToken();
    const res = await fetch(`/api/media/${mediaId}/audio`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      const detail =
        body && typeof body === "object" && "detail" in body
          ? String(body.detail)
          : `音频提取失败 (HTTP ${res.status})`;
      throw new ApiError(res.status, `HTTP_${res.status}`, detail);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${filename.replace(/\.[^.]+$/, "")}.mp3`;
    a.click();
    URL.revokeObjectURL(url);
  },

  routeMode(goal: string): Promise<RouteModeResponse> {
    return requestJson<RouteModeResponse>("/api/analysis/route", {
      method: "POST",
      body: JSON.stringify({ goal }),
      timeoutMs: 10_000,
    });
  },

  createAnalysisJob(mediaId: string, goal: string, mode: AnalysisMode): Promise<AnalysisJobOut> {
    return requestJson<AnalysisJobOut>("/api/analysis/jobs", {
      method: "POST",
      body: JSON.stringify({ media_id: mediaId, goal, mode }),
    });
  },

  revisePlan(
    mediaId: string,
    goal: string,
    mode: AnalysisMode,
    tasks: string[],
    comment = "",
  ): Promise<AnalysisJobOut> {
    return requestJson<AnalysisJobOut>("/api/analysis/jobs/revise", {
      method: "POST",
      body: JSON.stringify({ media_id: mediaId, goal, mode, tasks, comment }),
    });
  },

  getMedia(id: string): Promise<MediaOut> {
    return requestJson(`/api/media/${encodeURIComponent(id)}`);
  },

  activeAnalyses(): Promise<AnalysisJobOut[]> {
    return requestJson("/api/analysis/jobs/active");
  },

  analysisHistory(mediaId: string): Promise<JobSummary[]> {
    return requestJson(`/api/analysis/jobs/history?media_id=${encodeURIComponent(mediaId)}`);
  },

  getAnalysisJob(id: string): Promise<AnalysisJobOut> {
    return requestJson(`/api/analysis/jobs/${encodeURIComponent(id)}`);
  },

  getAnalysisStatus(mediaId: string, goal: string, mode: AnalysisMode): Promise<AnalysisJobOut> {
    const sp = new URLSearchParams({ media_id: mediaId, goal, mode });
    return requestJson<AnalysisJobOut>(`/api/analysis/jobs/status?${sp.toString()}`);
  },

  searchEvidence(mediaId: string, query: string, limit = 8): Promise<EvidenceHitOut[]> {
    const sp = new URLSearchParams({ media_id: mediaId, query, limit: String(limit) });
    return requestJson<EvidenceHitOut[]>(`/api/analysis/evidence/search?${sp.toString()}`);
  },

  getEvidenceDetail(mediaId: string, startMs: number): Promise<EvidenceDetailOut> {
    const sp = new URLSearchParams({ media_id: mediaId, start_ms: String(startMs) });
    return requestJson<EvidenceDetailOut>(`/api/analysis/evidence/detail?${sp.toString()}`);
  },

  askFollowUp(
    mediaId: string,
    question: string,
    goal: string,
    mode: AnalysisMode,
  ): Promise<FollowUpMessageOut> {
    return requestJson<FollowUpMessageOut>("/api/analysis/follow-up", {
      method: "POST",
      body: JSON.stringify({ media_id: mediaId, question, goal, mode }),
      timeoutMs: 120_000,
    });
  },

  listFollowUps(mediaId: string, goal: string, mode: AnalysisMode): Promise<FollowUpMessageOut[]> {
    const sp = new URLSearchParams({ media_id: mediaId, goal, mode });
    return requestJson<FollowUpMessageOut[]>(`/api/analysis/follow-up?${sp.toString()}`);
  },

  submitFeedback(
    mediaId: string,
    goal: string,
    mode: AnalysisMode,
    rating: -1 | 1,
    comment = "",
  ): Promise<FeedbackOut> {
    return requestJson<FeedbackOut>("/api/analysis/feedback", {
      method: "POST",
      body: JSON.stringify({ media_id: mediaId, goal, mode, rating, comment }),
    });
  },
};
