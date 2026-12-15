import { getStoredToken } from "./api";
import { createSseFrameParser, isTerminalHttpStatus } from "./sseParser";
import { TERMINAL_JOB_STATUSES, type AnalysisMode, type TaskEventPayload } from "./types";

export { createSseFrameParser, isTerminalHttpStatus, type SseFrame } from "./sseParser";

export interface SubscribeStreamOptions {
  url: string;
  signal: AbortSignal;
  idleTimeoutMs?: number;
  onEvent: (event: TaskEventPayload) => void;
  onReconnecting?: (attempt: number) => void;
  onTerminalError?: (message: string) => void;
}

export interface SubscribeAnalysisOptions {
  mediaId: string;
  goal: string;
  mode: AnalysisMode;
  signal: AbortSignal;
  idleTimeoutMs?: number;
  onEvent: (event: TaskEventPayload) => void;
  onReconnecting?: (attempt: number) => void;
  onTerminalError?: (message: string) => void;
}

/**
 * Subscribe to any FrameProof SSE endpoint with Bearer auth, 45s idle/heartbeat timeout,
 * monotonic sequence deduplication, and exponential backoff reset ONLY on stage change.
 */
export async function subscribeMediaEvents(opts: SubscribeStreamOptions): Promise<void> {
  const {
    url,
    signal,
    idleTimeoutMs = 45_000,
    onEvent,
    onReconnecting,
    onTerminalError,
  } = opts;

  let lastSequence = 0;
  let lastStage = "";
  let attempt = 0;

  while (!signal.aborted) {
    const token = getStoredToken();
    const attemptController = new AbortController();
    const combined = AbortSignal.any([signal, attemptController.signal]);
    let idleTimer: ReturnType<typeof setTimeout> | null = null;
    let reachedTerminal = false;

    const resetIdle = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = setTimeout(() => attemptController.abort(), idleTimeoutMs);
    };

    try {
      resetIdle();
      const res = await fetch(url, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
        signal: combined,
      });

      if (!res.ok) {
        if (isTerminalHttpStatus(res.status)) {
          onTerminalError?.(`无法订阅任务进度 (HTTP ${res.status})`);
          return;
        }
        throw new Error(`Transient HTTP ${res.status}`);
      }

      if (!res.body) {
        throw new Error("Empty SSE body");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      const parser = createSseFrameParser(
        (frame) => {
          resetIdle();
          if (frame.event !== "task-status") return;
          let parsed: TaskEventPayload;
          try {
            parsed = JSON.parse(frame.data) as TaskEventPayload;
          } catch {
            return;
          }
          if (parsed.sequence <= lastSequence) return;
          lastSequence = parsed.sequence;
          if (parsed.stage !== lastStage) {
            lastStage = parsed.stage;
            attempt = 0;
          }
          onEvent(parsed);
          if (TERMINAL_JOB_STATUSES.has(parsed.status)) {
            reachedTerminal = true;
          }
        },
        () => resetIdle(),
      );

      try {
        while (!combined.aborted && !reachedTerminal) {
          const { value, done } = await reader.read();
          if (done) break;
          resetIdle();
          parser.feed(decoder.decode(value, { stream: true }));
        }
        parser.feed(decoder.decode());
        parser.flush();
      } finally {
        await reader.cancel().catch(() => {});
      }

      if (reachedTerminal || signal.aborted) return;
      throw new Error("SSE closed before terminal state");
    } catch {
      if (signal.aborted) return;
      attempt += 1;
      onReconnecting?.(attempt);
      const delayMs = Math.min(15_000, 1_000 * 2 ** (attempt - 1));
      await new Promise<void>((resolve) => {
        const t = setTimeout(resolve, delayMs);
        signal.addEventListener(
          "abort",
          () => {
            clearTimeout(t);
            resolve();
          },
          { once: true },
        );
      });
    } finally {
      if (idleTimer) clearTimeout(idleTimer);
    }
  }
}

export function subscribeAnalysisEvents(opts: SubscribeAnalysisOptions): Promise<void> {
  const sp = new URLSearchParams({
    media_id: opts.mediaId,
    goal: opts.goal,
    mode: opts.mode,
  });
  return subscribeMediaEvents({
    url: `/api/analysis/jobs/events?${sp.toString()}`,
    signal: opts.signal,
    idleTimeoutMs: opts.idleTimeoutMs,
    onEvent: opts.onEvent,
    onReconnecting: opts.onReconnecting,
    onTerminalError: opts.onTerminalError,
  });
}
