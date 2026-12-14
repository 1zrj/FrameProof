export interface SseFrame {
  event: string;
  data: string;
}

/**
 * Incremental byte-boundary-safe SSE frame parser supporting LF, CR, and CRLF.
 * Zero runtime dependencies so it works identically in browsers, Node tests, and extensions.
 */
export function createSseFrameParser(
  onFrame: (frame: SseFrame) => void,
  onComment?: (comment: string) => void,
) {
  let buffer = "";
  let eventName = "message";
  let dataLines: string[] = [];

  function dispatch() {
    if (dataLines.length > 0) {
      onFrame({ event: eventName, data: dataLines.join("\n") });
    }
    eventName = "message";
    dataLines = [];
  }

  function processLine(line: string) {
    if (line === "") {
      dispatch();
      return;
    }
    if (line.startsWith(":")) {
      onComment?.(line.slice(1).trim());
      return;
    }
    const colonIdx = line.indexOf(":");
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
    if (value.startsWith(" ")) value = value.slice(1);

    if (field === "event") {
      eventName = value || "message";
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  return {
    feed(chunk: string) {
      buffer += chunk;
      let start = 0;
      for (let i = 0; i < buffer.length; i++) {
        const ch = buffer[i];
        if (ch === "\n") {
          processLine(buffer.slice(start, i));
          start = i + 1;
        } else if (ch === "\r") {
          if (i + 1 === buffer.length) {
            // Wait for next chunk in case `\r\n` is split across boundary
            break;
          }
          processLine(buffer.slice(start, i));
          if (buffer[i + 1] === "\n") i++;
          start = i + 1;
        }
      }
      buffer = buffer.slice(start);
    },
    flush() {
      if (buffer.length > 0) {
        processLine(buffer.replace(/\r$/, ""));
        buffer = "";
      }
      dispatch();
    },
  };
}

export function isTerminalHttpStatus(status: number): boolean {
  return status >= 400 && status < 500 && status !== 408 && status !== 429;
}
