const labels = {
  ASR: "语音",
  OCR: "画面文字",
  "ASR+OCR": "语音和画面文字",
  FRAME: "画面解读",
};

interface FollowUpSource {
  ms: number;
  label: string;
  snippet: string;
}

export function followUpSources(citations: Array<Record<string, unknown>>): FollowUpSource[] {
  const sources = new Map<number, FollowUpSource>();
  for (const { start_ms: ms, source, snippet } of citations) {
    if (typeof ms !== "number" || !Number.isSafeInteger(ms) || ms < 0 || sources.has(ms)) continue;
    if (typeof source !== "string" || !Object.hasOwn(labels, source)) continue;
    sources.set(ms, {
      ms,
      label: labels[source as keyof typeof labels],
      snippet: typeof snippet === "string" ? snippet : "",
    });
  }
  return [...sources.values()];
}
