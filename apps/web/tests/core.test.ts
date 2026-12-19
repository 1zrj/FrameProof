import assert from "node:assert/strict";
import test from "node:test";

import { parseSafeMarkdown, parseTimestampToSeconds, tokenizeInline } from "../src/lib/markdown.ts";
import { createSseFrameParser, type SseFrame } from "../src/lib/sseParser.ts";

test("SSE frame parser handles arbitrary 1-byte chunks with CRLF and comments", () => {
  const payload =
    ": keep-alive\r\n\r\n" +
    'event: task-status\r\ndata: {"sequence":1,"stage":"QUEUED"}\r\n\r\n' +
    'event: task-status\ndata: {"sequence":2,"stage":"ANALYSIS_COMPLETED"}\n\n';

  const frames: SseFrame[] = [];
  const comments: string[] = [];
  const parser = createSseFrameParser(
    (f) => frames.push(f),
    (c) => comments.push(c),
  );

  // Feed 1 character at a time to stress CRLF boundary splitting
  for (const ch of payload) {
    parser.feed(ch);
  }
  parser.flush();

  assert.equal(comments.length, 1);
  assert.equal(comments[0], "keep-alive");
  assert.equal(frames.length, 2);
  assert.equal(frames[0].event, "task-status");
  assert.equal(JSON.parse(frames[0].data).sequence, 1);
  assert.equal(JSON.parse(frames[1].data).stage, "ANALYSIS_COMPLETED");
});

test("parseTimestampToSeconds supports mm:ss, h:mm:ss, and long-minute formats", () => {
  assert.equal(parseTimestampToSeconds("01:15"), 75);
  assert.equal(parseTimestampToSeconds("1:02:03"), 3723);
  assert.equal(parseTimestampToSeconds("123:45"), 7425);
  assert.equal(parseTimestampToSeconds("01:99"), null);
});

test("Markdown parser strips <think>, skips timestamps inside code, and ignores raw HTML", () => {
  const md = [
    "<think>internal chain of thought</think>",
    "> **核验提示**：请点击 [00:15] 复核",
    "",
    "# 课程总结",
    "",
    "- 二叉树前序遍历 `[00:30]` 见 [01:15] 与 <img src=x onerror=alert(1)>",
    "",
    "```python",
    "# [02:00] inside fenced code must stay plain text",
    "```",
  ].join("\n");

  const blocks = parseSafeMarkdown(md);
  assert.equal(blocks.length, 4);
  assert.equal(blocks[0].type, "callout");
  assert.equal(blocks[1].type, "heading");
  assert.equal(blocks[2].type, "list");
  assert.equal(blocks[3].type, "codeblock");

  if (blocks[2].type === "list") {
    const tokens = blocks[2].items[0];
    const tsTokens = tokens.filter((t) => t.type === "timestamp");
    assert.equal(tsTokens.length, 1);
    assert.equal(tsTokens[0].type === "timestamp" ? tsTokens[0].seconds : -1, 75);

    const codeTokens = tokens.filter((t) => t.type === "code");
    assert.equal(codeTokens.length, 1);
    assert.equal(codeTokens[0].type === "code" ? codeTokens[0].value : "", "[00:30]");
  }

  // Raw HTML stays literal text token
  const inline = tokenizeInline("hello <script>alert(1)</script> [00:10]");
  assert.equal(inline[0].type, "text");
  assert.ok(inline[0].value.includes("<script>"));
});

test("restore prioritizes live jobs and preserves revision timing and report content", async () => {
  const { taskSnapshot, preferredJob } = await import("../src/lib/recovery.ts");
  const report = {
    id: "revision", media_id: "movie", goal: "提炼重点", mode: "LEARNING" as const,
    job_type: "REVISE", status: "completed_with_warnings" as const, stage: "DONE",
    attempts: 1, sequence: 10, created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:10:00Z", result_json: { markdown: "新版报告" },
    previous_result_json: { markdown: "上一版报告" },
  };
  const live = { ...report, id: "live", status: "running" as const, result_json: null };
  assert.equal(preferredJob([report, live])?.id, "live");
  assert.equal(preferredJob([report])?.id, "revision");
  assert.equal(preferredJob([]), undefined);
  assert.equal(taskSnapshot(live).startedAt, Date.UTC(2026, 11, 1, 10));
  assert.equal(taskSnapshot(live).resultMarkdown, null);
  assert.equal(taskSnapshot(report).resultMarkdown, "新版报告");
});


test("follow-up evidence links accept legacy citations and deduplicate valid times", async () => {
  const { followUpSources } = await import("../src/lib/followUpSources.ts");
  const sources = followUpSources([
    { start_ms: 0, source: "ASR" },
    { start_ms: 65_000, source: "FRAME", snippet: "蓝色背景" },
    { start_ms: 65_000, source: "FRAME" },
    { start_ms: 72_000, source: "OCR", snippet: "Beta" },
    { start_ms: -1 }, { start_ms: "1000" }, { start_ms: 10, source: "unknown" },
  ]);
  assert.deepEqual(sources.map((c) => [c.ms, c.label, c.snippet]), [
    [0, "语音", ""], [65_000, "画面解读", "蓝色背景"], [72_000, "画面文字", "Beta"],
  ]);
});


test("quality metrics separate support from binding, preserve zero and leave missing data blank", async () => {
  const { qualityMetrics, percent, claimCounts } = await import("../src/lib/quality.ts");
  const old = {
    passed: false, citation_match_rate: 0, claim_binding_rate: 1, timestamp_coverage_rate: 1,
    contradicted_claims: 1, unverified_claims: 0, missing_claims: 0, invalid_evidence_indexes: [0],
  };
  assert.deepEqual(qualityMetrics(old, undefined).map((m) => percent(m.value)), ["0%", "—", "—", "—"]);
  assert.equal(percent(Number.NaN), "—");
  const quality = {
    claim_support_rate: 0.5, task_completion_rate: null, time_coverage_rate: 0.375,
    covered_ms: 30000, duration_ms: 80000, tasks: [], evidence: [],
    claims: [
      { claim: "first", status: "DIRECT" as const, reason: "", evidence_indexes: [0], invalid_references: 0 },
      { claim: "second", status: "CONTRADICTED" as const, reason: "", evidence_indexes: [0], invalid_references: 0 },
    ],
  };
  assert.deepEqual(qualityMetrics(old, { quality }).map((m) => percent(m.value)), ["0%", "50%", "—", "37.5%"]);
  assert.deepEqual(claimCounts(quality.claims), { DIRECT: 1, UNVERIFIED: 0, CONTRADICTED: 1, MISSING: 0 });
});
