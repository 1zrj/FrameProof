import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { aggregate, caseMatches, status, tiou, type Row } from "../src/lib/benchmark.ts";
import { catalog, excerpts, loadRun } from "../src/lib/benchmarkServer.ts";
import { defaults, sizeOf, validConfig, validId } from "../src/lib/benchmarkJobs.ts";

test("job configuration restricts provider consent, model choices and the pinned subsets", () => {
  assert.ok(validConfig(defaults));
  for (const bad of [
    { methods: ["full"] },
    { methods: [] },
    { methods: ["bm25", "bm25"] },
    { methods: ["other"] },
    { sample: 100 },
    { dataset: "other" },
    { queryLimit: 0 },
    { rerankLimit: 99 },
    { timeout: "1" },
    { llm: "unknown" },
    { apiKey: "never accept credentials" },
  ]) {
    assert.ok(!validConfig({ ...defaults, ...bad }));
  }
  assert.ok(validConfig({ ...defaults, methods: ["adaptive", "bm25"], confirmed: true }));
  for (const sample of [23, 150] as const) {
    assert.equal(
      sizeOf({ ...defaults, sample, dataset: "lecturebench" }) +
        sizeOf({ ...defaults, sample, dataset: "tutorialvqa" }),
      sample,
    );
  }
  assert.ok(validId("job-" + "f".repeat(32)));
  assert.ok(!validId("../../pilot"));
});

function row(value: number | null, latency: number): Row {
  const score = {
    metrics: {
      "recall@1": 0,
      "recall@5": value ?? 0,
      "complete@5": Number(value === 1),
      "mrr@5": 0,
      "ndcg@5": 0,
    },
    targets: [],
    matched_ranks: [],
  };
  return {
    case_id: "test",
    method: "adaptive",
    dataset: "lecturebench",
    video_id: "demo",
    task: "multi-hop",
    question: "Why?",
    answerable: value !== null,
    latency_ms: latency,
    cost: null,
    trace: { candidate_count: 1, query_count: 1, reranker: "local", degraded: false },
    thresholds: value === null ? {} : { "0.5": score },
    hits: [],
  };
}

test("quality excludes unanswerable items while latency includes them", () => {
  const sample = [row(0, 10), row(0.5, 20), row(1, 30), row(null, 900)];
  const s = aggregate(sample, "0.5");
  assert.equal(s.r5, 0.5);
  assert.equal(s.positives, 3);
  assert.equal(s.p50, 25);
  assert.equal(s.p95, 900);
  assert.equal(s.cost, null);
  assert.equal(aggregate([sample[3]], "0.5").r5, null);
  assert.deepEqual(
    sample.map((r) => status(r, "0.5")),
    ["miss", "partial", "complete", "negative"],
  );
  assert.ok(caseMatches(sample[1], "0.5", "lecturebench", "late", "WHY"));
  assert.ok(!caseMatches(sample[3], "0.5", "", "miss", ""));
});

test("time overlap and batch allowlist", async () => {
  assert.equal(tiou({ start_ms: 5, end_ms: 10 }, { start_ms: 0, end_ms: 10 }), 0.5);
  assert.equal(tiou({ start_ms: 10, end_ms: 12 }, { start_ms: 0, end_ms: 10 }), 0);
  await assert.rejects(loadRun("../../.env"), /Unknown run/);
});

test("available local batches match the recorded reports", async (ctx) => {
  const batches = await catalog();
  if (!batches.length) return ctx.skip("No local dev benchmark data");
  for (const batch of batches) {
    const run = await loadRun(batch.id);
    assert.equal(run.rows.length, batch.size * batch.variants.length);
    const folder = "../api/benchmarks/data/runs/" + batch.id.split("/")[0];
    const summary = JSON.parse(await readFile(folder + "/summary.json", "utf8"));
    for (const method of batch.variants) {
      const records = run.rows.filter((r) => r.method === method);
      const totals = aggregate(records, "0.5");
      if (batch.kind === "online") {
        const job = JSON.parse(await readFile(folder + "/status.json", "utf8"));
        const snapshot = job.metrics[method];
        assert.equal(job.state, "completed");
        assert.equal(snapshot.count, totals.n);
        assert.equal(snapshot.answerable, totals.positives);
        assert.equal(snapshot.degraded, totals.degraded);
        assert.equal(snapshot.median, totals.p50);
        assert.ok(Math.abs(snapshot.scores["0.5"].r5 - totals.r5!) < 1e-6);
        assert.ok(
          Object.keys(await excerpts(batch.id, records.find((r) => r.answerable)!.case_id)).length,
        );
      }
      const expected =
        batch.kind === "repeat" ? summary.standalone.efficiency : summary.efficiency?.[method];
      if (expected) {
        assert.ok(Math.abs(totals.cost! - expected.cny) < 1e-7);
        assert.equal(totals.p50, expected.median_ms);
        assert.equal(totals.p95, expected.p95_ms);
      }
      for (const dataset of ["tutorialvqa", "lecturebench"]) {
        if (!records.some((r) => r.dataset === dataset)) continue;
        const group = summary.datasets[dataset];
        const scores =
          batch.kind === "repeat"
            ? summary.standalone.datasets[dataset]
            : (group.all?.[method] ?? group.methods?.[method] ?? group);
        for (const t of ["0.3", "0.5"] as const) {
          const s = aggregate(
            records.filter((r) => r.dataset === dataset),
            t,
          );
          assert.ok(Math.abs(s.r1! - scores.thresholds[t]["recall@1"]) < 1e-6);
          assert.ok(Math.abs(s.r5! - scores.thresholds[t]["recall@5"]) < 1e-6);
        }
      }
    }
    await assert.rejects(excerpts(batch.id, "not-a-sample"), /Unknown sample/);
  }
});
