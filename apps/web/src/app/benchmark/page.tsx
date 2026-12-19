import Link from "next/link";
import { Header } from "./Header";
import { catalog, loadRun } from "@/lib/benchmarkServer";
import { Benchmark } from "./Benchmark";
import "./benchmark.css";

export const dynamic = "force-dynamic";
export const metadata = { title: "评测中心 · FrameProof" };

export default async function Page({
  searchParams,
}: {
  searchParams: Promise<{ run?: string; view?: string; t?: string }>;
}) {
  const params = await searchParams;
  const available = await catalog();
  const current = available.find((b) => b.id === params.run) ?? available[0];
  const run = current && (await loadRun(current.id).catch(() => null));
  return (
    <div className="bench">
      <Header />
      <main className="b-wrap">
        {run ? (
          <Benchmark
            key={run.id}
            run={run}
            batches={available}
            view={params.view}
            threshold={params.t}
          />
        ) : (
          <section className="b-empty">
            <h1>评测中心</h1>
            <p>
              {current
                ? "这批结果不完整或与固定清单不一致，请检查本地评测文件。"
                : "暂无可读取的评测结果。请先准备 apps/api/benchmarks/data/runs 下的本地数据。"}
            </p>
            {available
              .filter((b) => b !== current)
              .map((b) => (
                <Link key={b.id} href={"?run=" + encodeURIComponent(b.id)}>
                  {b.label}
                </Link>
              ))}
          </section>
        )}
      </main>
    </div>
  );
}
