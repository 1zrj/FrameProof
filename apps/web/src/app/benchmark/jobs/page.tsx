import { archive } from "@/lib/benchmarkServer";
import { Header } from "../Header";
import { Jobs } from "./Jobs";
import "../benchmark.css";
import "./jobs.css";

export const dynamic = "force-dynamic";
export const metadata = { title: "运行与历史 · FrameProof" };
export default async function Page({
  searchParams,
}: {
  searchParams: Promise<{ new?: string; id?: string }>;
}) {
  const params = await searchParams;
  return (
    <div className="bench">
      <Header jobs />
      <main className="b-wrap">
        <Jobs archive={await archive()} create={params.new === "1"} initial={params.id} />
      </main>
    </div>
  );
}
