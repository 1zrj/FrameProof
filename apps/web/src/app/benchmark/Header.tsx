import Link from "next/link";
import { ArrowLeft, History, Plus, ShieldCheck } from "lucide-react";
export function Header({ jobs = false }: { jobs?: boolean }) {
  return (
    <header className="b-top">
      <div className="b-wrap">
        <Link className="b-brand" href="/">
          <span>
            <ShieldCheck size={21} />
          </span>
          FrameProof
        </Link>
        <span className="b-slash">/</span>
        <Link className="b-subbrand" href="/benchmark">
          Benchmark
        </Link>
        <Link className="b-back" href={jobs ? "/benchmark" : "/"}>
          <ArrowLeft size={16} />
          {jobs ? "评测中心" : "返回工作台"}
        </Link>
        {!jobs && (
          <>
            <Link href="/benchmark/jobs" className="b-history-link" prefetch={false}>
              <History size={16} />
              历史记录
            </Link>
            <Link href="/benchmark/jobs?new=1" className="b-primary" prefetch={false}>
              <Plus size={16} />
              新建评测
            </Link>
          </>
        )}
      </div>
    </header>
  );
}
