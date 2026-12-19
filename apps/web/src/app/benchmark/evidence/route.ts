import { excerpts } from "@/lib/benchmarkServer";

export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  try {
    return Response.json(await excerpts(params.get("run") ?? "", params.get("case") ?? ""), {
      headers: { "Cache-Control": "private, no-store" },
    });
  } catch {
    return Response.json({ error: "找不到该题的本地字幕" }, { status: 404 });
  }
}
