import type {
  AgentPlan,
  EvidenceDetailOut,
  EvidenceHitOut,
  FollowUpMessageOut,
  MediaOut,
  UserOut,
  VerificationReport,
} from "./types";

export const DEMO_USER: UserOut = {
  id: "00000000-0000-0000-0000-000000000001",
  username: "frameproof_demo",
  nickname: "Demo 体验官",
  role: "USER",
  created_at: new Date().toISOString(),
};

export const DEMO_MEDIA: MediaOut = {
  id: "00000000-0000-0000-0000-000000000101",
  filename: "数据结构与算法 · 二叉树遍历与 pgvector 索引.mp4",
  content_hash: "demo-md5-9f86d081884c",
  size_bytes: 184_549_376,
  duration_ms: 485_000,
  status: "READY",
  source_url: null,
  transcript_text:
    "【00:00 - 01:00】大家好，今天系统讲解二叉树三种深度优先遍历以及长视频检索中的 HNSW 向量索引。\n\n" +
    "【01:00 - 02:00】前序遍历遵循根节点、左子树、右子树的访问顺序，非常适合用来序列化和还原整棵树结构。\n\n" +
    "【06:00 - 07:00】在 PostgreSQL 中启用 pgvector 后，用 CREATE INDEX USING hnsw (embedding vector_cosine_ops) 即可兼顾业务过滤与余弦语义召回。",
  created_at: new Date().toISOString(),
};

export const DEMO_PLAN: AgentPlan = {
  tasks: [
    "梳理二叉树前序遍历的定义、访问顺序与典型应用场景",
    "提取 PostgreSQL + pgvector 构建 HNSW 索引的完整 SQL 与收益",
    "生成 3 道带时间戳证据的自测题与常见易错点",
  ],
  rationale: "学习复习模式（LEARNING）自动拆解 3 步知识掌握路径",
};

export const DEMO_EVALUATION: VerificationReport = {
  passed: true,
  citation_match_rate: 1.0,
  claim_binding_rate: 1.0,
  timestamp_coverage_rate: 1.0,
  contradicted_claims: 0,
  unverified_claims: 0,
  missing_claims: 0,
  invalid_evidence_indexes: [],
};

export const DEMO_MARKDOWN = `# 二叉树遍历与 pgvector 向量检索学习笔记

本视频从二叉树前序遍历的基础规律讲起，进一步延伸到如何用 PostgreSQL \`pgvector\` 的 HNSW 索引实现单库混合检索。

## 核心结论

- 二叉树前序遍历按**根节点 → 左子树 → 右子树**顺序访问，常用于树结构序列化 [01:12]
- PostgreSQL 启用 \`pgvector\` 后通过 HNSW 余弦索引实现单库过滤 + 语义召回，避免维护独立向量库 [06:18]

## outline

- 课程背景与两种数据结构对比 [00:15]
- 前序遍历递归与迭代实现要点 [01:12]
- HNSW 近似最近邻索引建表与查询实战 [06:18]

## quiz

- 前序遍历中根节点在何时被访问？（参考 [01:12]）
- 为什么在单库 \`pgvector\` 中删除视频时无需额外的向量补偿清理任务？（参考 [06:18]）

## pitfalls

- 容易把前序遍历（根-左-右）与中序遍历（左-根-右）混淆 [01:12]

## 时间戳证据

- [00:15] \`ASR\` 今天系统讲解二叉树三种深度优先遍历以及长视频检索中的 HNSW 向量索引
- [01:12] \`ASR+OCR\` 前序遍历遵循根节点、左子树、右子树的访问顺序 / Preorder: Root -> Left -> Right
- [06:18] \`OCR\` CREATE INDEX USING hnsw (embedding vector_cosine_ops)

## 后续建议

- 动手分别用递归和显式栈实现一次前序遍历
- 在本地 PostgreSQL 17 容器中实测 HNSW 索引的 \`EXPLAIN ANALYZE\` 执行计划`;

export const DEMO_EVIDENCE_HITS: EvidenceHitOut[] = [
  {
    start_ms: 60_000,
    end_ms: 120_000,
    source: "ASR+OCR",
    score: 0.94,
    snippet: "前序遍历遵循根节点、左子树、右子树的访问顺序 [画面] Preorder: Root -> Left -> Right",
  },
  {
    start_ms: 360_000,
    end_ms: 420_000,
    source: "ASR+OCR",
    score: 0.91,
    snippet: "PostgreSQL 中启用 pgvector 后用 HNSW 余弦索引 [画面] CREATE INDEX USING hnsw (embedding vector_cosine_ops)",
  },
];

export const DEMO_EVIDENCE_DETAILS: Record<number, EvidenceDetailOut> = {
  60_000: {
    start_ms: 60_000,
    end_ms: 120_000,
    transcript: "前序遍历遵循根节点、左子树、右子树的访问顺序，非常适合用来序列化和还原整棵树结构。",
    ocr_texts: ["Preorder: Root -> Left -> Right", "def preorder(node): ..."],
    evidence_frames: [],
  },
  360_000: {
    start_ms: 360_000,
    end_ms: 420_000,
    transcript:
      "在 PostgreSQL 中启用 pgvector 后，用 CREATE INDEX USING hnsw (embedding vector_cosine_ops) 即可兼顾业务过滤与余弦语义召回。",
    ocr_texts: ["CREATE INDEX USING hnsw (embedding vector_cosine_ops)"],
    evidence_frames: [],
  },
};

export const DEMO_FOLLOWUPS: FollowUpMessageOut[] = [
  {
    id: "demo-fu-1",
    question: "HNSW 建索引的 SQL 语句是在第几分钟出现的？",
    answer:
      "出现在 [06:18] 的画面 PPT 中，完整语法为：\n\n```sql\nCREATE INDEX USING hnsw (embedding vector_cosine_ops);\n```",
    citations_json: [{ start_ms: 360_000, source: "OCR" }],
    created_at: new Date().toISOString(),
  },
];
