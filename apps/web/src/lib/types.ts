export type AnalysisMode = "GENERAL" | "LEARNING" | "REVIEW" | "CREATION";
export type ModeSelection = "AUTO" | AnalysisMode;

export type JobStatus =
  | "queued"
  | "running"
  | "completed"
  | "completed_with_warnings"
  | "failed"
  | "dead_lettered";

export const TERMINAL_JOB_STATUSES = new Set<string>([
  "completed",
  "completed_with_warnings",
  "failed",
  "dead_lettered",
]);

export interface UserOut {
  id: string;
  username: string;
  nickname: string;
  role: string;
  created_at: string;
}

export interface AuthResponse {
  token: string;
  expires_at: string;
  user: UserOut;
}

export interface MediaOut {
  id: string;
  filename: string;
  content_hash: string | null;
  size_bytes: number;
  duration_ms: number | null;
  status: string;
  source_url: string | null;
  transcript_text?: string | null;
  created_at: string;
}

export interface UrlImportJobOut {
  job_id: string;
  media_id: string;
  status: string;
  stage: string;
  media?: MediaOut | null;
  error_message?: string | null;
}

export interface MediaListResponse {
  items: MediaOut[];
  next_cursor: string | null;
}

export interface PlaybackUrlOut {
  url: string;
  expires_at: string;
}

export interface AgentPlan {
  tasks: string[];
  rationale?: string;
}

export interface RouteModeResponse {
  mode: AnalysisMode;
  reason: string;
}

export interface VerificationReport {
  passed: boolean;
  citation_match_rate: number;
  claim_binding_rate: number;
  timestamp_coverage_rate: number;
  contradicted_claims: number;
  unverified_claims: number;
  missing_claims: number;
  invalid_evidence_indexes: number[];
}

export interface QualityReport {
  claim_support_rate: number | null;
  task_completion_rate: number | null;
  time_coverage_rate: number | null;
  covered_ms: number;
  duration_ms: number | null;
  tasks: Array<{
    title: string;
    status: "completed" | "partial" | "missing" | "unknown";
    reason: string;
    claim_indexes: number[];
  }>;
  claims: Array<{
    claim: string;
    status: "DIRECT" | "CONTRADICTED" | "UNVERIFIED" | "MISSING";
    reason: string;
    evidence_indexes: number[];
    invalid_references: number;
  }>;
  evidence: Array<{ timestamp_ms: number; source: string; quote: string; matched: boolean }>;
}

export interface AnalysisTrace {
  quality?: QualityReport;
  elapsed_ms?: number;
  planner_source?: "model" | "reused" | "fallback";
  retrieval?: {
    query_count: number;
    candidate_count: number;
    route_count: number;
    model_calls: number;
    reranker: "none" | "model" | "local";
    degraded: boolean;
  };
  round_details?: Array<{
    refreshed: boolean;
    resumed: boolean;
    critic_available: boolean;
    verified: boolean;
    passed: boolean;
    invalid_citations: number;
    conflicts: number;
    missing_requirements: string[];
    feedback: string;
    segment_count: number;
    segments: Array<{ start_ms: number; end_ms: number; snippet: string }>;
  }>;
  video_index?: {
    level: "L1" | "L2" | "L3";
    window_count: number;
    cache_hits: number;
    model_calls: number;
    degraded: boolean;
    overview?: string | null;
    chapters: Array<{ title: string; start_ms: number; end_ms: number }>;
  };
  model?: string;
  rounds?: number;
  estimated_tokens?: number;
  json_retries?: number;
  stage_duration_ms?: Record<string, number>;
}

export interface AnalysisJobOut {
  id: string;
  media_id: string;
  job_type: string;
  mode: AnalysisMode;
  goal: string;
  status: JobStatus;
  stage: string;
  sequence: number;
  attempts: number;
  plan_json?: AgentPlan | null;
  result_json?: {
    markdown?: string;
    structured?: Record<string, unknown>;
  } | null;
  previous_result_json?: {
    markdown?: string;
    structured?: Record<string, unknown>;
  } | null;
  evaluation_json?: VerificationReport | null;
  trace_json?: AnalysisTrace | null;
  error_type?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

export type JobSummary = Pick<AnalysisJobOut,
  "id" | "media_id" | "job_type" | "mode" | "goal" | "status" | "created_at"
>;

export interface TaskEventPayload {
  job_id: string;
  media_id: string;
  status: JobStatus;
  stage: string;
  sequence: number;
  message: string;
  plan?: AgentPlan | null;
  result_markdown?: string | null;
  evaluation?: VerificationReport | null;
  trace?: AnalysisTrace | null;
  error_message?: string | null;
}

export interface EvidenceHitOut {
  start_ms: number;
  end_ms: number;
  source: "ASR" | "OCR" | "ASR+OCR";
  score: number;
  snippet: string;
}

export interface EvidenceDetailOut {
  start_ms: number;
  end_ms: number;
  transcript: string;
  ocr_texts: string[];
  evidence_frames: string[];
}

export interface FollowUpMessageOut {
  trace_json?: {
    elapsed_ms: number;
    vision_calls: number;
    query_count: number;
    calls: Array<{ name: string; status: string; timestamps: number[] }>;
  } | null;
  id: string;
  question: string;
  answer: string;
  citations_json: Array<Record<string, unknown>>;
  created_at: string;
}

export interface FeedbackOut {
  id: string;
  media_id: string;
  rating: -1 | 1;
  comment: string;
  created_at: string;
}

export const MODE_OPTIONS: Array<{ value: ModeSelection; label: string; hint: string }> = [
  { value: "AUTO", label: "智能路由 (AUTO)", hint: "AI 根据你的目标自动选择最佳分析模式" },
  { value: "GENERAL", label: "通用分析", hint: "核心结论、时间戳证据与行动建议" },
  { value: "LEARNING", label: "学习复习", hint: "知识大纲、重点、自测题与易错点" },
  { value: "REVIEW", label: "内容审查", hint: "核查逻辑漏洞、夸大表述与存疑结论" },
  { value: "CREATION", label: "内容创作", hint: "提取爆点片段、标题钩子与口播脚本" },
];

export const GOAL_PRESETS: Array<{ label: string; goal: string; mode: ModeSelection }> = [
  {
    label: "学习笔记",
    mode: "LEARNING",
    goal: "整理本视频的知识框架、核心概念、易错点与 3 道自测题，并标注时间戳证据",
  },
  {
    label: "会议纪要",
    mode: "GENERAL",
    goal: "提炼会议的核心决议、待办事项、关键数据及对应时间点证据",
  },
  {
    label: "事实核查",
    mode: "REVIEW",
    goal: "审查视频中的核心论点，标注缺少依据、夸大或前后矛盾的说法及时间点",
  },
];
