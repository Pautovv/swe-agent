export type Preset = "full" | "context_eng" | "baseline";

export type MessageStatus =
  | "done"
  | "streaming"
  | "waiting_approval"
  | "stopped"
  | "error";

export interface TodoItem {
  content: string;
  status: "pending" | "in_progress" | "done";
}

export interface ThinkingActivity {
  id: string;
  type: "thinking";
  step?: number;
  text: string;
}

export interface TodoActivity {
  id: string;
  type: "todo";
  step?: number;
  items: TodoItem[];
}

export interface ToolActivity {
  id: string;
  type: "tool";
  call_id: string;
  name: string;
  arguments: Record<string, unknown>;
  status: "running" | "done" | "rejected";
  output?: string;
  duration_ms?: number;
  step?: number;
}

export interface SubagentActivity {
  id: string;
  type: "subagent";
  call_id: string;
  role: "explorer" | "verifier";
  task_description: string;
  status: "running" | "done";
  summary?: string;
  steps_used?: number;
  verification_passed?: boolean | null;
  duration_ms?: number;
  step?: number;
}

export interface CompactionActivity {
  id: string;
  type: "compaction";
  compaction_count: number;
  before_messages?: number;
  after_messages?: number;
  step?: number;
}

export type ActivityItem =
  | ThinkingActivity
  | TodoActivity
  | ToolActivity
  | SubagentActivity
  | CompactionActivity;

export interface HitlAction {
  tool_call_id?: string;
  tool?: string;
  arguments?: Record<string, unknown>;
  details?: unknown;
}

export interface HitlInterrupt {
  message: string;
  actions: HitlAction[];
}

export interface Telemetry {
  steps: number;
  compactions: number;
  verification_passed: boolean;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  total_tokens: number;
  cache_hit_rate: number;
  estimated_cost_usd: number;
  duration_ms: number;
  model: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  status: MessageStatus;
  activity: ActivityItem[];
  telemetry?: Telemetry | null;
  pending_interrupt?: HitlInterrupt | null;
  error?: string | null;
}

export interface SessionSummary {
  id: string;
  title: string;
  repo_path: string;
  preset: Preset;
  hitl_enabled: boolean;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface SessionDetail {
  id: string;
  title: string;
  repo_path: string;
  preset: Preset;
  hitl_enabled: boolean;
  created_at: string;
  updated_at: string;
  messages: ChatMessage[];
}

export interface UiConfig {
  default_repo_path: string;
  orchestrator_model: string;
  fast_model: string;
  default_hitl: boolean;
  recent_repos?: string[];
}
