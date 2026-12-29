import { count } from "@/lib/words"
import { cn } from "@/lib/utils"
import type { ReadingSource } from "@/parts/reading-source"

type Status = "ok" | "error" | "unknown"
type Outcome = "pass" | "fail" | "unknown"

export type Event = {
  kind: "agent" | "tool" | "model" | "message" | "retrieval" | "other"
  alias?: string; definition?: number; running?: boolean; inputTokens?: number | null; outputTokens?: number | null
  status: Status; label: string; parent: number | null; startMs: number | null; durationMs: number | null
}
type Runtime = {
  harnessApplied?: boolean; toolCallsReported?: boolean; toolErrorsReported?: boolean
  samplePolicy?: string; workflowId?: string; workflowAttempt?: number; workflowAttempts?: number; toolCalls?: number; toolErrors?: number
  source: "codex" | "claude" | "otlp" | "bluefold"; status: Status
  costUsd?: number; durationMs: number | null; inputTokens: number | null; outputTokens: number | null
}
export type WorkflowGraph = {
  nodes: { id: string; label: string }[]
  edges: { from: string; to: string }[]
  steps: Record<string, string>
}
export type Snapshot = Runtime & {
  events: Event[]; notes: string[]; workflow?: WorkflowGraph
  harness?: { repeats: { previous: number; step: number; ordered: boolean }[] }
}
export const changeKinds = {
  prompt: "Prompt", tools: "Tools", context: "Context", memory: "Memory", workflow: "Workflow",
  model: "Model", routing: "Model routing", data: "Data", finetune: "Fine-tuning", rl: "Reinforcement learning", other: "Other"
}
export type Finding = {
  code: string; title: string; detail: string; nextCheck: string; steps: number[]; kind: keyof typeof changeKinds
}
export type HarnessFinding = Pick<Finding, "code" | "title" | "detail" | "steps"> & {
  proposal: { kind: keyof typeof changeKinds; metric: keyof typeof changeMetrics; note: string; target: string } | null
}
export type HarnessPatch = { schema: 1 } & (
  | { op: "reuse_read_only"; value: true }
  | { op: "limit_retries" | "limit_history" | "limit_delegations"; value: number }
  | { op: "append_instruction"; value: string }
)
type HarnessDiagnostics = {
  metrics: {
    toolCalls: number; comparable: number; afterSuccess: number; retries: number; failedRetries: number; uncertain: number
    requests: number; measuredInputs: number; peakInput: number | null; cachedTokens: number | null
    agents: number; childRequests: number; childMeasured: number; childTokens: number | null; childTimeMs: number | null
  }
  findings: HarnessFinding[]
}
export const changeMetrics = { correctness: "Correctness", latency: "Latency", cost: "Cost", tokens: "Tokens", reliability: "Reliability" }
export type TraceSummary = Runtime & {
  checkKind?: "state" | "reply" | "other"; stateSource?: "live" | "replay" | "simulation"
  reviewedWith?: string; capped?: boolean; checkMissing?: boolean
  changeKind?: keyof typeof changeKinds
  experimentArm?: "control" | "candidate"; experimentId?: string; experimentStale?: boolean
  answerOnly?: boolean; promptTrial?: boolean; trialEdited?: boolean; trialSource?: string; trialRevision?: number; verdict?: Outcome
  id: string; version: string; name: string; createdAt: string; revision: number; example: boolean
  use: "none" | "train" | "regression"; outcome: Outcome; toolErrors: number; toolCalls: number; steps: number
}
export function taskOutcome(t: TraceSummary): Outcome {
  if (t.outcome === "fail" || t.verdict === "fail") return "fail"
  return t.verdict === "unknown" ? "unknown" : t.outcome
}
export type Trace = Snapshot & TraceSummary & {
  findings: Finding[]
  harnessDiagnostics?: HarnessDiagnostics
  changeHarness?: { finding: string; patch: HarnessPatch }
  changeNote?: string
  changeTarget?: string
  changeMetric?: keyof typeof changeMetrics
  changeThreshold?: number
  changeReportId?: string
  changePaper?: { id: string; title: string } | null
  changeReading?: ReadingSource
  prompt: string; expected: string; actual: string
  review: null | { agent: string; model?: string | null; finding: string; hypothesis: string; nextCheck: string; evidence: number[]; at: string }
}
export const sourceName = { codex: "Codex", claude: "Claude Code", otlp: "OpenTelemetry", bluefold: "Loopomi" }
export const traceSearchFields = (t: TraceSummary) => [t.name, t.version, sourceName[t.source]]
export const elapsed = (ms: number | null) => ms == null ? "—" : ms < 1000 ? `${+ms.toFixed(2)} ms` : `${+(ms / 1000).toFixed(2)} s`
export const tokens = (trace: Runtime) => trace.inputTokens == null || trace.outputTokens == null ? null : trace.inputTokens + trace.outputTokens

export function StatusBadge({ value, task = false }: { value: Status | Outcome; task?: boolean }) {
  const text = { ok: "OK", error: "Error", pass: "Passed", fail: "Failed", unknown: task ? "Unverified" : "Unknown" }
  const failed = value === "error" || value === "fail"
  return <span className={cn("inline-flex items-center gap-1.5 text-xs font-medium", failed ? "text-destructive" : "text-muted-foreground")}>
    <span aria-hidden="true" className={cn("size-1.5 rounded-full", failed ? "bg-current" : value === "unknown" ? "border border-current" : "bg-emerald-600 dark:bg-emerald-400")} />
    {text[value]}
  </span>
}

export function Overview({ trace, highlight }: { trace: Snapshot; highlight?: string }) {
  const focused = "rounded-sm bg-muted px-1 font-medium text-foreground"
  const tools = trace.events.filter(e => e.kind === "tool")
  const failures = tools.filter(e => e.status === "error")
  return <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xm text-muted-foreground">
    <span className="flex items-center gap-2">Runtime <StatusBadge value={trace.status} /></span>
    <span>{trace.toolCallsReported === false ? "Tool calls unknown" : count(trace.toolCalls ?? tools.length, "tool call")} · <span className={(trace.toolErrors ?? failures.length) ? "text-destructive" : ""}>{trace.toolErrorsReported === false ? "Errors unknown" : count(trace.toolErrors ?? failures.length, "error")}</span></span>
    {trace.durationMs !== null && <span className={highlight === "duration_outlier" ? focused : undefined}>{elapsed(trace.durationMs)}</span>}
    <span className={highlight === "token_outlier" ? focused : undefined}>{trace.inputTokens?.toLocaleString("en") ?? "—"} in / {trace.outputTokens?.toLocaleString("en") ?? "—"} out</span>
    {trace.costUsd != null && <span>Reported cost · ${trace.costUsd}</span>}
  </div>
}
