// Public views. The server owns all state transitions and worktree locations.
export type Area = "agent" | "inference" | "training"
export type WorkerSpec = {
  agent: "codex" | "claude"
  account: string
  model: string | null
  effort: string | null
  role: string
  instruction: string
  edit: boolean
}
export type TeamPlan = {
  root: string
  head: string
  branch: string
  dirty: boolean
  files: string[]
  truncated: boolean
  workers: WorkerSpec[]
  objective: string
  checks: string[]
  selected: string[]
}
export type Brief = { kind: Area | "research" | "memory"; title: string; context: string }
export type TeamPreview = { briefing?: Brief[]; queue?: string[]; queueHeld?: boolean; stamp: string; sources: Record<string, string>; handoff?: string; history?: {type: string; text: string}[] }
export type TurnActivity = {
  type: "activity"
  text: string
  at: string
  updatedAt: string
  firstTextAt?: string
  usage?: { scope: "message" | "turn"; inputTokens?: number; outputTokens?: number }
  endedAt?: string
  state?: "done" | "paused" | "stopped" | "failed"
  steps: { at: string; text: string; retryAtMs?: number }[]
  omitted?: number
}
export type TeamEvent = TurnActivity | {
  type: "user" | "agent" | "system" | "error" | "steer" | "command" | "output" | "experiment"
  text: string
  at: string
  changedFiles?: string[]
  requestedAt?: string
  unconfirmed?: boolean
}
type CheckResult = { code: number; seconds: number; output: string }
export type Comparison = { stamp: string; at: string; command: string; baseline: CheckResult; candidate: CheckResult }
export type Worker = WorkerSpec & {
  id: string
  accountName: string
  tree: string
  state: "waiting" | "running" | "paused" | "stopped" | "done" | "failed" | "stopping" | "pausing"
  reason: string
  events: TeamEvent[]
  stream: string
  canSteer: boolean
  workerAt?: string
  inboxStamp?: string
  recentSubmissions?: string[]
  queueHold?: string
  queue: string[]
  pending: string[]
  delivery?: { requestedAt: string | null; sentAt: string | null }
  applied: boolean
  changed: string[]
  loop?: import("@/parts/team-lab").TeamLoop
  comparisons?: Comparison[]
  terminal: { loop?: boolean; running: boolean; code: number | null; output: string; command: string } | null
}
export type TeamSummary = {
  id: string
  goal: string
  area: Area
  root: string
  updatedAt: string
  count: number
  active: number
  summary: string
}
export type Team = TeamSummary & {
  briefing: Brief[]
  workers: Worker[]
  files: string[]
  branch: string
  head: string
  checks: string[]
  objective: string
  createdAt: string
}
export type TeamDiff = { stamp: string; files: string[]; diff: string }
