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
  tools?: boolean
  budget?: number
}
export type SourceRow = {
  path: string; entry: boolean; line: number; dependencies: string[]
  symbols: { name: string; line: number }[]; calls: { name: string; line: number }[]
}
export type TeamPlan = {
  index: SourceRow[]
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
export type RoleExpertise = {
  duty: "engineer" | "reviewer" | "manager"
  skill: { name: string; description: string; instructions: string; version: string }
  knowledge: { title: string; source: string; text: string }[]
  experience: { outcome: string; detail: string }[]
  tools: { name: string; access: "read-only"; result: Record<string, unknown> }[]
  case: { title: string; source: string; requirements: string[]; measurements: Record<string, unknown>; actions: Record<string, string> }
  status: "pending" | "running" | "passed" | "failed" | "interrupted"
  score?: number | null
  attempts: number
}
export type TeamExpertise = {
  members: RoleExpertise[]
  manager?: RoleExpertise
  setupLimit: number
  includeProject: boolean
  unavailable: string[]
}
export type TeamPreview = {
  expertise?: TeamExpertise
  totalRequestLimit?: number
  roleCheck?: string
  requestLimit?: number
  directSend?: boolean
  filesChanged?: boolean
  inboxStamp?: string
  startupFiles?: Record<string, string>
  references?: Record<string, string>
  tools?: boolean
  briefing?: Brief[]
  queue?: string[]
  queueHeld?: boolean
  stamp: string
  sources: Record<string, string>
  handoff?: string
  handoffParts?: { role: string; text: string }[]
  history?: {type: string; text: string}[]
}
export type TurnActivity = {
  type: "activity"
  text: string
  at: string
  updatedAt: string
  firstTextAt?: string
  toolCount?: number
  usage?: { scope: "message" | "request" | "turn"; inputTokens?: number; outputTokens?: number }
  endedAt?: string
  state?: "done" | "paused" | "stopped" | "failed"
  steps: { at: string; text: string; retryAtMs?: number }[]
  omitted?: number
}
export type SourceMatch = { line: number; snippet: string; query: string }
export type OpenTeamFile = (path: string, match?: SourceMatch) => void
export type ToolEvent = {
  type: "tool"
  id: string
  at: string
  name: "list_files" | "find_symbol" | "dependencies" | "read_file" | "search" | "run_command" | "compare_versions"
  argument: string
  text: string
  state: "pending" | "approved" | "running" | "done" | "failed" | "declined" | "expired" | "stopped"
  result?: string
  links?: { path: string; relation: string; line?: number }[]
  evidence?: EvidencePair
  hits?: { path: string; line: number; snippet: string }[]
  stamp?: string
  diffStamp?: string
  expiresAtMs?: number
  reused?: boolean
  remembered?: boolean
  decidedAt?: string
  startedAt?: string
  endedAt?: string
  stage?: "baseline" | "candidate"
  output?: string
  truncated?: boolean
  pruned?: boolean
  runs?: { baseline?: Omit<CheckResult, "output">; candidate: Omit<CheckResult, "output"> }
}
export type TeamEvent = TurnActivity | ToolEvent | {
  type: "user" | "agent" | "system" | "error" | "steer" | "command" | "output" | "experiment"
  text: string
  at: string
  changedFiles?: string[]
  compareCommand?: string
  patchStamp?: string | null
  requestedAt?: string
  unconfirmed?: boolean
}
type CheckResult = { code: number; seconds: number; output: string }
export type EvidencePair = {
  verdict: "regression" | "matched" | "inconclusive"; reason?: string; workloadMatched?: boolean; total?: number
  passed?: number; candidatePassed?: number; lost?: number; lostCases?: string[]
  metrics?: {name: string; before: number; after: number; lower: boolean}[]
}
export type Comparison = { memorySaved?: boolean; evidence?: EvidencePair; stamp: string; at: string; command: string; baseline: CheckResult; candidate: CheckResult }
export type Worker = WorkerSpec & {
  deferred?: boolean
  id: string
  accountName: string
  tree: string
  state: "waiting" | "running" | "paused" | "stopped" | "done" | "failed" | "stopping" | "pausing"
  reason: string
  events: TeamEvent[]
  stream: string
  canSteer: boolean
  workerAt?: string
  patchStamp?: string | null
  inboxStamp?: string
  allowedCheckCount?: number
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
export type Manager = {
  phase: "working" | "reviewing" | "repairing" | "rechecking" | "summarizing" | "answering" | "blocked" | "stopped" | "complete"
  reason: string
  round: number
  stream: string
  events: { type: "user" | "agent"; at: string; text: string }[]
  reviewers: number[]
  dependencies?: number[][]
  blind?: boolean
  repair?: boolean
  revisions?: number
  openFindings?: number
  findings?: { member: number; path: string; case: string; expected: string; observed: string }[]
  requestLimit?: number
  requestsUsed?: number
  canRun: boolean
  canRetry: boolean
  stamp: string
}
export type Team = TeamSummary & {
  expertise?: TeamExpertise
  manager?: Manager
  briefing: Brief[]
  workers: Worker[]
  context?: string[]
  files: string[]
  branch: string
  head: string
  checks: string[]
  objective: string
  createdAt: string
}
export type TeamDiff = { stamp: string; files: string[]; diff: string }
