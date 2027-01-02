import { readAgentStream, type AgentFrame, type StreamCall } from "./lib/agent-stream"
import { useCallback, useEffect, useRef, useState } from "react"

/** What a call says when it cannot do something. `error` is a sentence for the person in front of the window. */
export class Problem extends Error {
  constructor(message: string, readonly code: string, readonly detail: string | null, readonly link: string | null) {
    super(message)
  }
}

const interrupted: Record<string, string> = {
  train_agent_classifier: "Training was interrupted. Retry with a smaller dataset.",
  review_project: "The review was interrupted. Your provider may charge again if you repeat it.",
}

export async function call<T>(name: string, args: object = {}, update?: (frame: AgentFrame) => void): Promise<T> {
  let answer: Response
  try {
    const headers = { "Content-Type": "application/json", ...(update ? { Accept: "application/x-ndjson" } : {}) }
    const bounded = name === "team_status" || (name === "team_control" && "submissionId" in args && args.submissionId)
    const signal = bounded ? AbortSignal.timeout?.(8000) : undefined
    answer = await fetch(`/api/${name}`, { method: "POST", headers, body: JSON.stringify(args), signal })
  } catch {
    if (name === "team_status") throw new Problem("Could not reach Yoomi. Retrying automatically.", "gone", null, null)
    throw new Problem("Yoomi is no longer running. Run yoomi in a terminal to start it again.", "gone", null, null)
  }
  if (update && answer.body && answer.headers.get("Content-Type")?.startsWith("application/x-ndjson")) {
    const frame = await readAgentStream<T>(answer.body, update, name as StreamCall).catch(() => {
      throw new Problem(interrupted[name] ?? "The response was interrupted. Check chat history before retrying.", "interrupted", null, null)
    })
    if (frame.type === "result") return frame.value
    const { error, code, detail, link } = frame.value
    throw new Problem(error, code, detail, link)
  }
  const said = await answer.json()
  if (!answer.ok) throw new Problem(said.error, said.code, said.detail, said.link)
  return said as T
}

export async function upload(project: string, file: File) {
  const answer = await fetch(`/upload?project=${encodeURIComponent(project)}&name=${encodeURIComponent(file.name)}`, { method: "POST", body: file })
  const said = await answer.json()
  if (!answer.ok) throw new Problem(said.error, said.code, said.detail, said.link)
  return said as { path: string; name: string }
}

const kept = new Map<string, unknown>()

type Loaded<T> = { data: T | undefined; problem: Problem | null; reload: () => void }

/**
 * Data that stays fresh. `every` is the time between two looks in milliseconds, or a function of the last answer.
 * The last answer is kept, so a page that was open before shows at once.
 */
export function useCall<T>(name: string | null, args: object = {}, every?: number | ((data: T | undefined) => number | undefined)): Loaded<T> {
  // Do not retain case labels, agent messages or large trace bodies after closing the view.
  const cache = !name?.startsWith("team_") && !name?.startsWith("project_run_") && name !== "project_question_preview" && !/^(?:reading_(?:retry|training|inference|method|analysis|suggestions|issues|plan|outcome)|(?:preview|review)_reading_)/.test(name ?? "") &&
    name !== "routing_evaluation_status" && name !== "agent_routing" && name !== "agent_session" && name !== "agent_accounts" && name !== "steering_status" &&
    name !== "agent_session_events" && name !== "agent_memory" &&
    name !== "preview_agent_run" && name !== "agent_run_status" && name !== "latest_agent_run" &&
    name !== "preview_agent_resume" && name !== "list_agent_sessions" &&
    name !== "preview_research_run" && name !== "list_research_runs" &&
    !(name === "task" && "id" in args && String(args.id).startsWith("reproduction-")) &&
    !["inference_sources_for_capture", "training_sources_for_log", "observation_history", "verification_plan", "project_overview", "project_file", "project_review_preview", "goal_training_runs", "goal_training_result", "list_home_drafts", "home_chat", "list_home_chats", "home_agent_status", "project_experiments", "project_report", "version_review", "inference_versions", "inference_live_options", "inference_preview", "inference_comparison", "benchmark_options", "benchmark_preview", "benchmark_result", "benchmark_case", "recent_benchmarks", "review_optimization", "automatic_diagnosis", "diagnosis_groups", "agent_failure_analysis", "replay_options", "replay_case", "reproduction_result", "training_log", "training_rollouts", "training_optimization", "training_workflow", "training_inventory", "training_sweep", "training_loop_preview", "training_data_audit", "training_comparison", "training_comparison_case", "training_review", "agent_capture", "agent_check_options", "capture_preview", "code_project", "code_file", "setup_preview", "inspect_agent_project", "harness_optimization_options", "harness_optimization_preview", "harness_draft_preview", "agent_efficiency", "case_contrast", "decision_report", "workflow_stability", "workflows", "workflow_preview", "preview_session", "discover_sessions", "traces", "trace", "monitor_insights", "trace_message", "regression_suite", "agent_scorecard", "paper_library", "research_report", "research_reports", "research_trials", "research_cases", "research_recommendations", "research_answers", "research_questions", "research_question", "reading_view", "research_experiments", "research_drafts", "research_draft", "read_paper", "reading_annotations", "saved_posts", "iterations", "diagnosis_preview", "prompt_preview", "draft_preview", "experiment_preview", "experiment_result", "prompt_experiments"].includes(name ?? "")
  const key = name && `${name} ${JSON.stringify(args)}`
  const [state, setState] = useState<{ key: string | null; data: T | undefined; problem: Problem | null }>({ key, data: key ? kept.get(key) as T : undefined, problem: null })
  const pace = useRef(every)
  pace.current = every
  const [turn, setTurn] = useState(0)

  useEffect(() => {
    if (!name || !key) return
    let timer: ReturnType<typeof setTimeout> | undefined
    let over = false
    async function look() {
      let data = kept.get(key!) as T | undefined
      try {
        data = await call<T>(name!, JSON.parse(key!.slice(name!.length + 1)))
        if (over) return
        // The same answer keeps the same object, so nothing on the page is drawn again.
        if (cache) {
          if (JSON.stringify(data) !== JSON.stringify(kept.get(key!))) kept.set(key!, data)
          data = kept.get(key!) as T
        }
        setState(old => old.key === key && old.data === data && !old.problem ? old : { key, data, problem: null })
      } catch (problem) {
        if (over) return
        // Keep only this mounted board on a transient outage. Switching projects,
        // losing access or closing the view must still drop the conversation.
        const transient = name === "team_status" && (!(problem instanceof Problem) || ["gone", "busy"].includes(problem.code))
        setState(old => ({ key, data: transient && old.key === key ? old.data : data, problem: problem as Problem }))
      }
      const wait = typeof pace.current === "function" ? pace.current(data) : pace.current
      if (wait && !over) timer = setTimeout(look, document.hidden ? Math.max(wait, 5000) : wait)
    }
    void look()
    return () => { over = true; clearTimeout(timer) }
  }, [name, key, turn, cache])

  const reload = useCallback(() => setTurn(n => n + 1), [])
  const mine = state.key === key
  return { data: mine ? state.data : key ? kept.get(key) as T : undefined, problem: mine ? state.problem : null, reload }
}

/** One action behind a button: whether it is going on, what went wrong, and how to start it. */
export function useAction() {
  const [going, setGoing] = useState(false)
  const [problem, setProblem] = useState<Problem | null>(null)
  const run = useCallback(async (work: () => Promise<void>) => {
    setGoing(true)
    setProblem(null)
    try {
      await work()
    } catch (e) {
      setProblem(e instanceof Problem ? e : new Problem(String(e), "tool_failed", null, null))
    } finally {
      setGoing(false)
    }
  }, [])
  return { going, problem, run, clear: useCallback(() => setProblem(null), []) }
}

export type Task<R = Record<string, unknown>> = {
  id: string; kind: string; state: "waiting" | "running" | "done" | "failed" | "cancelled"; reason: string; code: string | null; detail: string | null; link: string | null
  done: number | null; total: number | null; unit: string | null; startedAt: string; about: Record<string, unknown>; result: R | null
}
export const ended = (state: string) => ["done", "failed", "cancelled"].includes(state)

/** Runs `then` once when a task has ended. `then` may be a new function each time the page is drawn, and does not run again for that. */
export function useWhenEnded(state: string | undefined, then: () => void) {
  const latest = useRef(then)
  latest.current = then
  const now = !!state && ended(state)
  useEffect(() => { if (now) latest.current() }, [now])
}

/** Follows a task until it has ended. */
export function useTask<R = Record<string, unknown>>(id: string | null) {
  return useCall<Task<R>>(id ? "task" : null, { id }, task => task && ended(task.state) ? undefined : 500)
}

export type Settings = Record<string, number | boolean | null> & {
  epochs: number | null; maxSteps: number; batch: number; learningRate: number; loraR: number; loraAlpha: number; maxLength: number; seed: number; maxNewTokens: number; answersAtOnce?: number; timeLimitMinutes: number | null
}
/** `atOnce.text` is there when the two sides were not asked in the same groups. */
export type Count = { rows: number; matches: number | null; atOnce: { text: string | null } | null }
export type RunState = "ready" | "waiting" | "running" | "stalled" | "finished" | "failed" | "stopped" | "unknown"
export type Run = {
  run: string; folder: string; tool: string | null; toolVersion: string | null; method: string | null; metricsFrom: string | null; model: string | null; revision: string | null; rows: { train?: number; practice?: number; test?: number } | null
  settings: Settings | null; origin: string; tag: string | null; userNote: string | null; note: string | null; createdAt: string; state: RunState; reason: string | null; endedBy: string | null
  startedAt: string | null; endedAt: string | null; step: number | null; totalSteps: number | null; secondsLeft: number | null
  practiceLossBefore: number | null; practiceLossAfter: number | null; practiceLossWhy: string | null; warnings: string[] | null
  answers: Partial<Record<"practice" | "practice-before" | "test" | "test-before", Count>> | null; logTail: string[] | null; device: string | null; computer: string | null; exported: boolean; thinkingNote: string | null
}
export const over = (state: RunState) => ["finished", "failed", "stopped", "unknown"].includes(state)
export const going = (state: RunState) => ["waiting", "running", "stalled"].includes(state)

export type Metric = { step: number; loss?: number; evalLoss?: number; learningRate?: number; seconds?: number }
export type Answer = { id: string; question: unknown; right: string | null; response: string; matches: boolean; capped: boolean }
export type Verdict = {
  run: string; verdict: "better" | "worse" | "uncertain"; sentence: string; questions: number; better: number; worse: number; rightBefore: number; rightAfter: number; note: string; checkedAt: string
}
export type AgentAccountsState = {
  agent: string; active: string; autoSwitch: boolean; switchedFrom?: string
  accounts: { id: string; name: string; managed: boolean; signIn: string; cooldownUntil: string | null; signedIn: boolean | null; account: string | null }[]
}

export type AgentTarget = { agent: string; model: string | null; effort: string | null; account: string | null }

export type Agent = {
  chatgpt?: boolean
  modelNames?: Record<string, string>
  switchedFrom?: string
  profile?: { id: string; name: string; count: number; autoSwitch: boolean; signIn: string }
  managed?: boolean; address?: string; keyEnv?: string | null; customConfig?: boolean
  id: string; name: string; maker: string; kind: "plan" | "program" | "server"; installed: boolean; version: string | null; signedIn: boolean | null; account: string | null; tested: string | null
  plans: string | null; signIn: string | null; link: string | null; note: string | null; offline: boolean; models: string[] | null
}
/** One model of an agent. `efforts` is how hard it can think, and `model` the id to ask for when a level has one of its own. */
export type AgentModel = { id: string; name: string; note: string | null; default: boolean; older: boolean; efforts: { level: string; model: string | null }[]; effort: string | null }
/** `models` are the ids of the only models this limit is for, or null when it is for all of them. */
export type Window = { name: string; usedPercent: number; minutes: number | null; resetsAt: string | null; models: string[] | null }
export type Choices = {
  agent: string; takesModel: boolean; models: AgentModel[]; usual: string | null; modelsNote: string | null; modelsAt: string | null
  usage: { plan: string | null; windows: Window[] } | null; usageNote: string | null; usageLink: string | null; usageAt: string | null
}
export type Spent = { questions: number; uncounted: number; inputTokens: number; outputTokens: number }
export type Use = "improve" | "analysis" | "review" | "draft" | "trial" | "research" | "test" | "code"
export type Questions = { days: number; agents: (Spent & { agent: string; name: string; lastAt: string; models: (Spent & { model: string | null })[]; uses: (Spent & { use: Use | null })[] })[] }
export type LoopTarget = { name: string; host: string; index: string; nameOfGPU: string; memory: number }
export type TrainingLoop = {
  goal: string; setting: string; values: number[] | null; target: LoopTarget | null
  needsReference: boolean; baseline: string | null; candidate?: string; phase: string; deadline?: number; asking?: number
}
type TrialResult = {
  status: string; reason: string; fixed: number; regressed: number; paired: number
  before: number | null; after: number | null; unit: string
  label: string; samples: number
}
/** `questions`, `model` and a session's `model`, `effort` and `spent` are missing in older sessions. */
export type Round = { n: number; at: string; reason: string; changed: Record<string, number> | null; run: string | null; stopped: boolean; inputTokens: number | null; outputTokens: number | null; questions?: number; model?: string | null
  patch?: string; result?: TrialResult; review?: { observation: string; hypothesis: string; check: string; stop: string }
}
export type Session = {
  loop?: TrainingLoop
  on?: string | null
  id: string; createdAt: string; agent: string; agentName: string; startingRun: string; runs: number; minutes: number; goal: string; examples: number; model?: string | null; effort?: string | null; spent?: Spent; rounds: Round[]; best: string | null; sentence: string | null; outcome: string | null
  state: Task["state"]; reason: string; code: string | null; detail: string | null
}
export type Tool = {
  id: string; kind: "train" | "evaluate" | "watch" | "data" | "serve"; name: string; what: string; version: string | null; label: string; how: string; connect: string | null; methods: string[]; license: string; link: string; hardware: string
  tested: string | null; differs: string | null; note: string | null; installed: boolean; installable: boolean; size: number; needs: number | null; versions: { version: string; size: number; current: boolean }[]
  runs: Record<string, { canRun: boolean; why: string | null }>
}
/** Yoomi writes its jobs, and another computer trains them. */
export const exportsJobs = (tool: Tool | undefined) => tool?.label === "Exports a job"
export type Model = { name: string; revision: string; size: number; license: string | null; chatTemplate: boolean; maxTokens: number | null; parameters: number; trainingMemory: number; folder: string; from: string }
export type ModelInfo = { name: string; revision: string; parameters: number; trainingMemory: number; size: number; left: number; license: string | null; needsPermission: boolean; link: string; ready: boolean }
export type Setting = { name: string; type: "number" | "whole" | "yes_no"; default: number | boolean | null; min: number | null; max: number | null; text: string; group: string; usual?: number }
export type Computer = { name: string; host: string; system: string | null; cards: { index: string; name: string; memory: number }[]; free: number | null; seenAt: string; trouble: string | null; link: string | null }
export type Split = { method: "sft" | "dpo"; files: Files; rows: Record<Part, number>; format: string; notes: string[]; example: { question: string; right: string } }
export type Part = "train" | "practice" | "test"
export type Files = Record<Part, string>
export type Results = { file: string; tool: string; toolVersion: string | null; notes: string[]; results: Result[] }
export type Result = { model: string; task: string; metric: string; prompt: string | null; kind: "right_wrong" | "score"; higherIsBetter: boolean | null; questions: number; scored: number; average: number | null }
type Side = { file: string; tool: string; model: string; task: string; metric: string }
export type Comparison = {
  id: string; verdict: "better" | "worse" | "uncertain"; sentence: string; cannotKnow: string; notes: string[]; counted: string; questions: number; before: number | null; after: number | null
  better: number; worse: number; same: number; kind: Result["kind"]; needed: number | null; old: Side; new: Side; changedFile: string; createdAt: string
}
export type Project = { name: string; folder: string }
export type Log = { path: string; kind: string; tags: string[]; shown: string[]; runs: { name: string; steps: number; updatedAt: number | null; numbers: number }[]; series: Record<string, Record<string, [number, number][]>> }
export type Command = { tool: string; command: string; id?: string; tried?: boolean; note?: string | null; reads?: boolean; sends?: boolean }
export type Merged = { folder: string; size: number; name: string; notes: string[]; madeAt: string; check: { questions: number; same: number }; commands: Command[] }
export type Endpoint = { address: string | null; key: string; model: string; before: string; commands: Command[] }
