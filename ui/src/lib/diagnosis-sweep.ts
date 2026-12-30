import type { Plan } from "@/parts/optimization-setup"
import { at, go } from "@/route"

export type SweepSuggestion = {
  source?: "live"
  title: string
  evidence: string
  reviewedModel: string | null
  metricsURL: string | null
  experiment: string
  guardrail: string
  target: { server?: string; computer?: string; port?: number; model?: string; keyEnv?: string; localPort?: number }
  reviewedHost?: string | null
  gpuReference?: string
  gpuHypothesis?: string
  gpuSignals?: string[]
  tp?: { before: number; after: number }
  running: number | null
  waiting: number | null
  goal: "latency" | "throughput"
}

// Client concurrency is a test variable. A queue is evidence to explore lower
// loads, never a reason to add every waiting request to the next benchmark.
export function proposedLevels({ running, waiting }: Pick<SweepSuggestion, "running" | "waiting">) {
  if (running == null || !Number.isSafeInteger(running) || running < 1) return [1, 2, 4]
  const active = Math.min(8, running)
  const high = waiting && waiting > 0 ? Math.max(2, active) : Math.min(8, 2 * active)
  return high === 2 ? [1, 2] : [1, Math.ceil(high / 2), high]
}

type Choices = {
  servers: { id: string; address: string; model: string; ready: boolean }[]
  computers: { name: string; host: string }[]
}

export function observedEndpoint({ target, reviewedHost, reviewedModel, metricsURL }: SweepSuggestion, choices: Choices) {
  const { server, computer, port, model, keyEnv, localPort } = target
  if (server && choices.servers.some(s => s.id === server && s.ready && s.model === reviewedModel &&
      s.address.replace(/\/v1$/, "") + "/metrics" === metricsURL)) return { server }
  if (computer && port && choices.computers.some(c => c.name === computer && (!reviewedHost || c.host === reviewedHost))) {
    return { computer, port, model: model ?? "", keyEnv: keyEnv && /^(?:YOOMI|BLUEFOLD|POMI|LOOPOMI)_GPU_[A-Z0-9_]{1,115}$/.test(keyEnv) ? keyEnv : null }
  }
  if (localPort && model) {
    const matches = choices.servers.filter(s => s.ready && s.address === "http://127.0.0.1:" + localPort + "/v1" && s.model === model)
    if (matches.length === 1) return { server: matches[0].id }
  }
  // Do not silently send a future benchmark to the first unrelated saved server.
  return { server: "" }
}

type HomePlan = Pick<Plan, "levels" | "goal">
export type SweepDraft = SweepSuggestion | (HomePlan & { source: "home"; experiment: string; guardrail: string })

// A single in-memory handoff. Never put host or model details into the route,
// recent pages, local storage, or the saved benchmark's experiment metadata.
let pending: SweepDraft | undefined
let expiry: ReturnType<typeof setTimeout> | undefined

function onRouteChange() {
  if (location.hash !== at("benchmark", "optimize")) clearSweep()
}

export function clearSweep() {
  pending = undefined
  clearTimeout(expiry)
  removeEventListener("hashchange", onRouteChange)
}

export function currentSweep() {
  return location.hash === at("benchmark", "optimize") ? pending : undefined
}

export function planSweep(suggestion: SweepDraft) {
  clearSweep()
  pending = suggestion
  expiry = setTimeout(clearSweep, 5 * 60 * 1000)
  addEventListener("hashchange", onRouteChange)
  go("benchmark", "optimize")
}

export function planHomeSweep({ levels, goal }: HomePlan, experiment: string, verification: string) {
  // The agent can propose loads and a goal. Only the reviewer chooses where to send prompts.
  planSweep({ source: "home", levels: [...levels], goal, experiment, guardrail: verification })
}
