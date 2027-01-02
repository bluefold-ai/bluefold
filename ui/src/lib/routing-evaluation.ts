import type { AgentTarget } from "../api.ts"
import type { Purpose } from "./agent-routing.ts"

type Entry = { target: AgentTarget; estimatedCostUsd: number | null }
type Case = { id: string; expected: string; task: Purpose; selected: number; routeMs: number }

export type RoutingPreview = {
  id: string; agents: Entry[]; cases: (Case & { prompt: string })[]
  instructions: string; calls: number; estimatedCostUsd: number | null
}
export type RoutingRecord = {
  agents: Entry[]
  cases: (Case & { results: { response: string | null; durationMs: number; costUsd?: number | null }[] })[]
}
export type Measurements = {
  passed: number; errors: number; meanMs: number; p95Ms: number; tokens: number | null
  costUsd: number | null; estimatedCostUsd: number | null
}
export type RoutingReport = {
  count: number; calls: number; routed: Measurements; routeMs: number
  fixed: (Measurements & { fixed: string[]; regressed: string[]; selected: number; pairedP: number })[]
  randomMix: { expectedPasses: number; extraPasses: number; atLeastAsGood: number | null }
  missed: string[]; unsolved: string[]
  byTask: { task: Purpose; count: number; routed: number; fixed: number[]; missed: number }[]
  experimentCostUsd: number | null; experimentEstimateUsd: number | null
  rows: { id: string; task: Purpose; selected: number; routed: boolean; passed: boolean[] }[]
}
export type Evaluation = { record: RoutingRecord; report: RoutingReport }

export function price(measured: number | null, estimate: number | null) {
  const value = measured ?? estimate
  if (value === null) return "Unknown"
  const amount = value.toLocaleString("en", { style: "currency", currency: "USD", maximumFractionDigits: 6 })
  return measured === null ? "~" + amount : amount
}
