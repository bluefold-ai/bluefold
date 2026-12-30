import type { GpuDevice } from "@/parts/gpu-architecture"
import type { TraceReport, TraceTrial } from "./inference-trace"

// Absent and null both mean unobserved. Keep aggregate engine counters off the request timeline.
type Reading = number | null
export type FlowSnapshot = {
  source: "example" | "benchmark" | "vllm" | "live" | "trace"
  trace?: { recorded: boolean; report: TraceReport; trial: TraceTrial; paired: TraceTrial; profile: TraceTrial }
  label: string
  scope: string
  benchmarkId?: string
  outcome?: "passed" | "failed" | "capped" | "ungraded"
  framework?: string | null
  model?: string | null
  config: Record<string, string | number | boolean | null>
  inputTokens?: Reading
  outputTokens?: Reading
  cachedTokens?: Reading
  elapsedMs?: Reading
  ttftMs?: Reading
  tpotMs?: Reading
  clientQueueMs?: Reading
  queueMs?: Reading
  serverTtftMs?: Reading
  serverMeanItlMs?: Reading
  serverTokensPerSecond?: Reading
  prefillMs?: Reading
  decodeMs?: Reading
  gapsMs?: number[]
  maxTextGapMs?: Reading
  lastTextMs?: Reading
  textChunks?: Reading
  metrics?: Record<string, Reading>
  gpu?: GpuDevice | null
  layout?: { layers: number; kvHeads: number; headDim: number; bytes: number; blockSize: number }
}
