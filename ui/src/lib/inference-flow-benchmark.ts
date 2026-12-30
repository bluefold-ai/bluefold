import type { FlowSnapshot } from "./inference-flow-types"

export type Side = "before" | "after"
type Settings = { maxTokens: number; temperature: number; quantization?: string }
type Target = { model: string; transport: "server" | "ssh" }

export type SavedBenchmark = Record<Side, Target> & {
  id: string; names: string[]; stale: boolean; state: string
  config: Record<Side, Settings> & {
    repeats: number; concurrency: number; timeout: number; warmup: number
    optimization?: { levels: number[]; stream: boolean }
  }
  readingMethod?: { original: number; concurrency: number }
  readingLoop?: { rounds: { level: number }[] }
}

type Request = {
  status: "passed" | "failed" | "capped" | "ungraded" | "error"
  elapsedMs: number; ttftMs?: number | null; serverQueueMs?: number | null; serverTtftMs?: number | null
  prefillMs?: number | null; decodeMs?: number | null
  cachedTokens?: number; serverMeanItlMs?: number; serverTokensPerSecond?: number
  inputTokens: number | null; outputTokens: number | null
  textChunks?: number; lastTextMs?: number | null; maxTextGapMs?: number | null
}
export type RequestPair = Record<Side, Request | null>

// Match benchmarks.answer_slot. A paired research run uses one slot even when its two loads differ.
export function benchmarkLevels(run: SavedBenchmark): number[] {
  if (run.readingLoop) return run.readingLoop.rounds.map(round => round.level)
  return run.readingMethod ? [] : run.config.optimization?.levels ?? []
}

export const outcomes = { passed: "matched", failed: "mismatch", capped: "output limit reached", ungraded: "ungraded" }

export function benchmarkSnapshot(run: SavedBenchmark, pair: RequestPair, side: Side, index: number,
  attempt: number, level?: number): FlowSnapshot | null {
  const answer = pair[side]
  if (!answer || answer.status === "error") return null
  const { config, readingMethod } = run
  const target = config[side]
  const concurrency = readingMethod && side === "before" ? readingMethod.original
    : level ?? readingMethod?.concurrency ?? config.concurrency
  const { elapsedMs, inputTokens, outputTokens, ttftMs, textChunks, lastTextMs, maxTextGapMs } = answer
  // Match benchmark_metrics.tpot. Stream chunks can contain multiple tokens.
  const tpotMs = ttftMs != null && ttftMs <= elapsedMs && outputTokens != null && outputTokens > 1
    ? (elapsedMs - ttftMs) / (outputTokens - 1) : null
  const gap = textChunks != null && textChunks >= 2 && ttftMs != null && lastTextMs != null &&
    maxTextGapMs != null && lastTextMs <= elapsedMs && maxTextGapMs <= lastTextMs - ttftMs + 1e-6 ? maxTextGapMs : null

  // Keep prompts, responses, errors, free-form server notes and connection details out of the flow.
  return {
    source: "benchmark",
    outcome: answer.status,
    benchmarkId: run.stale ? undefined : run.id,
    label: (side === "before" ? "Baseline" : "Candidate") + " · Case " + (index + 1) + " · Attempt " + (attempt + 1),
    scope: "Single request · " + outcomes[answer.status] + " · Concurrency " + concurrency,
    model: run[side].model,
    config: {
      "API": "OpenAI-compatible", "Connection": run[side].transport === "ssh" ? "SSH tunnel" : "Server",
      "Concurrency limit": concurrency, "Streaming": config.optimization?.stream ?? false,
      "Output limit": target.maxTokens, "Temperature": target.temperature,
      ...(target.quantization && { "Quantization label": target.quantization }),
      "Timeout (s)": config.timeout, "Warmup requests": config.warmup,
    },
    elapsedMs, inputTokens, outputTokens, ttftMs, tpotMs, queueMs: answer.serverQueueMs,
    prefillMs: answer.prefillMs, decodeMs: answer.decodeMs,
    cachedTokens: answer.cachedTokens, serverMeanItlMs: answer.serverMeanItlMs, serverTokensPerSecond: answer.serverTokensPerSecond,
    serverTtftMs: answer.serverTtftMs, textChunks, lastTextMs, maxTextGapMs: gap,
  }
}
