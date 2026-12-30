import type { FlowSnapshot } from "./inference-flow-types"
import type { Kernel } from "./nsight"

export type NodeId = "engine" | "input" | "queue" | "prefill" | "decode" | "stream" |
  "kv" | "layers" | "dram" | "l2" | "l1" | "sm"

export const exampleFlow: FlowSnapshot = {
  source: "example", label: "Example request", scope: "Simulated request, engine and GPU counters",
  framework: "vLLM", model: "8B decoder",
  config: { dtype: "BF16", kvCacheDtype: "BF16", attentionBackend: "FlashAttention", tensorParallel: 1,
    pipelineParallel: 1, maxSequences: 32, maxBatchedTokens: 4096, maxModelLen: 8192, blockSize: 16,
    chunkedPrefill: true, prefixCaching: true, gpuMemoryUtilization: 0.9, temperature: 0.7, topP: 0.95 },
  layout: { layers: 32, kvHeads: 8, headDim: 128, bytes: 2, blockSize: 16 },
  inputTokens: 2048, cachedTokens: 512, outputTokens: 64,
  elapsedMs: 1476, ttftMs: 216, queueMs: 4, serverTtftMs: 136, prefillMs: 132, decodeMs: 1256, tpotMs: 20,
  serverMeanItlMs: 1256 / 63, serverTokensPerSecond: 64 / 1.392, maxTextGapMs: 34, textChunks: 64, lastTextMs: 1472,
  metrics: { running: 24, waiting: 4, batchSize: 24, kvCachePct: 78, prefixCacheHitPct: 35 },
}

const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 })
export function fmt(n: number | null | undefined, unit = "") {
  if (n == null || !Number.isFinite(n)) return "—"
  return (n > 0 && n < .01 ? "<0.01" : number.format(n)) + unit
}

export function size(n: number | null | undefined) {
  if (n == null) return "—"
  const i = n < 1024 ? 0 : Math.min(3, Math.floor(Math.log2(n) / 10))
  return fmt(n / 1024 ** i, [" B", " KiB", " MiB", " GiB"][i])
}

// Full-attention payload across all layers and heads. The last output was sampled,
// but its K and V are only needed if another decoding iteration consumes it.
export function kvEstimate(layout: FlowSnapshot["layout"], input: number | null | undefined, emitted: number) {
  if (!layout || input == null || ![input, emitted].every(x => Number.isSafeInteger(x) && x >= 0) ||
      !Object.values(layout).every(x => Number.isSafeInteger(x) && x > 0)) return null
  const { layers, kvHeads, headDim, bytes, blockSize } = layout
  const perToken = 2 * layers * kvHeads * headDim * bytes
  const tokens = input + Math.max(0, emitted - 1)
  const blocks = Math.ceil(tokens / blockSize)
  const reserved = blocks * blockSize * perToken
  if (!Number.isSafeInteger(perToken) || !Number.isSafeInteger(reserved)) return null
  return { tokens, perToken, blocks, payload: tokens * perToken, reserved }
}

export function clientTime(s: FlowSnapshot) {
  if (s.source === "live" || s.elapsedMs == null || s.ttftMs == null || s.ttftMs < 0 ||
    s.elapsedMs <= 0 || s.ttftMs > s.elapsedMs) return null
  return { first: s.ttftMs, after: s.elapsedMs - s.ttftMs, fraction: s.ttftMs / s.elapsedMs }
}

// Still useful for large reports. Peak per bin preserves a short stall when hundreds
// of chunks share a pixel. The index is the gap in the original, unbinned series.
export function chunkPeaks(gaps: number[], limit = 100) {
  const bins: { index: number; ms: number }[] = []
  for (let i = 0; i < gaps.length; i++) {
    const b = Math.floor(i * Math.min(gaps.length, limit) / gaps.length)
    if (!bins[b] || gaps[i] > bins[b].ms) bins[b] = { index: i + 1, ms: gaps[i] }
  }
  return bins
}

export type Finding = { id: NodeId; title: string; test: string }

// These observations suggest experiments. Never combine service percentiles or
// attribute a separately imported kernel to the latency of a particular request.
export function inspectFlow(s: FlowSnapshot): Finding {
  const m = s.metrics
  if (s.outcome === "failed" || s.outcome === "capped")
    return { id: "stream", title: s.outcome === "capped" ? "Output limit reached" : "Answer mismatch",
      test: "Review this case in results. Recheck the expected answer and output limit before accepting a latency improvement." }
  if (m?.preemptions && m.preemptions > 0)
    return { id: "kv", title: fmt(m.preemptions) + " preemptions in the sample interval",
      test: "Repeat at lower concurrency. Compare preemptions, KV occupancy and time to first token." }
  if (m?.waiting && m.waiting > 0 && s.source === "live")
    return { id: "queue", title: fmt(m.waiting) + " waiting at sample time",
      test: "Check whether the queue persists across samples. Sweep concurrency with the same prompt lengths." }
  if (s.queueMs != null && s.queueMs > 0 && s.ttftMs && s.queueMs * 2 >= s.ttftMs)
    return { id: "queue", title: fmt(s.queueMs, " ms") + " server wait · " + fmt(s.ttftMs, " ms") + " client TTFT",
      test: "Lower concurrency one step. Compare queue time and throughput on the same requests." }
  const t = clientTime(s)
  if (s.trace && t) {
    const { trial, paired } = s.trace
    if (!trial.sameTokens || !paired.sameTokens) return { id: "stream", title: "Token IDs differ from the reference.",
      test: "Compare the outputs before drawing conclusions about speed." }
    return { id: t.fraction >= .5 ? "prefill" : "decode",
      title: fmt(100 * (1 - t.fraction), "%") + " of host time after the first token",
      test: "Switch KV cache on and off at the same step. Compare the input positions processed and the time per pass." }
  }
  if (t && s.outputTokens != null && s.outputTokens <= 1)
    return { id: "stream", title: fmt(s.outputTokens) + (s.outputTokens === 1 ? " output token" : " output tokens"),
      test: "This response cannot show a per-token interval. Use a longer output to measure sustained generation." }
  if (t && t.fraction >= .5)
    return { id: "prefill", title: fmt(100 * t.fraction, "%") + " of client time before the first token",
      test: "Check server queue and prefill separately. Compare a cold prompt with a repeated prefix at fixed load." }
  if (t) return { id: "decode", title: fmt(100 * (1 - t.fraction), "%") + " of client time after the first token",
    test: "Hold output length fixed and vary batch size. Compare time per output token and stream gaps." }
  if (m?.prefillP95Ms != null || m?.decodeP95Ms != null)
    return { id: m.prefillP95Ms != null ? "prefill" : "decode", title: "Independent service percentiles",
      test: "Compare prefill and decode across repeated windows. Capture a single request to see its latency split." }
  if (s.gpu) return { id: "sm", title: "Device sample across all processes",
    test: "Check SM activity and DRAM together. Collect a kernel profile under the same workload." }
  if (s.source === "live") return { id: "queue", title: "Service sample",
    test: "Compare consecutive samples under a steady load. Look for sustained waiting or rising latency." }
  if (s.prefillMs != null || s.decodeMs != null || s.serverTtftMs != null) {
    const decode = s.decodeMs != null && (s.prefillMs == null || s.decodeMs > s.prefillMs)
    return { id: decode ? "decode" : "prefill", title: "Server timing available",
      test: "Compare the same case across targets. Stream responses to also measure when the client receives the first token." }
  }
  return { id: "stream", title: "No first-token breakdown",
    test: "Capture a streamed request with a first-token timestamp to separate startup from generation." }
}

export function kernelSignal(kernel: Kernel) {
  const { sm, dram } = kernel
  if (sm == null || dram == null) return "Collect SM and DRAM throughput together to compare utilization for this launch."
  if (dram > sm) return "DRAM throughput is closer to its peak than SM throughput. Compare bytes moved at a shorter context before inferring a bandwidth limit."
  if (sm > dram) return "SM throughput is closer to its peak than DRAM throughput. Compare instruction mix and achieved occupancy at the same batch size."
  return "Both resources report the same fraction of peak. Check stalls and launch dimensions before tuning."
}
