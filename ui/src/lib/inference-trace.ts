// Offline format produced by examples/inference/modal_flow.py. No prompts or token IDs.
export type TraceTrial = {
  trial: number
  cache: boolean
  sameTokens: boolean
  inputTokens: number
  tokenizeMs: number
  transferMs?: number
  detokenizeMs?: number
  elapsedMs: number
  peakBytes: number
  arrivalsMs: number[]
  forwardMs: number[]
  kvBytes: number[]
  layerUs?: [number, number, number][][] // [generated token][decoder layer][block, attention, MLP]
}

export type TraceReport = {
  format: "yoomi.cuda.v1"
  model: string
  revision: string
  framework: string
  torch: string
  cuda: string
  gpu: string
  sms: number
  memoryBytes: number
  device?: {
    compute: string; l2Bytes: number; sharedBytesPerSM: number; sharedBytesPerBlock: number
    registersPerSM: number; threadsPerSM: number; warpSize: number
  }
  attention: string
  layers: number
  heads: number
  kvHeads: number
  headDim: number
  trials: TraceTrial[]
}

const formatError = "Choose the JSON file produced by modal_flow.py (yoomi.cuda.v1)."
const pairsError = "Each prompt length needs 2–10 matching timed trials with KV cache on and off, then one profiled pair."

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}

function record(value: unknown, keys: string) {
  check(value && typeof value === "object" && !Array.isArray(value), formatError)
  const allowed = keys.split(" ")
  check(Object.keys(value).every(k => allowed.includes(k)), formatError)
  return value as Record<string, unknown>
}

function positive(value: unknown, max: number): value is number {
  return typeof value === "number" && value > 0 && value <= max
}

function count(value: unknown, max: number): value is number {
  return positive(value, max) && Number.isSafeInteger(value)
}

function text(value: unknown, pattern: RegExp) {
  return typeof value === "string" && value.length <= 160 && pattern.test(value)
}

function checkLayers(layers: unknown, count: number, forwardMs: number) {
  const message = "Check the per-layer CUDA times in microseconds for each generated token."
  check(Array.isArray(layers) && layers.length === count, message)
  let sum = 0
  for (const row of layers) {
    check(Array.isArray(row) && row.length === 3, message)
    const [block, attention, mlp] = row
    // Each event interval is rounded independently to 0.01 µs by the exporter.
    check(positive(block, forwardMs * 1000 + .01) && positive(attention, block) &&
      positive(mlp, block) && attention + mlp <= block + .02, message)
    sum += block
  }
  check(sum <= forwardMs * 1000 + count * .01, message)
}

function parseTrial(value: unknown, layers: number, perToken: number, capacity: number) {
  const t = record(value, "trial cache sameTokens inputTokens tokenizeMs transferMs detokenizeMs elapsedMs peakBytes arrivalsMs forwardMs kvBytes layerUs")
  check(count(t.trial, 11) && typeof t.cache === "boolean" && typeof t.sameTokens === "boolean" &&
    count(t.inputTokens, 1_000_000) && count(t.peakBytes, capacity), formatError)
  const { arrivalsMs, forwardMs, kvBytes, layerUs } = t
  check(Array.isArray(arrivalsMs) && arrivalsMs.length >= 2 && arrivalsMs.length <= 128 &&
    Array.isArray(forwardMs) && forwardMs.length === arrivalsMs.length &&
    Array.isArray(kvBytes) && kvBytes.length === arrivalsMs.length &&
    (layerUs === undefined || Array.isArray(layerUs) && layerUs.length === arrivalsMs.length),
    "Include timings and KV sizes for each of 2–128 output tokens.")
  const timingError = "Check tokenization, forward and arrival times in milliseconds against the total duration."
  check(positive(t.elapsedMs, 3_600_000) && positive(t.tokenizeMs, t.elapsedMs), timingError)
  if (t.transferMs !== undefined)
    check(t.transferMs === 0 || positive(t.transferMs, arrivalsMs[0] - t.tokenizeMs), timingError)
  if (t.detokenizeMs !== undefined)
    check(t.detokenizeMs === 0 || positive(t.detokenizeMs, t.elapsedMs - arrivalsMs.at(-1)), timingError)
  let previous = t.tokenizeMs
  for (let i = 0; i < arrivalsMs.length; i++) {
    check(positive(arrivalsMs[i], t.elapsedMs) && arrivalsMs[i] > previous &&
      positive(forwardMs[i], t.elapsedMs), timingError)
    previous = arrivalsMs[i]
    // The final generated token has not yet passed through the decoder.
    check(kvBytes[i] === (t.cache ? perToken * (t.inputTokens + i) : 0) && kvBytes[i] <= t.peakBytes,
      "Check the FP16 KV sizes against the model dimensions and cache setting.")
    if (layerUs) checkLayers(layerUs[i], layers, forwardMs[i])
  }
  return t as TraceTrial
}

export function tracePairs(report: TraceReport, inputTokens: number) {
  const rows = report.trials.filter(t => t.inputTokens === inputTokens).sort((a, b) => a.trial - b.trial)
  function split(cache: boolean) {
    const timed = rows.filter(t => t.cache === cache)
    const profile = timed.pop()
    check(profile?.layerUs && timed.length >= 2 && profile.trial === timed.length + 1 &&
      timed.every((t, i) => t.trial === i + 1 && !t.layerUs), pairsError)
    return { timed, profile }
  }
  const on = split(true), off = split(false)
  check(on.timed.length === off.timed.length, pairsError)
  return { on: on.timed, off: off.timed, onProfile: on.profile, offProfile: off.profile }
}

export function parseTrace(value: unknown): TraceReport {
  const data = record(value, "format model revision framework torch cuda gpu sms memoryBytes device attention layers heads kvHeads headDim trials")
  check(data.format === "yoomi.cuda.v1" && text(data.model, /^[\w.-]+(?:\/[\w.-]+)?$/) &&
    text(data.revision, /^[0-9a-f]{40}$/i) && text(data.gpu, /^[\w .()+-]+$/) && text(data.attention, /^[\w.-]+$/) &&
    [data.framework, data.torch, data.cuda].every(v => text(v, /^\d[\w.+-]*$/)), formatError)
  check(count(data.layers, 128) && count(data.heads, 1024) && count(data.kvHeads, data.heads) &&
    data.heads % data.kvHeads === 0 && count(data.headDim, 4096) && count(data.sms, 4096) &&
    count(data.memoryBytes, 2 ** 40), "Check the model dimensions and GPU configuration.")
  check(Array.isArray(data.trials) && data.trials.length <= 8 * 22, pairsError)
  if (data.device !== undefined) {
    const d = record(data.device, "compute l2Bytes sharedBytesPerSM sharedBytesPerBlock registersPerSM threadsPerSM warpSize")
    check(text(d.compute, /^\d{1,2}\.\d$/) && count(d.l2Bytes, data.memoryBytes) && count(d.sharedBytesPerSM, 2 ** 24) &&
      count(d.sharedBytesPerBlock, d.sharedBytesPerSM) && count(d.registersPerSM, 2 ** 24) &&
      count(d.threadsPerSM, 65536) && count(d.warpSize, d.threadsPerSM) && d.threadsPerSM % d.warpSize === 0,
      "Check the reported device limits.")
  }
  const perToken = 2 * data.layers * data.kvHeads * data.headDim * 2
  const { layers, memoryBytes } = data
  const trials = Array.from(data.trials, t => parseTrial(t, layers, perToken, memoryBytes))
  const lengths = new Set(trials.map(t => t.inputTokens))
  check(lengths.size >= 1 && lengths.size <= 8 && trials.every(t => t.arrivalsMs.length === trials[0].arrivalsMs.length),
    "Use 1–8 prompt lengths and the same output length throughout the trace.")
  const report = data as TraceReport
  for (const length of lengths) tracePairs(report, length)
  return report
}
