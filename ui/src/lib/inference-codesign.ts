import type { FlowSnapshot } from "./inference-flow-types"
import type { ProjectOverview } from "./project-overview"

export const parameters = {
  maxSequences: "Max sequences", maxBatchedTokens: "Batched tokens", maxPrefillTokens: "Prefill tokens",
  chunkedPrefill: "Chunked prefill", prefixCaching: "Prefix caching", maxModelLen: "Context length",
  tensorParallel: "Tensor parallel", pipelineParallel: "Pipeline parallel", dtype: "Precision",
  kvCacheDtype: "KV cache dtype", blockSize: "Block size", gpuMemoryUtilization: "GPU memory fraction",
  quantization: "Quantization", attentionBackend: "Attention backend", enforceEager: "Eager execution",
}
export type Parameter = keyof typeof parameters
export type Setting = {
  key: Parameter
  label: string
  declarations: { path: string; line: number; value: string; component: string }[]
  runtime: string | null
  status: "Different" | "Multiple" | "Match" | "Source only" | "Runtime only" | "Unverified"
}

function normalized(v: string) {
  const lower = v.toLowerCase()
  switch (lower) {
    case "enabled": return "true"
    case "disabled": return "false"
    case "half": case "fp16": return "float16"
    case "bf16": return "bfloat16"
    case "float": case "fp32": return "float32"
    default: return lower
  }
}

// A repository and a server may describe different deployments. Compare declarations
// by engine and never select an arbitrary recipe when several values are present.
export function compareSettings(s: FlowSnapshot, report?: ProjectOverview | null): Setting[] {
  const live = s.source === "live" && !!s.framework
  const events = !live ? [] : (report?.modules ?? []).flatMap(file => file.events.flatMap(e =>
    e.kind === "setting" && e.value && e.component && e.line > 0 &&
      (e.component.toLowerCase() === s.framework!.toLowerCase() || e.component === "Serving settings")
      ? [{ path: file.path, line: e.line, label: e.label, value: e.value, component: e.component }] : []))
  return (Object.keys(parameters) as Parameter[]).flatMap<Setting>(key => {
    const label = parameters[key]
    const declarations = events.filter(e => e.label === label)
    const distinct = new Set(declarations.map(d => normalized(d.value)))
    const runtime = s.config[key] != null ? String(s.config[key]) : null
    if (!runtime && !distinct.size) return []
    const verified = declarations.some(d => d.component !== "Serving settings")
    const status = distinct.size > 1 ? "Multiple" : !runtime ? "Source only" : !distinct.size ? "Runtime only" :
      !verified ? "Unverified" : distinct.has(normalized(runtime)) ? "Match" : "Different"
    return [{ key, label, runtime, declarations, status }]
  })
}

export type Inputs = {
  layers: number; kvHeads: number; headDim: number; blockSize: number; bytes: number
  tp: number; pp: number; context: number; batch: number
}
export const dimensions: Record<keyof Inputs, string> = {
  context: "Resident tokens / sequence", batch: "Active sequences", bytes: "Bytes / KV value",
  tp: "Tensor parallel", pp: "Pipeline parallel", layers: "Layers", kvHeads: "KV heads",
  headDim: "Head dimension", blockSize: "Tokens / block",
}

export function startingShape(s: FlowSnapshot): Partial<Inputs> {
  const c = s.config, trace = s.trace?.report
  const int = (n: unknown) => typeof n === "number" && Number.isSafeInteger(n) && n > 0 ? n : undefined
  const bytes = ({ fp8: 1, fp8_e4m3: 1, fp8_e5m2: 1, half: 2, bf16: 2, bfloat16: 2, fp16: 2, float16: 2, fp32: 4, float32: 4 } as Record<string, number>)[String(c.kvCacheDtype).toLowerCase()]
  return {
    layers: trace?.layers ?? s.layout?.layers ?? int(c.layers), kvHeads: trace?.kvHeads ?? s.layout?.kvHeads ?? int(c.kvHeads),
    headDim: trace?.headDim ?? s.layout?.headDim ?? int(c.headDim), blockSize: trace ? 1 : s.layout?.blockSize ?? int(c.blockSize),
    bytes: trace ? 2 : s.layout?.bytes ?? int(bytes), tp: trace ? 1 : int(c.tensorParallel), pp: trace ? 1 : int(c.pipelineParallel),
    // Neither the engine's context limit nor its cumulative token counter is a request length.
    context: s.inputTokens != null && s.outputTokens != null ? int(s.inputTokens + Math.max(0, s.outputTokens - 1)) : undefined,
    batch: trace ? 1 : int(s.metrics?.batchSize),
  }
}

// Uniform full attention with even pipeline stages. TP can replicate complete KV heads.
// Report the per-rank allocation, not a board-wide fit or a prediction of latency.
export function capacity(v: Inputs, queryHeads?: number) {
  const keys = Object.keys(dimensions) as (keyof Inputs)[]
  const bad = keys.find(k => !Number.isSafeInteger(v[k]) || v[k] <= 0)
  if (bad) return { error: "Enter a positive whole number for " + dimensions[bad].toLowerCase() + "." }
  if (![1, 2, 4].includes(v.bytes)) return { error: "Use 1, 2 or 4 bytes per KV value." }
  if (v.layers % v.pp) return { error: "This model requires equal layers per pipeline stage." }
  if (queryHeads && (queryHeads % v.tp || queryHeads % v.kvHeads))
    return { error: "The query heads must divide evenly across TP ranks and KV groups." }
  if (v.kvHeads % v.tp && v.tp % v.kvHeads) return { error: "KV heads must shard or replicate evenly across TP ranks." }
  const localHeads = Math.max(1, v.kvHeads / v.tp)
  const localLayers = v.layers / v.pp
  const perToken = 2 * v.bytes * localLayers * localHeads * v.headDim
  const blocks = Math.ceil(v.context / v.blockSize)
  const payload = perToken * v.context * v.batch
  const reserved = perToken * blocks * v.blockSize * v.batch
  const total = reserved * v.tp * v.pp
  if (!Number.isSafeInteger(total)) return { error: "Reduce the dimensions to stay within precise byte counts." }
  return { localHeads, localLayers, perToken, blocks, payload, reserved, total, waste: reserved - payload,
    copies: localHeads * v.tp / v.kvHeads }
}

export function bounds(shape: Inputs, config: FlowSnapshot["config"]) {
  const notes: string[] = []
  if (typeof config.maxSequences === "number" && shape.batch > config.maxSequences)
    notes.push("The proposed batch exceeds the sequence limit.")
  if (typeof config.maxModelLen === "number" && shape.context > config.maxModelLen)
    notes.push("The proposed context exceeds the engine limit.")
  if (typeof config.maxBatchedTokens === "number" && shape.batch > config.maxBatchedTokens)
    notes.push("One decode token per active sequence would exceed the iteration budget.")
  return notes
}

export type Pair = { at: number; a?: number | null; b?: number | null }
// Pair by poll, including zeroes. No interpolation or extrapolation across missed samples.
export function aligned(points: Pair[]) {
  const valid = points.filter((p): p is {at: number; a: number; b: number} =>
    Number.isFinite(p.a) && Number.isFinite(p.b))
  const n = valid.length
  if (n < 6 || valid.every(p => p.a === valid[0].a) || valid.every(p => p.b === valid[0].b))
    return { n, r: null }
  function center(key: "a" | "b") {
    const scale = Math.max(...valid.map(p => Math.abs(p[key])))
    const mean = valid.reduce((sum, p) => sum + p[key] / scale, 0) / n
    return valid.map(p => p[key] / scale - mean)
  }
  const x = center("a"), y = center("b")
  const r = x.reduce((sum, a, i) => sum + a * y[i], 0) / (Math.hypot(...x) * Math.hypot(...y))
  return { n, r: Number.isFinite(r) ? Math.min(1, Math.max(-1, r)) : null }
}

// Idealized one-pass decode traffic per rank. No claim about actual HBM reads,
// overlap or token latency. GiB for user input, decimal GB/s for bandwidth.
export function trafficModel(payload: number, weightGiB: number, rate: number) {
  if (!Number.isSafeInteger(payload) || payload <= 0 || !(weightGiB > 0 && rate > 0) ||
    !Number.isFinite(rate) || !Number.isFinite(weightGiB)) return null
  const weight = Math.round(weightGiB * 2 ** 30)
  const total = weight + payload
  const ms = total / (rate * 1e6)
  return weight > 0 && Number.isSafeInteger(total) && Number.isFinite(ms) && ms > 0 ? { total, ms, kvShare: payload * 100 / total } : null
}

export function poolLimit(reservedPerSequence: number, poolGiB: number) {
  const bytes = Math.floor(poolGiB * 2 ** 30)
  if (!Number.isSafeInteger(bytes) || bytes <= 0 ||
    !Number.isSafeInteger(reservedPerSequence) || reservedPerSequence <= 0) return null
  return Math.floor(bytes / reservedPerSequence)
}

export const variables = ["batch", "context", "bytes", "tp", "pp", "blockSize"] as const
export type Change = typeof variables[number]
export type CapacityTrial = { path: "kv" | "links"; change: string; check: string; model: string }
export function capacityTrial(base: Inputs, variable: Change, value: number, queryHeads?: number): CapacityTrial | null {
  const candidate = { ...base, [variable]: value }
  const a = capacity(base, queryHeads), b = capacity(candidate, queryHeads)
  if (a.reserved == null || b.reserved == null || base[variable] === value) return null
  const links = variable === "tp" || variable === "pp"
  const method = {
    batch: "Use controlled decode batches and check the actual scheduled batch on each step. Keep lengths fixed.",
    context: "Replay matched length buckets with fixed batch and generation length. Disable prefix sharing for both.",
    bytes: "Choose supported KV formats at these widths. Keep weights fixed and validate scaling and numerical accuracy.",
    tp: "Deploy both TP widths separately. Record rank placement, head replication and exposed collective time.",
    pp: "Deploy equal pipeline stages at both widths. Record placement, microbatching and pipeline idle time.",
    blockSize: "Check supported page sizes and identical attention backends. Measure tail padding and allocator overhead.",
  }
  return {
    path: links ? "links" : "kv",
    change: "Change only " + dimensions[variable].toLowerCase() + " from " + base[variable] + " to " + value + ". " + method[variable],
    check: "Measure KV blocks in use and peak memory on every rank, preemptions, per-token P95, goodput per GPU and output quality. " +
      "Record any other setting that changed. Reject OOMs, truncation or incorrect replies.",
    model: ["Modeled baseline under uniform full attention. No prefix sharing.",
      (Object.keys(dimensions) as (keyof Inputs)[]).map(k => dimensions[k] + " " + base[k]).join(" · "),
      "Estimated reserved KV bytes per rank " + a.reserved + " → " + b.reserved + ".",
      "Across " + base.tp * base.pp + " → " + candidate.tp * candidate.pp + " ranks, " + a.total + " → " + b.total + " bytes.",
      "Validate these assumptions against the deployment before running."].join("\n"),
  }
}
