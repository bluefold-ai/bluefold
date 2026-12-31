import type { Capture } from "./inference-paths"
import type { NodeId } from "./inference-flow"
import type { FlowSnapshot } from "./inference-flow-types"
import type { KernelCapture, KernelLaunch } from "./inference-kernels"
import type { Kernel } from "./nsight"

export type Evidence = {
  label: string
  metrics: Record<string, number | boolean>
  launch?: KernelLaunch
  node?: NodeId
  token?: number
  stage?: "data" | "recipe" | "train" | "validate" | "verify"
  step?: number
}
export type Check = { id: string; label: string; rows: Evidence[] }
export type Investigation = {
  source: FlowSnapshot["source"] | "kernels" | "recording" | "training" | "training_example"
  settings?: Record<string, number>
  rows: Evidence[]
  checks: Check[]
}

// Build from explicit fields. The local navigation target can contain a private
// module name, so keep it out of serialization even if a caller forgets to strip it.
function row(label: string, fields: Record<string, unknown>, target?: KernelLaunch | NodeId, token?: number): Evidence {
  const metrics: Evidence["metrics"] = {}
  for (const [key, value] of Object.entries(fields)) {
    if (typeof value === "boolean" || (typeof value === "number" && Number.isFinite(value))) metrics[key] = value
  }
  const result: Evidence = { label, metrics }
  if (Array.isArray(target)) Object.defineProperty(result, "launch", { value: target })
  else if (target) {
    result.node = target
    if (token != null) result.token = token
  }
  return result
}
const measured = (r: Evidence) => Object.keys(r.metrics).length > 0
const modules = new Set([
  "block", "embed_tokens", "input_layernorm", "lm_head", "mlp", "mlp.act_fn", "mlp.down_proj", "mlp.gate_proj",
  "mlp.up_proj", "norm", "post_attention_layernorm", "rotary_emb", "sampling", "self_attn", "self_attn.k_proj",
  "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj",
])
const ops = new Set([
  "aten::_efficient_attention_forward", "aten::_flash_attention_forward", "aten::add", "aten::addmm", "aten::arange",
  "aten::argmax", "aten::bmm", "aten::cat", "aten::copy_", "aten::cos", "aten::index_select", "aten::mean",
  "aten::mm", "aten::mul", "aten::neg", "aten::pow", "aten::rsqrt", "aten::silu", "aten::sin",
])
function operation(c: KernelCapture, launch: KernelLaunch) {
  const module = launch[2], op = c.specs[launch[3]].op
  return (modules.has(module) ? module : "other module") + " " + (ops.has(op) ? op : "other operator")
}

type Bucket = { count: number; sum: number; peak: KernelLaunch }
function add<K>(groups: Map<K, Bucket>, key: K, l: KernelLaunch) {
  const entry = groups.get(key) ?? { count: 0, sum: 0, peak: l }
  entry.count++
  entry.sum += l[7]
  if (l[7] > entry.peak[7]) entry.peak = l
  groups.set(key, entry)
}

function summary(label: string, b: Bucket, total?: number) {
  return row(label, {
    launches: b.count, gpuSumUs: b.sum / 1000, phaseSharePct: total ? 100 * b.sum / total : undefined,
    peakUs: b.peak[7] / 1000, peakToken: b.peak[0], peakLayer: b.peak[1],
  }, b.peak)
}

// These are subsets of the operator totals. Shapes identify candidate data
// movement, not the tensor contents, cache policy or a bandwidth bottleneck.
function attentionSubset(c: KernelCapture, l: KernelLaunch) {
  if (l[0] === 1 || l[2] !== "self_attn") return
  const { op, shapes } = c.specs[l[3]]
  if (shapes.length !== 2) return
  const [a, b] = shapes
  const context = c.inputTokens + l[0] - 1
  if (op === "aten::cat" && a.length === 4 && b.length === 4 &&
      a[0] === b[0] && a[1] === b[1] && a[3] === b[3] && a[2] === context - 1 && b[2] === 1)
    return "Decode self_attn aten::cat subset - 4D context append shape only"
  if (op === "aten::copy_" && a.length === 5 && b.length === 5 &&
      a[2] > 1 && a[3] === context && a.every((n, i) => n === b[i]))
    return "Decode self_attn aten::copy_ subset - 5D expanded group shape only"
}

export function kernelEvidence(c: KernelCapture, selected: KernelLaunch, recorded: boolean): Investigation {
  const [token, layer, module, index] = selected
  const spec = c.specs[index]
  const phase = token === 1 ? "Prefill" : "Decode"
  const phases = new Map<string, Bucket>()
  const mix = { Prefill: new Map<string, Bucket>(), Decode: new Map<string, Bucket>() }
  const layers = new Map<number, Bucket>()
  const subsets = new Map<string, Bucket>()
  const sameLayer: KernelLaunch[] = []
  for (const l of c.launches) {
    const part = l[0] === 1 ? "Prefill" : "Decode"
    add(phases, part, l)
    add(mix[part], operation(c, l), l)
    const subset = attentionSubset(c, l)
    if (subset) add(subsets, subset, l)
    if (l[0] !== token) continue
    if (l[1] === layer) sameLayer.push(l)
    if (l[2] === module && c.specs[l[3]].op === spec.op) add(layers, l[1], l)
  }
  const family = /fmha_cutlass/i.test(spec.name) ? " CUTLASS" : /gemv/i.test(spec.name) ? " GEMV" :
    /gemm/i.test(spec.name) ? " GEMM" : ""
  const rows = [
    row("Selected " + phase + " " + operation(c, selected) + family, {
      token, layer, gpuUs: selected[7] / 1000, cpuApiUs: selected[9] == null ? undefined : selected[9] / 1000,
      gridX: spec.grid[0], gridY: spec.grid[1], gridZ: spec.grid[2],
      blockX: spec.block[0], blockY: spec.block[1], blockZ: spec.block[2],
      registersPerThread: spec.registers, sharedBytesPerBlock: spec.sharedBytes, estimatedOccupancyPct: spec.occupancy,
    }, selected),
    row(recorded ? "Recorded T4 FP16 batch one" : "Imported kernel recording", {
      inputTokens: c.inputTokens, outputTokens: c.outputTokens, layers: c.layers, kvCache: c.cache,
      sameTokensAsReference: c.sameTokens, mappedLaunches: c.launches.length, unmappedLaunches: c.unmapped,
    }, selected),
    row(layer ? "Selected decoder layer at this step" : "Outside decoder blocks at this step", {
      token, layer, launches: sameLayer.length, gpuSumUs: sameLayer.reduce((n, l) => n + l[7], 0) / 1000,
    }, selected),
  ]
  const top: Evidence[] = [], attention: Evidence[] = []
  for (const part of ["Prefill", "Decode"] as const) {
    const total = phases.get(part)
    if (!total) continue
    rows.push(summary(part + " mapped launches across all steps", total))
    const byTime = [...mix[part]].sort((a, b) => b[1].sum - a[1].sum)
    const describe = ([name, b]: [string, Bucket]) => summary(part + " " + name, b, total.sum)
    top.push(...byTime.slice(0, 4).map(describe))
    const math = byTime.find(([name]) => name === "self_attn aten::_efficient_attention_forward" ||
      name === "self_attn aten::_flash_attention_forward")
    attention.push(...byTime.filter(([name]) => name === "self_attn aten::copy_" || name === "self_attn aten::cat" ||
      name === math?.[0]).map(describe))
  }
  for (const [label, group] of subsets) {
    const subset = summary(label, group, phases.get("Decode")!.sum)
    const [a, b] = c.specs[group.peak[3]].shapes
    subset.metrics.peakContext = c.inputTokens + group.peak[0] - 1
    subset.metrics.peakFirstInputLength = a.at(-2)!
    subset.metrics.peakSecondInputLength = b.at(-2)!
    attention.push(subset)
  }
  sameLayer.sort((a, b) => a[6] - b[6])
  const position = sameLayer.indexOf(selected)
  const context = sameLayer.slice(Math.max(0, position - 2), position + 3).map(l => row(operation(c, l), {
    gpuStartRelativeToSelectionUs: (l[6] - selected[6]) / 1000, gpuUs: l[7] / 1000,
    sameDevice: c.specs[l[3]].device === spec.device,
    sameStream: c.specs[l[3]].device === spec.device && l[4] === selected[4],
    selected: l === selected,
  }, l))
  for (const [i, dims] of spec.shapes.slice(0, 3).entries()) {
    const values: Record<string, number> = { input: i + 1, rank: dims.length }
    dims.slice(0, 14).forEach((n, j) => { values["dim" + j] = n })
    context.push(row("Selected operator input shape", values, selected))
  }
  const checks: Check[] = [
    { id: "operator_mix", label: "Rank module and operator sums within each phase", rows: top },
    { id: "launch_context", label: "Inspect nearby launches in this layer and selected input shapes", rows: context },
  ]
  if (layers.size > 1) {
    const ranked = [...layers.values()].sort((a, b) => a.sum - b.sum)
    const indices = new Set([0, Math.floor((ranked.length - 1) / 2), ranked.length - 1])
    checks.push({ id: "layer_spread", label: "Compare the selected module and operator across layers at this step",
      rows: [...indices].map(i => row("Layer ranked by operator sum from lowest", {
        token, rank: i + 1, measuredLayers: ranked.length, layer: ranked[i].peak[1],
        launches: ranked[i].count, gpuSumUs: ranked[i].sum / 1000,
      }, ranked[i].peak)) })
  }
  if (attention.length) checks.push({ id: "attention_work", label: "Compare attention math with copy and concatenation work", rows: attention })
  return { source: recorded ? "recording" : "kernels", rows, checks }
}

const stages: Record<NodeId, string> = {
  engine: "engine", input: "tokenization", queue: "scheduling", prefill: "prefill", decode: "decode",
  stream: "output", kv: "KV cache", layers: "decoder layers", dram: "device memory", l2: "L2 cache",
  l1: "L1 cache", sm: "SM activity",
}

function traceChecks(trace: NonNullable<FlowSnapshot["trace"]>, token: number): Check[] {
  const { trial, paired, profile, report } = trace
  const trials = report.trials.filter(t => !t.layerUs && t.inputTokens === trial.inputTokens)
  // Only the active trial has a matching stage inspector. Its paired bars
  // are visible for comparison but jumping there would show the wrong KV mode.
  const pass = (t: typeof trial, n: number) => row("CUDA forward pass and host arrival", {
    token: n, kvCache: t.cache, forwardMs: t.forwardMs[n - 1], kvBytes: t.kvBytes[n - 1],
    hostArrivalMs: t.arrivalsMs[n - 1], sameTokensAsReference: t.sameTokens,
  }, t === trial ? (n === 1 ? "prefill" : "decode") : undefined, n)
  const layers = profile.layerUs![token - 1]
  const ranked = layers.map(([totalUs, attentionUs, mlpUs], i) =>
    ({ layer: i + 1, totalUs, attentionUs, mlpUs })).sort((a, b) => b.totalUs - a.totalUs)
  return [
    { id: "kv_trials", label: "Compare timed KV on and off trials at the same prompt length", rows: [trial, paired].map(t => {
      const times = trials.filter(v => v.cache === t.cache)
      const ms = times.map(v => v.elapsedMs).sort((a, b) => a - b)
      return row("Host timing distribution at matched length", {
        inputTokens: t.inputTokens, kvCache: t.cache, trials: times.length, minMs: ms[0], maxMs: ms.at(-1),
        medianMs: (ms[Math.floor((ms.length - 1) / 2)] + ms[Math.floor(ms.length / 2)]) / 2,
        allMatchedReference: times.every(v => v.sameTokens), peakBytes: Math.max(...times.map(v => v.peakBytes)),
      }, t === trial ? "kv" : undefined)
    }) },
    { id: "token_progress", label: "Compare selected step and early and late passes with and without KV reuse",
      rows: [...new Set([token, 1, 2, trial.forwardMs.length])].flatMap(n => [pass(trial, n), pass(paired, n)]) },
    { id: "layer_costs", label: "Inspect slowest layers in the separate instrumented pass",
      rows: ranked.slice(0, 5).map(values => row("Separate profiled pass with hooks", {
        ...values, token, kvCache: profile.cache, sameTokensAsReference: profile.sameTokens,
      }, "layers", token)) },
  ]
}

function liveInvestigation(s: FlowSnapshot, focus: Evidence): Investigation {
  const m = s.metrics ?? {}, g = s.gpu, c = s.config
  const timing = row("Independent interval percentiles", {
    e2eP95Ms: m.e2eP95Ms, ttftP95Ms: m.ttftP95Ms, tpotP95Ms: m.tpotP95Ms, itlP95Ms: m.itlP95Ms,
    queueP95Ms: m.queueP95Ms, prefillP95Ms: m.prefillP95Ms, decodeP95Ms: m.decodeP95Ms,
  }, "queue")
  const queue = row("Service pressure", { waiting: m.waiting, running: m.running, preemptions: m.preemptions,
    kvCachePct: m.kvCachePct, prefixCacheHitPct: m.prefixCacheHitPct }, "kv")
  const load = row("Service throughput", {
    inputTokensPerSecond: m.inputTokensPerSecond, outputTokensPerSecond: m.outputTokensPerSecond,
    preemptionsPerSecond: m.preemptionsPerSecond,
  }, "stream")
  const compute = row("GPU across all processes", {
    utilizationPct: g?.utilization, smActivePct: g?.smActive, tensorActivePct: g?.tensorActive,
    smOccupancyPct: g?.smOccupancy, smClockMHz: g?.smClockMHz, temperatureC: g?.temperatureC, powerWatts: g?.powerWatts,
  }, "sm")
  const memory = row("Device memory across all processes", {
    usedMiB: g?.usedMemoryMiB, totalMiB: g?.totalMemoryMiB, dramActivePct: g?.dramActive,
    memoryBusyPct: g?.memoryBusy, clockMHz: g?.memoryClockMHz,
  }, "dram")
  const used = g?.usedMemoryMiB, total = g?.totalMemoryMiB
  const free = used != null && total != null && used >= 0 && used <= total ? total - used : undefined
  return {
    source: "live", rows: [focus, timing, queue, compute, memory].filter(measured),
    checks: [
      { id: "service_pressure", label: "Check service pressure against interval throughput and scheduler limits", rows: [
        row("Service coverage", { hasLatency: measured(timing), hasQueueOrCache: measured(queue), hasThroughput: measured(load) }, "queue"),
        load, row("Scheduler settings", { maxSequences: c.maxSequences, maxBatchedTokens: c.maxBatchedTokens,
          prefixCaching: c.prefixCaching, maxModelLen: c.maxModelLen, blockSize: c.blockSize }, "engine"),
      ].filter(measured) },
      { id: "device_activity", label: "Check device-wide activity and memory headroom", rows: [
        row("Device coverage", { hasComputeReadings: measured(compute), hasMemoryReadings: measured(memory),
          tensorParallel: c.tensorParallel, pipelineParallel: c.pipelineParallel }, "sm"),
        row("Device headroom across all processes", {
          freeMiB: free, freePct: free != null && total ? 100 * free / total : undefined,
        }, "dram"),
      ].filter(measured) },
    ],
  }
}

function snapshotEvidence(s: FlowSnapshot, node: NodeId, emitted: number): Investigation {
  const focus = row("Selected stage - " + stages[node], { simulated: s.source === "example", aggregate: s.source === "live" }, node)
  if (s.source === "live") return liveInvestigation(s, focus)
  if (s.trace) {
    const { trial: t, report: r, recorded } = s.trace
    const token = Math.min(t.forwardMs.length, Math.max(1, emitted))
    return {
      source: "trace",
      rows: [
        focus,
        row("Greedy FP16 workload", { recorded, inputTokens: t.inputTokens, outputTokens: t.arrivalsMs.length,
          layers: r.layers, heads: r.heads, kvHeads: r.kvHeads, headDim: r.headDim, kvCache: t.cache,
          sameTokensAsReference: t.sameTokens, peakBytes: t.peakBytes, deviceBytes: r.memoryBytes }, "engine"),
        row("Host request timing", { tokenizeMs: t.tokenizeMs, transferMs: t.transferMs, ttftMs: t.arrivalsMs[0],
          elapsedMs: t.elapsedMs, detokenizeMs: t.detokenizeMs, tpotMs: s.tpotMs }, "stream"),
        row("CUDA forward times", { prefillMs: s.prefillMs, decodeTotalMs: s.decodeMs,
          token, stepMs: t.forwardMs[token - 1], stepKvBytes: t.kvBytes[token - 1] }, token === 1 ? "prefill" : "decode", token),
      ],
      checks: traceChecks(s.trace, token),
    }
  }
  const m = s.metrics ?? {}, c = s.config
  const client = row("Client request", { elapsedMs: s.elapsedMs, ttftMs: s.ttftMs, tpotMs: s.tpotMs,
    clientQueueMs: s.clientQueueMs }, "stream")
  const server = row("Server request", { queueMs: s.queueMs, ttftMs: s.serverTtftMs, prefillMs: s.prefillMs,
    decodeMs: s.decodeMs, meanItlMs: s.serverMeanItlMs, tokensPerSecond: s.serverTokensPerSecond }, "queue")
  const workload = row("Request length and quality", { inputTokens: s.inputTokens, cachedTokens: s.cachedTokens,
    outputTokens: s.outputTokens, graded: s.outcome === "passed" || s.outcome === "failed",
    ...(s.outcome && { capped: s.outcome === "capped" }),
    ...((s.outcome === "passed" || s.outcome === "failed") && { answerMatched: s.outcome === "passed" }),
  }, "input")
  const config = row("Recorded limits and load", {
    concurrency: c["Concurrency limit"], streaming: c.Streaming, warmupRequests: c["Warmup requests"],
    outputLimit: c["Output limit"], maxConcurrency: c["Max concurrency"], targetRequestsPerSecond: c["Target requests/s"],
    completedRequests: c["Completed requests"], failedRequests: c["Failed requests"], maxSequences: c.maxSequences,
    maxBatchedTokens: c.maxBatchedTokens, running: m.running, waiting: m.waiting, kvCachePct: m.kvCachePct,
  }, "engine")
  return { source: s.source, rows: [focus, workload, client, server].filter(measured), checks: [
    { id: "time_split", label: "Separate client startup and output delivery from server measurements", rows: [
      row("Timing coverage", { clientMeasured: measured(client), serverMeasured: measured(server),
        hasClientFirstToken: s.ttftMs != null, hasServerQueue: s.queueMs != null }, "stream"),
      row("Output delivery", {
        afterFirstTokenMs: s.ttftMs != null && s.elapsedMs != null && s.elapsedMs >= s.ttftMs ? s.elapsedMs - s.ttftMs : undefined,
        maxTextGapMs: s.maxTextGapMs, lastTextMs: s.lastTextMs, textChunks: s.textChunks,
      }, "stream"),
    ].filter(measured) },
    { id: "load_and_quality", label: "Check recorded load limits against request quality", rows: [config].filter(measured) },
  ].filter(check => check.rows.length > 0) }
}

// Operation paths can overlap. Keep precision and sparsity separate and only
// generate metric names from known paths, never raw profiler column names.
function tensorRows(label: string, flops: Record<string, number>) {
  const values: [string, number][] = []
  for (const src of ["Bf16", "Tf32", "Fp8", "Fp16", "Fp32", "Fp64"]) {
    for (const dst of ["Fp16", "Fp32", "Fp64"]) {
      for (const mode of ["", "Dense", "Sparse"]) {
        const key = "Tensor " + src.toUpperCase() + " → " + dst.toUpperCase() + (mode && " · " + mode.toLowerCase())
        if (Number.isFinite(flops[key])) values.push(["tensor" + src + "To" + dst + mode + "Ops", flops[key]])
      }
    }
  }
  const rows: Evidence[] = []
  for (let i = 0; i < values.length; i += 16) {
    rows.push(row(label + " - Tensor paths", Object.fromEntries(values.slice(i, i + 16)), "sm"))
  }
  return rows
}

// A separately imported CSV has no correlation ID tying it to the selected
// request. Keep these readings behind a check and retain that scope on each row.
export function flowEvidence(s: FlowSnapshot, node: NodeId, emitted: number, profile?: Kernel | null, layerIndex?: number): Investigation {
  const data = snapshotEvidence(s, node, emitted)
  if (s.trace && layerIndex != null && ["prefill", "decode", "layers"].includes(node)) {
    const token = Math.max(1, emitted)
    const values = s.trace.profile.layerUs![token - 1]?.[layerIndex]
    if (values) {
      const [totalUs, attentionUs, mlpUs] = values
      data.rows.push(row("Selected layer in separate profiled pass with hooks", {
        token, layer: layerIndex + 1, totalUs, attentionUs, mlpUs, kvCache: s.trace.profile.cache,
        sameTokensAsReference: s.trace.profile.sameTokens,
      }, "layers", token))
    }
  }
  if (!profile) return data
  const c = profile.counters
  const systems = profile.instances != null
  const scope = systems ? "Nsight Systems kernel totals" : "Nsight Compute launch"
  const label = scope + " (unmatched to request)"
  const rows = (systems ? [
    row(label, { launches: profile.instances, totalGpuNs: profile.durationNs }, "sm"),
  ] : [
    row(label, { durationNs: profile.durationNs, achievedOccupancyPct: profile.occupancy,
      smThroughputPctOfPeak: profile.sm, registersPerThread: c?.registers, threadsPerBlock: c?.threads,
      gridBlocks: c?.grid, staticSharedBytesPerBlock: c?.staticSharedBytes, dynamicSharedBytesPerBlock: c?.dynamicSharedBytes,
      fp32Flops: c?.flops.FP32, fp64Flops: c?.flops.FP64 }, "sm"),
    row(label + " - L1/TEX", { l1TexBytes: c?.memory["L1/TEX"].bytes, l1TexSectorHitPct: c?.memory["L1/TEX"].hit }, "l1"),
    row(label + " - L2", { l2Bytes: c?.memory.L2.bytes, l2SectorHitPct: c?.memory.L2.hit }, "l2"),
    row(label + " - DRAM", { dramThroughputPctOfPeak: profile.dram, dramBytes: c?.memory.DRAM.bytes,
      dramReadBytes: c?.dramReadBytes, dramWriteBytes: c?.dramWriteBytes }, "dram"),
    ...tensorRows(label, c?.flops ?? {}),
  ]).filter(measured)
  if (rows.length) data.checks.push({ id: "nsight_profile", label: "Inspect separate " + label, rows })
  return data
}

// The caller keeps both polls in a single monitor window keyed by device. Send only
// the explicit numeric fields below. Project declarations and host identifiers stay local.
export function designEvidence(current: Capture, reference: Capture | undefined, node: NodeId,
  emitted: number, profile?: Kernel | null, layerIndex?: number): Investigation {
  const data = flowEvidence(current.s, node, emitted, profile, layerIndex)
  if (current.s.source !== "live") return data
  const { config: c, gpu } = current.s
  const related = reference?.s.source === "live" && reference.s.framework === current.s.framework &&
    reference.s.gpu?.index === gpu?.index && reference.at !== current.at ? reference : undefined
  const runtime = row("Reported runtime settings and full-attention dimensions when available", {
    tensorParallel: c.tensorParallel, pipelineParallel: c.pipelineParallel, gpuMemoryFraction: c.gpuMemoryUtilization,
    chunkedPrefill: c.chunkedPrefill, prefixCaching: c.prefixCaching, enforceEager: c.enforceEager,
    maxSequences: c.maxSequences, maxBatchedTokens: c.maxBatchedTokens, maxModelLen: c.maxModelLen, blockSize: c.blockSize,
    layers: c.layers, queryHeads: c.queryHeads, kvHeads: c.kvHeads, headDim: c.headDim,
  }, "engine")
  if (measured(runtime)) data.rows.push(runtime)
  if (related) {
    const { gpu: g, metrics: m } = related.s
    const engine = row("Reference poll - independent service percentiles and load", {
      ttftP95Ms: m?.ttftP95Ms, tpotP95Ms: m?.tpotP95Ms, queueP95Ms: m?.queueP95Ms, itlP95Ms: m?.itlP95Ms,
      prefillP95Ms: m?.prefillP95Ms, decodeP95Ms: m?.decodeP95Ms, running: m?.running, waiting: m?.waiting,
      kvCachePct: m?.kvCachePct, batchSize: m?.batchSize, outputTokensPerSecond: m?.outputTokensPerSecond,
    })
    const device = row("Reference poll - GPU across all processes", {
      utilizationPct: g?.utilization, smOccupancyPct: g?.smOccupancy, smActivePct: g?.smActive, tensorActivePct: g?.tensorActive,
      dramActivePct: g?.dramActive, memoryBusyPct: g?.memoryBusy, usedMiB: g?.usedMemoryMiB, smClockMHz: g?.smClockMHz,
      powerWatts: g?.powerWatts, temperatureC: g?.temperatureC,
    })
    data.rows.push(...[engine, device].filter(measured))
  }
  const board = gpu?.architecture?.profile
  const traffic = (label: string, t: Capture["traffic"]) => row(label, {
    nvlinkTxGBs: t?.nvlinkTxGBs, nvlinkRxGBs: t?.nvlinkRxGBs, pcieTxGBs: t?.pcieTxGBs, pcieRxGBs: t?.pcieRxGBs,
  })
  const rows = [
    row("Published GPU specifications only", { units: board?.units, matrixUnits: board?.matrixUnits,
      l2MB: board?.l2MB, peakBandwidthGBs: board?.bandwidthGBs, boardPowerWatts: board?.powerW }),
    traffic("Selected device-wide transfers across all processes", current.traffic),
    traffic("Reference device-wide transfers across all processes", related?.traffic),
  ].filter(measured)
  if (rows.length) data.checks.push({ id: "device_limits", label: "Inspect published limits and available device-wide transfers", rows })
  return data
}
