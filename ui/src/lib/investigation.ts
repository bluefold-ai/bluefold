import type { ProjectModule } from "./project-overview"
import type { FlowSnapshot } from "./inference-flow-types"
import type { TrainingReport } from "../parts/training-workflow"
import type { MetricSeries } from "../parts/training-metrics"

export const trainingLabels: Record<string, string> = {
  learningRate: "Learning rate", batch: "Batch per device", loraR: "LoRA rank", loraAlpha: "LoRA alpha",
  maxSteps: "Max steps", epochs: "Epochs", maxLength: "Training context", evalEvery: "Evaluation interval",
  accumulation: "Gradient accumulation",
}

export function sources(modules: ProjectModule[] | undefined, domain: "training" | "inference",
  labels: string[], framework?: string | null, nearby: string[] = []) {
  return (modules ?? []).filter(m => !m.components.some(c => c.kind === "data" || c.label === "Training logs"))
    .map(m => {
      const stage = m.components.filter(c => c.kind === domain)
      const engine = stage.find(c => framework && c.label.toLowerCase() === framework.toLowerCase())
      const matches = m.events.filter(e => e.kind === "setting" && labels.includes(e.label))
      const event = matches[0] ?? m.events.find(e => e.kind === "flow")
      const local = nearby.includes(m.path)
      const recipe = domain === "training" && m.recipe
      const reasons = [local && "Beside log", engine?.label ?? stage[0]?.label,
        matches[0]?.label ?? (recipe ? "Recipe" : event?.label)]
      const rank = Number(local) * 32 + Number(!!engine) * 16 + Number(!!matches.length) * 8 +
        Number(!!stage.length) * 4 + Number(!!recipe) * 2 + Number(!!m.entry)
      return { path: m.path, line: event?.line, rank, reason: reasons.filter(Boolean).join(" · ") || m.language || "Project file" }
    }).sort((a, b) => b.rank - a.rank || a.path.localeCompare(b.path))
}

export const servingMeasures = {
  ttftP95Ms: "P95 first token (ms)", tpotP95Ms: "P95 time per token (ms)", itlP95Ms: "P95 token gap (ms)",
  queueP95Ms: "P95 queue (ms)", prefillP95Ms: "P95 prefill (ms)", decodeP95Ms: "P95 decode (ms)",
  outputTokensPerSecond: "Output tokens/s", requestMeanMs: "Mean request (ms)", inferencesPerSecond: "Inferences/s",
  powerWatts: "Board power (W)", usedMemoryMiB: "Device memory (MiB)",
}
export const measures = {
  ...servingMeasures,
  memoryGiB: "GPU memory (GiB)", loss: "Training loss", evalLoss: "Validation loss", reward: "Training reward",
  trainThroughput: "Training tokens/s", stepTime: "Step time (s)", peakMemory: "Peak memory (GiB)",
}
export type Measure = keyof typeof measures
export const knobs: Record<string, string> = {
  maxSequences: "Max sequences", maxBatchedTokens: "Batched tokens", maxPrefillTokens: "Prefill tokens",
  maxModelLen: "Context length", gpuMemoryUtilization: "GPU memory fraction", blockSize: "Block size",
  tensorParallel: "Tensor parallel", pipelineParallel: "Pipeline parallel",
}
export type Point = {
  at: number; value?: number | null; load?: number | null; preemptions?: number | null; failures?: number | null; failed?: boolean
  inputSize?: number; outputSize?: number; settings?: Record<string, number>
}
export type Stream = { key: Measure; points: Point[]; source?: string }
export type Change = { setting: string; before: number; after: number }
export type WindowCheck = {
  metric: Measure; source?: string; action: string; baseline: Point[]; start: number; startValue?: number | null; change?: Change
  mode?: "saved" | "now" | "setting"; settings?: Record<string, number>
}

export type VerificationPlan = WindowCheck & {
  id: string; at: string; goal: number; interval?: number; mode: "saved" | "now" | "setting"
}

const finite = (x: number | null | undefined): x is number => x != null && Number.isFinite(x)
const inferenceKeys = Object.keys(servingMeasures) as (keyof typeof servingMeasures)[]
export function singleChange(a: FlowSnapshot["config"], b: FlowSnapshot["config"]): Change | undefined {
  const changed = [...new Set([...Object.keys(a), ...Object.keys(b)])].filter(k => a[k] !== b[k])
  const setting = changed[0]
  const before = a[setting], after = b[setting]
  if (changed.length === 1 && typeof before === "number" && typeof after === "number" &&
    (Object.hasOwn(trainingLabels, setting) || Object.hasOwn(knobs, setting))) return { setting, before, after }
}
export function inferenceStreams(history: { at?: number; s: FlowSnapshot }[], stage: string): Stream[] {
  const prefer: Record<string, Measure> = { queue: "queueP95Ms", prefill: "ttftP95Ms", decode: "tpotP95Ms",
    links: "outputTokensPerSecond", kv: "usedMemoryMiB", power: "powerWatts" }
  const samples = history.flatMap(({ at, s }) => {
    if (at == null) return []
    const load = s.metrics?.requestsPerSecond
    // Counter rates are workload proxies, never individual request lengths.
    const size = (rate?: number | null) => finite(load) && load > 0 && finite(rate) ? rate / load : undefined
    const settings = Object.fromEntries(Object.entries(s.config ?? {}).filter(([k, v]) =>
      Object.hasOwn(knobs, k) && typeof v === "number")) as Record<string, number>
    const point = { at, load, settings, preemptions: s.metrics?.preemptionsPerSecond,
      failures: s.metrics?.failedPerSecond, failed: (s.metrics?.failedPerSecond ?? 0) > 0,
      inputSize: size(s.metrics?.inputTokensPerSecond), outputSize: size(s.metrics?.outputTokensPerSecond) }
    return [{ point, s }]
  })
  return inferenceKeys.map(key => ({ key, points: samples.map(({ point, s }) => ({
    ...point, value: key === "powerWatts" || key === "usedMemoryMiB" ? s.gpu?.[key] : s.metrics?.[key],
  })) })).filter(stream => stream.points.some(p => finite(p.value)))
    .sort((a, b) => Number(b.key === prefer[stage]) - Number(a.key === prefer[stage]))
}

export function trainingStreams(series: MetricSeries[]): Stream[] {
  const tags: Partial<Record<Measure, string[]>> = {
    evalLoss: ["eval_loss", "eval/loss", "validation/loss", "val/loss", "evalloss", "validation/val_loss", "eval_metrics/eval_loss", "val_loss"],
    loss: ["loss", "train/loss", "training/loss"], reward: ["reward", "train/reward"],
    trainThroughput: ["tokens_per_second", "train/tokens_per_second", "train_tokens_per_second"],
    memoryGiB: ["gpu/memory_gib"], stepTime: ["step_time", "train/step_time", "step_time_s"], peakMemory: ["perf/max_memory_allocated_gb"],
  }
  return Object.entries(tags).flatMap(([key, names]) => {
    const candidates = series.filter(m => names.includes(m.source.toLowerCase()))
    if (candidates.length !== 1) return []
    const m = candidates[0]
    return [{ key: key as Measure, source: m.source, points: (m.recent ?? m.points).map(([at, value]) => ({ at, value })) }]
  })
}

// Never skip over missing polls, reuse a step or move the baseline while waiting.
export function complete(points: Point[], interval?: number) {
  return points.length === 3 && points.every(({ at, value }, i) => finite(value) && finite(at) && (!i ||
    at > points[i - 1].at && (!interval || at - points[i - 1].at <= interval * 3000)))
}
export function stableSettings(points: Point[], settings = points[0]?.settings) {
  return !settings || points.every(p => p.settings && Object.keys(settings).length === Object.keys(p.settings).length &&
    Object.entries(settings).every(([key, value]) => p.settings?.[key] === value))
}

export function compareWindow(check: WindowCheck, streams: Stream[], interval?: number) {
  const points = streams.find(s => s.key === check.metric && s.source === check.source)?.points ?? []
  const change = check.change
  const target = change ? { ...check.settings, [change.setting]: change.after } : check.settings
  if (check.mode === "saved") return { saved: true }
  if (!complete(check.baseline, interval) || check.baseline[2].at > check.start) return { invalid: true }
  let active = points.findIndex(p => p.at === check.start)
  if (check.mode === "setting" && change) {
    // Drop the transition poll. Its rate interval may include the previous deployment.
    active = points.findIndex(p => p.at > check.start && p.settings?.[change.setting] === change.after)
    if (active < 0) return { waiting: true }
    if (!stableSettings([points[active]], target)) return { invalid: true, drift: true }
  } else if (active < 0 || points[active].value !== check.startValue) return { invalid: true }
  const after = points.slice(active + 1, active + 4)
  if (after.some((p, i) => !finite(p.value) || p.at <= points[active + i].at ||
    (interval && p.at - points[active + i].at > interval * 3000))) return { invalid: true }
  if (change && after.some(p => p.settings?.[change.setting] !== change.after)) return { invalid: true, drift: true }
  if (after.length < 3) return { count: after.length }
  const all = [...check.baseline, ...after]
  const counter = (key: "load" | "preemptions" | "inputSize" | "outputSize" | "failures") => {
    const values = all.map(p => p[key])
    return values.every(finite) ? values : undefined
  }
  return { record: {
    metric: check.metric, action: check.action, times: all.map(p => p.at),
    before: check.baseline.map(p => p.value), after: after.map(p => p.value),
    failed: after.some(p => p.failed), failures: counter("failures"), mismatch: !stableSettings(after, target),
    inputSize: counter("inputSize"), outputSize: counter("outputSize"), preemptions: counter("preemptions"), load: counter("load"),
    observed: change && after.map(p => p.settings?.[change.setting]),
    setting: change?.setting, values: change && [change.before, change.after],
  } }
}

// Match exact steps and source tags. Never compare independent minima or
// interpolate across checkpoints. External logs cannot prove dataset identity.
export function pairedTraining(base: TrainingReport, candidate: TrainingReport, action: string, metric?: Measure) {
  const from = trainingStreams(base.metricSeries ?? [])
  const to = trainingStreams(candidate.metricSeries ?? [])
  const pairs = from.flatMap(a => {
    const b = to.find(s => s.key === a.key && s.source === a.source)
    if (!b) return []
    const first = a.points.slice(-3), second = b.points.slice(-3)
    if (!complete(first) || !complete(second) || first.some((p, i) => second[i].at !== p.at)) return []
    return [{ key: a.key, first, second }]
  })
  const pair = metric ? pairs.find(p => p.key === metric) : pairs[0]
  if (!pair) return null
  const val = pairs.find(p => p.key === "evalLoss")
  const a = base.recipe, b = candidate.recipe
  const change = singleChange(a.settings, b.settings)
  const mismatch = a.framework !== b.framework || a.method !== b.method || a.tuning !== b.tuning ||
    (!change && [...new Set([...Object.keys(a.settings), ...Object.keys(b.settings)])].some(k => a.settings[k] !== b.settings[k]))
  return {
    paired: true, metric: pair.key, action, mismatch,
    before: pair.first.map(p => p.value), after: pair.second.map(p => p.value),
    times: [...pair.first, ...pair.second].map(p => p.at),
    validation: val && [val.first[2].value, val.second[2].value],
    setting: change?.setting, values: change && [change.before, change.after],
    failed: candidate.state === "failed" || candidate.findings.some(f => f.level === "critical"),
  }
}
