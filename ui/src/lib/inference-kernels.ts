// The compact Kineto export stores shared launch metadata once. Keep the
// recorded token, module and CUDA correlation instead of inferring from time.
export const kernelByteLimit = 16 * 1024 * 1024

export type KernelSpec = {
  name: string
  api?: string
  op: string
  shapes: number[][]
  grid: [number, number, number]
  block: [number, number, number]
  registers: number | null
  sharedBytes: number | null
  occupancy: number | null
  device: number
}

export type KernelLaunch = [
  step: number, layer: number, module: string, specIndex: number, stream: number,
  correlation: number, startNs: number, durationNs: number, cpuLaunchNs: number | null, cpuDurationNs: number | null,
]

export type KernelCapture = {
  format: "yoomi.kineto.v1"
  project: string
  model: string
  revision: string
  torch: string
  cuda: string
  gpu: string
  framework: string
  attention: string
  layers: number
  inputTokens: number
  outputTokens: number
  cache: boolean
  sameTokens: boolean
  specs: KernelSpec[]
  launches: KernelLaunch[]
  unmapped: number
}

const formatError = "Choose a compact Kineto capture in yoomi.kineto.v1 format."
const specError = "Check the kernel names, tensor shapes and CUDA launch dimensions."
const launchError = "Check each launch’s token, layer, kernel index, stream, correlation and nanosecond timings."

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}

function record(value: unknown, keys: string) {
  check(value && typeof value === "object" && !Array.isArray(value), formatError)
  const fields = keys.split(" ")
  check(Object.keys(value).length === fields.length && fields.every(k => Object.hasOwn(value, k)), formatError)
  return value as Record<string, unknown>
}

function int(value: unknown, max = Number.MAX_SAFE_INTEGER, min = 0): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max
}

function text(value: unknown, pattern: RegExp, max = 160) {
  return typeof value === "string" && value.length <= max && pattern.test(value)
}

function checkSpec(input: unknown) {
  const hasApi = input != null && typeof input === "object" && Object.hasOwn(input, "api")
  const s = record(input, "name op shapes grid block registers sharedBytes occupancy device" + (hasApi ? " api" : ""))
  check(!hasApi || text(s.api, /^(?:cu[A-Za-z0-9_]+|other)$/, 96), specError)
  check(text(s.name, /^[!-~][ -~]*$/, 32768) && text(s.op, /^[\w.:+-]+$/, 512), specError)
  check(Array.isArray(s.shapes) && s.shapes.length <= 128, specError)
  for (const shape of s.shapes) {
    check(Array.isArray(shape) && shape.length <= 64, specError)
    for (const dim of shape) check(int(dim), specError)
  }
  const { grid, block } = s
  check(Array.isArray(grid) && grid.length === 3 && int(grid[0], 2 ** 31 - 1, 1) &&
    int(grid[1], 65535, 1) && int(grid[2], 65535, 1) && int(grid[0] * grid[1] * grid[2]), specError)
  check(Array.isArray(block) && block.length === 3 && int(block[0], 1024, 1) &&
    int(block[1], 1024, 1) && int(block[2], 64, 1) && block[0] * block[1] * block[2] <= 1024, specError)
  check(int(s.device, 1023) && (s.registers === null || int(s.registers, 1024)) &&
    (s.sharedBytes === null || int(s.sharedBytes, 2 ** 24)) &&
    (s.occupancy === null || typeof s.occupancy === "number" && s.occupancy >= 0 && s.occupancy <= 100), specError)
}

export function parseKernelCapture(input: unknown): KernelCapture {
  const c = record(input, "format project model revision torch cuda gpu framework attention layers inputTokens outputTokens cache sameTokens specs launches unmapped")
  check(c.format === "yoomi.kineto.v1" && text(c.project, /^[\w ./+()-]+$/) &&
    text(c.model, /^[\w.-]+(?:\/[\w.-]+)?$/) && text(c.revision, /^[a-f0-9]{40}$/i) &&
    text(c.gpu, /^[\w .()+-]+$/) && text(c.attention, /^[\w.-]+$/) && text(c.framework, /^[\w .()+-]+$/) &&
    [c.torch, c.cuda].every(v => text(v, /^\d[\w.+-]*$/)), formatError)
  check(typeof c.cache === "boolean" && typeof c.sameTokens === "boolean" &&
    int(c.layers, 1024, 1) && int(c.inputTokens, 2 ** 24, 1) && int(c.outputTokens, 16384, 1) &&
    int(c.unmapped), formatError)
  check(Array.isArray(c.launches) && c.launches.length > 0 && c.launches.length <= 160000,
    "Choose a capture with 1–160,000 mapped CUDA launches.")
  check(Array.isArray(c.specs) && c.specs.length > 0 && c.specs.length <= 160000, specError)
  for (const spec of c.specs) checkSpec(spec)

  let totalNs = 0
  for (const row of c.launches) {
    check(Array.isArray(row) && row.length === 10, launchError)
    const [step, layer, module, spec, stream, correlation, start, duration, cpuStart, cpuDuration] = row
    check(int(step, c.outputTokens, 1) && int(layer, c.layers) && text(module, /^[\w.:-]+$/) &&
      int(spec, c.specs.length - 1) && int(stream) && int(correlation), launchError)
    check(int(start) && int(duration) && int(start + duration) &&
      ((cpuStart === null && cpuDuration === null) || int(cpuStart) && int(cpuDuration) && int(cpuStart + cpuDuration)), launchError)
    totalNs += duration
    check(int(totalNs), launchError)
  }
  return c as KernelCapture
}

export type KernelStats = {
  launches: KernelLaunch[]
  totalNs: number
  activeNs: number
  startNs: number
  endNs: number
}

function empty(): KernelStats {
  return { launches: [], totalNs: 0, activeNs: 0, startNs: 0, endNs: 0 }
}

// Each bucket receives launches in GPU start order. Add only the part beyond
// the previous right edge, so nested or concurrent streams count just once.
function append(stats: KernelStats, row: KernelLaunch) {
  const start = row[6], duration = row[7], end = start + duration
  if (!stats.launches.length) stats.startNs = start
  stats.launches.push(row)
  stats.totalNs += duration
  stats.activeNs += Math.max(0, end - Math.max(start, stats.endNs))
  stats.endNs = Math.max(stats.endNs, end)
}

export function kernelStats(launches: readonly KernelLaunch[]) {
  const stats = empty()
  for (const row of [...launches].sort((a, b) => a[6] - b[6])) append(stats, row)
  return stats
}

export function indexKernels(capture: KernelCapture) {
  const all = kernelStats(capture.launches)
  const steps = new Map<number, KernelStats & { layers: Map<number, KernelStats> }>()
  for (const row of all.launches) {
    const [token, layer] = row
    let step = steps.get(token)
    if (!step) {
      step = { ...empty(), layers: new Map() }
      steps.set(token, step)
    }
    append(step, row)
    let block = step.layers.get(layer)
    if (!block) {
      block = empty()
      step.layers.set(layer, block)
    }
    append(block, row)
  }
  return { all, steps }
}

export function kernelTotals(launches: readonly KernelLaunch[]) {
  const totals = new Map<number, { specIndex: number; count: number; totalNs: number; maxNs: number }>()
  for (const row of launches) {
    const specIndex = row[3], duration = row[7]
    const item = totals.get(specIndex) ?? { specIndex, count: 0, totalNs: 0, maxNs: 0 }
    item.count++
    item.totalNs += duration
    item.maxNs = Math.max(item.maxNs, duration)
    totals.set(specIndex, item)
  }
  return [...totals.values()].sort((a, b) => b.totalNs - a.totalNs || a.specIndex - b.specIndex)
}

type PhaseGroup = { count: number; totalNs: number; slowest: KernelLaunch }
type Operation = { module: string; op: string; prefill?: PhaseGroup; decode?: PhaseGroup }

// One operator can launch different kernels for prefill and decode. Compare
// shares of each phase's GPU sum, never the sum against request latency.
export function operatorBreakdown(capture: KernelCapture) {
  const groups = new Map<string, Operation>()
  const totals = { prefill: 0, decode: 0 }
  const steps = new Set<number>()
  for (const row of capture.launches) {
    const [token, , module, index] = row
    const op = capture.specs[index].op
    const key = module + " " + op
    const item: Operation = groups.get(key) ?? { module, op }
    const phase = token === 1 ? "prefill" : "decode"
    const group = item[phase] ??= { count: 0, totalNs: 0, slowest: row }
    group.count++
    group.totalNs += row[7]
    if (group.slowest[7] < row[7]) group.slowest = row
    totals[phase] += row[7]
    groups.set(key, item)
    if (token > 1) steps.add(token)
  }
  const share = (item: Operation) => Math.max(
    (item.prefill?.totalNs ?? 0) / (totals.prefill || 1),
    (item.decode?.totalNs ?? 0) / (totals.decode || 1),
  )
  const rows = [...groups.values()].sort((a, b) => share(b) - share(a))
  return { totals, rows, decodeSteps: steps.size }
}
