// Nsight Compute raw CSV contains one units row, then a row per profiled launch.
// Nsight Systems cuda_gpu_kern_sum uses units in the header and aggregates launches.
export const profileByteLimit = 16 * 1024 * 1024

export type Kernel = {
  counters?: Counters
  name: string
  durationNs: number | null
  occupancy: number | null
  sm: number | null
  dram: number | null
  instances: number | null
}

export type KernelProfile = { source: "compute" | "systems", kernels: Kernel[] }

function invalid(): never {
  throw new Error("Choose a complete Nsight Compute raw CSV or Nsight Systems cuda_gpu_kern_sum CSV.")
}

// Consume one record at a time so a wide raw export never becomes a matrix in memory.
function* records(text: string) {
  if (text.length > profileByteLimit || text.includes("\0")) invalid()
  let i = text.startsWith("\uFEFF") ? 1 : 0
  while (i < text.length) {
    const row: string[] = []
    for (;;) {
      if (row.length === 16384) invalid()
      const quoted = text[i] === '"'
      const start = quoted ? ++i : i
      while (i < text.length) {
        if (text[i] === '"') {
          if (!quoted || text[i + 1] !== '"') break
          i += 2
        } else if (!quoted && /[\r\n,]/.test(text[i])) break
        else i++
      }
      let cell = text.slice(start, i)
      if (quoted) {
        if (text[i++] !== '"') invalid()
        cell = cell.replaceAll('""', '"')
      }
      row.push(cell.trim())
      if (text[i] !== ",") break
      i++
    }
    if (i < text.length && !/[\r\n]/.test(text[i])) invalid()
    if (text[i] === "\r") i++
    if (text[i] === "\n") i++
    if (row.length > 1 || row[0]) yield row
  }
}

function measurement(raw: string | undefined) {
  if (!raw || /^(?:n\/a|na|-|--|not available)$/i.test(raw)) return null
  if (!/^(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(raw)) invalid()
  const value = Number(raw.replaceAll(",", ""))
  if (!Number.isFinite(value)) invalid()
  return value
}

function nanoseconds(unit: string) {
  switch (unit) {
    case "ns": case "nsecond": return 1
    case "us": case "µs": case "μs": case "usecond": return 1e3
    case "ms": case "msecond": return 1e6
    case "s": case "second": return 1e9
    default: throw new Error("Export the report with base units so kernel durations can be read.")
  }
}

export const boundaries = ["L1/TEX", "L2", "DRAM"] as const
export type Boundary = typeof boundaries[number]
type Memory = { bytes: number | null; hit: number | null }
type Counters = {
  memory: Record<Boundary, Memory>
  flops: Record<string, number>
  registers: number | null
  threads: number | null
  grid: number | null
  staticSharedBytes?: number | null
  dynamicSharedBytes?: number | null
  dramReadBytes?: number | null
  dramWriteBytes?: number | null
}

function finite(n: number) {
  return Number.isFinite(n) && n >= 0 ? n : null
}

// Base units only. Never count rates or infer FLOPs from SM or tensor activity.
// Keep operation families separate so a mixed-precision launch has no synthetic total.
function counterReader(header: string[], units: string[]) {
  let found = false
  type Reader = (row: string[]) => number | null
  const counter = (key: string, allowed: RegExp): Reader => {
    const index = header.indexOf(key)
    if (index < 0 || !allowed.test(units[index])) return () => null
    found = true
    return row => measurement(row[index])
  }
  const bytes = /^(?:byte|B|bytes)$/
  const traffic = (prefix: string) => {
    const total = counter(prefix + "bytes.sum", bytes)
    const sectors = counter(prefix + "sectors.sum", /^sectors?$/)
    const read = counter(prefix + "bytes_read.sum", bytes)
    const write = counter(prefix + "bytes_write.sum", bytes)
    function bytesAtLevel(row: string[], r = read(row), w = write(row)) {
      const all = total(row)
      if (all != null) return all
      const count = sectors(row)
      if (count != null) return finite(count * 32)
      return r != null && w != null ? finite(r + w) : null
    }
    return { bytesAtLevel, read, write }
  }
  const cache = (prefix: string) => {
    const { bytesAtLevel } = traffic(prefix + "__t_")
    const hit = counter(prefix + "__t_sector_hit_rate.pct", /^%$/)
    return (row: string[]) => {
      const value = hit(row)
      if (value != null && value > 100) invalid()
      return { bytes: bytesAtLevel(row), hit: value }
    }
  }
  const l1 = cache("l1tex"), l2 = cache("lts"), dram = traffic("dram__")
  const operations: [string, Reader][] = []
  for (const [label, prefix] of [["FP32", "f"], ["FP64", "d"]]) {
    for (const sm of ["smsp", "sm"]) {
      const ops = ["add", "mul", "fma"].map(op => counter(
        sm + "__sass_thread_inst_executed_op_" + prefix + op + "_pred_on.sum", /^(?:inst|instruction|thread_inst)$/))
      operations.push([label, row => {
        const [a, b, c] = ops.map(read => read(row))
        return a != null && b != null && c != null ? finite(a + b + 2 * c) : null
      }])
    }
  }
  for (const [index, name] of header.entries()) {
    const tensor = /^sm__ops_path_tensor_src_(bf16|tf32|fp(?:8|16|32|64))_dst_(fp(?:16|32|64))(?:_sparsity_(on|off))?\.sum$/.exec(name)
    if (!tensor || !/^(?:op|operation|flop)s?$/i.test(units[index])) continue
    const path = "Tensor " + tensor[1].toUpperCase() + " → " + tensor[2].toUpperCase()
    const mode = tensor[3] === "on" ? " · sparse" : tensor[3] === "off" ? " · dense" : ""
    found = true
    operations.push([path + mode, row => measurement(row[index])])
  }
  const registers = counter("launch__registers_per_thread", /^(?:register(?:\/thread)?|reg|)$/)
  const threads = counter("launch__block_size", /^(?:thread(?:\/block)?|)$/)
  const grid = counter("launch__grid_size", /^(?:block|)$/)
  const bytesPerBlock = /^(?:byte|bytes|B)\/block$/
  const sharedStatic = counter("launch__shared_mem_per_block_static", bytesPerBlock)
  const sharedDynamic = counter("launch__shared_mem_per_block_dynamic", bytesPerBlock)
  if (!found) return undefined
  return (row: string[]): Counters => {
    const flops: Record<string, number> = {}
    for (const [label, read] of operations) {
      const value = read(row)
      if (value != null) flops[label] ??= value
    }
    const dramReadBytes = dram.read(row), dramWriteBytes = dram.write(row)
    const dramBytes = dram.bytesAtLevel(row, dramReadBytes, dramWriteBytes)
    return { flops, registers: registers(row), threads: threads(row), grid: grid(row),
      staticSharedBytes: sharedStatic(row), dynamicSharedBytes: sharedDynamic(row), dramReadBytes, dramWriteBytes,
      memory: { "L1/TEX": l1(row), L2: l2(row), DRAM: { bytes: dramBytes, hit: null } } }
  }
}

export function bandwidth(kernel: Kernel, level: Boundary) {
  const bytes = kernel.counters?.memory[level].bytes
  return bytes != null && kernel.durationNs ? finite(bytes / kernel.durationNs) : null
}

export function roofline(kernel: Kernel, level: Boundary, path: string, peakTF: number, peakGB: number) {
  const bytes = kernel.counters?.memory[level].bytes
  const ops = kernel.counters?.flops[path]
  if (!kernel.durationNs || !bytes || !ops) return null
  const intensity = ops / bytes
  const achieved = ops / kernel.durationNs / 1000
  const positive = (v: number) => Number.isFinite(v) && v > 0
  if (![intensity, achieved].every(positive)) return null
  const point = { intensity, achieved }
  const ridge = peakTF * 1000 / peakGB
  const roof = Math.min(peakTF, intensity * peakGB / 1000)
  const fraction = achieved / roof
  if (![peakTF, peakGB, ridge, roof, fraction].every(positive)) return { ...point, limit: null }
  return { ...point, limit: { ridge, roof, fraction, peakTF, peakGB } }
}

export function parseNsight(text: string): KernelProfile {
  const csv = records(text)
  const header = csv.next().value
  if (!header || new Set(header).size !== header.length) invalid()
  const col = (name: string) => header.indexOf(name)
  const compute = col("Kernel Name") >= 0
  const name = col(compute ? "Kernel Name" : "Name")
  const instances = col("Instances")
  const duration = compute ? col("gpu__time_duration.sum") : col("Total Time (ns)")
  const occupancy = col("sm__warps_active.avg.pct_of_peak_sustained_active")
  const sm = col("sm__throughput.avg.pct_of_peak_sustained_elapsed")
  const dram = col("dram__throughput.avg.pct_of_peak_sustained_elapsed")

  let counters: ReturnType<typeof counterReader>
  let scale = 1
  if (compute) {
    const units = csv.next().value
    if (!units || units.length !== header.length || units[name]) invalid()
    counters = counterReader(header, units)
    if (duration >= 0) scale = nanoseconds(units[duration])
    for (const index of [occupancy, sm, dram]) {
      if (index >= 0 && units[index] !== "%") invalid()
    }
  } else if (name < 0 || duration < 0 || instances < 0 || col("Time (%)") < 0 || col("Category") >= 0) invalid()

  const kernels: Kernel[] = []
  for (const row of csv) {
    if (kernels.length >= 100000) throw new Error("Export a smaller capture with up to 100,000 rows.")
    if (row.length !== header.length || !row[name] || row[name].length > 16384) invalid()
    const time = measurement(row[duration])
    const item: Kernel = {
      name: row[name], durationNs: time === null ? null : time * scale,
      occupancy: compute ? measurement(row[occupancy]) : null,
      sm: compute ? measurement(row[sm]) : null,
      dram: compute ? measurement(row[dram]) : null,
      instances: compute ? null : measurement(row[instances]),
    }
    if (counters) item.counters = counters(row)
    if (item.durationNs !== null && !Number.isFinite(item.durationNs)) invalid()
    if (!compute && (time === null || !item.instances || !Number.isSafeInteger(item.instances))) invalid()
    if (item.occupancy !== null && item.occupancy > 100) invalid()
    kernels.push(item)
  }
  if (!kernels.some(k => k.durationNs !== null || k.occupancy !== null || k.sm !== null || k.dram !== null ||
    k.counters && (k.counters.staticSharedBytes != null || k.counters.dynamicSharedBytes != null ||
      k.counters.dramReadBytes != null || k.counters.dramWriteBytes != null ||
      Object.keys(k.counters.flops).length || Object.values(k.counters.memory).some(m => m.bytes != null || m.hit != null)))) {
    throw new Error("No kernel measurements found. Include duration, achieved occupancy, SM or DRAM throughput.")
  }
  return { source: compute ? "compute" : "systems", kernels }
}
