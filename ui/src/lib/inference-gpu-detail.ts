import type { Kernel } from "./nsight"
import type { TraceSelection } from "./inference-trace-flow"

export type GpuNode = "dram" | "l1" | "l2" | "sm"

const dramPeak = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
export const captureMetrics = {
  dram: ["dram__bytes_read.sum", "dram__bytes_write.sum", dramPeak],
  l1: ["l1tex__t_sectors.sum", "l1tex__t_sector_hit_rate.pct"],
  l2: ["lts__t_sectors.sum", "lts__t_sector_hit_rate.pct"],
  sm: ["sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__warps_active.avg.pct_of_peak_sustained_active",
    dramPeak, "launch__block_size", "launch__grid_size", "launch__registers_per_thread"],
}

// The two timed trials have the same prompt, output length and trial number.
// The separate layer profile has extra instrumentation and a different peak.
export function traceMemory({ report, trial, paired }: TraceSelection) {
  const [on, off] = trial.cache ? [trial, paired] : [paired, trial]
  return {
    delta: on.peakBytes - off.peakBytes,
    runs: [on, off].map(t => ({
      label: t.cache ? "KV on" : "KV off",
      peak: t.peakBytes,
      pct: t.peakBytes / report.memoryBytes * 100,
      lastKV: t.kvBytes.at(-1),
    })),
  }
}

function perNs(amount: number, duration: number | null) {
  return duration && duration > 0 && Number.isFinite(amount / duration) ? amount / duration : null
}

export function dramTraffic(k: Kernel) {
  const read = k.counters?.dramReadBytes, write = k.counters?.dramWriteBytes
  // A separate total counter may have different coverage. Never infer a missing direction.
  const total = read != null && write != null ? read + write : null
  const direction = (bytes: number | null | undefined) => bytes == null ? null : {
    bytes, gbPerSecond: perNs(bytes, k.durationNs),
    share: total && Number.isFinite(total) ? bytes / total * 100 : null,
  }
  return { read: direction(read), write: direction(write) }
}

export function cacheLookups(k: Kernel, id: "l1" | "l2") {
  const c = k.counters?.memory[id === "l1" ? "L1/TEX" : "L2"]
  if (c?.hit == null || c.bytes === 0) return null
  // A measured hit rate can be rounded. Even with a sector count both outcomes are estimates.
  const count = c.bytes == null ? null : c.bytes / 32
  const hits = count != null && Number.isSafeInteger(count) ? Math.round(count * (c.hit / 100)) : null
  return { hits, misses: count != null && hits != null ? count - hits : null, hitPct: c.hit }
}

export function launchWork(k: Kernel) {
  const { grid, threads, flops } = k.counters ?? {}
  const perBlock = threads && Number.isSafeInteger(threads) ? Math.ceil(threads / 32) : null
  const warps = grid && perBlock && Number.isSafeInteger(grid) && Number.isSafeInteger(grid * perBlock)
    ? { blocks: grid, perBlock, total: grid * perBlock } : null
  return {
    warps,
    paths: Object.entries(flops ?? {}).flatMap(([name, ops]) => {
      const rate = perNs(ops, k.durationNs)
      return rate == null ? [] : [{ name, tflops: rate / 1000 }]
    }),
  }
}
