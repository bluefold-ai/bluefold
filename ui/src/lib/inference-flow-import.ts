import type { FlowSnapshot } from "./inference-flow-types"
import type { KernelProfile, Kernel } from "./nsight"
import type { VllmResult } from "./vllm"

// Only prepare the visible options and one snapshot, even for 100,000 requests or launches.
export type FlowChoices<T> = {
  size: number
  note: string
  option: (rank: number) => string
  pick: (rank: number) => T
}

const measurement = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 4 })
function duration(ms: number) {
  if (ms >= 1000) return measurement.format(ms / 1000) + " s"
  if (ms >= 1 || !ms) return measurement.format(ms) + " ms"
  return measurement.format(ms * 1000) + " µs"
}

export function requestChoices(report: VllmResult): FlowChoices<FlowSnapshot> {
  const rows = [...report.rows].sort((a, b) => b.elapsed - a.elapsed)
  const { traffic } = report
  const config: FlowSnapshot["config"] = {
    "Benchmark client": "vllm bench serve",
    "Duration (s)": report.duration,
    "Completed requests": rows.length,
    "Failed requests": report.failed,
  }
  if (traffic?.maxConcurrency != null) config["Max concurrency"] = traffic.maxConcurrency
  if (traffic?.requestRate != null) config["Target requests/s"] = traffic.requestRate === "inf" ? "Unlimited" : traffic.requestRate
  if (traffic?.burstiness != null) config.Burstiness = traffic.burstiness

  return {
    size: rows.length,
    note: rows.length.toLocaleString("en-US") + " completed · " + report.failed + " failed · Longest first",
    option(rank) {
      const row = rows[rank]
      return "Request #" + row.index + " · " + duration(row.elapsed) + " · " + row.input + " in / " + row.output + " out"
    },
    pick(rank) {
      const row = rows[rank]
      const gapsMs = report.gapsMs?.[row.index]
      return {
        source: "vllm", label: "Request #" + row.index,
        scope: "vLLM client report · Serving framework unverified", config,
        inputTokens: row.input, outputTokens: row.output,
        elapsedMs: row.elapsed, ttftMs: row.ttft, tpotMs: row.tpot,
        clientQueueMs: row.clientQueue, queueMs: row.serverQueue, serverTtftMs: row.serverTtft,
        gapsMs, maxTextGapMs: gapsMs?.reduce((peak, gap) => Math.max(peak, gap)),
      }
    },
  }
}

export function kernelChoices(profile: KernelProfile): FlowChoices<Kernel> {
  const { kernels, source } = profile
  const order = kernels.map((_, i) => i).sort((a, b) => (kernels[b].durationNs ?? -1) - (kernels[a].durationNs ?? -1))
  return {
    size: order.length,
    note: (source === "compute" ? "Compute · Single launch" : "Systems · Kernel total") + " · Independent of request timing",
    option(rank) {
      const index = order[rank]
      const { name, durationNs, instances } = kernels[index]
      const time = durationNs == null ? "" : duration(durationNs / 1e6) + " · "
      const launches = instances == null ? "" : instances + "× · "
      return "#" + (index + 1) + " · " + time + launches + (name.length > 100 ? name.slice(0, 100) + "…" : name)
    },
    pick: rank => kernels[order[rank]],
  }
}
