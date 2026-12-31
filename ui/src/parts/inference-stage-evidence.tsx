import { fmt, kernelSignal, kvEstimate, size } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { pathsFor, type Axis, type Capture, type Path } from "@/lib/inference-paths"
import { bandwidth, parseNsight, type Kernel } from "@/lib/nsight"
import { exampleCsv } from "@/lib/nsight-example"
import { LayerMap, type Cell } from "./inference-layer-map"

const [decode, prefill] = parseNsight(exampleCsv).kernels
export const exampleKernel = (path: Path) => path.id === "prefill" ? prefill : path.id === "decode" ? decode : null

// Keep simulated kernel counters and trace capacities out of live poll series.
export function stagePaths(point: Capture, hasProfile: boolean) {
  const { s } = point
  const routes = pathsFor(point)
  const { report, trial } = s.trace ?? {}
  const device = report?.device
  for (const path of routes) {
    if (s.source === "example") {
      const k = hasProfile ? null : exampleKernel(path)
      const kv = kvEstimate(s.layout, s.inputTokens, s.outputTokens ?? 0)
      if (k && path.id === "decode") path.hardware = [
        ["DRAM bandwidth", bandwidth(k, "DRAM"), " GB/s"], ["L2 hits", k.counters?.memory.L2.hit, "%"],
        ["L1/TEX hits", k.counters?.memory["L1/TEX"].hit, "%"], ["DRAM reads", (k.counters?.dramReadBytes ?? 0) / 1e6, " MB"],
        ["DRAM writes", (k.counters?.dramWriteBytes ?? 0) / 1e6, " MB"],
      ]
      if (k && path.id === "prefill") path.hardware = [
        ["SM throughput", k.sm, "% peak"], ["Blocks", k.counters?.grid, ""], ["Threads / block", k.counters?.threads, ""],
        ["Registers / thread", k.counters?.registers, ""], ["Shared / block", (k.counters?.dynamicSharedBytes ?? 0) / 1024, " KiB dynamic"],
      ]
      if (kv && path.id === "kv") path.hardware = [
        ["Est. KV / sequence", kv.payload / 2 ** 20, " MiB"], ["Blocks / sequence", kv.blocks, ""],
        ["Est. reserved", kv.reserved / 2 ** 20, " MiB"], ["Per token", kv.perToken / 1024, " KiB"],
      ]
    }
    if (report && trial) {
      const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
      const stats: Partial<Record<Path["id"], Axis[]>> = {
        queue: [["Input transfer", trial.transferMs, " ms"], ["Tokenization", trial.tokenizeMs, " ms"]],
        prefill: [["SM count", report.sms, ""], ["Threads / SM", device?.threadsPerSM, ""], ["Registers / SM", device?.registersPerSM, ""],
          ["Shared / SM", device ? device.sharedBytesPerSM / 1024 : null, " KiB"]],
        kv: [["Final KV payload", trial.kvBytes.at(-1)! / 2 ** 20, " MiB"], ["Peak allocation", trial.peakBytes / 2 ** 20, " MiB"],
          ["Device memory", report.memoryBytes / 2 ** 30, " GiB"]],
        decode: [["L2 capacity", device ? device.l2Bytes / 2 ** 20 : null, " MiB"], ["SM count", report.sms, ""],
          ["Warp size", device?.warpSize, ""], ["Forward mean", mean(trial.forwardMs.slice(1)), " ms"]],
      }
      if (stats[path.id]) path.hardware = stats[path.id]!
      if (path.id === "power") path.software.unshift(["Host rate", 1000 * trial.arrivalsMs.length / trial.elapsedMs, " tok/s"])
      if (path.id === "kv") path.software.unshift(["KV heads", report.kvHeads, ""])
    }
  }
  return routes
}

export function ResourceBars({ rows }: { rows: [string, string, number][] }) {
  return <div className="cd-bars">{rows.map(([label, value, portion]) =>
    <div key={label}><span>{label}</span><div aria-hidden="true"><i style={{ width: Math.max(0, Math.min(100, portion * 100)) + "%" }} /></div>
      <b>{value}</b></div>)}</div>
}

export function TraceEvidence({ s, path, cursor, move }: {
  s: FlowSnapshot; path: Path; cursor?: Cell; move: (cell: Cell) => void
}) {
  if (!s.trace) return null
  const { report, trial, profile, paired } = s.trace
  const first = path.id === "prefill"
  const active = first ? profile.layerUs?.slice(0, 1) : profile.layerUs?.slice(1)
  const top = active?.[0]?.map((_, i) => {
    const mean = (k: number) => active.reduce((sum, token) => sum + token[i][k], 0) / active.length
    return { i, total: mean(0), attn: mean(1), mlp: mean(2) }
  }).sort((a, b) => b.total - a.total).slice(0, 3)
  const [on, off] = trial.cache ? [trial, paired] : [paired, trial]
  const max = Math.max(on.elapsedMs, off.elapsedMs)
  return <>
    {top && (first || path.id === "decode") && <LayerMap key={path.id} trace={s.trace} prefill={first} cursor={cursor} move={move}/>}
    <h4>Timed pair · {trial.inputTokens} prompt tokens · {trial.arrivalsMs.length} generated</h4>
    <ResourceBars rows={[on, off].map(t => [t.cache ? "KV on" : "KV off", fmt(t.elapsedMs, " ms"), t.elapsedMs / max])}/>
    <p>{trial.sameTokens && paired.sameTokens ?
      "Both outputs matched reference tokens. Host time changed by " + fmt((on.elapsedMs / off.elapsedMs - 1) * 100, "%") + " with KV enabled in this pair." :
      "Reference tokens differ. Resolve output differences first."} Peak allocation changed from {size(off.peakBytes)} to {size(on.peakBytes)}.</p>
    {top && (first || path.id === "decode") && <>
      <h4>Slowest layers · {first ? "prefill" : "decode mean"}</h4>
      <table className="cd-table"><thead><tr><th>Layer</th><th>Block</th><th>Attention</th><th>MLP</th></tr></thead><tbody>
        {top.map(r => <tr key={r.i}><th scope="row">{r.i + 1}</th><td>{fmt(r.total)}</td><td>{fmt(r.attn)}</td><td>{fmt(r.mlp)}</td></tr>)}
      </tbody></table>
      <p className="cd-muted">µs per pass. Separate instrumented trial. Block timing includes child operations.
        {!profile.sameTokens && " Profiled tokens differed from reference."}</p>
    </>}
    <p className="cd-muted">{report.gpu} · CUDA {report.cuda} · {report.attention} · {report.layers} layers · {report.kvHeads} KV heads · {report.headDim} dimensions</p>
  </>
}

export function KernelBrief({ kernel, example }: { kernel: Kernel; example: boolean }) {
  const rows = [["SM throughput", kernel.sm], ["DRAM throughput", kernel.dram], ["Occupancy", kernel.occupancy]] as const
  return <div className="cd-kernel">
    <h4>{example ? "Simulated launch" : "Separate profile"} · <code>{kernel.name}</code></h4>
    {kernel.instances != null ? <p>{fmt(kernel.instances)} launches · {fmt(kernel.durationNs != null ? kernel.durationNs / 1e6 : null, " ms")} total. Use a Compute capture for per-launch counters.</p> : <>
      <p>{fmt(kernel.durationNs != null ? kernel.durationNs / 1000 : null, " µs")} · Throughput relative to each resource’s peak</p>
      <ResourceBars rows={rows.flatMap(([name, value]) => value == null ? [] : [[name, fmt(value, "%"), value / 100]])}/>
      <p>{kernelSignal(kernel)}</p>
    </>}
  </div>
}
