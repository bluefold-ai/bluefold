import { useState, type ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import { CopyButton } from "@/components/ui/copy-button"
import { fmt, size } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { cacheLookups, captureMetrics, dramTraffic, launchWork, traceMemory, type GpuNode } from "@/lib/inference-gpu-detail"
import type { TraceSelection } from "@/lib/inference-trace-flow"
import type { Kernel } from "@/lib/nsight"

type Metric = [label: string, pct: number | null | undefined, detail: ReactNode]

function Chart({ title, rows, initial }: { title: string; rows: Metric[]; initial?: string }) {
  const [selected, select] = useState(initial)
  const visible = rows.filter((row): row is [string, number, ReactNode] => row[1] != null)
  const active = visible.find(([name]) => name === selected) ?? visible[0]
  if (!active) return null
  return <div role="group" aria-label={title} className="grid gap-1 tabular-nums">
    <strong className="font-medium">{title}</strong>
    {visible.map(([label, pct]) => <button type="button" key={label} aria-pressed={label === active[0]}
      onClick={() => select(label)}
      className="group grid cursor-pointer gap-1 rounded-md px-2 py-1.5 text-left hover:bg-control-hover aria-pressed:bg-chart-primary-fill aria-pressed:text-action-ink focus-ring">
      <span className="flex items-center justify-between gap-1">{label} · {fmt(pct, "%")}
        <ChevronRight aria-hidden="true" className="size-3.5 shrink-0 group-aria-pressed:rotate-90" /></span>
      <span aria-hidden="true" className="h-1.5 overflow-hidden rounded-sm bg-muted">
        <span className="block h-full bg-chart-4" style={{ width: Math.min(100, pct) + "%" }} />
      </span>
    </button>)}
    <div aria-live="polite" className="mt-1 text-muted-foreground">{active[2]}</div>
  </div>
}

function Traffic({ kernel }: { kernel: Kernel }) {
  const { read, write } = dramTraffic(kernel)
  function rate(name: string, direction: typeof read) {
    if (!direction) return null
    return <p>{name} bandwidth · {direction.gbPerSecond == null ? "Needs a positive launch duration" :
      <><strong className="font-medium text-foreground">{fmt(direction.gbPerSecond, " GB/s")}</strong>
        <br />{fmt(direction.bytes, " B")} ÷ {fmt(kernel.durationNs, " ns")}</>}</p>
  }
  if (read?.share == null || write?.share == null) return <div className="grid gap-1">
    <p>{read?.bytes === 0 && write?.bytes === 0 ? "Zero bytes read or written in this launch." : "The traffic split needs both read and write counts and a positive total."}</p>
    {rate("Read", read)}{rate("Write", write)}
  </div>
  return <Chart title="Share of read and write bytes" rows={[
    ["Reads", read.share, <>{rate("Read", read)}<p>Check whether nearby threads can reuse weights or KV data.</p></>],
    ["Writes", write.share, <>{rate("Write", write)}<p>Check whether fusing operators could avoid writing temporary results.</p></>],
  ]} />
}

function Cache({ id, kernel }: { id: "l1" | "l2"; kernel: Kernel }) {
  const lookups = cacheLookups(kernel, id)
  if (!lookups) return <p>Collect the sector hit rate for a launch with cache traffic.</p>
  const estimate = (count: number | null, outcome: string) => count == null
    ? <p>Collect sector counts to estimate how many sectors {outcome}.</p>
    : <p className="font-medium text-foreground">≈ {fmt(count)} sectors {outcome}</p>
  return <Chart title="32-byte sector lookups" initial="Misses" rows={[
    ["Hits", lookups.hitPct, <>{estimate(lookups.hits, "hit")}<p>These lookups found data in {id === "l1" ? "L1/TEX" : "L2"}. Check the lookup count too. A higher hit rate can still mean more misses.</p></>],
    ["Misses", 100 - lookups.hitPct, <>{estimate(lookups.misses, "missed")}<p>{id === "l1"
      ? "Compare L2 traffic for the same launch. Some accesses bypass L1."
      : "Misses can go to device, host or peer memory. Check DRAM reads separately."}</p></>],
  ]} />
}

function Compute({ kernel }: { kernel: Kernel }) {
  const { warps, paths } = launchWork(kernel)
  const chart = kernel.sm != null || kernel.dram != null || kernel.occupancy != null
  return <>
    {chart ? <Chart title="Launch activity" rows={[
      ["SM throughput", kernel.sm, "Busiest SM pipeline relative to sustained peak. Check instruction mix before tuning a specific operation."],
      ["DRAM throughput", kernel.dram, "Memory throughput relative to sustained peak. Compare read and write bytes at device memory."],
      ["Occupancy", kernel.occupancy, "Average active warps relative to capacity during active cycles. Inspect register and shared memory pressure before increasing the block size."],
    ]} /> : <p>Collect SM throughput and occupancy to compare execution with warp residency.</p>}
    {warps && <p>{fmt(warps.total)} warps launched · {fmt(warps.blocks)} blocks × {fmt(warps.perBlock)} warps</p>}
    {paths.length > 0 && <details>
      <summary className="cursor-pointer text-action-ink focus-ring">Throughput by operation</summary>
      {paths.map(({ name, tflops }) => <p key={name}>{name} · {fmt(tflops, " TFLOP/s")}</p>)}
      <p className="text-muted-foreground">Each path uses the full launch duration.</p>
    </details>}
  </>
}

function TraceMemory({ trace }: { trace: TraceSelection }) {
  const { delta, runs } = traceMemory(trace)
  return <>
    <Chart key={String(trace.trial.cache)} title="Peak allocation / GPU capacity" initial={trace.trial.cache ? "KV on" : "KV off"}
      rows={runs.map(run => [run.label, run.pct, <>
        <p>Peak tensors · {fmt(run.peak / 2 ** 20, " MiB")}</p>
        <p>Final KV cache · {size(run.lastKV)}</p>
      </>])} />
    <p>{delta === 0 ? "Both trials had the same peak." :
      <>With KV caching, peak allocation was {size(Math.abs(delta))} {delta > 0 ? "higher" : "lower"}.</>} Peaks include temporary tensors and can occur before the last token.</p>
  </>
}

function Device({ id, gpu }: { id: GpuNode; gpu: FlowSnapshot["gpu"] }) {
  if (gpu && id === "sm" && [gpu.smActive, gpu.smOccupancy, gpu.tensorActive, gpu.utilization].some(n => n != null))
    return <Chart title="Device activity" rows={[
      ["SM active", gpu.smActive, "Fraction of cycles with at least one active warp. Check occupancy to see how many warps were resident."],
      ["SM occupancy", gpu.smOccupancy, "Resident warps relative to the maximum across the sample. Other workloads can contribute."],
      ["Tensor active", gpu.tensorActive, "Fraction of cycles using Tensor Cores. Operation counts require a kernel capture."],
      ["GPU utilization", gpu.utilization, "Share of the sample with a kernel running. Even a small kernel can keep this high."],
    ]} />
  if (gpu && id === "dram") {
    const { usedMemoryMiB: used, totalMemoryMiB: total, dramActive, memoryBusy } = gpu
    const occupied = used != null && total && total >= used ? used / total * 100 : null
    if (occupied != null || dramActive != null || memoryBusy != null)
      return <Chart title="Device memory activity" rows={[
        ["Capacity used", occupied, total != null && used != null && <>{fmt(total - used, " MiB")} outside reported usage. Reservations can limit new allocations.</>],
        ["DRAM active", dramActive, "Share of cycles with memory traffic. Read and write volumes require a kernel capture."],
        ["Memory busy", memoryBusy, "Share of the sample with device memory reads or writes. The byte rate can vary."],
      ]} />
  }
  return <p>Import a kernel capture to see {id === "sm" ? "SM activity" : id === "dram" ? "read and write traffic" : "cache hits and misses"}.</p>
}

function Capture({ id }: { id: GpuNode }) {
  const metrics = ["gpu__time_duration.sum", ...captureMetrics[id]].join(",")
  return <details className="min-w-0">
    <summary className="cursor-pointer text-action-ink focus-ring">Counters to collect</summary>
    <p className="mt-1">On the GPU host, check support with <code>ncu --query-metrics</code>. Profile the target launch with these options.</p>
    <div className="my-1 flex items-start gap-1">
      <code className="min-w-0 flex-1 whitespace-normal [overflow-wrap:anywhere]">--metrics {metrics}</code>
      <CopyButton value={"--metrics " + metrics} label="Copy Nsight Compute options" />
    </div>
    <p>Export raw CSV with base units and open it in the flow.</p>
  </details>
}

export function GpuDrilldown({ id, s, kernel, simulated }: {
  id: GpuNode; s: FlowSnapshot; kernel: Kernel | null; simulated: boolean
}) {
  const source = simulated ? "Simulated" : kernel ? kernel.instances != null ? "Nsight Systems summary" : "Independent Nsight Compute launch"
    : s.trace && id === "dram" ? "PyTorch · trial " + s.trace.trial.trial
    : s.gpu && (id === "dram" || id === "sm") ? "Device sample" : null
  return <section key={id + source} aria-label="GPU breakdown" className="grid min-w-0 gap-2 border-t pt-3 [overflow-wrap:anywhere]">
    {source && <p className="text-muted-foreground">{source}</p>}
    {simulated && !kernel ? <p>Step forward to prefill or decode to inspect an example kernel.</p>
      : !kernel && s.trace && id === "dram" ? <TraceMemory trace={s.trace} />
      : !kernel ? <Device id={id} gpu={s.gpu} /> : kernel.instances != null
      ? <p>{fmt(kernel.durationNs == null ? null : kernel.durationNs / kernel.instances, " ns")} per launch on average. The summary has no per-launch counters.</p>
      : id === "dram" ? <Traffic kernel={kernel} />
      : id === "sm" ? <Compute kernel={kernel} />
      : <Cache id={id} kernel={kernel} />}
    <Capture id={id} />
  </section>
}
