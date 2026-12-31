import { useState } from "react"
import { ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { EditExperiment } from "./code-launch"
import { CopyButton } from "@/components/ui/copy-button"
import { SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"

const labels: Record<string, string> = {
  SYS: "PCIe through the system interconnect across NUMA nodes",
  NODE: "PCIe across host bridges in one NUMA node",
  PHB: "PCIe through a host bridge",
  PXB: "PCIe across several switches",
  PIX: "PCIe through one switch",
}
const pathName = (path: string) => labels[path] ?? "NVLink path · " + path.slice(2) + " bonded links"
const format = (n: number | null) => n == null ? "—" : n > 0 && n < .01 ? "<0.01" :
  n.toLocaleString("en-US", { maximumFractionDigits: 2 })

type Traffic = {
  index: string; nvlinkTxGBs: number | null; nvlinkRxGBs: number | null; pcieTxGBs: number | null; pcieRxGBs: number | null
}
export type TpPlan = {
  current: number; candidate: number; group: string[]; weakest: string | null
  experiment: string; verification: string
}
export type Topology = {
  indices: string[]; matrix: string[][] | null; sampledAt: number; traffic: Traffic[]; note: string | null
  trend: { link: string; txBefore: number; txAfter: number; msBefore: number; msAfter: number } | null
  plan: TpPlan | null
}

export function placement(plan: TpPlan) {
  return "Test TP " + plan.current + " → " + plan.candidate + " · Candidate GPU " + plan.group.join(", ") +
    (plan.weakest ? " · Weakest path " + plan.weakest : "")
}

export function GpuPathMatrix({ matrix, ids, active }: { matrix: string[][]; ids: string[]; active?: string }) {
  const [selected, set] = useState<[number, number]>()
  const start = Math.max(0, ids.indexOf(active ?? ""))
  const [row, col] = selected ?? [start, start === 0 ? 1 : 0]
  const path = matrix[row][col]
  return <div className="grid min-w-0 content-start gap-2">
    <h3 className="font-medium">GPU paths</h3>
    <div className="max-h-64 overflow-auto">
      <table aria-label="GPU paths" className="w-full border-separate border-spacing-1 text-center tabular-nums">
        <thead><tr className="text-muted-foreground">
          <th className="sticky top-0 bg-background font-normal" scope="col">GPU</th>
          {ids.map(id => <th className="sticky top-0 bg-background font-normal" key={id} scope="col">{id}</th>)}
        </tr></thead>
        <tbody>{matrix.map((r, i) => <tr key={ids[i]}>
          <th scope="row" className="sticky left-0 bg-background px-1 font-normal text-muted-foreground">{ids[i]}</th>
          {r.map((via, j) => <td key={ids[j]}>{i === j ? <span className="text-muted-foreground">·</span> :
            <button type="button" aria-label={"GPU " + ids[i] + " to GPU " + ids[j] + " via " + via}
              aria-pressed={i === row && j === col} onClick={() => set([i, j])}
              className={cn("w-full min-w-11 rounded border border-transparent px-1.5 py-1.5 hover:border-muted-foreground focus-ring",
                via.startsWith("NV") ? "bg-chart-primary-fill text-chart-4" : "bg-muted",
                i === row && j === col && "border-chart-4")}>{via}</button>}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    <p>GPU {ids[row]} ↔ {ids[col]} · {path} · {pathName(path)}</p>
    <p className="text-muted-foreground">The path shows connectivity. Check a collective trace for the actual transfer route and time.</p>
  </div>
}

function Transfers({ traffic, dcgm }: { traffic: Traffic[]; dcgm: boolean }) {
  const hasData = traffic.some(r => [r.nvlinkTxGBs, r.nvlinkRxGBs, r.pcieTxGBs, r.pcieRxGBs].some(v => v != null))
  return <div className="grid min-w-0 content-start gap-2">
    <h3 className="font-medium">Communication · GB/s</h3>
    {hasData ? <>
      <div className="max-h-64 overflow-auto">
        <table aria-label="Communication rates" className="w-full text-right tabular-nums">
          <thead className="text-muted-foreground"><tr className="[&>th]:bg-background [&>th]:sticky [&>th]:top-0 [&>th]:font-normal">
            <th scope="col" className="text-left">GPU</th>
            {["NVLink TX", "NVLink RX", "PCIe TX", "PCIe RX"].map(label =>
              <th scope="col" className="px-2 whitespace-nowrap" key={label}>{label}</th>)}
          </tr></thead>
          <tbody>{traffic.map(row => <tr key={row.index} className="border-t border-border/70">
            <th scope="row" className="py-2 text-left font-normal">{row.index}</th>
            {[row.nvlinkTxGBs, row.nvlinkRxGBs, row.pcieTxGBs, row.pcieRxGBs].map((v, i) =>
              <td key={i} className="px-2">{format(v)}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
      <p className="text-muted-foreground">Device-wide transmit and receive rates include other jobs. A dash means no usable reading. These counters cannot identify individual peers or NCCL operations.</p>
    </> : <p className="text-muted-foreground">{dcgm ? "No matching transfer rates. Check the physical GPU UUIDs and enable the DCGM NVLink and PCIe profiling fields." :
      "Enable DCGM profiling on a new connection for per-device NVLink and PCIe transfer rates."}</p>}
  </div>
}

export function GpuTopology({ data, active, dcgm, compare }: {
  data: Topology; active?: string; dcgm: boolean; compare?: (plan: TpPlan) => void
}) {
  const { indices, matrix, plan, trend } = data
  return <section aria-label="GPU topology" className="@container/fabric grid min-w-0 gap-3 border-t border-border pt-4 text-xs leading-5">
    <SectionHeader title="GPU topology" description={"Host inventory · " + indices.length + " visible · Matrix checked " +
      new Date(data.sampledAt).toLocaleTimeString("en-GB")} />
    <div className="grid min-w-0 gap-4 @3xl/fabric:grid-cols-2">
      {matrix && <GpuPathMatrix key={indices.join(",")} matrix={matrix} ids={indices} active={active} />}
      <Transfers traffic={data.traffic} dcgm={dcgm} />
    </div>
    {trend && <div className="grid gap-1 border-l-2 border-warning pl-3">
      <h3 className="font-medium">Investigate communication during decode</h3>
      <p>{trend.link} TX across visible GPUs rose from {format(trend.txBefore)} to {format(trend.txAfter)} GB/s as per-token P95 rose from {format(trend.msBefore)} to {format(trend.msAfter)} ms.</p>
      <p className="text-muted-foreground">Medians of three polls each. Check sequence lengths, scheduler load and overlapping work before attributing the change to collectives.</p>
    </div>}
    {data.note && <p className="text-muted-foreground">{data.note}</p>}
    {plan && <div className="grid min-w-0 gap-1.5 border-t border-border pt-3">
      <h3 className="text-sm font-medium">Tensor parallel experiment</h3>
      <p className="font-medium">{placement(plan)}</p>
      <p>{plan.experiment} Confirm local rank mapping, model divisibility, memory headroom and a single pipeline stage.</p>
      <p className="text-muted-foreground">{plan.verification} Placement is a topology estimate. Verify the actual launch settings on both endpoints.</p>
      <div className="flex flex-wrap items-center gap-2">
        {compare && <Button size="sm" onClick={() => compare(plan)}>Compare TP endpoints <ArrowRight /></Button>}
        <EditExperiment label="Edit launch config" experiment={{ workspace: "inference", name: "Tensor parallel experiment",
          instruction: ["Propose a separate candidate launch configuration for this tensor parallel test. Preserve the baseline.",
            placement(plan), plan.experiment, "Check model divisibility, rank mapping and VRAM before running.", plan.verification].join("\n") }} />
        <CopyButton label="Copy tensor parallel plan" value={[placement(plan), plan.experiment, plan.verification].join("\n")} />
      </div>
    </div>}
  </section>
}
