import { useMemo, useState } from "react"
import { ChevronDown, ChevronRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { fmt } from "@/lib/inference-flow"
import { operatorBreakdown, type KernelCapture, type KernelLaunch } from "@/lib/inference-kernels"
import { time } from "./inference-kernel-launches"

const phases = ["prefill", "decode"] as const
const pageSize = 24

export function Operations({ capture, inspect }: {
  capture: KernelCapture; inspect: (launch: KernelLaunch) => void
}) {
  const [open, toggle] = useState(false)
  const [start, move] = useState(0)
  const { rows, totals, decodeSteps } = useMemo(() => operatorBreakdown(capture), [capture])
  const end = Math.min(start + pageSize, rows.length)
  const Icon = open ? ChevronDown : ChevronRight
  return <section className="grid min-w-0 grid-cols-1 gap-2 border-y py-2" aria-label="Operator comparison">
    <button className="flex flex-wrap items-center gap-x-4 gap-y-1 text-left focus-ring" aria-label="Compare operators" aria-expanded={open} onClick={() => toggle(!open)}>
      <strong className="flex items-center gap-1.5 text-action-ink"><Icon className="size-3.5" />Compare operators</strong>
      <span>Prefill · {rows.some(row => row.prefill) ? time(totals.prefill) : "—"}</span>
      <span>Decode · {decodeSteps ? time(totals.decode) + " across " + fmt(decodeSteps) + (decodeSteps === 1 ? " step" : " steps") : "—"}</span>
      <span className="ml-auto text-muted-foreground">GPU sums across recorded layers</span>
    </button>
    {open && <>
      <p className="text-muted-foreground">Each bar shows the share of kernel time in that phase. Select a cell to inspect its slowest launch.</p>
      <div className="kernel-operations">
        <div className="kernel-operation-head">
          <strong>Module · operator</strong>
          <strong className="text-action-ink">Prefill</strong>
          <strong className="text-success">Decode</strong>
        </div>
        {rows.slice(start, end).map(item => <div key={item.module + " " + item.op}>
          <span className="truncate" title={item.module + " · " + item.op}>{item.module} · {item.op}</span>
          {phases.map(phase => {
            const group = item[phase]
            if (!group) return <span className="text-muted-foreground" key={phase}>—</span>
            const share = totals[phase] ? 100 * group.totalNs / totals[phase] : 0
            const launch = group.slowest
            const title = phase + " · " + item.module + " · " + item.op
            return <button key={phase} className="focus-ring" data-phase={phase} aria-label={"Inspect " + title}
              title={title + " · Slowest " + time(launch[7]) + " · Token " + launch[0] + (launch[1] ? " · Layer " + launch[1] : " · Outside blocks")}
              onClick={() => { toggle(false); inspect(launch) }}>
              <span style={{ width: share + "%" }} aria-hidden />
              <span>{time(group.totalNs)}</span>
              <span className="text-muted-foreground">{fmt(group.count)} launches</span>
              <strong>{totals[phase] ? fmt(share, "%") : "—"}</strong>
            </button>
          })}
        </div>)}
      </div>
      {rows.length > pageSize && <div className="flex flex-wrap items-center gap-2">
        <Button size="xs" variant="outline" disabled={!start} onClick={() => move(start - pageSize)}>Previous operators</Button>
        {start + 1}–{end} / {rows.length}
        <Button size="xs" variant="outline" disabled={end === rows.length} onClick={() => move(end)}>Next operators</Button>
      </div>}
    </>}
  </section>
}
