import { useMemo, useState } from "react"
import { ChevronRight } from "lucide-react"
import { chunkPeaks, fmt } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { stageBreakdown, type StageId } from "@/lib/inference-stage-detail"
import { distribution } from "@/lib/vllm"

const titles = {
  input: "Prompt reuse", queue: "Admission pressure", prefill: "First output timing",
  decode: "Token cadence", stream: "Stream intervals",
}

function GapInspector({ gaps }: { gaps: number[] }) {
  // Sort only ordinary-sized series, once when the inspector opens. Bins and
  // selection always refer to the original order, including zero-length gaps.
  const { bins, peak, stats } = useMemo(() => {
    const bins = chunkPeaks(gaps, 9)
    const peak = bins.reduce((a, b) => a.ms >= b.ms ? a : b)
    return { bins, peak, stats: gaps.length <= 100_000 ? distribution(gaps) : null }
  }, [gaps])
  const [choice, select] = useState<number>()
  const index = choice && choice <= gaps.length ? choice : peak.index
  const reading = "Gap " + fmt(index) + " of " + fmt(gaps.length) + " · " + fmt(gaps[index - 1], " ms")
  return <div className="grid min-w-0 gap-1.5 tabular-nums">
    <strong aria-live="polite">{reading}</strong>
    <div className="flex h-12 items-stretch border-b">
      {bins.map(bin => <button key={bin.index} type="button" aria-label={"Inspect gap " + bin.index}
        title={"Gap " + fmt(bin.index) + " · " + fmt(bin.ms, " ms")} aria-pressed={index === bin.index}
        onClick={() => select(bin.index)}
        className="focus-ring flex min-w-0 flex-1 cursor-pointer items-end px-px hover:bg-muted">
        <span className={"min-h-px flex-1 rounded-t-xs bg-action-ink" + (index === bin.index ? "" : " opacity-40")}
          style={{ height: (peak.ms ? 100 * bin.ms / peak.ms : 0) + "%" }} />
      </button>)}
    </div>
    {gaps.length > 1 && <input type="range" className="focus-ring min-w-0 w-full accent-action-ink"
      aria-label="Stream gap" aria-valuetext={reading} min={1} max={gaps.length} value={index}
      onChange={e => select(e.currentTarget.valueAsNumber)} />}
    {stats && gaps.length > 1 && <p>P50 {fmt(stats.p50, " ms")} · P95 {fmt(stats.p95, " ms")}</p>}
    <p className="text-muted-foreground">{bins.length < gaps.length
      ? "Select a bar to jump to its largest gap. Use the slider for every interval."
      : "Each gap separates two stream events. One event can carry multiple tokens."}</p>
  </div>
}

type Props = { id: StageId; s: FlowSnapshot }

function Breakdown({ id, s }: Props) {
  if (id === "stream" && s.source !== "live" && s.gapsMs?.length)
    return <GapInspector key={s.label} gaps={s.gapsMs} />
  const { rows, unit, note } = stageBreakdown(id, s)
  const measured = rows.filter((row): row is [string, number] =>
    row[1] != null && Number.isFinite(row[1]) && row[1] >= 0)
  const scale = unit === "%" ? 100 : Math.max(0, ...measured.map(([, value]) => value))
  return <div className="grid gap-2 tabular-nums">
    {measured.map(([name, value]) => <div className="grid gap-1" key={name}>
      <span>{name} · {fmt(value, unit)}</span>
      {(unit === "%" || measured.length > 1) && <div className="h-1.5 overflow-hidden rounded-xs bg-muted" aria-hidden>
        <div className="h-full bg-action-ink" style={{ width: (scale ? 100 * value / scale : 0) + "%" }} />
      </div>}
    </div>)}
    <p className="text-muted-foreground">{note}</p>
  </div>
}

export function StageDrilldown({ id, s }: Props) {
  const [open, toggle] = useState(false)
  return <div className="grid min-w-0 gap-2 border-t pt-2">
    <button type="button" className="focus-ring flex min-h-6 cursor-pointer items-center justify-between gap-1 text-left font-medium text-action-ink hover:underline"
      aria-expanded={open} onClick={() => toggle(!open)}>
      {titles[id]}<ChevronRight aria-hidden className={"size-3.5 shrink-0" + (open ? " rotate-90" : "")} />
    </button>
    {open && <Breakdown id={id} s={s} />}
  </div>
}
