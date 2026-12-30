import { useLayoutEffect, useState } from "react"
import { Check, RotateCcw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { fmt } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { parseTrace, tracePairs, type TraceReport } from "@/lib/inference-trace"
import { medianDuration, traceSnapshot } from "@/lib/inference-trace-flow"
import recording from "@/lib/modal-t4-sample.json"
import { FlowPicker } from "./inference-flow-benchmark"
import { LocalReport } from "./inference-flow-import"

const example = parseTrace(recording)
type Change = (s: FlowSnapshot | null) => void

function read(text: string) {
  let data
  try { data = JSON.parse(text) }
  catch { throw new Error("Choose a single GPU trace JSON file from modal_flow.py.") }
  const report = parseTrace(data)
  return { size: 1, note: "Imported trace · Local only", option: () => "", pick: () => report }
}

function Comparison({ report, onChange }: { report: TraceReport; onChange: Change }) {
  const lengths = [...new Set(report.trials.map(t => t.inputTokens))].sort((a, b) => b - a)
  const [length, setLength] = useState(lengths[0])
  const [cached, setCached] = useState(true)
  const [index, setIndex] = useState(0)
  const { on, off, onProfile, offProfile } = tracePairs(report, length)
  const trial = (cached ? on : off)[index]
  const paired = (cached ? off : on)[index]
  const profile = cached ? onProfile : offProfile
  const matches = [...on, ...off].every(t => t.sameTokens)
  const baseline = medianDuration(off)
  const candidate = medianDuration(on)
  useLayoutEffect(() => {
    onChange(traceSnapshot({ report, trial, paired, profile }, report === example))
    return () => onChange(null)
  }, [onChange, report, trial, paired, profile])

  return <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2 text-xs tabular-nums">
    <FlowPicker label="Prompt length" value={String(length)} options={lengths.map(n => [String(n), fmt(n) + " input tokens"])}
      change={next => { setIndex(0); setLength(Number(next)) }} />
    <FlowPicker label="Timed trial" value={String(index)} options={on.map((t, i) => [String(i), "Trial " + t.trial])}
      change={next => setIndex(Number(next))} />
    <span className="text-muted-foreground">Median of {on.length} trials</span>
    <SegmentedControl aria-label="KV cache mode" className="h-auto flex-wrap" value={cached ? "on" : "off"}
      onValueChange={value => setCached(value === "on")}>
      <SegmentedControlItem value="off" className="h-7 text-xs">KV off · {fmt(baseline, " ms")}</SegmentedControlItem>
      <SegmentedControlItem value="on" className="h-7 text-xs">KV on · {fmt(candidate, " ms")}</SegmentedControlItem>
    </SegmentedControl>
    {matches ? <>
      <strong className="font-semibold">{candidate < baseline ? fmt(baseline / candidate, "×") + " speedup with KV"
        : candidate > baseline ? fmt((candidate / baseline - 1) * 100, "%") + " slower with KV" : "Same median time"}</strong>
      <span className="inline-flex items-center gap-1"><Check className="size-3.5 text-success" />{trial.forwardMs.length} token IDs matched</span>
    </> : <span className="text-destructive" role="status">Output changed in at least one trial. Review quality before comparing speed.</span>}
  </div>
}

export default function TraceSource({ onChange }: { onChange: Change }) {
  const [report, setReport] = useState<TraceReport | null>(example)
  return <>
    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
      <LocalReport name="GPU trace JSON" label="" accept=".json" limit={2 * 1024 * 1024}
        hint={report === example ? "Recorded on Modal · Explore offline or open a local modal_flow.py capture up to 2 MiB."
          : "Open a local modal_flow.py capture up to 2 MiB."}
        parse={read} onChange={setReport} />
      {!report && <Button size="xs" variant="outline" onClick={() => setReport(example)}><RotateCcw />Show T4 recording</Button>}
    </div>
    {report && <Comparison report={report} onChange={onChange} />}
  </>
}
