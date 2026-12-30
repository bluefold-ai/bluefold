import { useState } from "react"
import { ChevronDown, Paperclip } from "lucide-react"
import { useCall, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { at } from "@/route"
import { ProblemNote } from "./state"
import type { Workspace } from "./workspaces"

export type Source = { source: "training" | "inference"; run: string; label: string }
type Recent = { id: string; title: string; subtitle: string; status: string }
export const trainingExample: Source = { source: "training", run: "example", label: "LoRA example" }
export const inferenceExample: Source = { source: "inference", run: "example", label: "Inference example" }

export function sourceLink({ source, run }: Source) {
  return source === "inference" ? at("benchmark", run) :
    run === "example" ? at("watch", "example", "sft") : at("runs", run)
}

export function useHomeSources(project: string | null, runs: Run[] | undefined, open: boolean) {
  const { data, problem } = useCall<Recent[]>(open && project ? "recent_benchmarks" : null, { project })
  const training = (open ? runs : undefined)?.slice().reverse().map(r => ({
    source: "training" as const, run: r.run, label: r.run + " · " + r.state,
  })) ?? []
  const benchmarks = data?.filter(entry => entry.subtitle.endsWith(" · done") && entry.status !== "stale")
    .map(b => ({ source: "inference" as const, run: b.id, label: b.title + " · " + b.id.slice(-6) }))
  return { training, benchmarks, problem }
}

export function AttachRun({ workspace, project, runs, source, choose, disabled }: {
  workspace: Workspace; project: string | null; runs?: Run[]; source?: Source; choose: (s?: Source) => void; disabled: boolean
}) {
  const [open, show] = useState(false)
  const { training: savedRuns, benchmarks, problem } = useHomeSources(project, runs, open)
  function item(s: Source) {
    return <DropdownMenuItem key={s.source + s.run} onSelect={() => choose(s)}>
      <span className="truncate" title={s.label}>{s.label}</span>
    </DropdownMenuItem>
  }
  const training = project && <>
    <DropdownMenuLabel>Training runs</DropdownMenuLabel>
    {savedRuns.length ? savedRuns.map(item)
      : <DropdownMenuItem disabled>No training runs</DropdownMenuItem>}
  </>
  const inference = project && <>
    <DropdownMenuLabel>Recent benchmarks</DropdownMenuLabel>
    {problem ? <ProblemNote problem={problem} /> : benchmarks?.length ?
      benchmarks.map(item) :
      <DropdownMenuItem disabled>{benchmarks ? "No completed benchmarks" : "Loading…"}</DropdownMenuItem>}
  </>
  const inferenceFirst = workspace === "inference"
  return <DropdownMenu open={open} onOpenChange={show}>
    <DropdownMenuTrigger asChild>
      <Button type="button" size="sm" variant="ghost" className="min-w-0 max-w-full px-1.5 font-normal"
        disabled={disabled} aria-label="Choose context" title={source?.label ?? "Choose a training run or a benchmark"}>
        <Paperclip /><span className="hidden @sm:inline">Add context</span><ChevronDown className="size-3" />
      </Button>
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" className="w-72 max-w-[calc(100vw-2rem)]">
      <DropdownMenuItem onSelect={() => choose()}>Question only</DropdownMenuItem>
      {inferenceFirst ? inference : training}
      {inferenceFirst ? training : inference}
      <DropdownMenuLabel>Simulated examples</DropdownMenuLabel>
      {(inferenceFirst ? [inferenceExample, trainingExample] : [trainingExample, inferenceExample]).map(item)}
    </DropdownMenuContent>
  </DropdownMenu>
}

type Training = {
  simulated: boolean
  metrics: { key: string; label: string; first: number; last: number; best: number | null; bestStep: number | null }[]
  comparisons?: { baselineSteps: number; steps: number; total: number; after: number; regressed: number }[]
  practice: { practice?: { matches?: number; rows?: number } }
  signals: string[]
}
export type Sweep = {
  simulated: boolean; cases: number; repeats: number
  rows: { endpoint: string; concurrency: number; passed: number; lost: number; recommended: boolean; p95Ms: number | null; goodputPerSecond: number | null }[]
}
export type Evidence = Training | Sweep
const show = (n?: number | null) => n == null ? "—" : n.toLocaleString("en", { maximumSignificantDigits: 4 })

function Grid({ headings, rows }: { headings: string[]; rows: string[][] }) {
  return <div className="min-w-0 overflow-auto">
    <table className="w-full text-left text-xs tabular-nums">
      <thead><tr>{headings.map(label => <th key={label} className="border-b py-1.5 pr-3 font-medium text-muted-foreground">{label}</th>)}</tr></thead>
      <tbody>{rows.map((row, i) => <tr key={i}>{row.map((v, j) =>
        <td key={j} className="border-b border-border/60 py-1.5 pr-3">{v}</td>)}</tr>)}</tbody>
    </table>
  </div>
}

export function TrainingHighlights({ data }: { data: Evidence }) {
  if (!("metrics" in data)) return null
  const validation = data.metrics.find(m => m.key === "evalLoss")
  if (!data.comparisons && !validation) return null
  return <div className="grid min-w-0 gap-1">
    {validation?.bestStep != null && <p className="text-xs font-medium tabular-nums">
      Validation loss · Best {show(validation.best)} at step {validation.bestStep} · Last {show(validation.last)}
    </p>}
    {!!data.comparisons?.length && <>
      <h3 className="text-xs font-medium text-muted-foreground">Simulated practice results · Compared with {data.comparisons[0].baselineSteps} steps</h3>
      <Grid headings={["Trial", "Practice matches", "New errors"]} rows={data.comparisons.map(t =>
        [t.steps + " steps", t.after + " / " + t.total, String(t.regressed)])} />
    </>}
  </div>
}

export function Measurements({ data }: { data: Evidence }) {
  if (!("metrics" in data)) return <Grid headings={["Endpoint · Load", "Passed", "Lost", "P95 (ms)", "Goodput / s"]}
    rows={data.rows.map(r => [
      (r.recommended ? "✓ " : "") + r.endpoint + " · " + r.concurrency, r.passed + "/" + data.cases * data.repeats,
      String(r.lost), show(r.p95Ms), show(r.goodputPerSecond),
    ])} />
  const score = data.practice.practice
  return <div className="grid min-w-0 gap-2">
    {!!data.metrics.length && <Grid headings={["Metric", "First", "Last", "Best · Step"]} rows={data.metrics.map(m =>
      [m.label, show(m.first), show(m.last), m.bestStep == null ? "—" : show(m.best) + " · " + m.bestStep])} />}
    {score?.matches != null && <p>Practice matches · {score.matches} / {score.rows}</p>}
    {!!data.signals.length && <p className="text-xs text-muted-foreground">{data.signals.map(s => s.replaceAll("_", " ")).join(" · ")}</p>}
  </div>
}
