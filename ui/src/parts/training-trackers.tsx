import { useState } from "react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { count } from "@/lib/words"
import { EvidenceNote } from "./evidence-note"
import { LinesChart, short } from "./lines"
import { ProblemNote } from "./state"

type Reading = { label: string; unit: string; phase: string }
type Metric = Reading & { key: string; identity: string; source: string; count: number; lastStep: number; last: number; points: [number, number][] }
type History = {
  format: string; axis: string; runs: {id: string; name: string}[]; focus: string; metrics: Metric[]
  checkpoints: (Reading & {step: number; model: string; dataset: string | null; value: number})[]
}

const select = "min-w-0 max-w-full rounded-md border bg-background px-2 py-1.5 focus-ring"
const title = (metric: Reading) => (metric.phase === "train" ? "Train" : "Validation") + " · " + metric.label + (metric.unit ? " (" + metric.unit + ")" : "")

function Source({ name, history, update }: { name: string; history?: History; update: (value?: History) => void }) {
  const [local, setLocal] = useState(false)
  const [value, setValue] = useState("")
  const action = useAction()
  function reset(text: string) {
    update(); setValue(text); action.clear()
  }
  function read(run?: string) {
    if (!value.trim() || action.going) return
    update()
    void action.run(async () => update(await call<History>("training_tracker", local ? {local_run: value.trim()} : {path: value.trim(), run})))
  }
  return <form aria-label={name} className="grid min-w-0 content-start gap-2 rounded-md border p-3" onSubmit={e => {e.preventDefault(); read(history?.focus)}}>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="text-xm font-medium">{name}</h3>
      <select className={select} aria-label={name + " source"} disabled={action.going} value={local ? "local" : "file"}
        onChange={e => {setLocal(e.target.value === "local"); reset("")}}>
        <option value="file">Local export</option><option value="local">Local MLflow API</option>
      </select>
    </div>
    {local && <p>Read this run and its metric history from http://127.0.0.1:5000. Confirm this is your MLflow server. Loopomi sends the run ID and metric keys without credentials.</p>}
    <Input aria-label={name + (local ? " run ID" : " file")} autoComplete="off" spellCheck={false}
      placeholder={local ? "MLflow run ID" : "~/mlflow.db or ~/history.csv"} value={value} disabled={action.going} onChange={e => reset(e.target.value)} />
    <div className="flex flex-wrap gap-2">
      <Button type="submit" size="sm" disabled={action.going || !value.trim()}>{local ? "Read local run" : "Open history"}</Button>
      {value && <Button type="button" size="sm" variant="ghost" disabled={action.going} onClick={() => reset("")}>Clear</Button>}
    </div>
    {action.going && <p role="status">Reading history…</p>}
    <ProblemNote problem={action.problem} />
    {history && <>
      <select aria-label={name + " run"} className={select} disabled={history.runs.length === 1} value={history.focus} onChange={e => read(e.target.value)}>
        {history.runs.map(run => <option key={run.id} value={run.id}>{run.name}{history.format === "MLflow SQLite" && " · " + run.id}</option>)}
      </select>
      <p>{history.format} · Axis {history.axis} · {count(history.metrics.length, "metric")}</p>
      {!history.metrics.length && <p>No supported numeric training history in this run.</p>}
      {history.checkpoints.length > 0 && <details>
        <summary className="w-fit cursor-pointer focus-ring">{count(history.checkpoints.length, "model-linked reading")}</summary>
        <p className="py-1 text-muted-foreground">Short fingerprints identify logged models and dataset versions. A missing digest means the dataset version is unknown.</p>
        <ul className="max-h-48 divide-y overflow-auto [overflow-wrap:anywhere]">
          {history.checkpoints.map((c, i) => <li key={i} className="py-1">Model {c.model} · Data {c.dataset ?? "unknown"}<br />
            Step {c.step} · {title(c)} · {short(c.value)}</li>)}
        </ul>
      </details>}
    </>}
  </form>
}

function Comparison({ base, candidate }: { base: History; candidate?: History }) {
  const [key, setKey] = useState("")
  const current = base.metrics.find(m => m.key === key) ?? base.metrics[0]
  const matches = candidate?.metrics.filter(m => m.identity === current.identity && m.unit === current.unit) ?? []
  const other = matches.find(m => m.key === current.key) ?? (matches.length === 1 && base.metrics.filter(m => m.identity === current.identity).length === 1 ? matches[0] : undefined)
  const compatible = (candidate?.axis === "_step") === (base.axis === "_step")
  const runs = [{name: "Baseline", colour: "var(--run-1)", points: current.points}]
  if (other && compatible) runs.push({name: "Candidate", colour: "var(--run-2)", points: other.points})
  return <section aria-label="History comparison" className="grid min-w-0 gap-2 border-t pt-3">
    <SectionHeader title="Metric history" description="Compare matching phases and units. Check the dataset, step definition and training budget before interpreting a difference." />
    <select aria-label="History metric" className={select + " justify-self-start"} value={current.key} onChange={e => setKey(e.target.value)}>
      {base.metrics.map(m => <option key={m.key} value={m.key}>{title(m)} · {m.source}</option>)}
    </select>
    <LinesChart name={title(current)} runs={runs} exactSteps />
    <p>Baseline · {short(current.last)} at step {current.lastStep} · {count(current.count, "reading")}</p>
    {candidate && (!other ? <p>No unambiguous matching metric in the candidate.</p> : <>
      <p>Candidate · {short(other.last)} at step {other.lastStep} · {count(other.count, "reading")}</p>
      {!compatible ? <p>The W&amp;B event counter and training steps are different axes. Export a shared global step to compare.</p>
        : current.lastStep !== other.lastStep ? <p>Final steps differ. No final delta is shown.</p>
        : <p>Candidate minus baseline at step {current.lastStep} · {short(other.last - current.last)}</p>}
    </>)}
    <p className="text-muted-foreground">Charts show up to 120 points per run. Deltas use the final reported values. These logs alone cannot verify quality or establish the cause of a change.</p>
    <EvidenceNote kind="training" baseline={{ format: base.format, axis: base.axis, metric: current }}
      candidate={candidate && { format: candidate.format, axis: candidate.axis, metric: other }} />
  </section>
}

export function TrainingTrackers() {
  const [base, setBase] = useState<History>()
  const [candidate, setCandidate] = useState<History>()
  return <div className="grid min-w-0 gap-4 text-xs leading-5">
    <p>Open an MLflow SQLite backup or a W&amp;B CSV or JSONL history. For a running MLflow server, select the local API and enter a run ID. Only the selected histories are shown here.</p>
    <div className="grid min-w-0 gap-3 md:grid-cols-2">
      <Source name="Baseline" history={base} update={setBase} />
      <Source name="Candidate" history={candidate} update={setCandidate} />
    </div>
    {base && base.metrics.length > 0 && <Comparison base={base} candidate={candidate} />}
  </div>
}
