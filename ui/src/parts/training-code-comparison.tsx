import { useState } from "react"
import { call, useAction, type Log } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { number, settingNames } from "@/lib/words"
import { ProblemNote } from "./state"
import type { TrainingReport } from "./training-workflow"

type Reading = { key: string; label: string; unit: string; step: number; value: number }
export type TrainingBaseline = {
  step: number | null
  ambiguous: number
  issue?: string
  recipe: Record<string, string | number>
  metrics: Reading[]
}

// Copy the validated chart labels and last readings only. Original source tags,
// examples, paths, free-form notes and full time series stay in the workflow.
export function trainingBaseline(report: TrainingReport): TrainingBaseline {
  const recipe: TrainingBaseline["recipe"] = {}
  for (const key of ["framework", "method", "tuning"] as const) {
    const value = report.recipe[key]
    if (value) recipe[key] = value
  }
  for (const [key, value] of Object.entries(report.recipe.settings)) {
    if (Object.hasOwn(settingNames, key) && Number.isFinite(value)) recipe[key] = value
  }
  const readings = new Map<string, Reading | null>()
  for (const m of report.metricSeries ?? []) {
    const key = [m.phase, m.group, m.label].join("/")
    // Two tags for the same metric cannot safely be paired across runs.
    const label = (m.phase === "train" ? "Train" : "Validation") + " · " + m.label
    const ratio = m.unit === "ratio"
    readings.set(key, readings.has(key) ? null : {
      key, label, unit: ratio ? "%" : m.unit, step: m.lastStep, value: ratio ? m.last * 100 : m.last,
    })
  }
  const metrics = [...readings.values()].filter(m => m !== null)
  const ambiguous = readings.size - metrics.length
  // Hardware also derives ratios from aligned counters that the trainer may not log directly.
  for (const m of report.hardware?.metrics ?? []) {
    if (m.key === "memoryPct" && readings.has("train/Resources/GPU memory used")) continue
    if (["memoryPct", "communicationPct", "dataPct"].includes(m.key)) {
      metrics.push({ key: m.key, label: m.label, unit: m.unit, step: m.lastStep, value: m.last })
    }
  }
  // The last finite value can precede a failed step. Keep that failure visible.
  const failure = report.findings.find(f => f.level === "critical" || f.code === "time_limit")
  const issue = failure?.title ?? (report.state && ["failed", "stopped", "stalled"].includes(report.state) ? "Run " + report.state : undefined)
  return { step: Number.isSafeInteger(report.step) ? report.step : null, ambiguous, issue, recipe, metrics }
}

const labels = { ...settingNames, batch: "Batch", framework: "Framework", method: "Method", tuning: "Tuning" } as Record<string, string>
const format = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 5 })

function Results({ baseline, candidate }: { baseline: TrainingBaseline; candidate: TrainingBaseline }) {
  const keys = new Set([...Object.keys(baseline.recipe), ...Object.keys(candidate.recipe)])
  const changed = [...keys].filter(k => baseline.recipe[k] !== candidate.recipe[k])
  const missing: string[] = []
  const rows = baseline.metrics.flatMap(a => {
    const b = candidate.metrics.find(m => m.key === a.key)
    if (!b) missing.push(a.label + " missing from candidate")
    else if (a.unit !== b.unit) missing.push(a.label + " uses different units")
    else if (a.step !== b.step) missing.push(a.label + " at steps " + a.step + " and " + b.step)
    else return [{ a, b }]
    return []
  })
  for (const m of candidate.metrics) {
    if (!baseline.metrics.some(b => b.key === m.key)) missing.push(m.label + " missing from baseline")
  }
  return <div className="grid min-w-0 gap-1.5 [overflow-wrap:anywhere]">
    {candidate.issue && <p role="alert" className="text-warning">Candidate · {candidate.issue}. Earlier readings can precede the failure.</p>}
    {candidate.ambiguous > 0 && <p className="text-warning">Ambiguous candidate metrics excluded · {candidate.ambiguous}</p>}
    {changed.length > 0 && <p className="text-warning">Recipe differences · {changed.map(key =>
      (labels[key] ?? key) + " " + (baseline.recipe[key] ?? "unknown") + " → " + (candidate.recipe[key] ?? "unknown")
    ).join(" · ")}</p>}
    {(!baseline.recipe.method || !candidate.recipe.method) && <p className="text-muted-foreground">Training method missing from one or both recipes.</p>}
    {(baseline.step == null || candidate.step == null) ? <p className="text-warning">Run step missing from one or both logs.</p> :
      baseline.step !== candidate.step && <p className="text-warning">Different run steps · {baseline.step} vs {candidate.step}</p>}
    {rows.length ? <div className="max-h-52 overflow-y-auto">
      <table aria-label="Training log comparison" className="w-full table-fixed text-right tabular-nums">
        <thead className="sticky top-0 bg-card text-muted-foreground">
          <tr><th scope="col" className="w-[48%] text-left">Metric</th><th scope="col">Baseline</th><th scope="col">Candidate</th></tr>
        </thead>
        <tbody>{rows.map(({ a, b }) => <tr key={a.key} className="border-t">
          <th scope="row" className="py-1 pr-1 text-left font-normal">{a.label}{a.unit && " (" + a.unit + ")"}
            <span className="text-muted-foreground"> · step {a.step}</span></th>
          <td title={String(a.value)}>{format.format(a.value)}</td><td title={String(b.value)}>{format.format(b.value)}</td>
        </tr>)}</tbody>
      </table>
    </div> : <p role="status">No matching metrics at the same step.</p>}
    {missing.length > 0 && <details className="text-muted-foreground">
      <summary className="cursor-pointer focus-ring">Missing or unmatched readings ({missing.length})</summary>
      <ul>{missing.map(issue => <li key={issue}>{issue}</li>)}</ul>
    </details>}
    <p className="text-muted-foreground">Match the token budget, seed, data split and hardware. Equal steps can process different numbers of tokens.</p>
  </div>
}

export function TrainingCodeComparison({ baseline, record, signal }: {
  baseline: TrainingBaseline; signal?: string; record?: (candidate: TrainingReport) => Promise<string>
}) {
  const [path, setPath] = useState("")
  const [candidate, setCandidate] = useState<TrainingBaseline>()
  const [notice, setNotice] = useState("")
  const action = useAction()
  function reset() { setCandidate(undefined); setNotice(""); action.clear() }
  return <form aria-label="Compare training logs" className="grid min-w-0 gap-2 border-t pt-3 text-xs leading-5"
    onSubmit={event => {
      event.preventDefault()
      if (action.going || !path.trim()) return
      reset()
      void action.run(async () => {
        const log = await call<Pick<Log, "runs"> & { workflow: TrainingReport }>("training_log", { path: path.trim() })
        if (log.runs.length > 1) return setNotice("Multiple runs found. Choose a log file or folder with a single run.")
        const snapshot = trainingBaseline(log.workflow)
        if (!log.runs.length || !snapshot.metrics.length) return setNotice(snapshot.issue ?? "No supported candidate measurements found.")
        setCandidate(snapshot)
        if (record) setNotice(await record(log.workflow))
      })
    }}>
    <h3 className="font-medium">Compare training logs{baseline.step != null && " · baseline step " + number(baseline.step)}</h3>
    {baseline.ambiguous > 0 && <p className="text-warning">Ambiguous baseline metrics excluded · {baseline.ambiguous}</p>}
    {baseline.issue && <p role="alert" className="text-warning">Baseline · {baseline.issue}. Check the last successful step.</p>}
    <p className="text-muted-foreground">Local only. Compares the latest reading for each metric at matching steps.</p>
    {record && signal && <p className="text-muted-foreground">The same metric and gain target apply to both comparisons. Three matching steps for {signal} will be saved locally.</p>}
    <div className="flex min-w-0 flex-wrap gap-2">
      <Input size="sm" className="flex-1 basis-48 text-xs md:text-xs" aria-label="Candidate log file or folder"
        placeholder="Candidate log file or folder" value={path} autoComplete="off" spellCheck={false} disabled={action.going}
        onChange={e => { reset(); setPath(e.target.value) }} />
      <Button type="submit" size="sm" variant="outline" loading={action.going} disabled={!path.trim()}>Compare logs</Button>
    </div>
    <ProblemNote problem={action.problem} />
    {notice && <p role="status">{notice}</p>}
    {candidate && <Results baseline={baseline} candidate={candidate} />}
  </form>
}
