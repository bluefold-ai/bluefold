import { useState } from "react"
import { Activity, ArrowRight, CheckCheck, History, Pin } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { complete, stableSettings, knobs, measures, servingMeasures, type Measure, type Stream, type Change } from "@/lib/investigation"
import { reasons, repeatedChanges, type Observation } from "@/lib/observation-memory"
import { number, settingNames } from "@/lib/words"
import type { Observations } from "./observation-session"
import { ProblemNote } from "./state"

const setting = (name: string) => knobs[name] ?? settingNames[name] ?? name
const delta = (row: Observation) => row.setting && row.values ?
  setting(row.setting) + " " + row.values.map(number).join(" → ") : ""
const outcomes = (row: Observation) => (row.flags?.length ? row.flags : [row.outcome]).map(k => reasons[k]).join(" · ")
const groupSummary = (r: ReturnType<typeof repeatedChanges>[number]) =>
  [r.row.paired ? "Matched steps" : "Monitoring window", r.row.goal ? "Target ≥ " + r.row.goal + "%" : "Any gain",
    r.improved + " favorable", r.setbacks + " adverse", r.other + " other"].join(" · ")

export function observationBrief(observations: Observations, stage: string) {
  const rows = observations.data?.filter(r => r.action === stage) ?? []
  if (!rows.length) return ""
  const groups = repeatedChanges(rows, stage).filter(g => g.setbacks || g.count > 1).slice(0, 3)
  return ["Previous local observations on this path. Check comparability before repeating a change.",
    ...groups.map(g => [delta(g.row), measures[g.row.metric], groupSummary(g), g.warning, g.suggestion].filter(Boolean).join(" · ")),
    ...rows.slice(0, 3).map(r => [r.paired ? "Matched steps" : "Monitoring window", measures[r.metric],
      number(r.before) + " to " + number(r.after), outcomes(r), delta(r), r.goal ? "Minimum gain " + r.goal + "%" : ""].filter(Boolean).join(" · "))].join("\n")
}

function Evidence({ row }: { row: Observation }) {
  if (!row.samples) return null
  const min = Math.min(0, ...row.samples.flat())
  const width = Math.max(0, ...row.samples.flat()) - min || 1
  const counters: [string, number[] | undefined][] = [
    ["Requests/s", row.load], ["Input tokens/request", row.inputSize], ["Output tokens/request", row.outputSize],
    ["Preemptions/s", row.preemptions], ["Peak failures/s", row.peakFailures], ["Validation loss", row.validation],
  ]
  return <details className="mt-1">
    <summary>Readings and checks</summary>
    <div className="grid gap-3 py-2">
      {row.samples.map((values, i) => <div key={i} className="grid gap-1">
        <h4>{i ? "Candidate" : "Baseline"}</h4>
        {values.map((value, j) => {
          const time = row.times?.[3 * i + j]
          return <div key={j} className="grid grid-cols-[auto_1fr_auto] items-center gap-2 text-xs">
            <span className="cd-muted">{time == null ? j + 1 : row.metric in servingMeasures ?
              new Date(time).toLocaleTimeString("en-GB") : "Step " + number(time)}</span>
            <div className="relative h-1.5 rounded-xs bg-muted">
              <div className="absolute h-full rounded-xs" style={{ left: (Math.min(value, 0) - min) * 100 / width + "%",
                width: Math.abs(value) * 100 / width + "%", background: i ? "var(--chart-4)" : "var(--muted-foreground)" }}/>
            </div>
            <span>{number(value)}</span>
          </div>
        })}
      </div>)}
      <dl className="cd-more">{counters.map(([label, values]) => values && <div key={label}><dt>{label}</dt>
        <dd>{values.map(number).join(" → ")}</dd></div>)}</dl>
      {(row.inputSize || row.outputSize) && <p className="cd-muted">Token mix uses the ratio of interval token and request rates. It estimates workload shape.</p>}
    </div>
  </details>
}

function Reading({ row }: { row: Observation }) {
  const diff = row.before ? (100 * row.gain / Math.abs(row.before)).toLocaleString("en", {
    maximumFractionDigits: 2, signDisplay: "exceptZero",
  }) + "%" : null
  return <div className="grid gap-1 py-2">
    <div className="cd-row"><h4>{measures[row.metric]} · {number(row.before)} → {number(row.after)}</h4>
      <span className="cd-muted">{new Date(row.at).toLocaleString("en-US")}</span></div>
    <p>{outcomes(row)}{diff && " · Gain " + diff}{!!row.goal && " · Target ≥ " + row.goal + "%"}</p>
    <p className="cd-muted">{row.paired ? "Paired logs · steps " + row.steps?.join(", ") + " · " : "Window · "}{row.action}
      {delta(row) && " · " + delta(row)}</p>
    <Evidence row={row}/>
  </div>
}

type Linked = { observations: Observations; stage: string }
export function PastResult({ observations, stage }: Linked) {
  const rows = observations.data ?? []
  const last = rows.find(row => row.action === stage)
  if (!last) return null
  const grouped = repeatedChanges(rows, stage).filter(r => r.count > 1 || r.setbacks)
  return <div className="cd-emphasis"><h4>Previous observation on this path</h4><Reading row={last}/>
    {grouped.length ? grouped.slice(0, 3).map(r => <div key={r.row.id} className="grid gap-1 border-t py-2">
      <h4>{delta(r.row)} · {measures[r.row.metric]}</h4>
      <span className="cd-muted">{groupSummary(r)}</span>
      <p>{r.warning && r.warning + ". "}{r.suggestion}</p>
    </div>) : <p className="cd-muted">Check workload and deployment before repeating the change.</p>}</div>
}

export function VerificationStatus({ observations, show }: { observations: Observations; show: () => void }) {
  const { status, latest } = observations
  if (!status && !latest) return null
  return <Button variant="outline" size="xs" onClick={show}>
    {status ? <Activity/> : <CheckCheck/>}Verify · {status ?? (latest && reasons[latest.outcome])}
  </Button>
}

function Pending({ observations, stopped }: { observations: Observations; stopped: boolean }) {
  const { check, progress, status, action, last, update, interval } = observations
  if (!check) return null
  const gap = check.interval !== interval
  const valid = !gap && !stopped && last?.value != null && last.at >= check.baseline[2].at
  return <div className="cd-emphasis grid gap-2" role="status">
    <h4>{measures[check.metric]} · {check.action}</h4>
    <p className="cd-muted">{new Date(check.at).toLocaleString("en-US")} · {check.baseline.map(p => number(p.value!)).join(" / ")}
      {!!check.goal && " · Target ≥ " + check.goal + "%"}</p>
    {check.change && <p>{setting(check.change.setting)} · {number(check.change.before)} → {number(check.change.after)}</p>}
    <p>{status}{stopped && " · Monitoring paused or ended"}</p>
    {progress?.waiting && <p>Sampling starts after the server reports the target. The transition poll is excluded.</p>}
    {progress?.saved && <p>Start the candidate window once your change is running.</p>}
    {progress?.invalid && <p>{gap ? "Reconnect with the original polling interval." :
      progress.drift ? "Runtime settings changed during verification. Check the deployment before restarting." :
      "The series changed or a sample is missing. Restart to collect three fresh readings against the saved baseline."}</p>}
    <div className="cd-controls">
      {(progress?.invalid || progress?.saved) && <Button size="sm" disabled={!valid || action.going}
        onClick={() => update({ resume: check.id, anchor: last })}>{progress.saved ? "Start candidate" : "Restart collection"}</Button>}
      {action.problem && progress?.record && <Button size="sm" onClick={observations.retrySave}>Retry save</Button>}
      <Button size="sm" variant="outline" disabled={action.going} onClick={() => update({ cancel: check.id })}>Cancel check</Button>
    </div>
  </div>
}

export function VerificationTarget({ observations, action, baseline }: {
  observations: Observations; action: string; baseline: Stream[]
}) {
  const { stream, minimum, choose, edit, goal } = observations.target(action, baseline)
  if (!stream) return null
  return <>
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_6.5rem] items-end gap-2">
      <div className="grid min-w-0 gap-1"><span className="cd-muted">Metric</span>
        <Select value={stream.key} onValueChange={v => choose(v as Measure)}>
          <SelectTrigger aria-label="Verification metric" className="w-full"><SelectValue/></SelectTrigger>
          <SelectContent>{baseline.map(s => <SelectItem key={s.key} value={s.key}>{measures[s.key]}</SelectItem>)}</SelectContent>
        </Select>
      </div>
      <label className="grid gap-1"><span className="cd-muted">Min. gain (%)</span>
        <Input aria-label="Minimum improvement (%)" type="number" min={0} max={100} step="any" value={minimum} onChange={e => edit(e.target.value)}/></label>
    </div>
    {goal == null && <p role="alert">Choose a percentage from 0 to 100.</p>}
  </>
}

function Setup({ observations, action, baseline, stopped, change }: {
  observations: Observations; action: string; baseline: Stream[]; stopped: boolean; change?: Change
}) {
  const [knob, choose] = useState("")
  const [value, revise] = useState("")
  const { stream, goal } = observations.target(action, baseline)
  const points = stream?.points.slice(-3) ?? []
  const { interval, streams, update } = observations
  const last = streams.find(s => s.key === stream?.key && s.source === stream?.source)?.points.at(-1)
  const settings = points[2]?.settings
  const keys = Object.keys(knobs).filter(k => (settings?.[k] ?? 0) > 0)
  const key = keys.includes(knob) ? knob : keys[0]
  const before = settings?.[key]
  const validGoal = goal != null
  const clean = stableSettings(points) && !points.some(p => p.failed)
  const ready = complete(points, interval) && clean
  const busy = observations.action.going || observations.check === undefined
  const canStart = !busy && ready && validGoal && !stopped && last?.value != null && points[2].at <= last.at
  const after = Number(value)
  const validTarget = after !== before && after > 0 && (key === "gpuMemoryUtilization" ? after <= 1 : Number.isSafeInteger(after))
  function begin(mode: "now" | "saved" | "setting") {
    update({ create: { mode, action, metric: stream.key, source: stream.source, baseline: points, settings, goal, interval,
      anchor: mode === "saved" ? undefined : last, change: mode === "setting" ? { setting: key, before, after } : mode === "now" ? change : undefined } })
  }
  if (!stream) return <p>No supported metric in this snapshot. Collect latency, throughput or training loss.</p>
  return <>
    {interval != null && <VerificationTarget observations={observations} action={action} baseline={baseline}/>}
    <p className="cd-muted">{ready ?
      "Baseline · " + points.map(p => number(p.value!)).join(" / ") : !clean ? "Choose a stable baseline without configuration changes or request failures." :
        "Follow latest until three complete readings are available, then pin a baseline."}{stopped && " · Monitoring paused or ended"}</p>
    <div className="cd-controls">
      <Button disabled={!canStart} onClick={() => begin("now")}>Start verification</Button>
      <Button variant="outline" disabled={busy || !ready || !validGoal} onClick={() => begin("saved")}><Pin/>Save baseline</Button>
    </div>
    {!!keys.length && <details>
      <summary>Wait for a deployment setting</summary>
      <p className="cd-muted">Choose one numeric change. Yoomi waits for the serving engine to report it. No deployment is started.</p>
      <div className="mt-3 grid min-w-0 grid-cols-[minmax(0,1fr)_6.5rem] items-end gap-2">
        <Select value={key} onValueChange={k => { choose(k); revise("") }}>
          <SelectTrigger className="w-full" aria-label="Deployment setting"><SelectValue/></SelectTrigger>
          <SelectContent>{keys.map(k => <SelectItem key={k} value={k}>{setting(k)} · {number(settings![k])}</SelectItem>)}</SelectContent>
        </Select>
        <Input aria-label="Target setting value" placeholder="Target" value={value} type="number" step="any" onChange={e => revise(e.target.value)}/>
      </div>
      <Button className="mt-2" size="sm" variant="outline" disabled={!canStart || !validTarget}
        onClick={() => begin("setting")}>Watch for change <ArrowRight/></Button>
    </details>}
  </>
}

export function ObservationCheck(props: {
  observations: Observations; action: string; baseline: Stream[]; stopped: boolean; change?: Change
}) {
  const { observations, stopped } = props
  const { check, data, problem, action: save, expanded, expand } = observations
  return <>
    <h3>Compare two windows</h3>
    {check ? <Pending observations={observations} stopped={stopped}/> : <>
      <p>Start once the candidate is running, or save this baseline for later. The monitor collects three new readings even after you close this panel.</p>
      <Setup {...props}/>
    </>}
    <p className="cd-muted">Leaving the page stops polling. Return to the same workload to resume. Median changes describe a trend. Use a controlled replay to confirm quality and performance.</p>
    <ProblemNote problem={problem ?? save.problem}/>
    <div>
      <h4 className="flex items-center gap-1"><History className="size-4"/>Observation history · {data?.length ?? 0}</h4>
      <p className="cd-muted">Up to 40 local comparisons for this workload. No code or prompt is saved.</p>
      <div className="divide-y">{data?.slice(0, expanded ? undefined : 3).map(row => <Reading row={row} key={row.id}/>)}</div>
      {data && data.length > 3 && <Button variant="ghost" size="xs" onClick={() => expand(!expanded)}>{expanded ? "Show fewer" : "All observations"}</Button>}
    </div>
  </>
}
