import { useEffect, useRef, useState } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { complete, compareWindow, measures, type Measure, type Stream, type WindowCheck, type Change } from "@/lib/investigation"
import { number, settingNames } from "@/lib/words"
import { ProblemNote } from "./state"

const reasons = {
  improved: "Favorable direction", regressed: "Worse than baseline", flat: "No change",
  failed: "Failed requests or run failure", preemptions: "More preemptions", quality: "Validation loss rose",
  mismatch: "Inconclusive · recipe mismatch", load: "Inconclusive · inactive or changed request rate", unmatched: "Inconclusive · request rate unavailable",
}
type Result = {
  paired?: boolean; steps?: number[]; validation?: number[]
  id: string; action: string; metric: Measure; before: number; after: number; gain: number
  outcome: keyof typeof reasons; at: string; load?: number[]; setting?: string; values?: number[]
}

export function observationBrief(observations: ReturnType<typeof useObservations>, stage: string) {
  const rows = observations.data?.filter(r => r.action === stage).slice(0, 3)
  if (!rows?.length) return ""
  return ["Previous local observations on this path. Check comparability before repeating a change.",
    ...rows.map(r => [r.paired ? "Matched steps" : "Monitoring window", measures[r.metric],
      number(r.before) + " to " + number(r.after), reasons[r.outcome],
      r.setting && r.values ? r.setting + " " + r.values.map(number).join(" to ") : ""].filter(Boolean).join(" · "))].join("\n")
}

function Reading({ row }: { row: Result }) {
  return <div className="grid gap-1 py-2">
    <div className="cd-row"><h4>{measures[row.metric]} · {number(row.before)} → {number(row.after)}</h4>
      <span className="cd-muted">{new Date(row.at).toLocaleString()}</span></div>
    <p>{reasons[row.outcome]}{row.before !== 0 && " · " + (100 * (row.after - row.before) / Math.abs(row.before)).toLocaleString("en", { maximumFractionDigits: 2 }) + "%"}
      {row.load && " · " + row.load.map(number).join(" → ") + " req/s"}</p>
    {row.validation && <p>Validation loss · {row.validation.map(number).join(" → ")}</p>}
    <p className="cd-muted">{row.paired ? "Paired logs · steps " + row.steps?.join(", ") + " · " : "Window · "}{row.action}{row.setting && row.values ?
      " · " + (settingNames[row.setting] ?? row.setting) + " " + row.values.map(number).join(" → ") : ""}</p>
  </div>
}

// The monitor owns the streams. Keep this hook above the tabs so that a source
// inspection, new diagnosis or changed cursor cannot restart an armed check.
export function useObservations(scope: string | null, streams: Stream[], interval?: number) {
  const [check, arm] = useState<WindowCheck>()
  const [choice, select] = useState<{ stage: string; key: Measure }>()
  const target = (stage: string, baseline: Stream[]) => baseline.find(s => choice?.stage === stage && choice.key === s.key) ?? baseline[0]
  const saving = useRef<WindowCheck | null>(null)
  const [expanded, expand] = useState(false)
  const action = useAction()
  const { data, problem, reload } = useCall<Result[]>(scope ? "observation_history" : null, { scope })
  const progress = check && (check.scope === scope ? compareWindow(check, streams, interval) : { invalid: true })
  const { run } = action
  useEffect(() => {
    if (!check || !scope || !progress?.record || saving.current === check) return
    saving.current = check
    const record = progress.record
    void run(async () => {
      await call("observation_history", { scope, record })
      arm(undefined)
      reload()
    })
  }, [progress, check, run, scope, reload])
  function cancel() { arm(undefined); action.clear(); saving.current = null }
  async function append(record: object) {
    if (!scope) return
    await call("observation_history", { scope, record })
    reload()
  }
  return { check, arm, cancel, progress, data, problem, action, expanded, expand, streams, scope, append, interval, target, select }
}

export function PastResult({ observations, stage }: { observations: ReturnType<typeof useObservations>; stage: string }) {
  const last = observations.data?.find(row => row.action === stage)
  if (!last) return null
  return <div className="cd-emphasis"><h4>Previous observation on this path</h4><Reading row={last}/>
    <p className="cd-muted">Check workload and deployment before repeating the change.</p></div>
}

export function ObservationCheck({ observations, action, baseline, stopped, change }: {
  observations: ReturnType<typeof useObservations>; action: string; baseline: Stream[]; stopped: boolean; change?: Change
}) {
  const { check, arm, cancel, progress, data, problem, action: save, expanded, expand, streams } = observations
  const stream = observations.target(action, baseline)
  const points = stream?.points.slice(-3) ?? []
  const last = streams.find(s => s.key === stream?.key && s.source === stream?.source)?.points.at(-1)
  const ready = complete(points, observations.interval) && last && last.value != null && points[2].at <= last.at
  return <>
    <h3>Compare two windows</h3>
    <p>Pin the baseline before a change. Once the candidate is running, start a check. The next three readings are compared with the last three at the pin. Stay in this inspector while they arrive.</p>
    {check ? <div className="cd-emphasis" role="status">
      <h4>{measures[check.metric]} · {check.action}</h4>
      <p>{progress?.invalid ? "Series changed or incomplete. Pin a fresh baseline." : save.going ? "Saving observation…" :
        save.problem ? "Could not save this comparison." : (progress?.count ?? 0) + " of 3 new readings" + (stopped ? " · Monitoring paused or ended" : "")}</p>
      <Button size="xs" variant="outline" disabled={save.going} onClick={cancel}>Cancel check</Button>
    </div> : stream ? <>
      <Select value={stream.key} onValueChange={v => observations.select({ stage: action, key: v as Measure })}>
        <SelectTrigger aria-label="Verification metric" className="w-full"><SelectValue/></SelectTrigger>
        <SelectContent>{baseline.map(s => <SelectItem key={s.key} value={s.key}>{measures[s.key]}</SelectItem>)}</SelectContent>
      </Select>
      <p className="cd-muted">{ready ? "Baseline · " + points.map(p => number(p.value!)).join(" / ") :
        "Follow latest until three complete readings are available, then pin a baseline."}{stopped && " · Monitoring paused or ended"}</p>
      <Button disabled={stopped || !ready} onClick={() => last && arm({ metric: stream.key, source: stream.source, action,
        baseline: points, start: last.at, startValue: last.value, scope: observations.scope, change })}>Start verification</Button>
    </> : <p>No supported metric in this snapshot. Collect latency, throughput or training loss.</p>}
    <p className="cd-muted">Window medians describe a trend. Workload, training progress and other processes can affect it. A controlled replay with quality checks is required to establish a gain.</p>
    <ProblemNote problem={problem ?? save.problem}/>
    <div>
      <h4>Observation history · {data?.length ?? 0}</h4>
      <p className="cd-muted">Up to 40 local comparisons for this workload. No code or prompt is saved.</p>
      <div className="divide-y">{data?.slice(0, expanded ? undefined : 3).map(row => <Reading row={row} key={row.id}/>)}</div>
      {data && data.length > 3 && <Button variant="ghost" size="xs" onClick={() => expand(!expanded)}>{expanded ? "Show fewer" : "All observations"}</Button>}
    </div>
  </>
}
