import { useEffect, useState } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { count, moment } from "@/lib/words"
import { Approval } from "@/parts/agent-approval"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import { ProblemNote } from "@/parts/state"
import type { Trace } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Props = { project: string; trace: Trace }
type Preview = { stamp: string; message: string; before: string; after: string; count: number; maxCalls: number; versions: string[] }
type Trial = {
  experimentId: string; stale?: "baseline" | "answers"; version: string; scored: number; controlPass: number; candidatePass: number; fixed: number; unknown: number
  regressions: { name: string; id: string; baseline: boolean; control: boolean }[]
}
const labels = {
  running: "Running", stopping: "Stopping", stopped: "Stopped", regression: "Stopped on regression",
  unknown: "Stopped on an unverified result", error: "Trial failed", interrupted: "Interrupted", completed: "Completed",
}
type Batch = {
  id: string; source: string; revision: number; agent: string; model: string | null; effort: string | null
  createdAt: string; maxTrials: number; calls: number; status: keyof typeof labels; trials: Trial[]; error: string
}

const link = "w-fit rounded-sm underline underline-offset-2 focus-ring"
const field = "grid min-w-0 content-start gap-1.5 font-medium"
const hint = "text-xs leading-5 text-muted-foreground"
const activeRun = (batch?: Batch) => batch?.status === "running" || batch?.status === "stopping"

function Result({ batch, trace, project, reload }: { batch: Batch; trace: Trace; project: string; reload: () => void }) {
  const stop = useAction()
  return <div className="grid min-w-0 gap-2">
    <div className="flex flex-wrap items-start justify-between gap-2">
      <div className="min-w-0">
        <p role="status" className="tabular-nums">
          <span className={batch.status === "regression" || batch.status === "error" ? "text-destructive" : "font-medium"}>{labels[batch.status]}</span>
          {" · "}{batch.trials.length}/{batch.maxTrials} trials · {batch.calls}/{2 * batch.maxTrials} requests
        </p>
        <p className={hint}>{[moment(batch.createdAt), batch.agent, batch.model, batch.effort].filter(Boolean).join(" · ")}</p>
      </div>
      {batch.status === "running" && <Button size="sm" variant="outline" disabled={stop.going} loading={stop.going}
        onClick={() => void stop.run(async () => { await call("stop_research_trials", { project, id: batch.id }); reload() })}>Stop trials</Button>}
    </div>
    <ProblemNote problem={stop.problem} />
    {batch.status === "stopping" && <p className={hint}>Waiting for the current request. Loopomi will discard the unfinished pair.</p>}
    {batch.status === "unknown" && <p className={hint}>Open the results to review missing checks before running another trial.</p>}
    {batch.status === "interrupted" && <p className={hint}>Only complete pairs were saved. A new run needs your approval.</p>}
    {batch.error && <p className={hint}>{batch.error}</p>}
    {!!batch.trials.length && <ul className="divide-y divide-border border-l-2 border-border pl-3">
      {batch.trials.map(trial => <li key={trial.experimentId} className="grid min-w-0 gap-1 py-2 first:pt-0 last:pb-0">
        <p className="font-medium">{trial.version}</p>
        <p className="tabular-nums">Control {trial.controlPass}/{trial.scored} → Candidate {trial.candidatePass}/{trial.scored}
          {" · "}{trial.fixed} fixed{trial.unknown > 0 && " · " + trial.unknown + " unverified"}</p>
        {trial.stale !== "answers" && trial.regressions.map(row => <p key={row.id} className="text-destructive">
          <a className={link} href={at("eval", row.id)}>Investigate {row.name}</a>
          {" · "}Passed in {row.control && row.baseline ? "both the control and original" : row.control ? "the control" : "the original"}
        </p>)}
        {trial.stale === "answers" ? <p className={hint}>An answer changed or was removed. Only the saved counts remain.</p> :
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            <a className={link} href={at("cycle", "results", batch.source, trial.experimentId)}>View results</a>
            {batch.revision === trace.revision && (trial.stale ? <span className={hint}>Suite changed since this trial.</span>
              : <a className={link} href={at("regression", "case-" + batch.source, trial.version)}>Verify against original</a>)}
          </div>}
      </li>)}
    </ul>}
    {batch.revision !== trace.revision && <p className={hint}>The source changed after this run. Review the current plan before testing again.</p>}
  </div>
}

function Trials({ project, trace }: Props) {
  const windows = useNativeWindows()
  const task = useTaskAgent()
  const { active, ask } = task
  const [current, setCurrent] = useState("")
  const [version, setVersion] = useState("")
  const [limit, setLimit] = useState(2)
  const [packet, setPacket] = useState<{ key: string; data: Preview }>()
  const prepare = useAction()
  const start = useAction()
  const history = useCall<Batch[]>("research_trials", { project, source: trace.id },
    rows => start.going || activeRun(rows?.[0]) ? 750 : undefined)
  const [latest, ...earlier] = history.data ?? []
  const busy = start.going || activeRun(latest)
  const args = { project, id: trace.id, revision: trace.revision, current, version, max_trials: limit }
  const selected = active && { agent: active.agent, model: active.model, effort: active.effort }
  const key = JSON.stringify([args, selected])
  const review = packet?.key === key ? packet.data : undefined
  useEffect(() => { setPacket(undefined); prepare.clear() }, [key, prepare.clear])
  return <section aria-label="Controlled experiments" className="grid min-w-0 gap-3 border-t border-border py-3 text-xm [overflow-wrap:anywhere]">
    <div className="grid gap-1">
      <h4 className="font-medium">Paired prompt trials</h4>
      <p className={hint}>Compare instructions on the same regression cases in {trace.version}. Each trial uses two text requests. No project code or tools run.</p>
    </div>
    <ProblemNote problem={history.problem ?? start.problem ?? prepare.problem} />
    {latest && <section aria-label="Trial history" className="grid min-w-0 gap-3">
      <Result batch={latest} trace={trace} project={project} reload={history.reload} />
      {!!earlier.length && <details className="min-w-0">
        <summary className="w-fit cursor-pointer focus-ring">Earlier runs · {earlier.length}</summary>
        <div className="mt-3 grid min-w-0 gap-4">
          {earlier.map(batch => <Result key={batch.id} batch={batch} trace={trace} project={project} reload={history.reload} />)}
        </div>
      </details>}
    </section>}
    {windows ? <p className={hint}>Open Loopomi in WSL 2 to run prompt trials.</p>
      : busy ? <p className={hint} role="status">{activeRun(latest) ? "Stopping lets the current request finish. Only complete pairs are saved." : "Starting trials…"}</p>
      : !review ? <>
        <fieldset className="grid min-w-0 gap-3" disabled={prepare.going}>
          <label className={field}>Current instruction
            <Textarea className="max-h-36 resize-y font-normal" maxLength={2000} placeholder="Leave blank to use the tasks alone"
              value={current} onChange={e => setCurrent(e.target.value)} />
          </label>
          <div className="grid min-w-0 gap-1">
            <h5 className="font-medium">Saved candidate</h5>
            <p className="max-h-32 overflow-auto whitespace-pre-wrap">{trace.changeNote}</p>
          </div>
          <div className="flex min-w-0 flex-wrap gap-3">
            <label className={field + " flex-1 basis-40"}>Version prefix
              <Input className="font-normal" size="sm" maxLength={26} placeholder="e.g. retries-v2" value={version}
                onChange={e => setVersion(e.target.value)} />
            </label>
            <label className={field}>Trial limit
              <select className="h-control-md rounded-md border border-input bg-field-surface px-2 font-normal focus-ring"
                value={limit} onChange={e => setLimit(Number(e.target.value))}>
                {[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n} · {n * 2} requests</option>)}
              </select>
            </label>
          </div>
        </fieldset>
        <AgentFields task={task} label="Trial" disabled={prepare.going} />
        <p className={hint}>Stops on a regression against the control or recorded answers, a missing score, an error or the trial limit. Review both messages before sending.</p>
        <Button className="justify-self-start" variant="outline" size="sm" loading={prepare.going}
          disabled={!selected || !version.trim() || prepare.going}
          onClick={() => void prepare.run(async () => {
            start.clear()
            setPacket({ key, data: await call<Preview>("research_trial_preview", { ...args, ...selected }) })
          })}>Preview trials</Button>
      </> : <>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="font-medium">{count(limit, "trial")} · {count(review.count, "case")} per request</p>
          <Button size="xs" variant="link" onClick={() => setPacket(undefined)}>Edit trials</Button>
        </div>
        <p className={hint}>{review.versions.join(" · ")}</p>
        {[["Control", review.before], ["Candidate", review.after]].map(([title, text]) => <div key={title} className="grid min-w-0 gap-1">
          <h5 className="font-medium">{title}</h5>
          <pre tabIndex={0} className="max-h-40 overflow-auto rounded-md bg-muted p-3 text-xs leading-5 whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</pre>
        </div>)}
        <p className={hint}>Check both messages for sensitive text. Expected answers stay local. The request limit does not cap provider charges.</p>
        <Approval selection={task} key={review.stamp} label="Trial" action="Start trials" description={`Send up to ${review.maxCalls} requests to`}
          ready={!!selected} busy={busy} send={() => void start.run(async () => {
            setPacket(undefined)
            history.reload()
            try {
              await ask<Batch>("run_research_trials", { ...args, preview: review.message, stamp: review.stamp })
              setVersion("")
            } finally { history.reload() }
          })} />
      </>}
  </section>
}

export function ResearchTrials(props: Props) {
  return <Trials key={JSON.stringify([props.project, props.trace.id, props.trace.revision])} {...props} />
}
