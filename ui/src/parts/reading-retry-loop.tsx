import { useState } from "react"
import { call, useAction, useCall, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { count, moment } from "@/lib/words"
import { ProblemNote } from "@/parts/state"
import type { HarnessPatch } from "@/parts/trace"
import { at } from "@/route"

type Run = { project: string; id: string; revision: number; workflow: string; version: string }
type Review = {
  stamp: string; inputs: string[]; maxCalls: number; threshold: number; name: string; seconds: number
  variants: { patch: HarnessPatch; instruction: string }[]
}
export type RetryReport = {
  id: string; createdAt: string; calls: number; maxCalls: number; cases: number; stop: string; version?: string; stale?: boolean
  rounds: { limit: number; passed: number; checked: number; met: boolean }[]
}

export function RetryResults({ report, source }: { report: RetryReport; source: string }) {
  return <section aria-label="Retry results" className="grid gap-2">
    <p className="font-medium">{report.stop}</p>
    {report.stale && <p className="text-warning">Earlier results only. The compared cases changed or are no longer available.</p>}
    <p className="text-xs text-muted-foreground">{moment(report.createdAt)} · {report.calls} of {report.maxCalls} calls</p>
    <ol className="grid divide-y border-y">
      {report.rounds.map((row, i) => <li key={row.limit} className="flex flex-wrap justify-between gap-2 py-2">
        <span>{count(row.limit, "retry", "retries")} · {i === 0 ? "Saved limit" : "Exploratory"}</span>
        <span>{row.passed} passed · {row.checked}/{report.cases} checked{row.met && !report.stale && " · Goal met"}</span>
      </li>)}
    </ol>
    <p className="text-muted-foreground">The plan is unchanged. To verify another limit, edit the plan and run that limit separately.</p>
    {report.version && <Button asChild size="sm" className="justify-self-start">
      <a href={at("regression", "case-" + source, report.version)}>Compare {report.version} with baseline</a>
    </Button>}
  </section>
}

export function RetryHistory({ project, id, revision }: Pick<Run, "project" | "id" | "revision">) {
  const { data, problem } = useCall<RetryReport[]>("reading_retry_results", { project, id, revision })
  if (problem) return <ProblemNote problem={problem} />
  return data?.length ? <details>
    <summary className="w-fit cursor-pointer font-medium focus-ring">Previous retry experiments · {data.length}</summary>
    <div className="mt-3 grid gap-4">{data.map(report => <RetryResults key={report.id} report={report} source={id} />)}</div>
  </details> : null
}

export function RetryLoop({ run, first, start }: { run: Run; first: number; start: (id: string) => void }) {
  const [limits, setLimits] = useState([0, 1, 2, 3])
  const [rounds, setRounds] = useState(2)
  const [seconds, setSeconds] = useState("120")
  const [approved, approve] = useState(false)
  const action = useAction()
  const budget = { limits, rounds, seconds: Number(seconds) }
  const ready = limits.length >= 2 && Number.isInteger(budget.seconds) && budget.seconds >= 1 && budget.seconds <= 3600
  const preview = useCall<Review>(ready ? "preview_reading_retry_loop" : null, { ...run, budget })
  const packet = preview.data
  function reset() { approve(false); action.clear() }
  return <section aria-label="Adaptive retry experiment" className="grid min-w-0 gap-3 border-y py-3">
    <p>Start at {count(first, "retry", "retries")}. If the goal is met, try the next lower approved limit. Otherwise try a higher one. Stop on a regression, unknown check or workflow error.</p>
    <fieldset className="flex flex-wrap items-end gap-4" disabled={action.going}>
      <fieldset className="flex gap-3">
        <legend className="mb-1 font-medium">Allowed retry limits</legend>
        {[0, 1, 2, 3].map(n => <label key={n} className="flex h-7 items-center gap-1.5">
          <input type="checkbox" checked={limits.includes(n)} disabled={first === n} onChange={e => {
            const next = e.target.checked ? [...limits, n].sort() : limits.filter(x => x !== n)
            setLimits(next)
            setRounds(Math.max(2, Math.min(rounds, next.length)))
            reset()
          }} />{n}
        </label>)}
      </fieldset>
      <label className="grid gap-1">Max rounds
        <select value={rounds} disabled={limits.length < 2} className="h-7 rounded-md border bg-background px-2 focus-ring"
          onChange={e => { setRounds(Number(e.target.value)); reset() }}>
          {[2, 3, 4].filter(n => n <= limits.length).map(n => <option key={n}>{n}</option>)}
        </select>
      </label>
      <label className="grid gap-1">Time limit (seconds)
        <Input type="number" size="sm" min={1} max={3600} value={seconds} onChange={e => { setSeconds(e.target.value); reset() }} />
      </label>
    </fieldset>
    {!ready && <p role="alert">Choose at least two limits and a time budget of 1 to 3,600 whole seconds.</p>}
    <ProblemNote problem={action.problem ?? preview.problem} />
    {packet && <>
      <p>Fix the selected failure, keep every previous pass and reach {packet.threshold}% on the same cases. Only a complete first round can be verified as {run.version}. Later rounds save totals only.</p>
      <details>
        <summary className="w-fit cursor-pointer font-medium focus-ring">Review instructions and patches · {packet.variants.length}</summary>
        {packet.variants.map(({ patch, instruction }) => <div key={String(patch.value)} className="mt-2 grid gap-1">
          <p>{instruction}</p><code className="text-xs">{JSON.stringify(patch)}</code>
        </div>)}
      </details>
      <h3 className="font-medium">Workflow inputs · {packet.inputs.length}</h3>
      <ol tabIndex={0} className="grid max-h-40 list-decimal gap-1 overflow-auto rounded-md border py-2 pr-3 pl-8 text-muted-foreground focus-ring-inset">
        {packet.inputs.map((prompt, i) => <li key={i} className="whitespace-pre-wrap">{prompt}</li>)}
      </ol>
      <p>Each call sends one task, instruction and patch to the selected program. The program can access files, change data and incur charges. These limits cap workflow calls and time. Provider costs are unknown.</p>
      <label className="flex items-start gap-2">
        <input className="mt-1" type="checkbox" checked={approved} disabled={action.going} onChange={e => approve(e.target.checked)} />
        Allow {packet.name} to test retry limits {limits.join(", ")} for up to {rounds} rounds, {packet.maxCalls} calls and {packet.seconds} seconds.
      </label>
      <Button className="justify-self-start" disabled={!approved || action.going} loading={action.going} onClick={() => void action.run(async () => {
        approve(false)
        const task = await call<Task>("run_reading_retry_loop", { ...run, budget, stamp: packet.stamp, approved })
        start(task.id)
      })}>Start retry experiment</Button>
    </>}
  </section>
}
