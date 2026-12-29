import { useState } from "react"
import { call, useCall, type useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { count } from "@/lib/words"
import { BenchmarkResults, number, usd, type Summary } from "@/parts/benchmark-results"
import { GpuReadings, type Samples } from "@/parts/optimization-results"
import { Numeric, type Plan } from "@/parts/optimization-setup"
import { ProblemNote } from "@/parts/state"
import { go } from "@/route"

type Limits = {
  rounds: number; limit: number; seconds: number; levels: number[]; goal: Plan["goal"]
  maxRequests: number; maxOutputTokens: number; outputCostUsd: number | null; activeCostUsd: number | null
}
type Round = {
  level: number; gain?: number; reason: string
  summary: (Summary & Record<"before" | "after", { gpu?: Samples | null }>) | null
}
export type ReadingLoop = {
  settings: Limits; rounds: Round[]; best: number | null; stop: string | null
  elapsedSeconds?: number; usage?: { outputTokens: number | null; tokenCostUsd: number | null }
}

const small = "text-xs text-muted-foreground leading-5"
const goals = { throughput: "throughput", goodput: "goodput", cost: "cost per pass", latency: "p95 latency" }

function LimitsSummary({ settings }: { settings: Limits }) {
  return <div className="grid gap-1" aria-live="polite">
    <p className="font-medium tabular-nums">Up to {count(settings.rounds, "round")} · {count(settings.maxRequests, "request")} · {count(settings.maxOutputTokens, "output token")} · {settings.seconds} s</p>
    <p className={small}>Candidate loads · {settings.levels.join(", ")} · Totals include warmups.</p>
    <p className={small}>{settings.outputCostUsd != null ? "At the saved rate, the output allowance costs " + usd(settings.outputCostUsd) + ". Input charges depend on provider token counts."
      : settings.activeCostUsd != null ? "At the saved hourly rate, this time allowance costs " + usd(settings.activeCostUsd) + "." : "Pricing unknown. Requests may incur charges."} Bluefold cannot cap provider bills.</p>
  </div>
}

export function ReadingLoopReview({ project, method, cases, requests, timeout, gpu, action }: {
  project: string; method: { id: string; original: number; concurrency: number }
  cases: number; requests: number; timeout: number; gpu: boolean; action: ReturnType<typeof useAction>
}) {
  const { original, concurrency } = method
  const up = concurrency > original
  const end = up ? Math.min(8, cases) : 1
  const budgetRounds = Math.floor(500 / requests)
  const [limit, setLimit] = useState(up ? Math.min(end, concurrency + 1) : Math.max(end, concurrency - 1))
  const [rounds, setRounds] = useState(Math.min(budgetRounds, 3, Math.abs(limit - original)))
  const [seconds, setSeconds] = useState(300)
  const [approved, approve] = useState("")
  const maxRounds = Math.min(budgetRounds, Math.abs(limit - original))
  const budget = { limit, rounds, seconds }
  const args = { project, id: method.id, budget }
  const { data, problem } = useCall<{ stamp: string; settings: Limits }>("preview_reading_loop", args)
  const ready = !!data && !problem && !action.problem && !action.going
  const run = () => {
    if (!ready || approved !== data.stamp) return
    approve("")
    const from = location.hash
    void action.run(async () => {
      const { id } = await call<{ id: string }>("run_reading_loop", { ...args, stamp: data.stamp, approved: true })
      if (location.hash === from) go("benchmark", id)
    })
  }
  return <section aria-label="Automatic comparisons" className="grid min-w-0 gap-3 border-l-2 border-action-ink pl-3">
    <p>Start at {concurrency}. Compare each load with concurrency {original} on the same prompts and endpoint.
      Try a larger change after a gain, or test an intermediate load if progress stalls. Stop on a regression, unstable grades or errors.</p>
    <fieldset disabled={action.going} onChange={() => { approve(""); action.clear() }}
      className="grid min-w-0 gap-3 sm:grid-cols-3">
      <Numeric label={up ? "Maximum concurrency" : "Minimum concurrency"}
        min={up ? Math.max(concurrency, original + 2) : 1} max={up ? end : Math.min(concurrency, original - 2)}
        value={limit} set={n => {
          setLimit(n)
          if (Number.isInteger(n) && Math.abs(n - original) >= 2) setRounds(Math.min(rounds, Math.abs(n - original)))
        }} />
      <Numeric label="Maximum rounds" min={2} max={maxRounds} value={rounds} set={setRounds} />
      <Numeric label="Time budget (seconds)" min={timeout + 1} max={3600} value={seconds} set={setSeconds} />
    </fieldset>
    <p className={small}>New requests stop when less than {timeout} s remains for a full timeout. In-flight requests may finish.</p>
    <ProblemNote problem={problem ?? action.problem} />
    {data && <LimitsSummary settings={data.settings} />}
    <label className="flex items-start gap-2">
      <input type="checkbox" disabled={!ready} checked={ready && approved === data.stamp}
        onChange={e => approve(e.target.checked && data ? data.stamp : "")} className="mt-1 shrink-0" />
      <span>I approve sending these prompts for all rounds within these limits{gpu && " and running nvidia-smi on the listed hosts"}. Providers may charge for requests. Replies stay in this project.</span>
    </label>
    <Button className="justify-self-start" disabled={!ready || approved !== data.stamp} loading={action.going} onClick={run}>Start automatic comparisons</Button>
  </section>
}

export function ReadingLoopResults({ project, id, loop, names, original, repeats, active, stale, done }: {
  project: string; id: string; loop: ReadingLoop; names: string[]; original: number
  repeats: number; active: boolean; stale: boolean; done: number
}) {
  const [selected, select] = useState<number>()
  const row = loop.rounds.find(r => r.level === selected) ?? loop.rounds.find(r => r.level === loop.best) ?? loop.rounds.at(-1)
  return <>
    <section aria-label="Automatic comparisons" className="grid min-w-0 gap-2 border-t pt-4">
      <h2 className="font-medium">Automatic comparisons · {goals[loop.settings.goal]}</h2>
      <LimitsSummary settings={loop.settings} />
      {!active && <p className={small}>Sent · {count(done, "request")}
        {loop.elapsedSeconds != null && " · " + number(loop.elapsedSeconds) + " s elapsed"}
        {loop.usage?.outputTokens != null && " · " + count(loop.usage.outputTokens, "reported output token")}
        {loop.usage?.tokenCostUsd != null && " · Estimated token cost " + usd(loop.usage.tokenCostUsd)}</p>}
      {loop.stop && loop.elapsedSeconds != null && <p>{loop.stop}</p>}
      {!active && !stale && loop.best != null && <p>Largest gain within the selected limits at concurrency {loop.best}. Confirm it with another run before changing production settings.</p>}
      {!!loop.rounds.length && <div className="grid min-w-0 gap-1">
        {loop.rounds.map((r, i) => <button key={r.level} type="button" aria-pressed={row === r}
          className="grid min-w-0 gap-x-3 rounded-md px-2 py-2 text-left hover:bg-muted aria-pressed:bg-muted focus-ring sm:grid-cols-[12rem_6rem_1fr]"
          onClick={() => select(r.level)}>
          <span className="font-medium">Round {i + 1} · Load {original} → {r.level}</span>
          <span className="tabular-nums">{r.gain != null && (r.gain > 0 ? "+" : "") + number(100 * r.gain) + "%"}</span>
          <span className={small}>{r.reason}</span>
        </button>)}
        <p className={small}>Positive percentages mean improvement against the baseline measured in that round. Select a round to inspect its replies.</p>
      </div>}
    </section>
    {row?.summary && <>
      <BenchmarkResults key={row.level} project={project} id={id} summary={row.summary} names={names}
        level={row.level} repeats={repeats} before={"Concurrency " + original} after={"Concurrency " + row.level} />
      {(row.summary.before.gpu || row.summary.after.gpu) && <GpuReadings summary={row.summary} />}
    </>}
  </>
}
