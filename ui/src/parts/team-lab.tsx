import { useEffect, useState } from "react"
import { Check, FlaskConical, Square } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { ProblemNote } from "@/parts/state"
import { identity, Review, selectStyle, type TaskProps, working } from "@/parts/team-common"

const metrics = {
  pass_rate: "Case pass rate ↑", p95_ms: "P95 latency (ms) ↓", throughput: "Throughput ↑", cost: "Cost ↓",
  loss: "Validation loss ↓", accuracy: "Accuracy ↑", memory_mb: "Peak memory (MB) ↓", score: "Score ↑",
}
type Metric = keyof typeof metrics
type Setting = { key: string; path: string; line: number; name: string; value: number }
type Config = {
  setting: string; command: string; values: number[]; trials: number; seconds: number
  retries: number; advisor: boolean; metric: Metric
}
type Plan = { stamp: string; setting: Setting; maxRuns: number; maxRequests: number; config: Config }
type Measurement = {
  label: string; setting: number; seconds: number; code: number; verdict: string; value: number | null
  passed: number | null; total: number | null; output: string; reason: string
}
export type TeamLoop = {
  plan: Plan; keptStamp?: string; state: "running" | "verified" | "failed" | "inconclusive" | "stopped" | "kept"
  reason: string; runs: Measurement[]; requests: number; retries: number; fallback?: string
  winner: { value: number; score: number; baseline: number; stamp: string } | null
}

const format = (value: number | null, metric: Metric) => value === null ? "—" :
  metric === "pass_rate" ? (value * 100).toFixed(1) + "%" : String(Number(value.toPrecision(6)))

function suggestions(name: string, value: number) {
  const key = name.toLowerCase()
  if (key === "top_p") return [0.95, 0.9, 0.8, 1]
  if (key === "temperature") return [0.2, 0.5, 0.8, 1]
  if (!value) return [1, 2, 3]
  if (Number.isInteger(value)) {
    if (value === 1) return [2, 3, 4]
    return [Math.floor(value / 2), value * 2, value * 4, Math.floor(value / 4), Math.floor(value / 8)]
  }
  return [value / 2, value * 2, value * 4].map(v => Number(v.toPrecision(8)))
}

function Results({ project, team, worker, refresh, loop }: TaskProps & { loop: TeamLoop }) {
  const action = useAction()
  const [review, setReview] = useState(false)
  const { plan, runs, state, winner } = loop
  const { config, setting } = plan
  const metric = config.metric
  const params = { project, id: team.id, worker: worker.id }
  const running = state === "running"
  return <section className="grid min-w-0 gap-2 border-b pb-4 [overflow-wrap:anywhere]" aria-live="polite">
    <div className="flex flex-wrap items-center gap-2">
      <h3 className="mr-auto font-medium">{metrics[metric]} · {setting.name}</h3>
      {running && <Button variant="outline" size="sm" loading={action.going} onClick={() => void action.run(async () => {
        await call("team_control", { ...params, action: "stop_terminal" })
        refresh()
      })}><Square />Stop experiment</Button>}
    </div>
    {winner && <div className="flex flex-wrap items-center gap-2">
      <span className="text-lg font-medium tabular-nums">{format(winner.baseline, metric)} → {format(winner.score, metric)}</span>
      <span className="inline-flex items-center gap-1 text-xs text-success"><Check className="size-3.5" />Verified on repeat</span>
    </div>}
    <p className={cn("text-xm", state === "failed" ? "text-destructive" : "text-muted-foreground")}>{loop.reason}</p>
    <div className="text-xs text-muted-foreground">
      {runs.length} / {plan.maxRuns} runs · {loop.retries} retries · {loop.requests} agent requests
    </div>
    {loop.fallback && <p className="text-xs text-warning">{loop.fallback}</p>}
    <div className="max-h-80 divide-y overflow-auto text-xs">
      {runs.map((run, i) => <details key={i} className="py-2">
        <summary className="cursor-pointer rounded-sm focus-ring">
          <span className="inline-flex w-[calc(100%-1.3rem)] flex-wrap items-center gap-2 tabular-nums">
            <span className="mr-auto">{run.label} · {run.setting}</span>
            <strong>{format(run.value, metric)}</strong>
            <span className="text-muted-foreground">{run.total ? run.passed + "/" + run.total + " passed" : "Exit " + run.code}</span>
            <span className={cn("capitalize", run.verdict === "improved" && "text-success",
              ["regression", "failed", "worse", "inconclusive"].includes(run.verdict) && "text-warning")}>{run.verdict}</span>
          </span>
        </summary>
        {run.reason && <p className="mt-2">{run.reason}</p>}
        <pre tabIndex={0} className="mt-2 max-h-40 overflow-auto rounded-lg bg-muted p-2 whitespace-pre-wrap">{run.output || "No output"}</pre>
      </details>)}
    </div>
    {winner && state === "verified" && <Button className="w-fit" size="sm" onClick={() => setReview(true)}
      disabled={worker.applied || working(worker) || worker.terminal?.running}>Review {setting.name} = {winner.value}</Button>}
    {winner && review && <Review title="Keep this setting in the worktree?" confirm="Keep in worktree" cancel={() => setReview(false)}
      description="Only this value changes. Review the full diff in Changes before applying it to the original checkout."
      submit={async () => {
        await call("keep_team_trial", { ...params, stamp: winner.stamp, approved: true })
        setReview(false)
        refresh()
      }}>
      <code>{setting.path} · line {setting.line}</code>
      <code>{setting.name} · {setting.value} → {winner.value}</code>
      <p>{metrics[config.metric]} · {format(winner.baseline, metric)} → {format(winner.score, metric)}</p>
    </Review>}
    <ProblemNote problem={action.problem} />
  </section>
}

function Controls({ project, team, worker, refresh }: TaskProps) {
  const params = { project, id: team.id, worker: worker.id }
  const { data, problem, reload } = useCall<Setting[]>("team_settings", params)
  const previous = worker.loop?.plan.config
  const [key, setKey] = useState(previous?.setting ?? "")
  const selected = data?.find(s => s.key === key) ?? data?.[0]
  const [metric, setMetric] = useState<Metric>(previous?.metric ?? ({ inference: "p95_ms", agent: "pass_rate", training: "loss" } as const)[team.area])
  const [command, setCommand] = useState(previous?.command ?? "")
  const [values, setValues] = useState("")
  const [trials, setTrials] = useState(previous?.trials ?? 3)
  const [seconds, setSeconds] = useState(previous?.seconds ?? 300)
  const [retries, setRetries] = useState(previous?.retries ?? 1)
  const [advisor, setAdvisor] = useState(previous?.advisor ?? false)
  const [preview, setPreview] = useState<Plan & { diff: string }>()
  const action = useAction()
  const current = selected?.value
  const name = selected?.name
  useEffect(() => {
    if (current === undefined || !name) return
    const suggested = suggestions(name, current).filter(v => v !== current && v > 0 && v <= 1e12)
    setValues(suggested.slice(0, 3).join(", "))
  }, [current, name, selected?.key])
  if (problem) return <ProblemNote problem={problem}><Button variant="link" onClick={reload}>Retry</Button></ProblemNote>
  if (!data) return <p role="status">Looking for numeric settings…</p>
  if (!selected) return <p>No numeric setting found in the assigned files. Use a simple assignment like <code>batch_size = 8</code> or a numeric JSON field. Use Terminal to check other changes.</p>
  const choices = values.split(/[,\uff0c\s]+/).filter(Boolean).map(Number)
  const config: Config = { metric, setting: selected.key, command, trials: Math.min(trials, choices.length), seconds, retries, advisor, values: choices }
  return <form className="grid min-w-0 gap-3" onSubmit={event => {
    event.preventDefault()
    void action.run(async () => setPreview(await call<Plan & { diff: string }>("team_loop_preview", { ...params, config })))
  }}>
    <h3 className="font-medium">Test one setting</h3>
    <label className="grid min-w-0 gap-1.5">Setting
      <select aria-label="Experiment setting" className={selectStyle} value={selected.key} onChange={e => setKey(e.target.value)}>
        {data.map(s => <option key={s.key} value={s.key}>{s.name} = {s.value} · {s.path} · line {s.line}</option>)}
      </select>
    </label>
    <label className="grid gap-1.5">Candidate values
      <Input aria-label="Candidate values" value={values} onChange={e => setValues(e.target.value)} placeholder="2, 4, 8" />
    </label>
    <label className="grid gap-1.5">Metric
      <select className={selectStyle} aria-label="Experiment metric" value={metric} onChange={e => setMetric(e.target.value as Metric)}>
        {Object.entries(metrics).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
      </select>
    </label>
    <label className="grid min-w-0 gap-1.5">Check command
      <Textarea aria-label="Check command" className="min-h-16 font-mono md:text-xm" rows={2} spellCheck={false}
        maxLength={2000} value={command} onChange={e => setCommand(e.target.value)} placeholder="python3 evaluate.py" />
    </label>
    <div className="grid min-w-0 gap-1.5 text-xs text-muted-foreground">
      <p>Exit with 0 and print one JSON object on the last line. Use the same case IDs each time. {metric === "pass_rate" && "Yoomi calculates the pass rate."}</p>
      <code className="break-all rounded-md bg-muted p-2">{JSON.stringify({ ...(metric !== "pass_rate" && { [metric]: metric === "accuracy" ? 0.95 : 1.25 }), cases: { a: true, b: false } })}</code>
    </div>
    <div className="grid grid-cols-3 gap-2">
      {([["Max trials", trials, setTrials, 1, 8], ["Time (sec)", seconds, setSeconds, 5, 1800], ["Retries", retries, setRetries, 0, 2]] as const)
        .map(([label, value, set, min, max]) => <label className="grid min-w-0 gap-1.5" key={label}>{label}
          <Input type="number" aria-label={label} min={min} max={max} value={value} onChange={e => set(Number(e.target.value))} />
        </label>)}
    </div>
    <label className="flex gap-2"><input type="checkbox" checked={advisor} onChange={e => setAdvisor(e.target.checked)} />
      Ask {identity(worker, worker.accountName)} to choose each next value</label>
    <p className="text-xs text-muted-foreground">{advisor ? "The agent receives numeric choices, the metric and aggregate outcomes only. Usage charges may apply."
      : "Yoomi explores near the best result so far, starting with your first value. No agent calls."}</p>
    <Button type="submit" disabled={!command.trim() || !choices.length} loading={action.going}><FlaskConical />Review experiment</Button>
    <ProblemNote problem={action.problem} />
    {preview && <Review title="Run this experiment?" confirm="Start experiment" cancel={() => setPreview(undefined)}
      description="Each check runs with your local permissions in a fresh Git worktree. Commands can access external resources and incur costs. Only run a trusted, repeatable check."
      consent="I approve these values, the command and the run limits."
      submit={async () => {
        await call("start_team_loop", { ...params, config: preview.config, stamp: preview.stamp, approved: true })
        setPreview(undefined)
        refresh()
      }}>
      <code className="break-all">{team.root} · {team.head.slice(0, 8)}</code>
      <p>{preview.setting.path} · {preview.setting.name} = {preview.setting.value} → {preview.config.values.join(", ")}</p>
      <p>{metrics[preview.config.metric]} · up to {preview.config.trials} candidates, {preview.config.retries} retries total and six repeats, three of the best value and three of the current one.</p>
      <p>At most {preview.maxRuns} command runs in {preview.config.seconds} seconds. Each command has a 3-minute limit.</p>
      {preview.config.advisor && <p>Up to {preview.maxRequests} requests to {identity(worker, worker.accountName)} with numeric choices, metric, area and aggregate results. If unavailable, Yoomi can continue locally.</p>}
      <pre className="rounded-lg bg-muted p-3 whitespace-pre-wrap">{preview.config.command}</pre>
      <p>Baseline uses this worktree’s current patch. No changes are kept automatically. You can review the aggregate results before including them in a follow-up.</p>
      {preview.diff && <pre tabIndex={0} className="max-h-40 overflow-auto rounded-lg bg-muted p-3 text-xs">{preview.diff}</pre>}
    </Review>}
  </form>
}

export function TeamLab(props: TaskProps) {
  const { worker } = props
  const busy = working(worker) || worker.terminal?.running
  return <section className="min-h-0 min-w-0 flex-1 overflow-auto p-4 text-xm">
    <div className="grid min-w-0 gap-4">
      <h2 className="font-medium">Automatic experiments</h2>
      {worker.loop && <Results {...props} loop={worker.loop} />}
      {!worker.edit ? <p>Choose a worker with editing enabled to compare settings.</p>
        : worker.applied ? <p>Undo this patch before trying more settings.</p>
        : busy ? !worker.loop && <p>Wait for this task to finish before starting an experiment.</p>
        : <Controls {...props} key={worker.events.length} />}
    </div>
  </section>
}
