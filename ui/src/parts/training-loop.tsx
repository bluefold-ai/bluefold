import { useState } from "react"
import { Eye, Play } from "lucide-react"
import { call, useAction, useCall, type Computer, type LoopTarget, type Round, type Run, type Task, type TrainingLoop } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { count, madeWith, moment, number, settingNames, shortModel } from "@/lib/words"
import { at, go } from "@/route"
import { AgentFields, profileName, useTaskAgent } from "./agent-switcher"
import { EditExperiment } from "./code-launch"
import { ProblemNote } from "./state"
import { trainingBaseline } from "./training-code-comparison"
import type { TrainingReport } from "./training-workflow"

const goals: Record<string, string> = { quality: "Practice accuracy", speed: "Token throughput", memory: "GPU memory" }
const settings = { auto: "Suggested changes", learningRate: "Learning rate", batch: "Rows per step", maxSteps: "Steps" }
const local = "@local"
const link = "w-fit underline underline-offset-2 focus-ring"
const destination = (t: LoopTarget | null) => t ? t.name + " (" + t.host + ") · GPU " + t.index + " · " + t.nameOfGPU + " · " + number(t.memory) + " MiB" : "This computer"

type Config = {
  reading_draft?: string
  project: string; run: string; goal: string; setting: string; values: number[] | null; on: string | null
  runs: number; minutes: number; agent: string; model?: string | null; effort?: string | null; _account?: string; _route?: string
}
type Preview = {
  stamp: string; target: LoopTarget | null; needsReference: boolean; diagnosis: string; message: string
  trainRows: number; practiceRows: number; candidates: { setting: string; before: number; after: number; reason: string }[]
}

function ReviewLoop({ config, recipient, disabled, onStart }: {
  config: Config; recipient: string; disabled: boolean; onStart: (id: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [approved, setApproved] = useState(false)
  const { data, problem } = useCall<Preview>(open ? "training_loop_preview" : null, config)
  const action = useAction()
  const guided = config.agent !== "fixed"
  const start = () => {
    if (!data?.candidates.length || disabled || !approved || action.going) return
    setApproved(false)
    void action.run(async () => {
      const session = await call<Task>("start_training_loop", { ...config, stamp: data.stamp, approved: true })
      onStart(session.id)
    })
  }
  return <Dialog open={open} onOpenChange={next => {
    if (!action.going) { setOpen(next); setApproved(false); action.clear() }
  }}>
    <DialogTrigger asChild><Button disabled={disabled}><Eye />Preview training loop</Button></DialogTrigger>
    <DialogContent showCloseButton={!action.going} className="grid-cols-[minmax(0,1fr)] text-xm [overflow-wrap:anywhere] sm:max-w-2xl">
      <DialogHeader>
        <DialogTitle>Review auto training</DialogTitle>
        <DialogDescription>{config.run} · {goals[config.goal]} · Up to {count(config.runs, "trial")} in {count(config.minutes, "minute")}, including setup time.</DialogDescription>
      </DialogHeader>
      <ProblemNote problem={problem} />
      {!data && !problem && <p role="status">Checking the baseline and earlier trials…</p>}
      {data && <>
        <section aria-label="Training destination" className="grid gap-1">
          <p className="font-medium">{destination(data.target)}</p>
          {data.target ? <p>Each job transfers its configuration, {count(data.trainRows, "training row")} and {count(data.practiceRows, "practice example")} over SSH. Yoomi may install the trainer and download the model there. GPU charges may apply.</p> : <p>Yoomi collects missing practice answers locally before the first trial.</p>}
          {data.needsReference && <p className="text-warning">One additional reference run trains first on this GPU. Its measurements can change the initial choices below. The same time limit covers all jobs.</p>}
          {config.reading_draft && <p>Start {config.reading_draft} first. Try only the step limits below, in order. Stop on a clear gain or incomplete evidence.</p>}
          <p className="text-muted-foreground">The final test stays private. Each trial writes a separate configuration and keeps the baseline intact.</p>
        </section>
        <section aria-label="Candidate changes" className="grid gap-2">
          <h3 className="font-medium">Initial diagnosis</h3>
          <p>{data.diagnosis}</p>
          {config.goal !== "quality" && <p className="text-muted-foreground">Verification requires three or more readings at matching steps.</p>}
          {data.candidates.length ? <ul className="max-h-48 divide-y overflow-y-auto border-y">
            {data.candidates.map(c => <li key={c.setting + c.after} className="grid gap-1 py-2 sm:grid-cols-[13rem_1fr]">
              <span className="font-medium tabular-nums">{settingNames[c.setting]} {number(c.before)} → {number(c.after)}</span>
              <span className="text-muted-foreground">{data.diagnosis.startsWith(c.reason) ? "First suggestion" : c.reason}</span>
            </li>)}
          </ul> : <p role="status">No eligible changes. Try another parameter or range.</p>}
        </section>
        {guided && data.candidates.length > 0 && <section className="grid gap-2">
          <p>Up to one request per trial to <strong className="font-medium">{recipient}</strong>. Updated summaries include settings, aggregate metrics and earlier results. Provider fees may apply.</p>
          <details><summary className="cursor-pointer focus-ring">Preview agent summary</summary>
            <pre className="mt-2 max-h-44 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{data.message}</pre>
          </details>
        </section>}
        {data.candidates.length > 0 && <label className="flex items-start gap-2">
          <input className="mt-1" type="checkbox" disabled={action.going} checked={approved} onChange={e => setApproved(e.target.checked)} />
          <span>I approve {data.target ? "transfers and training on " + data.target.name : "local training"}{guided && " and the agent requests above"}. Yoomi may start each job automatically within this budget.</span>
        </label>}
        <ProblemNote problem={action.problem} />
      </>}
      <DialogFooter>
        <Button variant="outline" disabled={action.going} onClick={() => { setApproved(false); setOpen(false) }}>Back to settings</Button>
        {!!data?.candidates.length && <Button disabled={!approved || disabled || action.going} loading={action.going} onClick={start}><Play />Start auto training</Button>}
      </DialogFooter>
    </DialogContent>
  </Dialog>
}

function Option({ label, entries, value, set }: { label: string; entries: [string, string][]; value: string; set: (s: string) => void }) {
  return <Field>
    <FieldLabel>{label}</FieldLabel>
    <Select value={value} onValueChange={set} disabled={!entries.length}>
      <SelectTrigger aria-label={label} className="w-full"><SelectValue placeholder="Choose a computer" /></SelectTrigger>
      <SelectContent>{entries.map(([id, name]) => <SelectItem key={id} value={id}>{name}</SelectItem>)}</SelectContent>
    </Select>
  </Field>
}

export function ReadingLoop({ project, draft, baseline, before, after }: {
  project: string; draft: string; baseline: string; before: number; after: number
}) {
  const [runs, setRuns] = useState(1)
  const [minutes, setMinutes] = useState<number | null>(60)
  const schedule = (n: number) => Array.from({ length: n }, (_, i) => Math.round(after + (before - after) * i / n))
  const config = { project, run: baseline, reading_draft: draft, goal: "quality", setting: "maxSteps",
    values: schedule(runs), runs, minutes: minutes ?? 0, agent: "fixed", on: null }
  return <details className="text-xm">
    <summary className="w-fit cursor-pointer rounded-sm text-action-ink focus-ring">Auto training with a budget</summary>
    <div className="mt-2 grid gap-3">
      <p className="text-xs text-muted-foreground">Start with this draft, then try intermediate step limits if needed. Each local trial checks the same practice cases against {baseline}.</p>
      <div className="flex flex-wrap items-end gap-3">
        <Field className="w-auto"><FieldLabel htmlFor="reading-loop-count">Step limits in order</FieldLabel>
          <Select value={String(runs)} onValueChange={value => setRuns(Number(value))}>
            <SelectTrigger id="reading-loop-count"><SelectValue /></SelectTrigger>
            <SelectContent>{Array.from({ length: Math.min(3, Math.abs(before - after)) }, (_, i) => i + 1).map(n =>
              <SelectItem key={n} value={String(n)}>{schedule(n).join(" → ")} · {count(n, "trial")}</SelectItem>)}
            </SelectContent>
          </Select>
        </Field>
        <Field className="w-36"><FieldLabel htmlFor="reading-loop-minutes">Minutes at most</FieldLabel>
          <NumberField id="reading-loop-minutes" min={1} max={1440} value={minutes} onValueChange={setMinutes} />
        </Field>
        <ReviewLoop key={JSON.stringify(config)} config={config} recipient="Local planner"
          disabled={!minutes || !Number.isInteger(minutes) || minutes < 1 || minutes > 1440} onStart={id => go("improve", id)} />
      </div>
    </div>
  </details>
}

export function AutoTraining({ project, runs, initial, onStart }: {
  project: string; runs: Run[]; initial?: string; onStart: (id: string) => void
}) {
  const available = runs.filter(r => r.origin === "made here" && r.state === "finished").reverse()
  const [from, setFrom] = useState(initial ?? available[0]?.run)
  const base = available.find(r => r.run === from) ?? available[0]
  const { data: computers, problem } = useCall<Computer[]>("computers")
  const [destinationId, setDestination] = useState<string>()
  const [goal, setGoal] = useState("quality")
  const [setting, setSetting] = useState("auto")
  const [input, setInput] = useState("")
  const [trials, setTrials] = useState<number | null>(3)
  const [minutes, setMinutes] = useState<number | null>(60)
  const [guided, setGuided] = useState(false)
  const task = useTaskAgent(base?.run)
  if (!base) return <SectionHeader title="Finish a training run first" description="Auto training needs a baseline made in this project with at least 30 practice examples."
    actions={<Button asChild variant="outline"><a href={at("new")}>New run</a></Button>} />

  const hosts = base.tool === "mlx-lm" ? [] : (computers ?? []).filter(c => c.system?.startsWith("Linux") && c.cards.length && !c.trouble)
  const destinations: [string, string][] = hosts.map(c => [c.name, c.name])
  if (!base.computer && !base.exported) destinations.unshift([local, "This computer"])
  const where = destinationId ?? base.computer ?? (base.exported ? "" : local)
  const selected = destinations.some(([id]) => id === where)
  const computer = hosts.find(c => c.name === where)
  const values = input.trim() ? input.split(",").map(v => Number(v.trim())) : null
  const invalid = values && (values.length > 8 || values.some(v => !Number.isFinite(v) || v <= 0 || (setting !== "learningRate" && !Number.isInteger(v))))
  const ready = selected && !invalid && trials && minutes && (!guided || task.active)
  const recipient = [task.title, profileName(task.selected), task.names.model, task.names.effort].filter(Boolean).join(" · ")
  const config: Config = {
    project, run: base.run, goal, setting, values, on: where === local ? null : where, runs: trials ?? 0, minutes: minutes ?? 0,
    ...(guided && task.active ? { agent: task.active.agent, model: task.active.model, effort: task.active.effort, _account: task.selected?.profile?.id, _route: task.active.routingTask } : { agent: "fixed" }),
  }
  return <section aria-label="Auto training setup" className="grid min-w-0 gap-4">
    <p className="max-w-[76ch] text-sm text-muted-foreground">Train one change at a time and compare the same practice questions. Stop on a clear gain without regressions, insufficient evidence or the budget limit. Fewer than five fixes can be luck and only make a candidate.</p>
    <div className="grid gap-4 sm:grid-cols-2">
      <div className="grid min-w-0 content-start gap-2">
        <Option label="Baseline run" entries={available.map(r => [r.run, r.run])} value={base.run} set={v => { setFrom(v); setDestination(undefined) }} />
        <FieldDescription className="[overflow-wrap:anywhere]"><a className={link} href={at("runs", base.run)}>{shortModel(base.model)}</a> · {madeWith(base)} · {base.computer || "This computer"}</FieldDescription>
      </div>
      <div className="grid min-w-0 content-start gap-2">
        <Option label="Training computer" entries={destinations} value={selected ? where : ""} set={setDestination} />
        {base.tool === "mlx-lm" ? <FieldDescription>MLX-LM runs on this computer only.</FieldDescription> :
          <FieldDescription className="[overflow-wrap:anywhere]">{computer ? [...new Set(computer.cards.map(card => card.name))].join(", ") :
            selected ? "Use a saved Linux computer for remote GPU training." : "Choose a Linux computer with a visible NVIDIA GPU."} <a href={at("computers")} className={link}>Manage SSH computers</a></FieldDescription>}
        <ProblemNote problem={problem} />
      </div>
      <Option label="Optimization goal" entries={Object.entries(goals)} value={goal} set={setGoal} />
      <Option label="Trial parameter" entries={Object.entries(settings)} value={setting} set={key => { setInput(""); setSetting(key) }} />
      {setting !== "auto" && <Field className="sm:col-span-2">
        <FieldLabel htmlFor="loop-values">Trial values</FieldLabel>
        <Input id="loop-values" value={input} aria-invalid={!!invalid} onChange={e => setInput(e.target.value)}
          placeholder={setting === "batch" ? "2, 4, 8" : setting === "learningRate" ? "0.00001, 0.00005" : "40, 80, 120"} />
        {invalid ? <p role="alert" className="text-xs text-destructive">Enter one to eight positive {setting === "learningRate" ? "numbers" : "whole numbers"}, separated by commas.</p>
          : <FieldDescription>Enter up to eight values separated by commas, or leave blank for suggestions.</FieldDescription>}
      </Field>}
      <Field><FieldLabel htmlFor="loop-trials">Trial limit</FieldLabel><NumberField id="loop-trials" min={1} max={8} value={trials} onValueChange={setTrials} /></Field>
      <Field><FieldLabel htmlFor="loop-minutes">Minutes at most</FieldLabel><NumberField id="loop-minutes" min={1} max={1440} value={minutes} onValueChange={setMinutes} /></Field>
    </div>
    <div className="flex min-w-0 flex-wrap items-center gap-2 border-t pt-3">
      <div role="group" aria-label="Who plans" className="flex w-fit rounded-lg bg-muted p-0.5">
        {["Local planner", "Use agent"].map((label, i) => <button type="button" key={label} aria-pressed={guided === !!i}
          className="rounded-md px-3 py-1 text-xm text-muted-foreground focus-ring aria-pressed:bg-background aria-pressed:text-foreground aria-pressed:shadow-sm"
          onClick={() => setGuided(!!i)}>{label}</button>)}
      </div>
      {guided && <AgentFields task={task} label="Auto training" disabled={false} />}
      <div className="ml-auto">
        <ReviewLoop key={JSON.stringify([config, recipient])} config={config} recipient={recipient} disabled={!ready} onStart={onStart} />
      </div>
    </div>
    <p className="text-xs text-muted-foreground">{guided ? "Your agent may choose a listed change or stop. Review what it will receive before starting." : "The local planner ranks trials without calling an agent."} Previewing starts no training.</p>
  </section>
}

export function LoopProgress({ loop, live }: { loop: TrainingLoop; live: boolean }) {
  return <section aria-label="Training loop" className="grid min-w-0 gap-1 text-sm [overflow-wrap:anywhere]">
    <p className="font-medium">{goals[loop.goal]} · {destination(loop.target)}</p>
    <p className="text-muted-foreground">{loop.needsReference ? "GPU reference" : "Baseline"} {loop.baseline
      ? <a className={link} href={at("runs", loop.baseline)}>{loop.baseline}</a> : "pending"}
      {loop.deadline && <> · Deadline {moment(new Date(loop.deadline * 1000).toISOString())}</>}
    </p>
    {live && <p role="status">{loop.phase}</p>}
  </section>
}

export function RoundEvidence({ round, loop, report }: { round: Round; loop: TrainingLoop; report?: TrainingReport }) {
  const { result, review } = round
  const gain = result && result.before != null && result.after != null
    ? result.label + " · " + number(result.before) + " → " + number(result.after) + " " + result.unit : null
  const paired = result?.paired ? count(result.paired, "paired answer") + " · " + result.fixed + " fixed · " + result.regressed + " regressed" : null
  const instruction = result ? [
    "Investigate this " + goals[loop.goal].toLowerCase() + " experiment using the attached training code.",
    ...Object.entries(round.changed ?? {}).map(([key, value]) => "Trial setting " + key + " = " + value),
    result.status + " · " + result.reason, gain, paired,
    "Propose one isolated change and a reproducible verification check. Preserve the model, seed and data splits. Keep the final test untouched."
  ].filter(Boolean).join("\n") : ""
  return <div className="mt-2 grid min-w-0 gap-2 text-xm">
    {round.patch && <details>
      <summary className="w-fit cursor-pointer font-medium focus-ring">Training configuration diff</summary>
      <pre className="mt-2 overflow-x-auto rounded-md bg-muted p-3 text-xs" aria-label="Changes to config.yaml">{round.patch}</pre>
    </details>}
    {review && <details>
      <summary className="w-fit cursor-pointer font-medium focus-ring">Agent assessment</summary>
      <dl className="mt-2 grid gap-1.5">
        {(["observation", "hypothesis", "check", "stop"] as const).map((key, i) =>
          <div key={key}><dt className="font-medium text-foreground">{["Observation", "Hypothesis", "Verification", "Stop condition"][i]}</dt><dd>{review[key]}</dd></div>)}
      </dl>
    </details>}
    {result && <>
      <div className="flex flex-wrap items-baseline gap-2 text-foreground">
        <Badge variant={result.status === "improved" ? "success" : result.status === "regressed" || result.status === "failed" ? "danger" : "secondary"}>
          {result.status[0].toUpperCase() + result.status.slice(1)}
        </Badge>
        {gain && <span className="tabular-nums">{gain}{loop.goal !== "quality" && " · " + count(result.samples, "matched reading")}</span>}
      </div>
      {result.before != null && result.after != null && <div className="grid max-w-xl gap-1 text-xs tabular-nums" role="group" aria-label={"Measured " + result.label}>
        {[result.before, result.after].map((value, index) => {
          const ceiling = loop.goal === "quality" ? result.paired : result.unit === "%" ? 100 : Math.max(result.before!, result.after!)
          return <div key={index} className="grid grid-cols-[5rem_minmax(0,1fr)_auto] items-center gap-2">
            <span>{index ? "Trial" : "Reference"}</span>
            <span className="h-2 overflow-hidden rounded-sm bg-muted" aria-hidden="true">
              <span className={index ? "block h-full bg-chart-3" : "block h-full bg-chart-1"} style={{width: (ceiling > 0 ? value / ceiling * 100 : 0) + "%"}} />
            </span>
            <span className="min-w-20 text-right">{number(value)}{loop.goal === "quality" ? " / " + result.paired : result.unit === "%" ? "%" : " " + result.unit}</span>
          </div>
        })}
      </div>}
      {paired && <p className="tabular-nums">{paired}</p>}
      <p>{result.reason}</p>
      <div className="flex flex-wrap items-center gap-3">
        {round.run && loop.baseline && result.status !== "failed" && <a className={link} href={at("training-compare", round.run, loop.baseline)}>Compare practice answers</a>}
        <EditExperiment label="Review in Code" experiment={{ workspace: "training", name: "Auto training review", instruction, baseline: report && trainingBaseline(report) }} />
      </div>
    </>}
  </div>
}
