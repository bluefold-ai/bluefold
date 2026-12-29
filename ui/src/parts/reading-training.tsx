import { useId, useState } from "react"
import { ArrowRight } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { count, shortModel } from "@/lib/words"
import { MethodSource, readingActions, type MethodInput, type ReadingLaneProps } from "@/parts/reading-source"
import { MissingBaseline, ReadingAnalysis } from "@/parts/reading-analysis"
import { ReadingOutcome, ReadingSuggestion, useReadingPlan } from "@/parts/reading-advisor"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"
import { ReadingLoop } from "./training-loop"

type Baseline = { run: string; model: string; steps: number }
type Preview = {
  stamp: string; before: number; after: number; model: string; method: string
  seed: number; learningRate: number; batch: number; train: number; practice: number
}
type Result = { run: string; created: boolean }
type Link = { baseline: string; excerpt: MethodInput; before: number; after: number }
const small = "text-xs leading-5 text-muted-foreground"

export function ReadingTraining({ project, excerpt, preset, initialBaseline, close, setBusy, onSaved }: ReadingLaneProps) {
  const windows = useNativeWindows()
  const options = useCall<Baseline[]>(windows ? null : "reading_training_options", { project })
  const [choice, choose] = useState(initialBaseline)
  const [value, edit] = useState<string>()
  const [result, saved] = useState<Result>()
  const action = useAction()
  const hint = useId()
  const base = choice ? options.data?.find(row => row.run === choice) : options.data?.find(row => row.steps !== preset) ?? options.data?.[0]
  const local = useReadingPlan(project, "training", base?.run, excerpt)
  const starter = local.data?.value ?? (base && (base.steps === 1 ? 2 : Math.floor(base.steps / 2)))
  const steps = Number(preset ?? value ?? starter)
  const invalid = !Number.isInteger(steps) || steps < 1 || steps > 10_000_000
  const issue = invalid ? "Enter a whole number from 1 to 10,000,000." :
    steps === base?.steps ? (preset == null ? "Choose a different step count to compare." :
      "This run already uses the saved limit. Choose a run with a different step count.") : null
  const args = { project, run: base?.run, steps, excerpt }
  const preview = useCall<Preview>(base && !issue && !result && !local.loading ? "preview_reading_training" : null, args)
  const plan = preview.data
  const problem = options.problem ?? preview.problem ?? action.problem

  function save() {
    if (!plan || problem || action.going) return
    setBusy(true)
    void action.run(async () => {
      saved(await call<Result>("draft_reading_training", { ...args, stamp: plan.stamp, approved: true }))
      onSaved()
    }).finally(() => setBusy(false))
  }

  if (result) return <div role="status" className="grid gap-2 text-sm">
    <p>{result.created ? "Draft saved. Start training when you’re ready." : "You already saved this trial."}</p>
    <Button asChild className="justify-self-start">
      <a href={at("runs", result.run)} onClick={close}>Open {result.run}<ArrowRight /></a>
    </Button>
  </div>
  if (windows) return <p className={small}>Open Bluefold in WSL 2 to prepare a local training run on Windows.</p>
  if (options.problem) return <ProblemNote problem={options.problem}><Button variant="outline" size="sm" onClick={options.reload}>Refresh</Button></ProblemNote>
  if (!options.data) return <p role="status" className={small}>Finding finished training runs…</p>
  if (!base && options.data.length) return <MissingBaseline
    rows={options.data.map(t => ({ key: t.run, label: t.run + " · " + shortModel(t.model) }))} choose={key => { choose(key); edit(undefined); action.clear() }} />
  if (!base) return <div className="grid gap-2 text-sm">
    <p>Finish a local training run in this project to use it as a baseline.</p>
    <Button asChild variant="outline" className="justify-self-start">
      <a href={at("runs")} onClick={close}>Open training runs<ArrowRight /></a>
    </Button>
  </div>
  return <section aria-label="Training steps experiment" className="grid min-w-0 gap-3">
    <fieldset disabled={action.going} className="grid min-w-0 gap-3 sm:grid-cols-[minmax(0,1fr)_8rem]">
      <label className="grid min-w-0 gap-1.5 text-xm font-medium">
        Baseline run
        <select value={base.run}
          className="h-control-md min-w-0 w-full truncate rounded-md border border-input bg-field-surface px-2 font-normal focus-ring"
          onChange={e => { choose(e.target.value); edit(undefined); action.clear() }}>
          {options.data.map(row => <option key={row.run} value={row.run}>
            {row.run} · {shortModel(row.model)} · {count(row.steps, "step")}
          </option>)}
        </select>
      </label>
      <label className="grid min-w-0 gap-1.5 text-xm font-medium">
        New step limit
        <Input type="number" min={1} max={10000000} step={1} disabled={preset != null} value={preset ?? value ?? starter}
          aria-invalid={!!issue} aria-describedby={hint}
          onChange={e => { edit(e.target.value); action.clear() }} />
      </label>
    </fieldset>
    <ReadingSuggestion project={project} lane="training" baseline={base.run} excerpt={excerpt} local={local}
      current={steps} apply={n => { edit(String(n)); action.clear() }} />
    <p id={hint} className={issue ? "text-xs text-destructive" : small}>
      {issue ?? "Change only the step limit. Other settings stay fixed."}
    </p>
    <div aria-live="polite" className="grid min-w-0 gap-1 border-y py-3 text-xm">
      {plan && <>
        <h3 className="font-medium tabular-nums">Training steps · {plan.before} → {plan.after}</h3>
        <p className={small + " [overflow-wrap:anywhere]"}>Fixed · {plan.model} · {plan.method.toUpperCase()} · {count(plan.train, "training row")} · Seed {plan.seed} · Batch {plan.batch} · Learning rate {plan.learningRate}</p>
        <p>Compare accuracy on the same {count(plan.practice, "practice case")}. This draft won’t score the test set.</p>
      </>}
      {!issue && !plan && !problem && <p className={small}>Checking the baseline and passage…</p>}
      {issue && <p className={small}>Baseline · {count(base.steps, "step")}</p>}
    </div>
    <ReadingAnalysis project={project} lane="training" baseline={base.run} value={steps} enabled={!!plan} busy={action.going} close={close} />
    <ProblemNote problem={problem} />
    <div className={readingActions}>
      <p className={small + " mr-auto"}>Saves a local job and source link. Training starts separately.</p>
      {problem && <Button variant="ghost" size="sm" onClick={() => {
        options.reload(); preview.reload(); action.clear()
      }}>Refresh</Button>}
      <Button disabled={!plan || !!problem} loading={action.going} onClick={save}>Save training draft</Button>
    </div>
  </section>
}

export function TrainingMethod({ project, run, baseline, ready, finished = true }: {
  project: string; run: string; baseline?: string | null; ready?: boolean; finished?: boolean
}) {
  const windows = useNativeWindows()
  const { data } = useCall<Link | null>("reading_training_source", { project, run })
  if (!data || (baseline !== undefined && data.baseline !== baseline)) return null
  return <section aria-label="Research method" className="grid min-w-0 gap-1.5 border-l-2 border-action-ink pl-3">
    <p className={small}>Training steps · {data.before} → {data.after} · <a className="underline underline-offset-2 focus-ring" href={at("runs", data.baseline)}>Baseline {data.baseline}</a></p>
    <MethodSource excerpt={data.excerpt} />
    {finished && !ready && <ReadingOutcome project={project} lane="training" id={run} />}
    {ready && !windows && <ReadingLoop key={run} project={project} draft={run} baseline={data.baseline}
      before={data.before} after={data.after} />}
  </section>
}
