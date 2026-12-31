import { useEffect, useRef, useState } from "react"
import { Bot, CheckCheck, ChevronRight, Database, FlaskConical, Gauge, SlidersHorizontal, TriangleAlert, Activity } from "lucide-react"
import { call, useAction, useCall, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"
import { count, number, settingNames } from "@/lib/words"
import { readings } from "@/lib/inference-agent"
import type { Evidence } from "@/lib/inference-agent-evidence"
import { trainingEvidence } from "@/lib/training-agent-evidence"
import { withPracticeEvidence, type PracticeReport } from "@/lib/training-practice-evidence"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"
import { Approval } from "./agent-approval"
import { useAgentChoice } from "./agent-switcher"
import { ProblemNote } from "./state"
import { MetricDiagnosis, type Analysis, type Finding as Pattern } from "./metric-diagnosis"
import { EditExperiment } from "./code-launch"
import { FlowAgent } from "./inference-flow-agent"
import { trainingBaseline } from "./training-code-comparison"
import { TrainingHardware, type Hardware } from "./training-hardware"
import { TrainingSweep } from "./training-sweep"
import { TrainingMemory } from "./training-memory"
import { TrainingInvestigation } from "./training-investigation"
import { TrainingMetrics, type MetricSeries } from "./training-metrics"

const stages = [
  ["data", "Data", Database], ["recipe", "Recipe", SlidersHorizontal], ["train", "Train", Activity],
  ["validate", "Validate", Gauge], ["verify", "Verify", CheckCheck]
] as const
type Stage = typeof stages[number][0]
type Summary = { key: string; label: string; count: number; first: number; last: number; firstStep: number; lastStep: number; best: number | null; bestStep: number | null }
type Finding = { stage: Stage; code: string; level: "critical" | "warning" | "info"; title: string; detail: string; action: string; change: Record<string, number> | null }
type Change = { setting: string; before: number; after: number }
type TrialOptions = { values: Record<string, number>; stamp: string }
type Score = { rows?: number; matches?: number; practiceLossAfter?: number }
type Packet = { message: string; stamp: string }
type Source = { project?: string; run: string | null; path?: string }
export type TrainingReport = {
  analysis?: Analysis; state?: string | null
  metricSeries?: MetricSeries[]
  hardware?: Hardware
  trialOptions?: TrialOptions | null
  experiment?: Change & { code: string; fixed: Record<string, number>; check: string } | null
  projectHint?: string
  recipe: { framework: string | null; method: string | null; tuning: string | null; signals: string[]; notes: string[]; settings: Record<string, number> }
  data: { train?: number; practice?: number }; practice: Record<string, Score>; metrics: Summary[]
  step: number | null; findings: Finding[]; trial: Change & { stamp: string } | null; remote: boolean
  comparison: Change & { run: string; scores: [Score, Score] } | null; review: Packet | null
}

function changeText(c: Change) {
  return (settingNames[c.setting] ?? c.setting) + " " + number(c.before) + " → " + number(c.after)
}

function scoreText(score?: Score) {
  return score && score.matches != null && score.rows ? score.matches + " of " + score.rows + " right" : "No score"
}

function Coach({ source, packet, baseline, close }: { source: Source; packet: Packet; baseline?: ReturnType<typeof trainingBaseline>; close: () => void }) {
  const { ask } = useAgentChoice()
  const action = useAction()
  const [advice, setAdvice] = useState<Record<string, string>>()
  const plan = advice ? ["Review this post-training experiment against the selected trainer files.",
    ...Object.entries(advice).map(([key, value]) => key + " · " + value),
    "Propose one minimal change with a reproducible check. Keep the original data splits and final test untouched."].join("\n") : ""
  return <Dialog open onOpenChange={open => { if (!open) close() }}>
    <DialogContent className="sm:max-w-2xl">
      <DialogHeader>
        <DialogTitle>{advice ? "Your agent’s proposed experiment" : "Review the training summary"}</DialogTitle>
        <DialogDescription>{advice ? "A suggestion for this snapshot. No settings changed." :
          "Only the text below goes to your agent. It excludes source files, examples, paths, model names and final test results."}</DialogDescription>
      </DialogHeader>
      {advice ? <><dl className="grid gap-3 text-sm">{Object.entries(advice).map(([key, value]) => <div key={key}>
        <dt className="font-medium capitalize">{key}</dt><dd className="whitespace-pre-line text-muted-foreground [overflow-wrap:anywhere]">{value}</dd>
      </div>)}</dl>
        <div className="flex flex-wrap items-center gap-2">
          <CopyButton value={plan} label="Copy agent experiment" />
          <EditExperiment label="Review in Code" experiment={{ workspace: "training", name: "Agent experiment", instruction: plan, baseline }} />
        </div>
      </> : <>
        <pre className="max-h-56 overflow-y-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{packet.message}</pre>
        <Approval label="Training" description="Send this summary to" action="Suggest an experiment" busy={action.going} ready
          send={choice => void action.run(async () => setAdvice(await ask<Record<string, string>>("review_training", {
            ...source, stamp: packet.stamp, approved: true
          }, choice)))} />
        <ProblemNote problem={action.problem} />
      </>}
    </DialogContent>
  </Dialog>
}

export function NewTrial({ source, trial, options, preset, proposed, onClose }: {
  source: Source; trial: TrainingReport["trial"]; options: TrialOptions; preset?: Change; proposed?: boolean
  /** Home provides its own trigger to refresh the source before opening this dialog. */
  onClose?: () => void
}) {
  const [open, setOpen] = useState(!!onClose)
  const initial = preset ?? trial
  const [key, pick] = useState(initial?.setting ?? "maxSteps")
  const [text, edit] = useState(initial ? String(initial.after) : "")
  const action = useAction()
  const before = options.values[key], after = Number(text)
  const suggested = trial && key === trial.setting && after === trial.after
  const valid = Number.isFinite(after) && after > 0 && after !== before && (key === "learningRate" || Number.isInteger(after))
  const create = () => action.run(async () => {
    const proposal = trial && suggested ? { stamp: trial.stamp } : { stamp: options.stamp, change: { [key]: after } }
    const made = await call<{run: string}>("draft_training_trial", { ...source, ...proposal, approved: true })
    go("runs", made.run)
  })
  return <>
    {!onClose && <Button size="sm" variant={trial || proposed ? "default" : "outline"} onClick={() => { action.clear(); setOpen(true) }}>
      <FlaskConical />{proposed ? "Review proposed trial" : preset ? "Review suggested change" : trial ? "Review trial" : "Plan a trial"}
    </Button>}
    <Dialog open={open} onOpenChange={next => { setOpen(next); if (!next) onClose?.() }}>
      <DialogContent>
        <DialogHeader><DialogTitle>Draft one change from {source.run}</DialogTitle>
          <DialogDescription>Keep the base model, data splits, seed and all other settings. Start training separately after you review the draft.</DialogDescription>
        </DialogHeader>
        <div className="grid grid-cols-2 gap-3 text-xm">
          <label className="grid gap-1.5">Setting
            <Select value={key} onValueChange={v => { pick(v); edit(trial?.setting === v ? String(trial.after) : ""); action.clear() }} disabled={action.going}>
              <SelectTrigger aria-label="Trial setting" className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>{Object.keys(options.values).map(k => <SelectItem key={k} value={k}>{settingNames[k] ?? k}</SelectItem>)}</SelectContent>
            </Select>
          </label>
          <label className="grid gap-1.5">New value
            <Input value={text} inputMode={key === "learningRate" ? "decimal" : "numeric"} placeholder={String(before)}
              disabled={action.going} onChange={e => { edit(e.target.value); action.clear() }} />
          </label>
        </div>
        <p aria-live="polite" className="text-sm font-medium tabular-nums">{valid
          ? changeText({setting: key, before, after})
          : "Current value " + before + ". Enter a different positive " + (key === "learningRate" ? "number." : "whole number.")}</p>
        <p className="text-xm text-muted-foreground">{key === "batch" ? "The step limit stays fixed. Changing the batch size changes the number of examples seen." :
          key === "maxSteps" ? "A new schedule can produce different weights at the same step." : "Compare both runs on the same practice questions before using the final test."}</p>
        <ProblemNote problem={action.problem} />
        <Button className="justify-self-end" loading={action.going} disabled={!valid} onClick={() => void create()}>Create draft</Button>
      </DialogContent>
    </Dialog>
  </>
}

function diagnosisAction(report: TrainingReport, source: Source, example: boolean, windows: boolean, finding: Pattern) {
  if (report.comparison && source.run) return <Button asChild size="sm">
    <a href={at("training-compare", source.run, report.comparison.run)}>Check practice results</a>
  </Button>
  if (finding.code === "validation_divergence" && report.experiment?.code === "validation_rise") return null
  if (example) return <Button asChild size="sm"><a href={at("training-compare", "example")}>Verify on example cases</a></Button>
  const options = report.trialOptions
  if (!options || windows) return <span className="text-muted-foreground">Copy the plan to your trainer.</span>
  let preset: Change | undefined
  if (!report.findings.some(f => f.level === "critical")) {
    const batch = ["training_throughput", "rollout_time"].includes(finding.code) ||
      finding.code.startsWith("drop_") || finding.code.startsWith("spike_train_timing") || finding.primary.endsWith("step_time") ||
      finding.primary.endsWith("time_per_step")
    const rate = ["gradient_loss", "preference_gap", "reward_kl", "policy_clipping"].includes(finding.code) ||
      finding.code.startsWith("spike_")
    const setting = batch ? "batch" : rate ? "learningRate" : undefined
    if (setting) {
      const before = options.values[setting]
      const after = batch ? Math.floor(before / 2) : before / 2
      if (after > 0) preset = { setting, before, after }
    }
  }
  if (!preset) return <span className="text-muted-foreground">Review the plan in your trainer.</span>
  return <NewTrial key={options.stamp + finding.code} source={source} trial={report.trial} options={options} preset={preset} />
}

function Measurements({ metrics }: { metrics: Summary[] }) {
  return <dl className="grid min-w-0 divide-y divide-border text-xs tabular-nums">
    {metrics.map(m => <div key={m.key} className="flex min-w-0 flex-wrap items-baseline justify-between gap-x-5 gap-y-1 py-1.5">
      <dt className="font-medium">{m.label}</dt>
      <dd className="flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
        <span>{m.count > 1 && number(m.first) + " → "}<b className="font-medium text-foreground">{number(m.last)}</b> · step {m.lastStep}</span>
        {m.best != null && m.count > 1 && <span>{["loss", "evalLoss"].includes(m.key) ? "Low" : "High"} {number(m.best)} · step {m.bestStep}</span>}
      </dd>
    </div>)}
  </dl>
}

function StageDetail({ stage, report }: { stage: Stage; report: TrainingReport }) {
  const { data, recipe, practice, metrics } = report
  if (stage === "data") return <p>{data.train ? number(data.train) + " training rows · " + (data.practice ?? 0) + " practice rows." :
    "Split sizes are unknown. Check that validation examples stay out of training."} This view uses aggregate counts and metrics only.</p>
  if (stage === "recipe") return <div className="grid gap-2">
    <p>{recipe.signals.join(" · ") || "No recognized recipe alongside these measurements."}</p>
    <dl className="flex flex-wrap gap-x-5 gap-y-1.5 text-xs">{Object.entries(recipe.settings).map(([key, value]) =>
      <div key={key} className="flex gap-1.5"><dt className="text-muted-foreground">{key === "batch" && !report.data.train ? "Per-device batch" : settingNames[key] ?? key}</dt><dd>{number(value)}</dd></div>)}</dl>
    {recipe.notes.map(note => <p className="text-muted-foreground" key={note}>{note}</p>)}
  </div>
  if (stage === "verify") return <div className="grid gap-1">
    <p>Before training · {scoreText(practice["practice-before"])} &nbsp; After training · {scoreText(practice.practice)}</p>
    <p className="text-muted-foreground">Compare answers on the same practice set. Reserve final test results for a separate check.</p>
  </div>
  const selected = metrics.filter(m => (m.key === "evalLoss") === (stage === "validate"))
  if (selected.length) return <Measurements metrics={selected} />
  const recorded = report.metricSeries?.filter(m => m.phase === stage)
  if (recorded?.length) return <p className="text-muted-foreground">
    {count(recorded.length, stage === "train" ? "training metric" : "validation metric")} recorded. Open Explore metrics for values and trends.
  </p>
  return <p className="text-muted-foreground">{stage === "train" ?
    "Waiting for training metrics. A recipe alone cannot confirm that a run started." : "No validation loss recorded. Check a fixed validation split at regular steps."}</p>
}

export function TrainingWorkflow({ report, source, example = false, pause, seek, paused, job }: {
  paused?: boolean; job?: Run
  report: TrainingReport; source: Source; example?: boolean; pause?: () => void; seek?: (step: number) => void
}) {
  const windows = useNativeWindows()
  const [selected, setSelected] = useState<Stage>()
  const [cited, cite] = useState<Evidence>()
  const detail = useRef<HTMLDivElement>(null)
  const [request, setRequest] = useState<Packet>()
  const { recipe, metrics, step, findings, trial, comparison, experiment } = report
  const validation = metrics.find(m => m.key === "evalLoss")
  const validationMetrics = report.metricSeries?.filter(m => m.phase === "validate").length
  const active = selected ?? findings[0]?.stage ?? (step == null ? "recipe" : "train")
  const labels = {
    data: report.data.train ? count(report.data.train, "row") : "Unknown",
    recipe: [recipe.method, recipe.tuning].filter(Boolean).join(" · ") || recipe.framework || (recipe.signals.length ? "Detected" : "Unknown"),
    train: step == null ? "No steps" : "Step " + number(step),
    validate: validation ? count(validation.count, "check") : validationMetrics ? count(validationMetrics, "metric") : "No loss",
    verify: scoreText(report.practice.practice)
  }
  const hasRollouts = ["GRPO", "RL", "RLHF", "PPO", "RLOO"].includes(recipe.method ?? "") ||
    metrics.some(m => ["reward", "zeroRewardSpread", "completionTruncation", "responseAtLimit"].includes(m.key))
  const finding = findings.find(f => f.code === experiment?.code)
  const combined = experiment?.code === "validation_rise" && report.analysis?.findings.length === 1 &&
    report.analysis.findings[0].code === "validation_divergence"
  const plan = experiment && finding ? [
    finding.title, finding.detail, "Change only " + experiment.setting + " from " + experiment.before + " to " + experiment.after + ".",
    ...Object.entries(experiment.fixed).map(([key, value]) => "Keep " + key + " = " + value), experiment.check
  ] : findings.flatMap(f => [f.title, f.detail, f.action])
  const summary = [recipe.framework, recipe.method, recipe.tuning, report.remote && "Remote mirror"].filter(Boolean).join(" · ")
  const instruction = [example ? "Simulated post-training example" : "Post-training experiment", summary, ...plan, "Keep the model, splits and seed fixed. Reserve the final test for independent verification."].join("\n")
  const baseline = example || comparison ? undefined : trainingBaseline(report)
  const hardware = report.hardware?.diagnosis
  const edit = <EditExperiment label="Edit training code" experiment={{
    workspace: "training", name: finding?.title ?? "Training experiment", baseline,
    instruction: [
      example ? "Simulated training example" : "Post-training experiment",
      "Propose one isolated change to the attached training script or recipe. Leave prior runs and checkpoints untouched.",
      [recipe.method, recipe.tuning].filter(Boolean).join(" · "),
      ...(experiment && finding ? plan : plan.length ? plan.slice(0, 3) : ["Add step timing, validation loss and peak GPU memory logging without changing optimization settings."]),
      ...(hardware && hardware.code === experiment?.code ? hardware.signals.map(s =>
        s.label + " median " + number(s.before) + " → " + number(s.after) + " " + s.unit) : []),
      "Keep the model, splits and seed fixed. Compare validation and practice results. Reserve the final test.",
    ].filter(Boolean).join("\n"),
  }} />
  const draft = !windows && report.trialOptions && <NewTrial key={report.trialOptions.stamp + trial?.stamp} source={source} trial={trial} options={report.trialOptions} />
  // Linked candidates need paired review first. A running mirror or an external
  // log cannot supply a verified local training job for an editable trial.
  const options = !example && !comparison && !report.remote && source.project && source.run ? report.trialOptions : null
  const investigation = <FlowAgent origin={JSON.stringify([source.project, source.path, source.run, example])}
    sourceId={source.project && source.run ? "run:" + source.run : undefined}
    pause={pause} snapshot={async () => {
      const data = trainingEvidence(report, active, example)
      if (comparison && source.project && source.run && comparison.scores.every(s => s.rows)) {
        const pair = await call<PracticeReport>("training_comparison", {
          project: source.project, candidate: source.run, baseline: comparison.run,
        })
        return withPracticeEvidence(data, pair)
      }
      if (options) data.settings = options.values
      return data
    }} locate={row => {
      if (row.stage) setSelected(row.stage)
      if (row.step != null) seek?.(row.step)
      cite(row)
      requestAnimationFrame(() => detail.current?.scrollIntoView({ block: "nearest" }))
    }} handoff={({ finding: { setting, value } }, goal) => <>
      {options && setting && setting !== "none" && value != null && <>
        <p className="w-full font-medium tabular-nums">{changeText({ setting, before: options.values[setting], after: value })}</p>
        <NewTrial source={source} options={options} trial={null} proposed
          preset={{ setting, before: options.values[setting], after: value }} />
      </>}
      {comparison && source.run && <Button asChild size="sm" variant="outline">
        <a href={at("training-compare", source.run, comparison.run)}>Check paired answers</a>
      </Button>}
      <EditExperiment label="Draft code change" experiment={{ workspace: "training", name: "Post-training experiment", instruction: goal, baseline }} />
    </>} />
  return <section aria-label="Post-training workflow" className="@container grid min-w-0 gap-3 rounded-(--radius-panel) border border-border bg-card p-panel text-xm">
    <SectionHeader title="Post-training workflow" description={summary || "Only observed signals are shown. Select a stage to inspect the evidence."} actions={<>
      <TrainingInvestigation active={active} report={report} source={source} example={example} job={job} paused={paused}
        trial={s => !windows && s.trialOptions && !s.comparison && !s.remote &&
          <NewTrial key={s.trialOptions.stamp} source={source} trial={s.trial} options={s.trialOptions}/>}/>
      {!!report.metricSeries?.length && <TrainingMetrics series={report.metricSeries} />}
      {hasRollouts && <Button asChild size="sm" variant="outline"><a href={at("watch", "inspect", "rollouts")}>Inspect rollouts</a></Button>}
      {!experiment && !comparison && edit}
      {!experiment && plan.length > 0 && <CopyButton value={instruction} label="Copy experiment plan" />}
      {!windows && report.review && <Button variant="ghost" size="sm" title="Review the full summary once with your default agent"
        onClick={() => setRequest(report.review ?? undefined)}><Bot />Quick suggestion</Button>}
      {!windows && source.project && source.run && report.trialOptions && !comparison && <TrainingSweep key={source.run} project={source.project} run={source.run} />}
      {!trial && draft}
    </>} />
    {report.projectHint && <p className="text-xs text-muted-foreground">Project hint · {report.projectHint}. The recipe could not be linked to this run. Its settings are excluded.</p>}
    <div role="group" aria-label="Training stages" className="flex min-w-0 flex-col gap-1 @2xl:flex-row @2xl:items-center">
      {stages.map(([key, name, Icon], index) => {
        const warning = findings.some(f => f.stage === key && f.level !== "info")
        return <div key={key} className="flex min-w-0 items-center gap-1 @2xl:contents">
          {index !== 0 && <ChevronRight aria-hidden className="hidden size-3.5 shrink-0 text-subtle-foreground @2xl:block" />}
          <button type="button" aria-pressed={active === key} onClick={() => { setSelected(key); cite(undefined) }}
            className={cn("focus-ring flex min-w-0 flex-1 items-center justify-between gap-1.5 rounded-lg border border-border bg-background px-3 py-2 text-left transition-colors hover:bg-control-hover @2xl:grid",
              active === key && "border-chart-4 bg-chart-primary-fill ring-1 ring-chart-4/15")}>
            <span className="flex items-center gap-1.5 font-medium"><Icon aria-hidden className="size-3.5 shrink-0" />{name}
              {warning && <TriangleAlert aria-label="Needs review" className="size-3.5 text-warning" />}</span>
            <span className="min-w-0 truncate text-xs text-muted-foreground tabular-nums">{labels[key]}</span>
          </button>
        </div>
      })}
    </div>
    <div ref={detail} className="grid min-w-0 grid-cols-1 items-start gap-3 leading-5 @2xl:grid-cols-[minmax(0,1fr)_auto]">
      <div className="grid min-w-0 gap-2">
        {cited && <section aria-label="Cited training evidence" className="border-l-2 border-action pl-3 text-xs">
          <strong className="font-medium">Snapshot · {cited.label}</strong>
          <p className="text-muted-foreground tabular-nums">{readings(cited)}</p>
        </section>}
        <StageDetail report={report} stage={active} />
      </div>
      <div className="flex min-w-0 flex-wrap gap-1">{investigation}</div>
    </div>
    {report.analysis && <MetricDiagnosis analysis={report.analysis} source={source} baseline={baseline} example={example}
      watchable={!example && !!source.run && (!!source.path || report.state === "running")}
      actions={item => diagnosisAction(report, source, example, windows, item)} />}
    {report.hardware && <TrainingHardware data={report.hardware} baseline={baseline} example={example} linked={!!experiment && experiment.code === report.hardware.diagnosis?.code && !source.project} />}
    <TrainingMemory project={example ? undefined : source.project} run={comparison?.run ?? source.run} proposed={experiment}>
    {experiment && finding && <section aria-label="Recommended trial" className="grid min-w-0 gap-2 border-t border-border pt-3 leading-5">
      {!combined && !finding.code.startsWith("hardware_") && <>
        <h3 className="flex items-center gap-2 font-medium"><TriangleAlert aria-hidden className={cn("size-4 shrink-0", finding.level === "critical" ? "text-destructive" : "text-warning")} />{finding.title}</h3>
        <p className="text-muted-foreground">{finding.detail}</p>
      </>}
      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2 border-l-2 border-chart-4 pl-3">
        <div className="grid min-w-0 flex-1 basis-72 gap-1">
          <p className="font-medium tabular-nums">{changeText(experiment)}
            {experiment.setting === "maxSteps" && <span className="font-normal text-muted-foreground"> · {count(experiment.before - experiment.after, "fewer step", "fewer steps")}</span>}
          </p>
          {!combined && !finding.code.startsWith("hardware_") && <p>{experiment.check}</p>}
          {!trial && !example && <p className="text-xs text-muted-foreground">Keep the model, splits, seed and other settings fixed.</p>}
        </div>
        <div className="flex flex-wrap items-center gap-1">
          {edit}
          <CopyButton value={instruction} label="Copy experiment plan" />
          {trial && draft}
          {example && <Button asChild size="sm"><a href={at("training-compare", "example")}>Compare example answers</a></Button>}
        </div>
      </div>
    </section>}
    </TrainingMemory>
    {comparison && <div className="grid gap-1 border-t border-border pt-3">
      <h3 className="font-medium">Compared with <a className="underline" href={at("runs", comparison.run)}>{comparison.run}</a> · {changeText(comparison)}</h3>
      <p>Practice answers · {comparison.scores.map(s => scoreText(s)).join(" → ")}</p>
      <p>Practice loss · {comparison.scores.map(s => s.practiceLossAfter != null ? number(s.practiceLossAfter) : "Missing").join(" → ")}</p>
      <p className="text-muted-foreground">Check paired answers for regressions before changing the recipe again.</p>
      {source.run && <Button asChild size="sm" className="mt-1 justify-self-start">
        <a href={at("training-compare", source.run, comparison.run)}>Review paired answers</a>
      </Button>}
    </div>}
    {findings.filter(f => f !== finding && !f.code.startsWith("hardware_")).map(f => <div className="grid min-w-0 gap-1 border-t border-border pt-3 leading-5" key={f.code}>
      <h3 className="flex items-center gap-2 font-medium">{f.level !== "info" && <TriangleAlert aria-hidden className={cn("size-4 shrink-0", f.level === "critical" ? "text-destructive" : "text-warning")} />}{f.title}</h3>
      <p className="text-muted-foreground">{f.detail}</p>
      <p>{f.action}</p>
    </div>)}
    {request && <Coach source={source} packet={request} baseline={baseline} close={() => setRequest(undefined)} />}
  </section>
}

export function RunWorkflow({ project, run }: { project: string; run: Run }) {
  const source = { project, run: run.run }
  const { data, problem, reload } = useCall<TrainingReport>("training_workflow", source, ["running","waiting","stalled"].includes(run.state) ? 2000 : undefined)
  // Refresh the report in place. A completed job or a new practice score must
  // not discard a pending agent reply or change an approved snapshot.
  const revision = JSON.stringify([run.state, run.answers?.practice, run.answers?.["practice-before"]])
  const previous = useRef(revision)
  useEffect(() => {
    if (previous.current !== revision) {
      previous.current = revision
      reload()
    }
  }, [revision, reload])
  return data ? <TrainingWorkflow report={data} source={source} job={run} /> : <ProblemNote problem={problem} />
}
