import { useEffect, useMemo, useState } from "react"
import { Download, FileJson, Play, Plus, Trash2 } from "lucide-react"
import { call, ended, Problem, useAction, useCall, useTask, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { count, moment } from "@/lib/words"
import { CaseEditor, GoalFields, HistorySettings, type Preview, type Request, type Setup } from "@/parts/goal-controls"
import { attribute, download, GoalResults, Priorities, type Report } from "@/parts/goal-results"
import { TrainingCoverage, type EvaluationAudit } from "@/parts/goal-study"
import { SaveReport } from "@/parts/report-evidence"
import { ProblemNote, TaskLine } from "@/parts/state"
import { useNativeWindows } from "@/platform"

type TrainingSetup = Setup & { dynamic: boolean; timeout: number; starter: string }
type TrainingRequest = Request & {
  trainer: string; dynamic: boolean; timeout: number; autoResearch?: boolean; library?: boolean; staged?: boolean
}
type TrainingPreview = Omit<Preview, "baseline"> & {
  training: number; stamp: string; audit?: EvaluationAudit
  trainer: { path: string; interpreter: string; source: string; canPropose: boolean; canExport: boolean } | null
}
type TrainingTask = Task<{ decision: string; selected: string | null; hasModel: boolean }>
type Config = { unit?: string; ngram?: number; maxFeatures?: number }
type Candidate = { name: string; config: Config }

function Configurations({ data, change }: { data: string; change: (data: string) => void }) {
  const payload = useMemo(() => JSON.parse(data), [data])
  const candidates: Candidate[] = payload.candidates ?? []
  function update(patch: object) {
    change(JSON.stringify({ ...payload, ...patch }, null, 2))
  }
  function row(name: string, config: Config, index?: number) {
    const identifier = index == null ? "Baseline" : "Candidate " + (index + 1)
    const edit = (patch: Config, next = name) => {
      const settings = { ...config, ...patch }
      if (index == null) update({ baseline: settings })
      else update({ candidates: candidates.map((value, i) => i === index ? { name: next, config: settings } : value) })
    }
    return <div className="contents" key={identifier}>
      {index == null ? <span>Baseline</span> :
        <Input size="sm" aria-label={identifier + " name"} required maxLength={128} value={name} onChange={e => edit({}, e.target.value)} />}
      <Select value={config.unit ?? "word"} onValueChange={unit => edit({ unit })}>
        <SelectTrigger size="sm" aria-label={identifier + " unit"} className="min-w-0"><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value="word">Word</SelectItem>
          <SelectItem value="char">Char</SelectItem>
        </SelectContent>
      </Select>
      <Input type="number" size="sm" min={1} max={5} required aria-label={identifier + " n-gram size"}
        value={config.ngram === 0 ? "" : config.ngram ?? 1} onChange={e => edit({ ngram: +e.target.value })} />
      <Input type="number" size="sm" min={1} max={2048} required aria-label={identifier + " max features"}
        value={config.maxFeatures === 0 ? "" : config.maxFeatures ?? 512} onChange={e => edit({ maxFeatures: +e.target.value })} />
      {index == null ? <span /> :
        <Button type="button" size="icon-xs" variant="ghost" aria-label={"Remove " + identifier}
          onClick={() => update({ candidates: candidates.filter((_, i) => i !== index) })}><Trash2 /></Button>}
    </div>
  }
  return <section className="min-w-0 space-y-2">
    <SectionHeader title="Model configurations" actions={<Button type="button" variant="ghost" size="xs" disabled={candidates.length >= 64}
      onClick={() => {
        let i = candidates.length + 1
        while (candidates.some(c => c.name === "trial-" + i)) i++
        update({ candidates: [...candidates, { name: "trial-" + i, config: { unit: "char", ngram: 3, maxFeatures: 512 } }] })
      }}><Plus />Add candidate</Button>} />
    <div className="grid grid-cols-[minmax(0,1.5fr)_minmax(4.5rem,1fr)_minmax(2.5rem,0.7fr)_minmax(3.5rem,1fr)_auto] items-center gap-1.5 text-xs">
      <span className="text-muted-foreground">Name</span><span className="text-muted-foreground">Unit</span>
      <span className="text-muted-foreground">N-gram</span><span className="text-muted-foreground">Max features</span><span />
      {row("baseline", payload.baseline)}
      {candidates.map(({ name, config }, i) => row(name, config, i))}
    </div>
    <p className="text-xs text-muted-foreground">Use sequences of 1–5 words or characters. Limit vocabulary size to 1–2,048 features per model.</p>
  </section>
}

function TrainerReview({ trainer, approved, approve }: {
  trainer: NonNullable<TrainingPreview["trainer"]>; approved: boolean; approve: (value: boolean) => void
}) {
  return <div className="grid min-w-0 gap-2 border-t pt-3 text-xs">
    <p className="font-semibold">Review Python trainer</p>
    <p>Interpreter · {trainer.interpreter}</p>
    <p className="text-muted-foreground">Dynamic proposals {trainer.canPropose ? "available" : "unavailable"} · Model export {trainer.canExport ? "available" : "unavailable"}</p>
    <CodeBlock title={trainer.path} code={trainer.source} label="Trainer source" lineNumbers className="[--code-height:15rem]" />
    <p className="text-warning">This code runs with your account’s access to files and the network. It can read sensitive data or change files. Only run code and dependencies you trust.</p>
    <label className="flex items-start gap-2 font-medium">
      <input type="checkbox" className="mt-0.5 shrink-0" checked={approved} onChange={e => approve(e.target.checked)} />
      I reviewed this trainer and trust its environment.
    </label>
  </div>
}

export function TrainingModelButton({ id, project }: { id: string; project: string | null }) {
  const action = useAction()
  return <>
    <Button variant="secondary" loading={action.going} onClick={() => action.run(async () => {
      const model = await call("goal_training_model", { id, project })
      download("yoomi-trained-model.json", JSON.stringify(model, null, 2))
    })}><Download />Export model</Button>
    <ProblemNote className="order-last" problem={action.problem} />
  </>
}

function TrainingResult({ id, project, back }: { id: string; project: string | null; back: () => void }) {
  const task = useTask(id)
  const state = task.data?.state
  const result = useCall<Report & { example: boolean }>(state === "done" ? "goal_training_result" : null, { id, project })
  if (result.data) return <GoalResults report={result.data} example={result.data.example} edit={back}
    modelButton={result.data.training?.hasModel && <TrainingModelButton id={id} project={project} />} />
  return <>
    <PageHeader title={state === "cancelled" ? "Training stopped" : state === "failed" ? "Training failed" : state === "done" ? "Loading report" : "Training models"}
      description={state && !ended(state) ? "Training continues if you leave this page. Reopen this task under Recent training runs." : undefined}
      actions={<Button variant="secondary" onClick={back}>Back to setup</Button>} />
    {task.data && !ended(task.data.state) && <TaskLine task={task.data} onCancel={task.reload} />}
    {state === "failed" && task.data && <ProblemNote problem={{ message: task.data.reason, detail: task.data.detail, link: null }} />}
    <ProblemNote problem={task.problem ?? result.problem}>
      <Button size="sm" onClick={task.problem ? task.reload : result.reload}>Retry</Button>
    </ProblemNote>
  </>
}

function RecentRuns({ project, open }: { project: string | null; open: (id: string) => void }) {
  const recent = useCall<TrainingTask[]>("goal_training_runs", { project }, rows => rows?.some(row => !ended(row.state)) ? 1500 : undefined)
  if (recent.problem) return <ProblemNote problem={recent.problem}><Button size="sm" onClick={recent.reload}>Retry</Button></ProblemNote>
  if (!recent.data?.length) return null
  return <section className="space-y-2">
    <SectionHeader title="Recent training runs" />
    <ol className="max-h-52 divide-y overflow-y-auto border-y">
      {recent.data.map(task => <li key={task.id}>
        <button className="flex w-full min-w-0 flex-wrap items-center justify-between gap-1 px-2 py-2 text-left hover:bg-muted focus-ring-inset"
          onClick={() => open(task.id)}>
          <span>{task.about.custom ? "Python trainer" : "Text classifier"}{task.about.example ? " · Example" : ""} · {moment(task.startedAt)}</span>
          <span className="text-xs text-muted-foreground">{task.result?.selected} {task.result?.decision?.replaceAll("_", " ") ?? task.reason}</span>
        </button>
      </li>)}
    </ol>
  </section>
}

function TrainingEditor({ project, example }: { project: string | null; example: TrainingSetup }) {
  const windows = useNativeWindows()
  const [request, setRequest] = useState<TrainingRequest>({
    data: example.data, goal: example.goal, budget: example.budget, project, history: false,
    trainer: "", timeout: example.timeout, dynamic: example.dynamic, staged: true,
  })
  const [custom, setCustom] = useState(false)
  const [editing, setEditing] = useState(false)
  const [approved, setApproved] = useState(false)
  const [save, setSave] = useState(true)
  const [source, setSource] = useState<TrainingPreview>()
  const [preview, setPreview] = useState<TrainingPreview>()
  const [problem, setProblem] = useState<Problem | null>(null)
  const [id, setId] = useState<string>()
  const action = useAction()
  const { data, goal, budget, dynamic, trainer, history, policy, timeout, autoResearch, library } = request
  const waitingForPath = custom && !trainer.trim()
  const canRepair = dynamic && !custom && !goal.maxRegressions && goal.direction === "maximize" && ["accuracy", "correct"].includes(goal.metric)

  function update(patch: Partial<TrainingRequest>) {
    setRequest({ ...request, ...patch })
    setApproved(false)
    setPreview(undefined)
    setProblem(null)
    action.clear()
  }
  function open(id: string | undefined) {
    setId(id)
    update({})
    window.scrollTo(0, 0)
  }

  // Keep training data and reviewed source text out of the shared RPC cache.
  useEffect(() => {
    setApproved(false)
    setPreview(undefined)
    if (id || waitingForPath) return
    if (policy && Object.values(policy).includes(null)) {
      setProblem(new Problem("Complete the history settings or reset them to the defaults.", "invalid", null, null))
      return
    }
    let active = true
    const timer = setTimeout(async () => {
      try {
        const next = await call<TrainingPreview>("preview_goal_training", request)
        if (active) { setSource(next); setPreview(next); setProblem(null) }
      } catch (err) {
        if (active) setProblem(err as Problem)
      }
    }, 250)
    return () => { active = false; clearTimeout(timer) }
  }, [request, id, waitingForPath, policy])

  if (id) return <TrainingResult key={id} id={id} project={project} back={() => open(undefined)} />
  const canStart = preview && (custom ? !!preview.trainer && approved : !preview.trainer)
  const canSave = !!project && source?.example === false
  return <>
    <PageHeader title="Train models" description="Fit a baseline and compare fresh models on development cases. Only the selected model gets a separate validation check."
      actions={<Button variant="secondary" disabled={action.going} onClick={() => setEditing(true)}><FileJson />Edit or import JSON</Button>} />
    {editing && <CaseEditor current={data} example={example} training close={() => setEditing(false)} apply={async setup => {
      if (waitingForPath) throw new Error("Enter a project trainer path before loading its training data.")
      const patch = { data: setup.data, budget: setup.budget, goal: setup.goal, history: false, policy: undefined, autoResearch: false, library: false }
      const next = await call<TrainingPreview>("preview_goal_training", { ...request, ...patch })
      setSource(next)
      update(patch)
      setEditing(false)
    }} />}
    <form onSubmit={event => {
      event.preventDefault()
      if (canStart && preview && !action.going) void action.run(async () => {
        setApproved(false)
        try {
          const task = await call<TrainingTask>("start_goal_training", {
            ...request, stamp: preview.stamp, approved: custom && approved, ...(canSave && save ? { save: true } : {}),
          })
          open(task.id)
        } catch (err) {
          update({})
          throw err
        }
      })
    }}>
      <fieldset disabled={action.going} className="grid min-w-0 grid-cols-1 items-start gap-6 @3xl:grid-cols-[1.25fr_1fr] @4xl:gap-10">
        <div className="grid min-w-0 gap-5">
          <section className="grid min-w-0 gap-2 border-y py-3">
            <SectionHeader title="Trainer" />
            <SegmentedControl aria-label="Model trainer" value={custom ? "python" : "builtin"} onValueChange={value => {
              setCustom(value === "python")
              update({ trainer: "", history: false, policy: undefined, autoResearch: false, library: false, staged: value === "builtin" })
            }}>
              <SegmentedControlItem value="builtin">Text classifier</SegmentedControlItem>
              <SegmentedControlItem value="python" disabled={!project || windows}>Custom Python</SegmentedControlItem>
            </SegmentedControl>
            {custom ? <>
              <label className="grid gap-1.5">Python file in this project
                <Input placeholder="trainer.py" value={trainer} required spellCheck={false} onChange={e => update({ trainer: e.target.value })} />
              </label>
              <p className="text-xs text-muted-foreground">Use a relative path inside {project}. Preview reads the source without running it.</p>
              <details className="text-xs">
                <summary className="cursor-pointer rounded-sm focus-ring">Python trainer interface</summary>
                <p className="mt-2"><code>train(training, config)</code> returns a predictor that takes an input and returns a response and any declared metrics.</p>
                <p className="mt-1">Implement <code>propose(feedback)</code> to return a name, configuration and reason, or return <code>None</code> to stop. Add <code>export_model(predictor)</code> to save a JSON model.</p>
              </details>
              <Button type="button" variant="link" className="justify-self-start" size="xs"
                onClick={() => download("trainer.py", example.starter, "text/plain")}><Download />Download starter trainer</Button>
            </> : <p className="text-xs text-muted-foreground">Train on this computer’s CPU using text inputs and 2–64 distinct labels.
              {windows ? " Use WSL 2 for custom Python." : !project && " Open a project in the title bar to use a custom Python trainer."}</p>}
            {source && <div className="mt-1">
              <h2 className="font-medium">{source.example ? "Example" : "Imported cases"}{source.protocol && " · " + source.protocol}</h2>
              <p className="text-muted-foreground">{source.training} training · {source.development} development ({source.required} required) · {source.validation} validation</p>
            </div>}
            {preview?.audit && <TrainingCoverage audit={preview.audit} />}
          </section>
          {!custom && source && !source.trainer && <Configurations data={data} change={data => update({ data })} />}
          {source && <GoalFields goal={goal} budget={budget} source={source} update={update} />}
        </div>
        <section aria-label="Training plan" className="grid min-w-0 gap-4 rounded-lg border bg-muted/20 p-4">
          <SectionHeader title="Training plan" />
          {!custom && <div className="space-y-1.5 border-b pb-3">
            <label className="flex items-center justify-between gap-2 font-medium">
              Run a pilot first
              <Switch checked={!!request.staged} onCheckedChange={staged => update({ staged })} />
            </label>
            <p className="text-xs text-muted-foreground">On larger development sets, test each fitted model on a few cases first. Stop only if it can no longer qualify. Keep pilot results for the full check.</p>
          </div>}
          <div className="space-y-1.5">
            <label className="flex items-center justify-between gap-2 font-medium">
              Generate candidates
              <Switch checked={dynamic} onCheckedChange={dynamic => update({ dynamic, autoResearch: false, library: false })} />
            </label>
            <p className="text-xs text-muted-foreground">{dynamic ?
              "Yoomi proposes new configurations from development results. Each trial counts toward your budget." :
              "Train only the baseline and the candidates you supply."}</p>
            {canRepair && <p className="text-xs text-muted-foreground">If a higher-scoring candidate loses passing cases, Yoomi can try to recover them while keeping its fixes.</p>}
          </div>
          {!custom && dynamic && <div className="grid gap-1.5 border-t pt-3">
            <label className="flex items-center justify-between gap-2 font-medium">
              Auto research
              <Switch checked={!!autoResearch} onCheckedChange={autoResearch => update({ autoResearch, library: false })} />
            </label>
            <p className="text-xs text-muted-foreground">When progress stalls on development cases, Yoomi can test up to two new approaches within your trial budget.</p>
            {autoResearch && <>
              <label className="mt-1 flex items-center justify-between gap-2">
                Search local Research library
                <Switch size="sm" checked={!!library} onCheckedChange={library => update({ library })} />
              </label>
              <p className="text-xs text-muted-foreground">Use {library ? "bundled sources and saved research" : "bundled sources only"}. Research stays on this computer.</p>
            </>}
          </div>}
          <label className="flex items-center justify-between gap-3">Time limit (seconds)
            <Input className="w-24" type="number" min={1} max={86400} required value={timeout || ""} onChange={e => update({ timeout: +e.target.value })} />
          </label>
          <div className="grid min-w-0 gap-2 border-t pt-3">
            <label className="flex items-center justify-between gap-2 font-medium">
              Use local project history
              <Switch checked={history} disabled={!project || !source || source.example} onCheckedChange={history => update({ history, policy: undefined })} />
            </label>
            <p className="text-xs text-muted-foreground">{!project ?
              "Open a project and import your own data to compare with similar projects." : source?.example ?
              "Import your own data with a protocol and context to use history in this project." :
              "Set protocol and context in the JSON. Running saves a summary of development votes on this computer."}</p>
            {history && source && <>
              <p className="text-xs text-muted-foreground">{Object.entries(source.context).map(([k, v]) => attribute(k) + " = " + v).join(" · ")}</p>
              <HistorySettings policy={policy} change={policy => update({ policy })} />
            </>}
          </div>
          {canSave && <SaveReport checked={save} onChange={setSave} />}
          <div className="grid min-w-0 gap-1" aria-live="polite">
            {preview ? <>
              <p>{count(preview.methods.length, "initial candidate")} · {count(budget, "trial")} available</p>
              {preview.methods.length > 0 && <p className="text-xs text-muted-foreground">Original order · {preview.methods.join(" → ")}</p>}
              {preview.plan && <Priorities plan={preview.plan} />}
            </> : problem ? <ProblemNote problem={problem}><Button type="button" size="sm" onClick={() => update({})}>Refresh preview</Button></ProblemNote>
              : <p className="text-muted-foreground">{waitingForPath ? "Choose a trainer to preview its source." : "Updating preview…"}</p>}
          </div>
          {preview?.trainer && <TrainerReview trainer={preview.trainer} approved={approved} approve={setApproved} />}
          <p className="text-xs text-muted-foreground">Inputs stay in the local task folder until completion. Reports and validated models stay on this computer and can contain training information.</p>
          <ProblemNote problem={action.problem} />
          <Button type="submit" disabled={!canStart} loading={action.going}><Play />{custom ? "Run trusted trainer" : "Start training"}</Button>
        </section>
      </fieldset>
    </form>
    <RecentRuns project={project} open={open} />
  </>
}

export function GoalTraining({ project }: { project: string | null }) {
  const example = useCall<TrainingSetup>("goal_training_example")
  return example.data ? <TrainingEditor example={example.data} project={project} /> : example.problem ?
    <ProblemNote problem={example.problem}><Button size="sm" onClick={example.reload}>Retry</Button></ProblemNote> :
    <p role="status">Loading training example…</p>
}
