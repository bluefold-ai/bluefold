import { useEffect, useRef, useState } from "react"
import { FileJson, Play, Upload } from "lucide-react"
import { call, Problem, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { count } from "@/lib/words"
import { attribute, GoalResults, measurement, Priorities, type Plan, type Report } from "@/parts/goal-results"
import { ProblemNote } from "@/parts/state"

type Limits = Record<string, number>
type Goal = {
  metric: string; direction: string; target?: number | null; satisfy?: boolean; minGain?: number; maxRegressions?: number
  minimums?: Limits; maximums?: Limits; maxIncreasePct?: Limits
}
type Setup = { data: string; budget: number; goal: Goal }
type Policy = { minProjects: number | null; minSimilarity: number | null; minAgreement: number | null; maxAgeDays: number | null }
type Request = Setup & { history: boolean; project: string | null; policy?: Policy }
type Preview = {
  example: boolean; protocol: string; context: Record<string, string>; development: number; validation: number; required: number
  metrics: string[]; methods: string[]; reducers: Record<string, string>; baseline: Limits; plan: Plan | null
}
const defaultGoal = { metric: "accuracy", direction: "maximize" }
const bounds = { minimums: "Minimum", maximums: "Maximum", maxIncreasePct: "Max rise %" }

function CaseEditor({ current, example, apply, close }: {
  current: string; example: Setup; apply: (setup: Setup, source: Preview) => void; close: () => void
}) {
  const [text, setText] = useState(current)
  const upload = useRef<HTMLInputElement>(null)
  const action = useAction()
  function select(file?: File) {
    if (!file) return
    void action.run(async () => {
      if (file.size > 4 * 1024 * 1024) throw new Error("Choose a JSON file up to 4 MiB.")
      setText(await file.text())
    })
  }
  return <Dialog open onOpenChange={open => { if (!open && !action.going) close() }}>
    <DialogContent className="sm:max-w-3xl">
      <DialogHeader>
        <DialogTitle>Experiment cases</DialogTitle>
        <DialogDescription>Paste or open JSON with saved responses for each method. Yoomi checks for an exact match with the expected response. Use unique inputs and IDs across splits. Up to 5,000 cases and 4 MiB.</DialogDescription>
      </DialogHeader>
      <div className="grid min-w-0 gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <input type="file" accept=".json,application/json" aria-label="Experiment JSON file" hidden ref={upload}
            onChange={event => { select(event.target.files?.[0]); event.target.value = "" }} />
          <Button variant="secondary" disabled={action.going} onClick={() => upload.current?.click()}><Upload />Open JSON</Button>
          <Button variant="ghost" disabled={action.going} onClick={() => { action.clear(); setText(example.data) }}>Load example</Button>
        </div>
        <Textarea aria-label="Experiment JSON" className="h-[35vh] min-w-0 field-sizing-fixed font-mono text-xs md:text-xs" spellCheck={false}
          value={text} disabled={action.going} onChange={event => { action.clear(); setText(event.target.value) }} />
        <p className="text-xs text-muted-foreground">For your own data, remove <code>"example": true</code>. Set <code>protocol</code> and <code>context</code> to compare similar projects. Metric reductions include mean, p95, sum, min and max.</p>
        <p className="text-xs text-muted-foreground">Loading a new dataset resets the goal and budget.</p>
      </div>
      <ProblemNote problem={action.problem} />
      <DialogFooter>
        <Button variant="ghost" disabled={action.going} onClick={close}>Cancel</Button>
        <Button loading={action.going} disabled={!text.trim()} onClick={() => action.run(async () => {
          const setup = { data: text, budget: 8, goal: defaultGoal }
          const source = await call<Preview>("preview_goal_experiment", { ...setup, project: null, history: false })
          const { metric, maximums, minimums, maxIncreasePct } = example.goal
          const compatible = [metric, ...Object.keys({ ...maximums, ...minimums, ...maxIncreasePct })].every(name => source.metrics.includes(name))
          apply(source.example && compatible ? { ...example, data: text } : setup, source)
        })}>Use cases</Button>
      </DialogFooter>
    </DialogContent>
  </Dialog>
}

function Choice({ label, value, options, change }: { label: string; value: string; options: string[]; change: (value: string) => void }) {
  return <div className="grid min-w-0 gap-1.5">{label}
    <Select value={value} onValueChange={change}>
      <SelectTrigger aria-label={label} className="min-w-0 font-normal"><SelectValue /></SelectTrigger>
      <SelectContent>{options.map(name => <SelectItem key={name} value={name}>{name}</SelectItem>)}</SelectContent>
    </Select>
  </div>
}

function Constraints({ goal, set, source }: { goal: Goal; set: (patch: Partial<Goal>) => void; source: Preview }) {
  return <section className="grid min-w-0 gap-3">
    <SectionHeader title="Limits" />
    <div className="grid grid-cols-[1.25fr_repeat(3,minmax(0,1fr))] items-center gap-x-2 gap-y-2.5 text-xs">
      <span className="text-muted-foreground">Metric</span>
      {Object.values(bounds).map(label => <span key={label} className="text-muted-foreground">{label}</span>)}
      {source.metrics.map(metric => <div className="contents" key={metric}>
        <span>{metric}{Object.hasOwn(source.reducers, metric) && <span className="block text-muted-foreground">{source.reducers[metric]}</span>}</span>
        {(Object.keys(bounds) as (keyof typeof bounds)[]).map(key => <Input key={key} size="sm" aria-label={bounds[key] + " " + metric}
          type="number" step="any" min={key === "maxIncreasePct" ? 0 : undefined} placeholder="—"
          value={Object.hasOwn(goal[key] ?? {}, metric) ? goal[key]![metric] : ""}
          onChange={event => {
            const limits = { ...goal[key], [metric]: +event.target.value }
            if (event.target.value === "") delete limits[metric]
            set({ [key]: limits })
          }} />)}
      </div>)}
    </div>
    <details>
      <summary className="cursor-pointer rounded-sm focus-ring">Acceptance rules</summary>
      <div className="mt-3 grid grid-cols-2 gap-3">
        <label className="grid gap-1">Minimum gain
          <Input type="number" step="any" min={0} disabled={goal.satisfy} value={goal.minGain ?? ""} placeholder="0"
            onChange={e => set({ minGain: e.target.value ? +e.target.value : undefined })} />
        </label>
        <label className="grid gap-1">Allowed regressions
          <Input type="number" min={0} value={goal.maxRegressions ?? ""} placeholder="0"
            onChange={e => set({ maxRegressions: e.target.value ? +e.target.value : undefined })} />
        </label>
        <label className="col-span-2 flex items-center gap-2">
          <Switch size="sm" disabled={goal.target == null} checked={!!goal.satisfy} onCheckedChange={satisfy => set({ satisfy, minGain: undefined })} />
          Accept any result meeting the target and limits
        </label>
      </div>
    </details>
    <p className="text-xs text-muted-foreground">Required cases must pass. By default, upgrades must improve the metric and keep every passing case.</p>
  </section>
}

const defaults = { minProjects: 2, minSimilarity: 0.6, minAgreement: 0.75, maxAgeDays: 90 }

function HistorySettings({ policy = defaults, change }: { policy?: Policy; change: (policy: Policy) => void }) {
  function field(key: keyof Policy, label: string, min: number, percent = false) {
    const value = policy[key]
    return <label className="grid gap-1">{label}
      <Input type="number" size="sm" required min={min} max={percent ? 100 : undefined} step={percent ? 0.01 : 1}
        value={value == null ? "" : percent ? Number((value * 100).toFixed(2)) : value}
        onChange={event => {
          const value = event.target.valueAsNumber
          change({ ...policy, [key]: !Number.isFinite(value) ? null : percent ? Number(value.toFixed(2)) / 100 : value })
        }} />
    </label>
  }
  return <details className="text-xs">
    <summary className="cursor-pointer rounded-sm focus-ring">History settings</summary>
    <div className="mt-2 grid grid-cols-2 gap-3">
      {field("minProjects", "Minimum projects", 1)}
      {field("maxAgeDays", "Maximum age (days)", 0)}
      {field("minSimilarity", "Minimum similarity (%)", 0.01, true)}
      {field("minAgreement", "Minimum agreement (%)", 50.01, true)}
    </div>
    <Button type="button" variant="link" size="xs" className="mt-2" onClick={() => change(defaults)}>Reset history settings</Button>
  </details>
}

function Editor({ example, project }: { example: Setup; project: string | null }) {
  // The bundled example has separate simulated history. Every import starts with real history off.
  const [request, setRequest] = useState<Request>({ ...example, project: null, history: true })
  const [source, setSource] = useState<Preview>()
  const [preview, setPreview] = useState<Preview>()
  const [problem, setProblem] = useState<Problem | null>(null)
  const [report, setReport] = useState<Report>()
  const [editing, setEditing] = useState(false)
  const action = useAction()
  const { goal, budget, history } = request
  function update(patch: Partial<Request>) {
    action.clear()
    setProblem(null)
    setPreview(undefined)
    setRequest({ ...request, ...patch })
  }
  const set = (patch: Partial<Goal>) => update({ goal: { ...goal, ...patch } })
  // Keep case text out of the general RPC cache. A late preview must never enable a newer request.
  useEffect(() => {
    if (request.policy && Object.values(request.policy).includes(null)) {
      setProblem(new Problem("Complete the history settings or reset them to the defaults.", "invalid", null, null))
      return
    }
    let active = true
    const timer = setTimeout(async () => {
      try {
        const next = await call<Preview>("preview_goal_experiment", request)
        if (active) { setSource(next); setPreview(next) }
      } catch (err) {
        if (active) setProblem(err as Problem)
      }
    }, 200)
    return () => { active = false; clearTimeout(timer) }
  }, [request])

  if (report) return <GoalResults report={report} example={!!source?.example} edit={() => { setReport(undefined); update({}); window.scrollTo(0, 0) }} />
  return <>
    <PageHeader title="Goal-based experiment" description="Replay recorded responses from an agent, model or inference setup. Yoomi compares methods locally and checks the winner once on separate cases."
      actions={<Button variant="secondary" disabled={action.going} onClick={() => setEditing(true)}><FileJson />Edit or import JSON</Button>} />
    {editing && <CaseEditor current={request.data} example={example} close={() => setEditing(false)} apply={(setup, next) => {
      setSource(next)
      update({ ...setup, history: next.example, project: null, policy: undefined })
      setEditing(false)
    }} />}
    {!source ? problem ? <ProblemNote problem={problem}><Button size="sm" onClick={() => update({})}>Retry</Button></ProblemNote>
      : <p role="status">Loading cases…</p> :
      <form onSubmit={event => {
        event.preventDefault()
        if (preview && !action.going) void action.run(async () => {
          const result = await call<Report>("run_goal_experiment", request)
          setReport(result)
          window.scrollTo(0, 0)
        })
      }}>
        <fieldset disabled={action.going} className="grid min-w-0 grid-cols-1 items-start gap-6 @3xl:grid-cols-[1.25fr_1fr] @4xl:gap-10">
          <div className="grid min-w-0 gap-5">
            <section className="space-y-1 border-y py-3">
              <h2 className="font-semibold">{source.example ? "Example" : "Imported cases"}{source.protocol && " · " + source.protocol}</h2>
              <p className="text-muted-foreground">{source.development} development ({source.required} required) · {source.validation} validation · {count(source.methods.length, "method")}</p>
            </section>
            <section className="grid min-w-0 gap-3">
              <SectionHeader title="Goal" />
              <div className="grid min-w-0 grid-cols-2 gap-3">
                <Choice label="Metric" options={source.metrics} value={goal.metric} change={metric => set({ metric, target: null, minGain: undefined, satisfy: false })} />
                <Choice label="Direction" options={["maximize", "minimize"]} value={goal.direction} change={direction => set({ direction })} />
                <label className="grid gap-1.5">Target{goal.metric === "accuracy" ? " (%)" : ""}
                  <Input type="number" step="any" placeholder="Optional" value={goal.target ?? ""}
                    onChange={event => set(event.target.value ? { target: +event.target.value } : { target: null, satisfy: false })} />
                </label>
                <label className="grid gap-1.5">Trial budget
                  <Input type="number" required min={1} max={64} value={budget || ""} onChange={event => update({ budget: +event.target.value })} />
                </label>
              </div>
            </section>
            <Constraints goal={goal} set={set} source={source} />
          </div>
          <section aria-label="Trial plan" className="grid min-w-0 gap-4 rounded-lg border bg-muted/20 p-4">
            <SectionHeader title="Trial plan" />
            <div className="space-y-1.5">
              <p>Baseline · {source.metrics.map(metric => measurement(metric, source.baseline[metric])).join(" · ")}</p>
              <p className="text-xs text-muted-foreground">Original order · {source.methods.join(" → ")}</p>
            </div>
            <div className="space-y-1.5 border-t pt-3">
              <label className="flex items-center justify-between gap-2 font-medium">
                {source.example ? "Simulate project history" : "Use local project history"}
                <Switch checked={history} disabled={!source.example && !project}
                  onCheckedChange={checked => update({ history: checked, project: checked && !source.example ? project : null, policy: undefined })} />
              </label>
              <p className="text-xs text-muted-foreground">{source.example ? "The example uses fictional projects. It never reads or updates your history."
                : project ? "Compare similar projects on this computer. Running saves a local summary of development results without case text."
                  : "Open a project in the title bar before importing cases to use local history."}</p>
            </div>
            {history && <div className="grid gap-2">
              <p className="text-xs text-muted-foreground">{Object.entries(source.context).map(([k, v]) => attribute(k) + " = " + v).join(" · ")}</p>
              <HistorySettings policy={request.policy} change={policy => update({ policy })} />
            </div>}
            <div aria-live="polite">
              {preview?.plan ? <Priorities plan={preview.plan} /> : preview ? <p>Yoomi will try methods in the original order.</p> :
                problem ? <ProblemNote problem={problem} /> : <p className="text-muted-foreground">Updating preview…</p>}
            </div>
            <ProblemNote problem={action.problem} />
            <Button type="submit" loading={action.going} disabled={!preview}><Play />Run experiment</Button>
          </section>
        </fieldset>
      </form>}
  </>
}

export default function GoalExperimentPage({ project }: { project: string | null }) {
  const { data, problem, reload } = useCall<Setup>("goal_experiment_example")
  return <div className="@container mx-auto grid w-full min-w-0 max-w-5xl grid-cols-1 gap-5 text-xm [overflow-wrap:anywhere]">
    {data ? <Editor project={project} example={data} /> : problem ?
      <ProblemNote problem={problem}><Button size="sm" onClick={reload}>Retry</Button></ProblemNote>
      : <p role="status">Loading example…</p>}
  </div>
}
