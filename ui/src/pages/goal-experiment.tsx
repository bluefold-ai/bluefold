import { Activity, useEffect, useRef, useState } from "react"
import { FileJson, Play } from "lucide-react"
import { call, Problem, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Switch } from "@/components/ui/switch"
import { count } from "@/lib/words"
import { CaseEditor, GoalFields, HistorySettings, type Preview, type Request, type Setup } from "@/parts/goal-controls"
import { attribute, GoalResults, measurement, Priorities, type Report } from "@/parts/goal-results"
import { GoalRouting, RoutingResults, type RoutingReport } from "@/parts/goal-routing"
import { SaveReport } from "@/parts/report-evidence"
import { at } from "@/route"
import { GoalTraining, TrainingModelButton } from "@/parts/goal-training"
import { ProblemNote } from "@/parts/state"

function Editor({ example, project }: { example: Setup; project: string | null }) {
  // The bundled example has separate simulated history. Every import starts with real history off.
  const [request, setRequest] = useState<Request>({ ...example, project: null, history: true })
  const [source, setSource] = useState<Preview>()
  const [preview, setPreview] = useState<Preview>()
  const [problem, setProblem] = useState<Problem | null>(null)
  const [report, setReport] = useState<Report>()
  const [save, setSave] = useState(true)
  const [editing, setEditing] = useState(false)
  const action = useAction()
  const { goal, budget, history } = request
  function update(patch: Partial<Request>) {
    action.clear()
    setProblem(null)
    setPreview(undefined)
    setRequest({ ...request, ...patch })
  }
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
    {editing && <CaseEditor current={request.data} example={example} close={() => setEditing(false)} apply={async setup => {
      const next = await call<Preview>("preview_goal_experiment", { ...setup, project: null, history: false })
      const { metric, maximums, minimums, maxIncreasePct } = example.goal
      const compatible = [metric, ...Object.keys({ ...maximums, ...minimums, ...maxIncreasePct })].every(name => next.metrics.includes(name))
      setSource(next)
      update({ ...setup, ...(next.example && compatible ? { goal: example.goal, budget: example.budget } : {}), history: next.example, project: null, policy: undefined })
      setEditing(false)
    }} />}
    {!source ? problem ? <ProblemNote problem={problem}><Button size="sm" onClick={() => update({})}>Retry</Button></ProblemNote>
      : <p role="status">Loading cases…</p> :
      <form onSubmit={event => {
        event.preventDefault()
        if (preview && !action.going) void action.run(async () => {
          const result = await call<Report>("run_goal_experiment",
            project && save && !source.example ? { ...request, project, save } : request)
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
            <GoalFields goal={goal} budget={budget} source={source} update={update} />
          </div>
          <section aria-label="Trial plan" className="grid min-w-0 gap-4 rounded-lg border bg-muted/20 p-4">
            <SectionHeader title="Trial plan" />
            <div className="space-y-1.5">
              <p>Baseline · {source.metrics.map(metric => measurement(metric, source.baseline[metric])).join(" · ")}</p>
              <p className="text-xs text-muted-foreground">Original order · {source.methods.join(" → ")}</p>
              {source.study && <p className="text-xs">Pilot · {source.study.area} · {count(source.study.pilotSize, "case")} · {count(source.study.regression, "regression case")}
                {source.study.workBudget != null && " · Budget of " + source.study.workBudget + " estimated units"}</p>}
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
              {preview?.plan ? <Priorities plan={preview.study ? { ...preview.plan, transfer: preview.study.order } : preview.plan} /> :
                preview?.study ? <p>Planned order · {preview.study.order.join(" → ")}</p> :
                preview ? <p>Yoomi will try methods in the original order.</p> :
                problem ? <ProblemNote problem={problem} /> : <p className="text-muted-foreground">Updating preview…</p>}
            </div>
            {project && !source.example && <SaveReport checked={save} onChange={setSave} />}
            <ProblemNote problem={action.problem} />
            <Button type="submit" loading={action.going} disabled={!preview}><Play />Run experiment</Button>
          </section>
        </fieldset>
      </form>}
  </>
}

function SavedReport({ project, id }: { project: string | null; id: string }) {
  const original = useCall<Report | RoutingReport>(project ? "project_report" : null, { project, id })
  const [comparison, setComparison] = useState<Report | RoutingReport>()
  const action = useAction()
  const file = useRef<HTMLInputElement>(null)
  const data = comparison ?? original.data

  function compare(source?: File) {
    if (!source || action.going) return
    void action.run(async () => {
      if (source.size > 4 * 1024 * 1024) throw new Error("Choose a JSON file up to 4 MiB.")
      setComparison(await call<Report | RoutingReport>("project_report", { project, id, data: await source.text() }))
    })
  }
  return <div className="@container mx-auto grid w-full min-w-0 max-w-5xl grid-cols-1 gap-5 text-xm [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <a className="rounded-sm text-action-ink hover:underline focus-ring" href={at("experiments")}>All experiments</a>
      {original.data && <div className="flex flex-wrap items-center gap-2 text-xs">
        {comparison?.sourceMatches && !action.problem && <span role="status">Source JSON matches this report</span>}
        <input hidden ref={file} type="file" accept=".json,application/json" aria-label="Source JSON"
          onChange={e => { compare(e.target.files?.[0]); e.target.value = "" }} />
        <Button size="sm" variant="secondary" loading={action.going} onClick={() => file.current?.click()}><FileJson />Check source JSON</Button>
      </div>}
    </div>
    <ProblemNote problem={action.problem} />
    {!project ? <p>Open the original project to view this report.</p> :
      original.problem ? <ProblemNote problem={original.problem}><Button size="sm" onClick={original.reload}>Retry</Button></ProblemNote> :
      !data ? <p role="status">Loading report…</p> :
      "maxCallPct" in data ? <RoutingResults report={data} /> :
        <GoalResults report={data} example={false} modelButton={data.training?.hasModel && data.record?.taskId &&
          <TrainingModelButton id={data.record.taskId} project={project} />} />}
  </div>
}

export default function GoalExperimentPage({ project, reportId }: { project: string | null; reportId?: string }) {
  return reportId ? <SavedReport project={project} id={reportId} /> : <Experiment project={project} />
}

function Experiment({ project }: { project: string | null }) {
  const [mode, setMode] = useState("replay")
  const { data, problem, reload } = useCall<Setup>("goal_experiment_example")
  return <div className="@container mx-auto grid w-full min-w-0 max-w-5xl grid-cols-1 gap-5 text-xm [overflow-wrap:anywhere]">
    <SegmentedControl aria-label="Experiment mode" value={mode} onValueChange={setMode}
      className="h-auto min-h-control-md [&>button]:whitespace-normal @max-sm:grid @max-sm:w-full @max-sm:grid-cols-3 @max-sm:[&>button]:px-1">
      <SegmentedControlItem value="replay">Replay predictions</SegmentedControlItem>
      <SegmentedControlItem value="train">Train models</SegmentedControlItem>
      <SegmentedControlItem value="route">Route requests</SegmentedControlItem>
    </SegmentedControl>
    <Activity mode={mode === "replay" ? "visible" : "hidden"}>
      {data ? <Editor project={project} example={data} /> : problem ?
      <ProblemNote problem={problem}><Button size="sm" onClick={reload}>Retry</Button></ProblemNote>
        : <p role="status">Loading example…</p>}
    </Activity>
    <Activity mode={mode === "train" ? "visible" : "hidden"}>
      <GoalTraining project={project} />
    </Activity>
    <Activity mode={mode === "route" ? "visible" : "hidden"}>
      <GoalRouting project={project} />
    </Activity>
  </div>
}
