import { useRef, useState, type CSSProperties, type ReactNode } from "react"
import { ArrowRight, ChartNoAxesCombined, FileCode2, Pin, Radio, ScanSearch } from "lucide-react"
import { useCall, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { measures, pairedTraining, sources, trainingLabels, trainingStreams } from "@/lib/investigation"
import { trainingEvidence } from "@/lib/training-agent-evidence"
import { number, settingNames } from "@/lib/words"
import { at } from "@/route"
import { EditExperiment } from "./code-launch"
import { CodeDivider } from "./code-divider"
import { FlowAgent } from "./inference-flow-agent"
import { InvestigationTabs, SourceList, SourceProject, useSourceProject, type View } from "./investigation"
import { TeamWorkbench } from "./team-workbench"
import { InvestigationPatch } from "./investigation-patch"
import { LinesChart, short } from "./lines"
import { ObservationCheck, PastResult, observationBrief, VerificationStatus, VerificationTarget } from "./observation-check"
import { useObservations, type Observations } from "./observation-session"
import { ProjectReader, useProjectReader, type Location, type SourceReport } from "./project-reader"
import { ProblemNote } from "./state"
import { trainingBaseline, TrainingCodeComparison } from "./training-code-comparison"
import { TrainingMemory } from "./training-memory"
import type { TrainingReport } from "./training-workflow"

type Stage = TrainingReport["findings"][number]["stage"]
type Props = {
  report: TrainingReport; source: { project?: string; path?: string; run: string | null }
  active: Stage; example: boolean; paused?: boolean; job?: Run
  trial: (report: TrainingReport) => ReactNode
}
const step = (n: number | null) => n == null ? "No steps" : "Step " + number(n)

function issues(report: TrainingReport) {
  const hw = report.hardware?.diagnosis
  const items = report.findings.map(f => ({
    stage: f.stage, code: f.code, title: f.title, observation: f.detail, action: f.action,
    check: report.experiment?.code === f.code ? report.experiment.check : "", hypothesis: "", metric: "",
  }))
  if (hw) {
    const index = items.findIndex(f => f.code === hw.code)
    const issue = { stage: "train" as const, code: hw.code, title: hw.title, observation: hw.observation,
      action: hw.experiment, check: hw.check, hypothesis: hw.alternative, metric: hw.signals[0]?.label ?? "" }
    if (index === -1) items.push(issue)
    else items[index] = issue
  }
  for (const f of report.analysis?.findings ?? []) {
    if (items.some(item => item.code === f.code)) continue
    items.push({ stage: f.code.includes("validation") ? "validate" : "train", code: f.code,
      title: f.title, observation: f.detail, hypothesis: f.hypothesis, action: f.experiment,
      check: f.guardrail, metric: f.primaryLabel })
  }
  return items
}

function TrainingSources({ report, snapshot, open }: {
  report?: SourceReport | null; snapshot: TrainingReport; open: (place: Location) => void
}) {
  const settings = Object.entries(snapshot.recipe.settings)
  return <div className="cd-body">
    <h3>Recipe and settings</h3>
    <p className="cd-muted">File declarations can be overridden at launch. Match them to the selected run and check all conflicting values.</p>
    {!settings.length && <p>No numeric settings detected.</p>}
    {settings.length > 0 && <table className="cd-table">
      <thead><tr><th>Parameter</th><th>Snapshot</th><th>Source</th></tr></thead>
      {settings.map(([key, value]) => {
        const matches = report?.modules?.flatMap(m => m.events.flatMap(e =>
          e.kind === "setting" && e.label === trainingLabels[key] && e.value ? [{ path: m.path, line: e.line, value: e.value }] : [])) ?? []
        const conflict = matches.some(m => Number.isFinite(Number(m.value)) && Number(m.value) !== value)
        return <tbody key={key}>
          <tr><th scope="row">{trainingLabels[key] ?? settingNames[key] ?? key}</th><td>{number(value)}</td>
            <td className={conflict ? "text-warning" : ""}>{conflict ? "Check values" : matches.length ? "Declared" : "—"}</td></tr>
          {!!matches.length && <tr><td colSpan={3}><div className="cd-locations">
            {matches.map((m, i) => <Button key={i} size="xs" variant="outline" className="min-w-0 max-w-full"
              onClick={() => open(m)}><FileCode2/><span className="truncate">{m.path}</span>L{m.line} · {m.value}</Button>)}
          </div></td></tr>}
        </tbody>
      })}
    </table>}
    {snapshot.recipe.notes.map((note, i) => <p key={i} className="cd-muted">{note}</p>)}
  </div>
}

export function TrainingInvestigation(props: Props) {
  const [open, show] = useState(false)
  const [verify, review] = useState(false)
  const { source: { project, path, run }, job, report, example } = props
  const identity = example ? null : JSON.stringify(["training", project, path, run, job?.model, job?.device,
    job?.revision, report.recipe.framework, report.recipe.method])
  const observations = useObservations(identity, open, () => trainingStreams(report.metricSeries ?? []), undefined,
    report.state === "failed" || report.findings.some(f => f.level === "critical"))
  function inspect(check: boolean) { review(check); show(true) }
  return <>
    <Button size="sm" variant="secondary" onClick={() => inspect(false)}><ScanSearch/>Inspect training</Button>
    {!open && <VerificationStatus observations={observations} show={() => inspect(true)}/>}
    {open && <Inspector {...props} observations={observations} verify={verify} close={() => show(false)}/>}
  </>
}

function Inspector({ report: latest, active, example, source, job, trial, paused, close, observations, verify }: Props & {
  close: () => void; observations: Observations; verify: boolean
}) {
  const reader = useProjectReader()
  const frame = useRef<HTMLDivElement>(null)
  const panel = useRef<HTMLElement>(null)
  const [view, switchTo] = useState<View>(verify ? "Verify" : "Diagnosis")
  const [pin, freeze] = useState<TrainingReport | null>(latest)
  const [width, resize] = useState(46)
  const [initialStage] = useState(() =>
    (verify && issues(latest).find(f => f.stage === (observations.check ?? observations.latest)?.action)?.stage) || active)
  const [selected, select] = useState<string>()
  const [measurement, choose] = useState<string>()
  const { project, path, run } = source
  const snapshot = pin ?? latest
  const { recipe, comparison } = snapshot
  const environment = [example ? "Simulation" : snapshot.remote ? "Remote mirror" : path ? "Watched log" : "Local run",
    job?.device, job?.model, recipe.framework, recipe.method, recipe.tuning].filter(Boolean).join(" · ")
  const watching = !example && !paused && !!(path || job && ["running", "waiting", "stalled"].includes(job.state))
  const managed = useCall<SourceReport | null>(project && !example ? "project_overview" : null, { project })
  const watched = useCall<{ report: SourceReport; nearby: string[] } | null>(path && !example ? "training_sources_for_log" : null, { path, run })
  const override = useSourceProject(reader.reset)
  const report = override.project ? override.data : managed.data ?? watched.data?.report
  const items = issues(snapshot)
  const issue = items.find(f => f.code === selected) ?? items.find(f => f.stage === initialStage) ?? items[0]
  const stage = issue?.stage ?? initialStage
  const proposal = snapshot.experiment?.code === issue?.code ? snapshot.experiment : null
  const labels = proposal ? [trainingLabels[proposal.setting]] : Object.keys(recipe.settings).map(key => trainingLabels[key])
  const files = sources(report?.modules, "training", labels, recipe.framework, override.project ? undefined : watched.data?.nearby)
  const series = snapshot.metricSeries ?? []
  const memory = snapshot.hardware?.diagnosis?.code === issue?.code && snapshot.hardware?.diagnosis?.signals.some(s => s.key === "memoryPct")
  const metric = series.find(m => m.key === measurement) ?? series.find(m => m.label === issue?.metric) ??
    (memory && series.find(m => m.source === "gpu/memory_gib") || undefined) ??
    series.find(m => m.phase === (stage === "validate" ? "validate" : "train") && m.label === "Loss") ?? series[0]
  const currentMetric = latest.metricSeries?.find(m => m.key === metric?.key)
  const baseline = trainingBaseline(snapshot)
  const baselineStreams = trainingStreams(series).sort((a, b) =>
    Number(b.source === metric?.source) - Number(a.source === metric?.source))
  const check = issue?.check || "Compare the same validation steps and practice examples. Reject regressions and keep the final test reserved."
  const change = proposal ? "Change only " + proposal.setting + " from " + proposal.before + " to " + proposal.after + "." :
    issue?.action ?? "Add validation loss, step duration and peak device memory logging before changing optimization settings."
  const instruction = [example ? "Simulated training example" : "Post-training experiment",
    [recipe.framework, recipe.method, recipe.tuning, snapshot.remote && "Remote mirror"].filter(Boolean).join(" · "),
    issue?.title, issue?.observation, issue?.hypothesis,
    ...baseline.metrics.slice(0, 12).map(m => m.label + " at step " + m.step + " · " + number(m.value) + " " + m.unit),
    change, ...(proposal ? Object.entries(proposal.fixed).map(([k, v]) => "Keep " + k + " = " + v) : []),
    "Keep model, data splits and seed fixed. Preserve original runs and checkpoints.", check, observationBrief(observations, stage)].filter(Boolean).join("\n")
  const { stream, goal } = observations.target(stage, baselineStreams)
  const primary = stream?.key
  function visit(next: View) {
    if (next !== "Diagnosis") freeze(snapshot)
    if (reader.visible) reader.hide()
    switchTo(next)
    if (panel.current) panel.current.scrollTop = 0
    if (frame.current && frame.current.clientWidth < 820) requestAnimationFrame(() => panel.current?.scrollIntoView({ block: "start" }))
  }
  function open(place: Location) {
    visit("Source")
    reader.open(place)
  }
  return <Dialog open onOpenChange={close}>
    <DialogContent className="cd-dialog flex flex-col gap-0 overflow-hidden p-0 sm:max-w-[min(92rem,calc(100%-2rem))]"
      onEscapeKeyDown={event => {
        if (!reader.visible) return
        event.preventDefault()
        if (!document.activeElement?.hasAttribute("data-source-search")) reader.hide()
      }}>
      <div className="cd-head">
        <div>
          <DialogTitle>Training investigation</DialogTitle>
          <DialogDescription>{environment} · {pin ? "Pinned" : "Latest"} · {step(snapshot.step)}</DialogDescription>
        </div>
        <div className="cd-controls">
          <span className="cd-muted" role="status">{example ? "Replay" : paused ? "Paused" : watching ? "Monitoring" : latest.state ?? "Saved"} · {step(latest.step)}</span>
          {(watching || example) && <Button size="sm" variant="secondary" onClick={() => freeze(pin ? null : latest)}>
            {pin ? <><Radio/>Follow latest</> : <><Pin/>Pin snapshot</>}</Button>}
          <FlowAgent key={override.project} origin={snapshot} pause={() => freeze(snapshot)} sourceId={project && run ? "run:" + run : undefined}
            snapshot={() => trainingEvidence(snapshot, stage, example)}
            locate={row => { if (row.stage) select(items.find(f => f.stage === row.stage)?.code); visit("Diagnosis") }}
            handoff={(_, goal) => <>
              <InvestigationPatch report={report} files={files} instruction={[goal, observationBrief(observations, stage)].filter(Boolean).join("\n")}/>
              <EditExperiment label="Draft code change" experiment={{ workspace: "training", name: "Post-training experiment", instruction: [goal, observationBrief(observations, stage)].filter(Boolean).join("\n"), baseline: example ? undefined : baseline }}/>
            </>}/>
        </div>
      </div>
      <div className="cd-split" ref={frame} style={{ "--cd-right": width + "%" } as CSSProperties}>
        <section className="cd-left">
          <div className="cd-row">
            <h3>{run || "Training recipe"}</h3>
            <Button size="xs" variant="outline" onClick={() => visit("Source")}><FileCode2/>{report && report.name !== run ? report.name : "View sources"}</Button>
          </div>
          <p className="cd-muted">{example ? "Example only. No real data or history." : watching ?
            "Live readings continue while you inspect a snapshot." : "Review the recorded steps and recipe."}</p>
          {currentMetric && watching && <div className="iv-live mb-3">
            <span>{currentMetric.lastStep === latest.step ? "Latest" : "Last recorded"} · {step(currentMetric.lastStep)}</span><b>{currentMetric.label} · {short(currentMetric.last)} {currentMetric.unit}</b>
            {metric && metric.lastStep !== currentMetric.lastStep && <span>Snapshot · {short(metric.last)} {metric.unit}</span>}
          </div>}
          {metric && <div className="grid min-w-0 gap-2">
            <Select value={metric.key} onValueChange={choose}>
              <SelectTrigger size="sm" className="w-full" aria-label="Training signal"><SelectValue/></SelectTrigger>
              <SelectContent>{series.map(m => <SelectItem key={m.key} value={m.key}>{m.phase === "train" ? "Train" : "Validation"} · {m.label} · {m.source}</SelectItem>)}</SelectContent>
            </Select>
            <div className="cd-row">
              <h4>{short(metric.first)} → {short(metric.last)} {metric.unit}</h4>
              <span className="cd-muted">{step(metric.firstStep)} → {step(metric.lastStep)}</span>
            </div>
            {metric.points.length > 1 && <LinesChart name={metric.label} exactSteps runs={[{
              points: metric.points, name: metric.label, colour: "var(--chart-4)",
            }]}/>}
          </div>}
          <h3 className="mt-4 mb-2">Findings</h3>
          <div className="divide-y border-y">
            {items.map((item, index) => <button key={index} aria-pressed={issue === item} className="iv-finding focus-ring-inset"
              onClick={() => { select(item.code); choose(undefined); visit("Diagnosis") }}>
              <span className="cd-muted capitalize">{item.stage}</span><b>{item.title}</b><ArrowRight className="size-4"/>
            </button>)}
            {!items.length && <p className="py-3">No anomaly identified in this snapshot.</p>}
          </div>
          {snapshot.hardware?.metrics.length ? <div className="cd-observation">
            <h4><ChartNoAxesCombined/>Hardware readings</h4>
            <dl className="cd-more">{snapshot.hardware.metrics.map(m => <div key={m.key}>
              <dt>{m.label} · {step(m.lastStep)}</dt><dd>{short(m.last)} {m.unit}</dd></div>)}</dl>
          </div> : null}
        </section>
        <div className="cd-divider"><CodeDivider label="Training panel width" container={frame} initial={46} move={resize} size={width} min={36} max={62}/></div>
        <section className="cd-inspector" ref={panel} aria-label="Training inspector">
          <InvestigationTabs view={view} select={visit} reading={reader.visible}/>
          {reader.visible && report ? <ProjectReader reader={reader} report={report}/> : <>
            {view === "Diagnosis" && <section className="cd-body">
              <h3>{issue?.title ?? "Collect a baseline"}</h3>
              <p>{issue?.observation ?? "Collect loss, validation and step timings before proposing an optimization."}</p>
              {issue?.hypothesis && <p className="cd-emphasis">{issue.hypothesis}</p>}
              <h4>Suggested experiment</h4><p>{change}</p>
              {baseline.metrics.length > 0 && <table className="cd-table">
                <thead><tr><th>Signal</th><th>Step</th><th>Value</th></tr></thead>
                <tbody>{baseline.metrics.slice(0, 12).map(m => <tr key={m.key}><th scope="row">{m.label}</th>
                  <td>{number(m.step)}</td><td>{short(m.value)} {m.unit}</td></tr>)}</tbody>
              </table>}
              <div className="cd-controls">
                <Button onClick={() => visit("Experiment")}>Design experiment <ArrowRight/></Button>
                <Button variant="outline" onClick={() => visit("Source")}><FileCode2/>Check sources</Button>
              </div>
            </section>}
            {view === "Source" && <>
              {!example && <SourceProject link={override}/>}
              {!override.project && <ProblemNote problem={managed.problem ?? watched.problem}/>}
              <TrainingSources report={report} snapshot={snapshot} open={open}/>
              <SourceList files={files} open={open} report={report} context={[environment, step(snapshot.step), issue?.title].filter(Boolean).join(" · ")}/>
            </>}
            {view === "Experiment" && <section className="cd-body">
              <div className="cd-row"><h3>{issue?.title ?? "Instrument training"}</h3><CopyButton label="Copy experiment" value={instruction}/></div>
              <p>{change}</p>
              <h4>Hold constant</h4><p>Base model, splits, seed and all other settings.</p>
              <h4>Verification</h4><p>{check}</p>
              <PastResult observations={observations} stage={stage}/>
              <TeamWorkbench project={project} intent={{ area: "training", goal: instruction,
                snapshot: { title: issue?.title ?? "Training snapshot", readings: baseline.metrics
                  .filter(m => m.step === baseline.step).slice(0, 4).map(m => ({
                    label: m.label.replace(/^Train · /, ""), value: number(m.value) + " " + m.unit,
                  })) },
                sourceId: project && run && !example ? "run:" + run : undefined,
                root: report?.source.kind === "local" ? report.source.path : undefined }}/>
              <InvestigationPatch instruction={instruction} report={report} files={files}/>
              <div className="cd-controls">{trial(snapshot)}
                <Button variant="outline" onClick={() => visit("Verify")}>Review verification <ArrowRight/></Button>
              </div>
            </section>}
            {view === "Verify" && <section className="cd-body">
              <h3>Practice and validation</h3><p>{check}</p>
              {comparison && run && <div className="cd-emphasis">
                <h4>{settingNames[comparison.setting] ?? comparison.setting} · {number(comparison.before)} → {number(comparison.after)}</h4>
                <p>{comparison.scores.map(s => s.rows ? (s.matches ?? 0) + " / " + s.rows + " correct" : "Awaiting score").join(" → ")}</p>
                <Button size="sm" variant="outline" asChild><a href={at("training-compare", run, comparison.run)}>Check paired answers</a></Button>
              </div>}
              {!example && <VerificationTarget observations={observations} action={stage} baseline={baselineStreams}/>}
              {!example && baseline.metrics.length > 0 && <TrainingCodeComparison key={JSON.stringify([snapshot.step, stage, primary])} baseline={baseline} signal={primary && measures[primary]}
                record={async candidate => {
                  const record = pairedTraining(snapshot, candidate, stage, primary)
                  if (!record) return "No three matching steps for the selected signal. Comparison was not saved."
                  if (goal == null) return "Choose a valid gain target and compare again to save the result."
                  await observations.append({ ...record, goal })
                  return "Saved paired observation · " + measures[record.metric] + ". Confirm the same model, splits and hardware."
                }}/>}
              <TrainingMemory project={project} run={comparison?.run ?? run} proposed={proposal}/>
              {example ? <p>Replay a real run to record comparisons. Example steps stay out of history.</p> :
                <ObservationCheck observations={observations} action={stage} baseline={baselineStreams} stopped={!watching}/>}
            </section>}
          </>}
        </section>
      </div>
    </DialogContent>
  </Dialog>
}
