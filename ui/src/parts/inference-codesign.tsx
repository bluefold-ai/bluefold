import { TeamWorkbench } from "./team-workbench"
import { inferenceGoal, inferenceSnapshot } from "@/lib/team-inference"
import { useMemo, useRef, useState, type CSSProperties, type Ref } from "react"
import {
  ArrowRight, ArrowRightLeft, Boxes, ChartNoAxesCombined, ChevronRight, CircuitBoard, CodeXml,
  Cpu, FileCode2, FlaskConical, Layers, MemoryStick, Network, Pin, Radio, Waypoints, Zap,
} from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { fmt, inspectFlow, type NodeId } from "@/lib/inference-flow"
import { designEvidence } from "@/lib/inference-agent-evidence"
import { compareSettings, parameters, type CapacityTrial, type Setting } from "@/lib/inference-codesign"
import { findingPath, pathsFor, type Axis, type Path, type PathId, type Capture } from "@/lib/inference-paths"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import type { ProjectOverview } from "@/lib/project-overview"
import type { Kernel } from "@/lib/nsight"
import { count } from "@/lib/words"
import { useNativeWindows } from "@/platform"
import { CodeDivider } from "./code-divider"
import { EditExperiment, useCodeLaunch } from "./code-launch"
import { Capacity } from "./inference-capacity"
import { GpuPathMatrix, placement } from "./gpu-topology"
import { exampleKernel, KernelBrief, stagePaths, TraceEvidence } from "./inference-stage-evidence"
import type { Cell } from "./inference-layer-map"
import { DesignSettings } from "./inference-design-settings"
import { FlowAgent } from "./inference-flow-agent"
import { FlowProfile } from "./inference-flow-import"
import { PairChart, Readings } from "./inference-pair"
import { KernelRoofline } from "./kernel-roofline"
import { ProjectReader, useProjectReader, type Location } from "./project-reader"
import { sources, inferenceStreams, singleChange } from "@/lib/investigation"
import { InvestigationTabs, SourceList, SourceProject, useSourceProject, type Links, type View } from "./investigation"
import { InvestigationPatch } from "./investigation-patch"
import { ObservationCheck, PastResult, observationBrief, VerificationStatus } from "./observation-check"
import { useObservations, type Observations } from "./observation-session"
import type { Optimization, Verification } from "./optimization-results"
import { at as route } from "@/route"
import { ProblemNote } from "./state"
import "@/styles/inference-codesign.css"

const tabs = ["Evidence", "Capacity", "Kernel"] as const
type Tab = typeof tabs[number] | Exclude<View, "Diagnosis">
const icons = { queue: Waypoints, prefill: Boxes, kv: Layers, decode: MemoryStick, links: Network, power: Zap }
const missing = {
  queue: "Trace dispatch gaps", prefill: "Collect tensor activity", decode: "Collect memory traffic",
  kv: "Model KV capacity", links: "Collect link counters", power: "Sample board power",
}
const clock = (ts: number) => new Date(ts).toLocaleTimeString("en-GB")
const nodePath = (id: NodeId): PathId =>
  id === "queue" || id === "prefill" || id === "decode" || id === "kv" ? id :
    id === "engine" ? "links" : id === "sm" || id === "input" ? "prefill" : "decode"
const reading = ([name, value, unit]: Axis) => name + " · " + fmt(value, unit)
const observed = (row: Axis) => row[1] != null
type Window = {
  history: Capture[]; stopped: boolean; interval: number; identity: string; environment: string
  plan?: (s: FlowSnapshot, path: Path, finding?: Capture["finding"]) => void
  placement?: { text: string; plan: () => void }
}
type Props = {
  project: string | null; point: Capture; monitor?: Window; profile?: Kernel | null
}

function Routes({ routes, active, select, s }: {
  routes: Path[]; active: Path; select: (p: Path) => void; s: FlowSnapshot
}) {
  return <section className="cd-routes" aria-label="Software and hardware paths">
    <div className="cd-column"><span>Serving stage</span><span>Hardware path</span></div>
    {routes.map(p => {
      const Icon = icons[p.id]
      const preferred = p.id === "queue" ? [1, 2] : p.id === "prefill" ? [0, 2] : []
      const a = preferred.map(i => p.software[i]).find(axis => axis && observed(axis)) ?? p.software.find(observed)
      const b = p.hardware.find(observed)
      const c = p.settings.find(key => s.config[key] != null)
      const alternate = p.id === "links" && typeof s.config.tensorParallel === "number" ? "TP " + s.config.tensorParallel :
        c ? parameters[c] + " · " + String(s.config[c]) : "No stage reading"
      const single = p.id === "links" && (s.config.tensorParallel === 1 || s.trace)
      return <button key={p.id} className="cd-path focus-ring" aria-pressed={active === p} onClick={() => select(p)}>
        <span><Icon/><b>{p.title}</b><small>{a && !(p.id === "links" && c) ? reading(a) : alternate}</small></span>
        <i aria-hidden="true"><ArrowRight/></i>
        <span><b>{p.resource}</b><small>{b ? reading(b) : single ? "Single TP rank" : missing[p.id]}</small><ChevronRight/></span>
      </button>
    })}
  </section>
}

function Experiment({ project, path, s, bench, tp, report, file, kernel, trial, finding, cursor, files, observations, verify }: {
  project: string | null; files: Links; observations: ReturnType<typeof useObservations>; verify: () => void
  cursor?: Cell
  trial?: CapacityTrial; finding?: Capture["finding"]
  path: Path; s: FlowSnapshot; bench?: Window["plan"]; tp?: Window["placement"]
  report?: ProjectOverview | null; file?: string; kernel?: Kernel | null
}) {
  const launch = useCodeLaunch()
  const windows = useNativeWindows()
  const local = report?.source.kind === "local" ? report.source.path : undefined
  const summary = [...path.software, ...path.hardware].filter(observed).map(reading).join("\n")
  const settings = path.settings.flatMap(key => typeof s.config[key] === "number" || typeof s.config[key] === "boolean" ?
    [parameters[key] + " · " + String(s.config[key])] : [])
  const times = cursor && s.trace?.profile.layerUs?.[cursor.token]?.[cursor.layer]
  const layer = cursor && times && "Separate profiled pass · Token " + (cursor.token + 1) + " · Layer " +
    (cursor.layer + 1) + " · Block " + fmt(times[0], " µs") + " · Attention " + fmt(times[1], " µs") + " · MLP " + fmt(times[2], " µs")
  const readings = [summary, layer, ...settings].filter(Boolean).join("\n")
  const evidence = [readings, trial?.model].filter(Boolean).join("\n")
  const change = trial?.change ?? finding?.experiment ?? path.change
  const check = trial?.check ?? finding?.verification ?? path.check
  const instruction = [s.source === "example" ? "Simulated inference example." :
    s.source === "live" ? "Service interval and device-wide counters. Placement unverified." : "Single inference request.",
    path.question, evidence, ...(finding ? [finding.title, finding.observation, finding.alternative] : []), "Propose one reversible change.", change, "Verification", check,
    observationBrief(observations, path.id)].filter(Boolean).join("\n")
  return <section className="cd-body">
    <div className="cd-row"><h3>Test one change</h3><CopyButton label="Copy experiment" value={instruction}/></div>
    <p>{change}</p>
    {trial && <p className="cd-emphasis whitespace-pre-wrap">{trial.model}</p>}
    <h4>Verify on the same workload</h4>
    <p>{check}</p>
    <p className="cd-muted">Keep a baseline. Match model revision, prompt set and warm-up. Reject an apparent speedup if the candidate loses previously correct cases.</p>
    {!!readings && <details><summary>Readings and settings in this draft</summary><p className="whitespace-pre-wrap">{readings}</p></details>}
    <PastResult observations={observations} stage={path.id}/>
    <TeamWorkbench project={project} intent={{ area: "inference", root: local, sourceId: s.benchmarkId,
      snapshot: inferenceSnapshot(s, finding?.title), goal: inferenceGoal(s, instruction, kernel) }}/>
    <InvestigationPatch report={report} instruction={instruction} files={files} preferred={file}/>
    <Button size="sm" variant="outline" onClick={verify}>Review verification <ArrowRight/></Button>
    {!trial && path.id === "links" && tp && <><p>{tp.text}</p><Button onClick={tp.plan}>Review TP comparison <ArrowRight/></Button></>}
    {!trial && (path.id === "queue" || finding?.test === "concurrency") && bench && <Button onClick={() => bench(s, path, finding)}>Review concurrency sweep <ArrowRight/></Button>}
    {!windows && <Button variant="secondary" onClick={() => launch({
      source: local, previewFile: local ? file : undefined,
      experiment: { workspace: "inference", name: path.title + " experiment", instruction, kernel: kernel ?? undefined },
    })}><CodeXml/>{local ? "Draft in project" : "Draft in Code"}</Button>}
    {bench && <p className="cd-muted">Leaving the monitor ends sampling. Review the targets and workload before sending any requests.</p>}
    {bench && !trial && <p className="cd-muted">Only client load changes in a concurrency sweep. For a server change, prepare a second endpoint and compare the two deployments.</p>}
  </section>
}

function BenchmarkCheck({ project, id }: { project: string; id: string }) {
  const { data, problem } = useCall<{ verification?: Verification; optimization?: Optimization; stale: boolean }>(
    "benchmark_result", { project, id })
  const check = data?.verification
  return <>
    <h3>Paired benchmark</h3>
    <ProblemNote problem={problem}/>
    {data?.stale && <p className="text-warning">Inputs changed. Run a fresh benchmark.</p>}
    {check ? <>
      <h4>{check.status} · {check.reason}</h4>
      {check.hardware && <p>Hardware · {check.hardware.status} · {check.hardware.reason}</p>}
      {check.hypothesis && <p>{check.hypothesis.reason}</p>}
    </> : <p>{data?.optimization?.reason ?? "A saved request alone cannot confirm an improvement."}</p>}
    {data?.optimization?.memory?.trials.map((trial, i) => <p key={i}>Concurrency {trial.level} · {trial.status}
      {trial.changePct != null && " · " + fmt(trial.changePct, "%")} · {trial.reason}</p>)}
    <Button variant="outline" asChild><a href={route("benchmark", id)}>Open benchmark results</a></Button>
  </>
}

type Investigation = Props & { observations: Observations; verify: boolean }

function Lab({ point, project, monitor, profile, reader, observations, verify }: Investigation & { reader: ReturnType<typeof useProjectReader> }) {
  // A patch review can outlast the monitor's rolling history.
  const tail = (p: Capture) => monitor?.history.filter(row => p.at != null && row.at != null && row.at <= p.at).slice(-3) ?? []
  const [pin, setPin] = useState<Capture | null>(monitor ? point : null)
  const [baseline, keep] = useState(() => tail(point))
  function freeze(p: Capture | null) {
    if (p && p.at !== pin?.at) keep(tail(p))
    setPin(p)
  }
  const [reference, compare] = useState<Capture>()
  const latest = monitor?.history.at(-1) ?? point
  const current = pin ?? latest
  const { s, at, topology, finding } = current
  const [cursor, move] = useState<Cell>()
  const [uploaded, setKernel] = useState<Kernel | null>(null)
  const kernel = uploaded ?? profile
  const routes = useMemo(() => stagePaths(current, !!kernel), [current, kernel])
  const [chosen, select] = useState<PathId>(() => {
    const restored = verify ? routes.find(p => p.id === (observations.check ?? observations.latest)?.action) : null
    return restored?.id ?? findingPath(finding) ?? nodePath(inspectFlow(s).id)
  })
  const path = routes.find(p => p.id === chosen)!
  const screen = findingPath(finding) === chosen ? finding : undefined
  const previous = reference && pathsFor(reference).find(p => p.id === chosen)
  const [trial, setTrial] = useState<CapacityTrial>()
  const [tab, changeTab] = useState<Tab>(verify ? "Verify" : "Evidence")
  const [width, resize] = useState(46)
  const example = !kernel && s.source === "example" ? exampleKernel(path) : null
  const launch = kernel ?? example
  const frame = useRef<HTMLDivElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const override = useSourceProject(reader.reset)
  const agentOrigin = useMemo(() => ({ s, kernel, chosen, cursor, reference, source: override.project }), [s, kernel, chosen, cursor, reference, override.project])
  const { data: link, problem } = useCall<{ report: ProjectOverview | null; match: "none" | "framework" | "ambiguous" | "selected" }>(
    s.source === "live" || (project && (s.benchmarkId || s.source === "vllm")) ? "inference_sources_for_capture" : null,
    { project, framework: point.s.framework })
  const report = override.project ? override.data : link?.report
  const settings = useMemo(() => compareSettings(s, report), [s, report])
  const conflicts = settings.filter(r => r.status === "Different" || r.status === "Multiple")
  const matching = path.settings.map(k => settings.find(row => row.key === k)).filter((r): r is Setting => !!r)
  const files = useMemo(() => sources(report?.modules, "inference", path.settings.map(k => parameters[k]), s.framework),
    [report, path.settings, s.framework])
  const view = tab === "Source" || tab === "Experiment" || tab === "Verify" ? tab : "Diagnosis"
  const locations = [...new Set(matching.flatMap(r => r.declarations.map(d => d.path)))]
  const file = locations.length === 1 ? locations[0] : undefined
  const series = useMemo(() => monitor?.history.flatMap((p, index) => p.at == null ? [] :
    [{ index, at: p.at, path: pathsFor(p).find(r => r.id === chosen)! }]) ?? [], [monitor?.history, chosen])
  function setTab(next: Tab, plan?: CapacityTrial) {
    if (monitor && next !== "Evidence") freeze(current)
    if (plan || next === "Evidence" || next === "Capacity") setTrial(plan)
    changeTab(next)
    if (reader.visible) reader.hide()
    if (panel.current) panel.current.scrollTop = 0
    reveal()
  }
  function reveal() {
    if (frame.current && frame.current.clientWidth < 820) requestAnimationFrame(() => panel.current?.scrollIntoView({ block: "start" }))
  }
  function inspect(next: PathId, token?: number) {
    move(s.trace && token && token <= s.trace.trial.arrivalsMs.length && (next === "prefill" ? token === 1 : token >= 2)
      ? { token: token - 1, layer: cursor?.layer ?? 0 } : undefined)
    select(next)
    setTab("Evidence")
  }
  function open(place: Location) {
    if (monitor) freeze(current)
    changeTab("Source")
    reader.open(place)
    reveal()
  }
  const tp = topology?.plan && monitor?.placement?.text === placement(topology.plan) ? monitor.placement : undefined
  const status = monitor && at != null ? (pin ? "Pinned " : "Latest ") + clock(at) : s.label
  const livePath = monitor && pathsFor(latest).find(r => r.id === chosen)
  const priority = inspectFlow(s)
  return <>
    <div className="cd-head">
      <div>
        <DialogTitle>Inference co-design</DialogTitle>
        <DialogDescription>{[monitor?.environment, s.framework, s.model, s.gpu && "GPU " + s.gpu.index + " · " + s.gpu.name, status].filter(Boolean).join(" · ")}</DialogDescription>
      </div>
      <div className="cd-controls">
        {monitor && <>
          <span className="cd-muted" role="status">{monitor.stopped ? "Stopped" : "Sampling"} · {count(monitor.history.length, "poll")}</span>
          <Button variant="secondary" size="sm" onClick={() => { setTrial(undefined); freeze(pin ? null : latest) }}>
            {pin ? <><Radio/>Follow latest</> : <><Pin/>Pin sample</>}</Button>
          <Button size="sm" variant="outline" onClick={() => compare(reference ? undefined : current)}>
            <ArrowRightLeft/>{reference ? "Clear reference" : "Set reference"}</Button>
        </>}
        <FlowAgent origin={agentOrigin} sourceId={s.benchmarkId} pause={() => { if (monitor) freeze(current) }}
          handoff={report?.source.kind === "local" && files.length ? (_, goal) => <>
            <InvestigationPatch report={report} files={files} preferred={file} instruction={[goal, observationBrief(observations, path.id)].filter(Boolean).join("\n")}/>
            <EditExperiment label="Draft code change" experiment={{ workspace: "inference", name: "Inference experiment", instruction: [goal, observationBrief(observations, path.id)].filter(Boolean).join("\n") }}/>
          </> : undefined}
          snapshot={() => designEvidence(current, reference, path.node, cursor ? cursor.token + 1 : chosen === "prefill" ? 1 : s.outputTokens ?? 0, kernel, cursor?.layer)}
          locate={row => { if (row.node) inspect(row.node === "layers" && row.token === 1 ? "prefill" : nodePath(row.node), row.token) }} />
      </div>
    </div>
    <div ref={frame} className="cd-split" style={{ "--cd-right": width + "%" } as CSSProperties}>
      <section className="cd-left">
        <div className="cd-row"><h3>Execution paths</h3>
          <Button size="xs" variant="outline" onClick={() => setTab("Source")}>
            <FileCode2/>{conflicts.length ? count(conflicts.length, "setting") + " to check" : "View settings"}</Button>
        </div>
        <p className="cd-muted">{s.scope}</p>
        {monitor && livePath && latest.at != null && <div className="iv-live">
          <span>{monitor.stopped ? "Stopped" : "Latest"} · {clock(latest.at)}</span>
          {[livePath.software.find(observed), livePath.hardware.find(observed)].map((axis, i) =>
            axis && <b key={i}>{reading(axis)}</b>)}
        </div>}
        <Routes routes={routes} active={path} select={p => inspect(p.id)} s={s}/>
        <div className="cd-observation">
          <h4><ChartNoAxesCombined/> {finding?.title ?? priority.title}</h4>
          <p>{finding?.observation ?? priority.test}</p>
          {finding && findingPath(finding) && !screen && <Button variant="link" size="xs" onClick={() => inspect(findingPath(finding)!)}>
            Show supporting readings <ArrowRight/></Button>}
        </div>
        {monitor && <p className="cd-muted">Pin a sample to inspect it while monitoring continues. Set a reference and select another poll to compare readings.</p>}
        {reference?.at != null && <p className="cd-emphasis">Reference {clock(reference.at)} → {status}</p>}
      </section>
      <div className="cd-divider">
        <CodeDivider label="Co-design panel width" container={frame} initial={46} move={resize} size={width} min={36} max={62}/>
      </div>
      <section className="cd-inspector" ref={panel} aria-label="Co-design inspector">
        <InvestigationTabs view={view} reading={reader.visible} select={v => setTab(v === "Diagnosis" ? "Evidence" : v)}/>
        {view === "Diagnosis" && !reader.visible && <div className="px-3 pt-3">
          <SegmentedControl aria-label="Diagnosis details" value={tab} className="h-auto flex-wrap"
            onValueChange={v => setTab(v as Tab)}>
            {tabs.map(t => <SegmentedControlItem key={t} value={t}>{t}</SegmentedControlItem>)}
          </SegmentedControl>
        </div>}
        {reader.visible && report ? <ProjectReader reader={reader} report={report}/> : <>
          {tab === "Evidence" && <section className="cd-body">
            <h3>{path.question}</h3>
            {screen ? <div className="cd-emphasis">
              <h4>Window medians · {screen.n} polls</h4>
              {screen.signals.map(r => <p key={r.key}>{r.label} · {fmt(r.before, r.unit)} → {fmt(r.after, r.unit)}</p>)}
              <p>{screen.alternative}</p>
            </div> : <p>{path.inspect}</p>}
            {chosen === "links" && topology?.matrix && topology.indices.length > 1 &&
              <GpuPathMatrix key={topology.indices.join(",")} matrix={topology.matrix} ids={topology.indices} active={s.gpu?.index}/>}
            {s.source === "example" && example && <p className="cd-muted">Simulated request timings and one illustrative kernel launch. The launch covers only part of the stage.</p>}
            {monitor && at != null && <PairChart key={chosen} path={path} series={series} stamp={at}
              select={i => freeze(monitor.history[series[i].index])} interval={monitor.interval}/>}
            {previous && reference?.at != null && <p className="cd-muted">Reference {clock(reference.at)} → {status}</p>}
            <div className="cd-axes">
              <Readings label={path.title} axes={path.software} before={previous?.software}/>
              <Readings label={path.resource} axes={path.hardware} before={previous?.hardware}/>
            </div>
            <TraceEvidence s={s} path={path} cursor={cursor} move={move}/>
            {launch && <KernelBrief kernel={launch} example={!!example}/>}
            {s.source === "live" && <p className="cd-muted">P95 values are independent. Device counters cover all processes. Verify worker placement before attributing GPU activity to a request.</p>}
            {!!matching.length && <div className="cd-knobs">{matching.map(r => {
              const d = r.declarations.length === 1 && r.declarations[0]
              return <Button size="xs" variant="secondary" key={r.key} onClick={() => d ? open(d) : setTab("Source")}>
                {r.label} · {r.runtime ?? "Source only"}{d && <><FileCode2/>L{d.line}</>}
              </Button>
            })}</div>}
            <div className="cd-controls">
              <Button onClick={() => setTab("Experiment")}><FlaskConical/>Design experiment</Button>
              {chosen === "kv" || chosen === "links" ? <Button variant="outline" onClick={() => setTab("Capacity")}>Model KV capacity</Button> :
                <Button variant="outline" onClick={() => setTab("Kernel")}><Cpu/>Inspect kernel</Button>}
            </div>
          </section>}
          {tab === "Source" && <>
            {s.source !== "example" && <SourceProject link={override}/>}
            {!override.project && <ProblemNote problem={problem}/>}
            {!override.project && link?.match === "framework" && <p className="cd-emphasis m-3">One recent project uses {point.s.framework}. Verify that {report?.name} is the deployed source before editing.</p>}
            {!override.project && link?.match === "ambiguous" && <p className="cd-emphasis m-3">Several projects use {point.s.framework}. Choose the deployed source project above.</p>}
            <DesignSettings s={s} settings={settings} report={report} read={open}/>
            <SourceList report={report} files={files} open={open} context={[path.title, path.resource, s.framework, monitor?.environment, status].filter(Boolean).join(" · ")}/>
          </>}
          {tab === "Verify" && <section className="cd-body">
            <h3>{path.title} · verification</h3>
            <p>{trial?.check ?? screen?.verification ?? path.check}</p>
            {monitor ? <ObservationCheck observations={observations} action={chosen} stopped={monitor.stopped}
              change={singleChange(s.config, latest.s.config)} baseline={inferenceStreams(pin ? baseline : monitor.history.slice(-3), chosen)}/> :
              project && s.benchmarkId ? <BenchmarkCheck project={project} id={s.benchmarkId}/> :
              <p>Open a live monitor to compare observation windows or select a paired benchmark for a measured verdict. Examples and isolated traces are excluded from history.</p>}
          </section>}
          {tab === "Experiment" && !override.project && link?.match === "framework" && <p className="cd-emphasis m-3">Suggested project · {report?.name}. Only the serving framework matched. Confirm the checkout before proposing edits.</p>}
          {tab === "Experiment" && <Experiment project={project} s={s} path={path} cursor={cursor} trial={trial} finding={screen} report={report} file={file} kernel={kernel} bench={monitor?.plan}
            tp={tp} files={files} observations={observations} verify={() => setTab("Verify")}/>}
        </>}
        <div hidden={tab !== "Capacity" || reader.visible}><Capacity s={s} review={plan => {
          move(undefined)
          select(plan.path)
          setTab("Experiment", plan)
        }}/></div>
        <div hidden={tab !== "Kernel" || reader.visible}>
          <div className="cd-body">
            <h3>Kernel and memory hierarchy</h3>
            <p>{kernel ? "Separate capture. Verify kernel identity, input shape, phase and GPU in a trace before connecting it to this sample." :
              example ? "Simulated Nsight Compute counters for the selected stage." :
              "Select a launch from a local Nsight Compute export or inspect totals from a Systems summary. CSV contents stay on this device."}</p>
            <FlowProfile onChange={setKernel}/>
            {launch && <KernelBrief kernel={launch} example={!!example}/>}
            {launch && launch.instances == null && <KernelRoofline key={launch.name} kernel={launch} example={!!example}/>}
          </div>
        </div>
      </section>
    </div>
  </>
}

export function CoDesign({ triggerRef, ...props }: Omit<Props, "monitor"> & { monitor?: () => Omit<Window, "history"> & { history: () => Capture[] }; triggerRef?: Ref<HTMLButtonElement> }) {
  const [open, show] = useState(false)
  const [initial, start] = useState<Capture>()
  const [verify, review] = useState(false)
  const session = props.monitor?.()
  const monitor = open && session ? { ...session, history: session.history() } : undefined
  const observations = useObservations(session?.identity ?? null, open,
    () => inferenceStreams(monitor?.history ?? session?.history() ?? [], ""), session?.interval)
  function inspect(check: boolean) { start(props.point); review(check); show(true) }
  return <>
    <Button ref={triggerRef} variant="secondary" size="sm" onClick={() => inspect(false)}>
      <CircuitBoard/>Co-design</Button>
    {!open && <VerificationStatus observations={observations} show={() => inspect(true)}/>}
    {open && initial && <OpenedDesign {...props} point={initial} monitor={monitor} verify={verify}
      observations={observations} close={() => show(false)}/>}
  </>
}

function OpenedDesign({ close, ...props }: Investigation & { close: () => void }) {
  const reader = useProjectReader()
  return <Dialog open onOpenChange={close}>
    <DialogContent className="cd-dialog flex flex-col gap-0 overflow-hidden p-0 sm:max-w-[min(92rem,calc(100%-2rem))]"
      onEscapeKeyDown={event => {
        if (!reader.visible) return
        event.preventDefault()
        if (!document.activeElement?.hasAttribute("data-source-search")) reader.hide()
      }}>
      <Lab {...props} reader={reader}/>
    </DialogContent>
  </Dialog>
}
