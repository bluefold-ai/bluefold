import { useRef, useState, type ReactNode } from "react"
import { ArrowRight, ChevronLeft, ChevronRight, Cpu, Network, Server, Workflow } from "lucide-react"
import { Button } from "@/components/ui/button"
import { SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { planSweep, proposedLevels, type SweepSuggestion } from "@/lib/diagnosis-sweep"
import { TeamWorkbench } from "./team-workbench"
import { inferenceGoal, inferenceSnapshot } from "@/lib/team-inference"
import { liveFlow } from "@/lib/inference-flow-live"
import { CoDesign } from "./inference-codesign"
import { GpuTopology, placement, type Topology, type TpPlan } from "./gpu-topology"
import { FlowMap } from "./inference-flow-map"
import { MetricDiagnosis, type Analysis } from "./metric-diagnosis"
import { GpuArchitecture, type Bottleneck, type GpuDevice as Device } from "./gpu-architecture"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

export type Scope = {
  stamp: string; address: string | null; paths: string[]; host: string | null; model: string | null
  keyEnv: string | null; gpuQuery: string | null; topologyQuery?: string; dcgmPort: number | null
}
type Engine = {
  workload?: string | null
  framework: string | null; version: string | null; evidence: string[]; notes: string[]
  settings: Record<string, number | string | boolean | null>
  metrics: Record<string, number | null>
}
export type LiveSample = {
  at: number; engine: Engine | null; host: { devices: Device[]; note: string | null; topology?: Topology } | null; notes: string[]
}

const clock = (ts: number) => new Date(ts).toLocaleTimeString("en-GB")
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 })
function show(value: number | string | boolean | null | undefined, unit = "") {
  if (value == null) return "—"
  if (typeof value === "boolean") return value ? "On" : "Off"
  if (typeof value === "string") return value
  return (value > 0 && value < .01 ? "<0.01" : number.format(value)) + unit
}
function memory(d: Device) {
  return show(d.usedMemoryMiB) + " / " + show(d.totalMemoryMiB) + " MiB"
}
function Readings({ title, rows }: { title: string; rows: [string, string][] }) {
  return <section className="grid min-w-0 content-start gap-2">
    <h3 className="font-medium">{title}</h3>
    <dl className="grid gap-1.5 text-xs tabular-nums">
      {rows.map(([field, value]) => <div key={field} className="flex min-w-0 justify-between gap-2">
        <dt className="text-muted-foreground">{field}</dt><dd className="text-right">{value}</dd>
      </div>)}
    </dl>
  </section>
}
function Source({ icon, label, name, detail }: { icon: ReactNode; label: string; name: string; detail: string }) {
  return <div className="flex min-w-0 flex-1 items-center gap-3">
    <span className="text-muted-foreground">{icon}</span>
    <div className="grid min-w-0 gap-0.5">
      <span className="text-xs text-muted-foreground">{label}</span>
      <strong className="truncate font-medium" title={name}>{name}</strong>
      <span className="truncate text-xs text-muted-foreground" title={detail}>{detail}</span>
    </div>
  </div>
}

type Point = { at: number; value: number | null | undefined }
function Trend({ title, unit, points, index, color, choose, gap }: {
  title: string; unit: string; points: Point[]; index: number; color: string; choose: (ts: number) => void; gap: number
}) {
  const from = points[0].at
  const duration = Math.max(1, points.at(-1)!.at - from)
  const x = (p: Point) => points.length === 1 ? 100 : (p.at - from) / duration * 100
  const max = unit === "%" ? 100 : Math.max(.01, ...points.map(p => p.value ?? 0))
  const y = (v: number) => 92 - v / max * 84
  const active = points[index]
  const segments: string[][] = []
  for (const [i, point] of points.entries()) {
    if (point.value == null) continue
    if (points[i - 1]?.value == null || point.at - points[i - 1].at > gap) segments.push([])
    segments.at(-1)!.push(x(point) + "," + y(point.value))
  }
  return <div className="grid min-w-0 grid-cols-[7.25rem_minmax(0,1fr)] items-center gap-2 border-b border-border/70 py-1.5">
    <div className="grid gap-0.5">
      <span className="text-xs text-muted-foreground">{title}</span>
      <strong className={"text-base font-medium tabular-nums " + color}>{show(active.value, unit)}</strong>
      {segments.length > 0 && unit !== "%" && <span className="text-xs text-muted-foreground">Peak {show(Math.max(...points.map(p => p.value ?? 0)), unit)}</span>}
    </div>
    <div className="relative h-14 cursor-crosshair border-y border-border/50" aria-hidden
      onPointerMove={e => {
        if (e.pointerType !== "mouse") return
        const box = e.currentTarget.getBoundingClientRect()
        const target = from + (e.clientX - box.left) / box.width * duration
        choose(points.reduce((a, b) => Math.abs(a.at - target) < Math.abs(b.at - target) ? a : b).at)
      }}>
      <div className="absolute inset-x-0 top-1/2 border-t border-border/50" />
      {segments.length === 0 ? <span className="absolute inset-x-0 top-1/2 w-fit -translate-y-1/2 bg-background pr-2 text-xs text-muted-foreground">No readings</span> :
        <svg className={"absolute inset-0 h-full w-full overflow-visible " + color} viewBox="0 0 100 100" preserveAspectRatio="none">
          {segments.map((points, i) => <g key={i}>
            <polygon points={points[0].split(",")[0] + ",100 " + points.join(" ") + " " + points.at(-1)!.split(",")[0] + ",100"} fill="currentColor" opacity=".06" />
            <polyline points={points.length > 1 ? points.join(" ") : points[0] + " " + points[0]}
              vectorEffect="non-scaling-stroke" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" fill="none" />
          </g>)}
        </svg>}
      <div className="absolute inset-y-0 border-l border-muted-foreground/50" style={{ left: x(active) + "%" }} />
      {active.value != null && <span className={"absolute size-2 -translate-1/2 rounded-full border border-background bg-current " + color}
        style={{ left: x(active) + "%", top: y(active.value) + "%" }} />}
    </div>
  </div>
}

function Assessment({ sample, gpu }: { sample: LiveSample; gpu?: Device }) {
  const m = sample.engine?.metrics
  const queue = m?.waiting
  const cache = m?.kvCachePct
  const [title, detail] = queue != null && queue > 0
    ? ["Requests are waiting", show(queue) + " waiting at this sample. Compare queue time and first-token latency under a lower request rate before changing the server."]
    : cache != null && cache >= 90
      ? ["KV cache is nearly full", "Check the prompt length mix and active sequences. Compare with a shorter context on the same workload."]
      : gpu && gpu.smOccupancy == null
        ? ["Occupancy unavailable", "Enable SM occupancy in the DCGM exporter or inspect an Nsight Compute capture for a specific kernel."]
        : gpu?.smOccupancy != null
          ? ["Device and kernel activity", "Check SM occupancy against GPU busy time. Use a kernel profile below to investigate the work inside a sample."]
          : queue === 0
            ? ["No queue at this sample", "Compare prefill and decode times across samples before testing another concurrency level."]
            : ["Check metric coverage", "Enable the engine’s Prometheus endpoint to see live request counts. Rates and P95 estimates need consecutive readings."]
  return <div className="grid gap-1.5"><h3 className="font-medium">{title}</h3><p className="text-xs leading-5 text-muted-foreground">{detail}</p></div>
}

function Devices({ devices, uuid, select }: { devices: Device[]; uuid?: string; select: (value: string) => void }) {
  return <section className="grid min-w-0 gap-2 border-t border-border pt-4">
    <SectionHeader title="GPU profile" description="Device-wide readings include other processes. DCGM counters match physical GPUs by UUID." />
    <Table aria-label="GPU profile">
      <TableHeader><TableRow>{["Device", "GPU busy", "VRAM used / total", "SM active", "SM occupancy", "Tensor active", "DRAM active"].map((title, i) =>
        <TableHead key={title} className={i ? "text-right" : ""}>{title}</TableHead>)}</TableRow></TableHeader>
      <TableBody>{devices.map(d => <TableRow key={d.uuid} className="tabular-nums">
        <TableCell><button type="button" className="cursor-pointer rounded-sm text-left focus-ring hover:underline aria-pressed:text-action-ink"
          title={d.uuid} aria-pressed={uuid === d.uuid} onClick={() => select(d.uuid)}>GPU {d.index} · {d.name}</button></TableCell>
        <TableCell className="text-right">{show(d.utilization, "%")}</TableCell>
        <TableCell className="text-right">{memory(d)}</TableCell>
        {[d.smActive, d.smOccupancy, d.tensorActive, d.dramActive].map((n, i) => <TableCell key={i} className="text-right">{show(n, "%")}</TableCell>)}
      </TableRow>)}</TableBody>
    </Table>
  </section>
}

export function LiveDashboard({ project, samples, scope, interval, analysis, session, stopped, target, selectDevice }: {
  project: string | null
  samples: LiveSample[]; scope: Scope; interval: number; analysis?: Analysis; session: string; stopped: boolean
  target: SweepSuggestion["target"]; selectDevice: (uuid: string) => void
}) {
  const windows = useNativeWindows()
  const snapshot = useRef<HTMLButtonElement>(null)
  const [selected, setSelected] = useState<string>()
  function select(uuid: string) {
    setSelected(uuid)
    selectDevice(uuid)
  }
  const last = samples.at(-1)!
  const latest = last.engine?.metrics
  const packet = !stopped && analysis?.packet || null
  const active = last.host?.devices.find(d => d.uuid === analysis?.device)
  const changingGpu = !stopped && selected && selected !== analysis?.device && last.host?.devices.some(d => d.uuid === selected)
  const [cursor, setCursor] = useState<number>()
  const [hover, setHover] = useState<number>()
  const [showFlow, setShowFlow] = useState(false)
  const focused = samples.findIndex(s => s.at === (hover ?? cursor))
  const index = focused < 0 ? samples.length - 1 : focused
  const sample = samples[index]
  const { engine, host } = sample
  const devices = host?.devices ?? []
  const gpu = devices.find(d => d.uuid === selected) ?? devices[0]
  const latestGpu = [...samples].reverse().find(s => s.host?.devices.length)?.host?.devices[0]
  const track = gpu?.uuid ?? selected ?? latestGpu?.uuid
  const read = (s: LiveSample) => s.host?.devices.find(d => d.uuid === track)
  const screen = !changingGpu && gpu && active?.uuid === gpu.uuid ? analysis?.bottleneck : undefined
  const diagnosis = screen?.test === "concurrency" && latest ? {
    ...screen,
    experiment: screen.experiment + " Try client concurrency levels " +
      proposedLevels({ running: latest.running, waiting: latest.waiting }).join(" → ") + ".",
  } : screen
  const destination = {
    reviewedModel: scope.model, metricsURL: scope.address && scope.address + scope.paths[0],
    target: { ...target, keyEnv: scope.keyEnv ?? undefined }, reviewedHost: scope.host,
    gpuReference: analysis?.gpuReference,
  }
  const m = engine?.metrics
  const hasReadings = !!gpu || Object.values(m ?? {}).some(value => value != null)
  const snapshotFlow = liveFlow(sample, gpu, scope.model)
  const flow = showFlow ? snapshotFlow : null
  const following = !stopped && (focused < 0 || (cursor == null && index === samples.length - 1))
  const settings = engine?.settings
  const triton = engine?.framework === "Triton"
  const canReplay = !!last.engine?.framework && last.engine.framework !== "Triton" && !windows
  const compareTP = canReplay && latest ? (plan: TpPlan) => planSweep({
    ...destination, gpuReference: undefined, tp: { before: plan.current, after: plan.candidate },
    title: "Tensor parallel experiment", evidence: placement(plan), experiment: plan.experiment,
    guardrail: plan.verification, running: latest.running, waiting: latest.waiting, goal: "latency",
  }) : undefined
  function reviewDiagnosis(finding: Bottleneck, m: Engine["metrics"]) {
    planSweep({
      ...destination, title: finding.title, gpuHypothesis: finding.code, gpuSignals: finding.signals.map(s => s.key),
      evidence: finding.n + " polls · " +
        finding.signals.map(s => s.label + " " + show(s.before, s.unit) + " → " + show(s.after, s.unit)).join(" · "),
      experiment: finding.experiment, guardrail: finding.verification,
      running: m.running, waiting: m.waiting, goal: "latency",
    })
  }
  const capture = (point: LiveSample) => {
    const device = read(point)
    return { at: point.at, s: liveFlow(point, device, scope.model),
      topology: device && point.host?.topology,
      finding: point === last && device?.uuid === active?.uuid ? diagnosis : undefined,
      traffic: device && point.host?.topology?.traffic.find(t => t.index === device.index) }
  }
  const tp = last.host?.topology?.plan
  const time = (key: string) => show(m?.[key], " ms")
  const notes = [...sample.notes, ...(engine?.notes ?? []), host?.note].filter(Boolean)
  const trend = (title: string, unit: string, color: string, value: (s: LiveSample) => Point["value"]) =>
    <Trend title={title} unit={unit} index={index} color={color} choose={setHover} gap={(interval + 8) * 1000}
      points={samples.map(s => ({ at: s.at, value: value(s) }))} />
  return <>
    <section aria-label="Sources" className="flex min-w-0 flex-col gap-4 rounded-lg border border-border bg-gray-alpha-50 p-4 @2xl/results:flex-row @2xl/results:items-center">
      <Source icon={<Network size={18} />} label={scope.host ? "SSH computer" : "Connection"}
        name={scope.host ?? scope.address ?? "This computer"} detail={scope.model ?? (engine ? "Automatic model selection" : "GPU only")} />
      {engine && <>
        <ArrowRight size={15} className="hidden text-muted-foreground @2xl/results:block" />
        <Source icon={<Server size={18} />} label="Inference engine"
          name={[engine.framework ?? "Unknown", engine.version].filter(Boolean).join(" · ")}
          detail={engine.evidence.join(" · ") || "No matching signature"} />
      </>}
      {host && <>
        <ArrowRight size={15} className="hidden text-muted-foreground @2xl/results:block" />
        <Source icon={<Cpu size={18} />} label={scope.dcgmPort ? "nvidia-smi + DCGM" : "nvidia-smi"}
          name={gpu ? "GPU " + gpu.index + " · " + gpu.name : "GPU unavailable"} detail={gpu?.driver ? "Driver " + gpu.driver : "Device-wide readings"} />
      </>}
    </section>
    {notes.length > 0 && <div className="grid gap-1 border-l-2 border-warning pl-3 text-xs leading-5">{notes.map((note, i) => <p key={i}>{note}</p>)}</div>}
    <section className="grid min-w-0 gap-x-5 gap-y-2 @3xl/results:grid-cols-[minmax(0,1fr)_15rem]">
      <SectionHeader className="@3xl/results:col-span-2" title={engine ? "Request performance" : "Device activity"} actions={<>
        {devices.length > 1 && gpu && <Select value={gpu.uuid} onValueChange={select}>
          <SelectTrigger size="sm" aria-label="Active GPU"><SelectValue /></SelectTrigger>
          <SelectContent>{devices.map(d => <SelectItem key={d.uuid} value={d.uuid}>GPU {d.index}</SelectItem>)}</SelectContent>
        </Select>}
        <Button size="icon-xs" variant="ghost" aria-label="Previous sample" disabled={!index} onClick={() => setCursor(samples[index - 1].at)}><ChevronLeft /></Button>
        <span className="font-mono text-xs">{clock(sample.at)}</span>
        <Button size="icon-xs" variant="ghost" aria-label="Next sample" disabled={index === samples.length - 1}
          onClick={() => setCursor(samples[index + 1].at)}><ChevronRight /></Button>
        {cursor != null && <Button size="xs" variant="outline" onClick={() => setCursor(undefined)}>Latest</Button>}
        <CoDesign triggerRef={snapshot} key={JSON.stringify([track, project])} project={project} point={capture(sample)} monitor={() => ({
          history: () => samples.map(capture), interval, stopped,
          identity: JSON.stringify(["inference", project, scope.stamp, track, last.engine?.framework, last.engine?.version,
            ...(!scope.model && last.engine?.workload ? [last.engine.workload] : [])]),
          environment: scope.host ? "SSH" : scope.address ? "Server" : "Local GPU",
          placement: tp && compareTP ? { text: placement(tp), plan: () => compareTP(tp) } : undefined,
          plan: canReplay ? (s, path, finding) => {
            if (finding?.test === "concurrency" && s.metrics && destination.gpuReference)
              return reviewDiagnosis(finding, s.metrics)
            planSweep({
              ...destination, title: path.title + " and " + path.resource, evidence: "Inspect a fixed workload across client loads.",
              experiment: path.change, guardrail: path.check, running: s.metrics?.running ?? null,
              waiting: s.metrics?.waiting ?? null, goal: "latency",
            })
          } : undefined,
        })}/>
        <Button size="xs" variant="outline" aria-expanded={showFlow} aria-controls={showFlow ? "live-flow" : undefined}
          disabled={!showFlow && !hasReadings} onClick={() => setShowFlow(!showFlow)}>
          <Workflow />{showFlow ? "Hide flow" : "View flow"}
        </Button>
      </>} />
      {flow && <section id="live-flow" aria-label="Live inference flow" className="grid min-w-0 gap-1 pb-2 @3xl/results:col-span-2">
        <div className="flow-page min-w-0 text-xm [overflow-wrap:anywhere]">
          <FlowMap s={{ ...flow, label: (following ? "Following latest" : "Selected sample") + " · " + clock(sample.at) }} profile={null}
            monitor={{ sample: sample.at + "/" + track, pin: () => { setHover(undefined); setCursor(sample.at) } }} />
        </div>
        <div className="flex min-w-0 flex-wrap items-center justify-end gap-x-2 gap-y-1">
          {!stopped && <span className="text-xs text-muted-foreground" id="snapshot-note">Monitoring continues while you inspect a snapshot.</span>}
          <Button size="xs" variant="outline" disabled={!hasReadings} aria-describedby={stopped ? undefined : "snapshot-note"}
            onClick={() => snapshot.current?.click()}>
            Open snapshot <ArrowRight />
          </Button>
        </div>
      </section>}
      <div className="grid min-w-0 content-start gap-1">
        <div onPointerLeave={() => setHover(undefined)}>
          {engine && <>
            {triton ? trend("Mean request", " ms", "text-chart-4", s => s.engine?.metrics.requestMeanMs)
              : samples.some(s => s.engine?.metrics.ttftP95Ms != null) || !samples.some(s => s.engine?.metrics.outputTokensPerSecond != null)
              ? trend("First token · P95", " ms", "text-chart-4", s => s.engine?.metrics.ttftP95Ms)
              : trend("Output rate", " tok/s", "text-chart-4", s => s.engine?.metrics.outputTokensPerSecond)}
            {trend("Waiting", "", "text-warning", s => s.engine?.metrics.waiting)}
            {triton && trend("Inferences", " /s", "text-success", s => s.engine?.metrics.inferencesPerSecond)}
            {samples.some(s => s.engine?.metrics.prefixCacheHitPct != null) && trend("Prefix hit rate", "%", "text-success", s => s.engine?.metrics.prefixCacheHitPct)}
            {samples.some(s => s.engine?.metrics.preemptionsPerSecond) && trend("Preemptions", " /s", "text-warning", s => s.engine?.metrics.preemptionsPerSecond)}
          </>}
          {host && trend("GPU busy", "%", "text-success", s => read(s)?.utilization)}
          {host && scope.dcgmPort && trend("SM occupancy", "%", "text-chart-4", s => read(s)?.smOccupancy)}
          {host && !engine && trend("Power", " W", "text-warning", s => read(s)?.powerWatts)}
        </div>
        <div className="flex flex-wrap justify-between gap-1 pl-[7.75rem] text-xs text-muted-foreground tabular-nums">
          <span>{clock(samples[0].at)}</span><span>{samples.length} {samples.length === 1 ? "sample" : "samples"}</span><span>{clock(samples.at(-1)!.at)}</span>
        </div>
      </div>
      <aside className="grid min-w-0 content-start gap-4 @3xl/results:border-l @3xl/results:border-border @3xl/results:pl-5">
        <Assessment sample={sample} gpu={gpu} />
        {triton && <Readings title="Triton · interval means" rows={[
          ["Request", time("requestMeanMs")], ["Queue", time("queueMeanMs")], ["Execution batch", show(m?.batchMean)],
        ]} />}
        {engine && !triton && <Readings title="Latency · P95" rows={[
          ["First token", time("ttftP95Ms")], ["Queue", time("queueP95Ms")], ["Prefill", time("prefillP95Ms")],
          ["Decode", time("decodeP95Ms")], ["Per output token", time("tpotP95Ms")], ["Inter-token", time("itlP95Ms")], ["End to end", time("e2eP95Ms")],
        ]} />}
        {hasReadings && <TeamWorkbench project={project} intent={{ area: "inference",
          snapshot: inferenceSnapshot(snapshotFlow, index === samples.length - 1 ? diagnosis?.title : undefined),
          goal: inferenceGoal(snapshotFlow, index === samples.length - 1 && diagnosis ?
            [diagnosis.title, diagnosis.observation, diagnosis.alternative, diagnosis.experiment, diagnosis.verification].join("\n") :
            "Measure queueing, prefill and decode separately. Compare one reversible change.") }}/>}
        {engine && !triton && !windows && <Button variant="outline" size="sm" asChild><a href={at("benchmark", "optimize")}>Test a configuration <ArrowRight /></a></Button>}
      </aside>
    </section>
    {host?.topology && <GpuTopology data={host.topology} active={gpu?.index} dcgm={!!scope.dcgmPort}
      compare={index === samples.length - 1 ? compareTP : undefined} />}
    {gpu?.architecture && <GpuArchitecture key={"architecture:" + gpu.uuid} gpu={gpu} engine={m} time={clock(sample.at)}
      historical={index !== samples.length - 1} diagnosis={diagnosis} dcgm={!!scope.dcgmPort}
      plan={canReplay && diagnosis && latest ? () => reviewDiagnosis(diagnosis, latest) : undefined} />}
    {changingGpu ? <p className="text-xs text-muted-foreground">Updating diagnosis for this GPU on the next sample. Any previous agent watch ended.</p> :
      analysis && <MetricDiagnosis key={"diagnosis:" + analysis.device} live watchable={!stopped} device={active ? "GPU " + active.index : undefined} analysis={{ ...analysis, packet }}
      source={{ session, stamp: packet?.stamp }} locate={ts => {
        if (active) select(active.uuid)
        setCursor(ts)
        document.querySelector('[aria-label="Sources"]')?.scrollIntoView({block: "start"})
      }}
      actions={finding => canReplay && latest && finding.code !== "prefix_reuse" && <Button size="sm" onClick={() => {
        const evidence = samples.find(s => s.at === finding.at)?.engine?.metrics ?? latest
        planSweep({
          title: finding.title,
          evidence: (finding.correlation == null ? "" : "r = " + finding.correlation.toFixed(2) + " · ") + finding.n + " samples",
          ...destination, experiment: finding.experiment, guardrail: finding.guardrail,
          running: evidence.running, waiting: evidence.waiting,
          goal: finding.code.includes("throughput") || finding.code.includes("PerSecond") ? "throughput" : "latency",
        })
      }}>Plan concurrency test <ArrowRight /></Button>} />}
    <div className="grid min-w-0 gap-5 border-t border-border pt-4 @xl/results:grid-cols-2 @3xl/results:grid-cols-3">
      {m && triton && <Readings title="Triton workload" rows={[
        ["Pending requests", show(m.waiting)], ["Successful requests", show(m.requestsPerSecond, " /s")],
        ["Failed requests", show(m.failedPerSecond, " /s")], ["Inferences", show(m.inferencesPerSecond, " /s")],
        ["Batch executions", show(m.executionsPerSecond, " /s")],
      ]} />}
      {m && !triton && <Readings title="Workload" rows={[
        ["Input tokens · total", show(m.inputTokens)], ["Output tokens · total", show(m.outputTokens)],
        ["Input rate", show(m.inputTokensPerSecond, " tok/s")], ["Output rate", show(m.outputTokensPerSecond, " tok/s")],
        ["Request rate", show(m.requestsPerSecond, " /s")], ["Running", show(m.running)], ["Waiting", show(m.waiting)],
        ["Current batch", show(m.batchSize)], ["Tokens / step · mean", show(m.tokensPerStep)], ["KV cache used", show(m.kvCachePct, "%")],
      ]} />}
      {m && engine?.framework === "vLLM" && <Readings title="Prefix cache and preemptions" rows={[
        ["Prefix tokens hit", show(m.prefixCacheHitPct, "%")], ["Preemptions · interval", show(m.preemptions)],
        ["Preemption rate", show(m.preemptionsPerSecond, " /s")],
      ]} />}
      {settings && !triton && <Readings title="Engine configuration" rows={[
        ["Precision", show(settings.dtype)], ["Quantization", show(settings.quantization)], ["Tensor parallelism", show(settings.tensorParallel)],
        ["Pipeline parallelism", show(settings.pipelineParallel)], ["Sequence limit", show(settings.maxSequences)],
        ["Batched token limit", show(settings.maxBatchedTokens)], ["Context limit", show(settings.maxModelLen)],
        ["Prefix caching", show(settings.prefixCaching)], ["KV precision", show(settings.kvCacheDtype)], ["KV block size", show(settings.blockSize)],
        ...(settings.maxPrefillTokens ? [["Prefill token limit", show(settings.maxPrefillTokens)] as [string, string]] : []),
      ]} />}
      {gpu && <Readings title={"GPU " + gpu.index + " · Hardware"} rows={[
        ["VRAM", memory(gpu)], ["Memory busy", show(gpu.memoryBusy, "%")], ["SM occupancy", show(gpu.smOccupancy, "%")],
        ["SM active", show(gpu.smActive, "%")], ["Tensor active", show(gpu.tensorActive, "%")], ["DRAM active", show(gpu.dramActive, "%")],
        ["Power draw", show(gpu.powerWatts, " W")], ["Temperature", show(gpu.temperatureC, " °C")],
        ["SM clock", show(gpu.smClockMHz, " MHz")], ["Memory clock", show(gpu.memoryClockMHz, " MHz")],
      ]} />}
    </div>
    {devices.length > 0 && <Devices devices={devices} uuid={gpu?.uuid} select={select} />}
    <p className="border-b border-border pb-4 text-xs leading-5 text-muted-foreground">
      A dash means no measurement. {triton && "Rates and means use consecutive samples. Mean batch size counts executed examples per batch, excluding cache hits. "}
      {engine && !triton && "Rates and histogram P95 estimates use consecutive samples. Token totals are cumulative. "}
      {host && "GPU busy time and SM occupancy measure different activity. Occupancy requires the matching DCGM counter."}
    </p>
  </>
}
