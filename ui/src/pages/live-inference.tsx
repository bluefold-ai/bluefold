import { useEffect, useRef, useState } from "react"
import { ArrowLeft, Square } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { type SweepSuggestion } from "@/lib/diagnosis-sweep"
import type { ProjectSource } from "@/lib/project-overview"
import { type Analysis } from "@/parts/metric-diagnosis"
import { GpuCatalog } from "@/parts/gpu-architecture"
import { CudaProfile } from "@/parts/cuda-profile"
import { LiveDashboard, type LiveSample, type Scope } from "@/parts/live-dashboard"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Options = {
  servers: { id: string; name: string; address: string; model: string; keyEnv: string | null; local: boolean }[]
  computers: { name: string; host: string }[]
}
type Review = { scope: Scope; args: {target: SweepSuggestion["target"]}; interval: number }
type Monitor = Review & { id: string }
export type LiveService = Extract<ProjectSource, { kind: "service" }>
const closeSession = (id: string) => { void call("stop_inference_live", { id }).catch(() => {}) }

function Check({ label, checked, change }: { label: string; checked: boolean; change: (value: boolean) => void }) {
  return <label className="inline-flex cursor-pointer items-center gap-2">
    <input type="checkbox" checked={checked} onChange={e => change(e.target.checked)} />{label}
  </label>
}

function Connect({ start, initial }: { start: (monitor: Monitor) => void; initial?: LiveService }) {
  const windows = useNativeWindows()
  const { data, problem } = useCall<Options>("inference_live_options")
  const target = initial?.target ?? { localPort: 8000 }
  const [destination, choose] = useState("server" in target ? target.server : "computer" in target ? "ssh:" + target.computer : "local")
  const [port, setPort] = useState(String("localPort" in target ? target.localPort : "port" in target ? target.port : 8000))
  const [model, setModel] = useState("")
  const [variable, setVariable] = useState("")
  const [auth, setAuth] = useState(false)
  const [readGpu, setGpu] = useState(initial?.gpu ?? false)
  const [only, setOnly] = useState(false)
  const [topology, setTopology] = useState(false)
  const [dcgm, setDcgm] = useState(false)
  const [exporter, setExporter] = useState("9400")
  const [seconds, setSeconds] = useState("2")
  const [review, setReview] = useState<Review>()
  const action = useAction()
  const server = data?.servers.find(s => s.id === destination)
  const ssh = destination.startsWith("ssh:")
  const available = destination === "local" || !!server || (ssh && data?.computers.some(c => "ssh:" + c.name === destination))
  const gpu = readGpu && (!server || server.local)
  const gpuOnly = gpu && only
  const keyEnv = ssh ? variable.trim() : server?.keyEnv
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])

  function preview() {
    if (!available) return
    const filter = !gpuOnly && model.trim() ? { model: model.trim() } : {}
    const target = server ? { server: server.id } : ssh
      ? { computer: destination.slice(4), port: gpuOnly ? 8000 : Number(port), ...filter, keyEnv: !gpuOnly && keyEnv || undefined }
      : { localPort: gpuOnly ? 8000 : Number(port), ...filter }
    const args = { target, gpu, gpuOnly, ...(gpu && topology ? { topology } : {}), dcgmPort: gpu && dcgm ? Number(exporter) : null, useKey: !!keyEnv && auth && !gpuOnly }
    void action.run(async () => {
      const scope = await call<Scope>("inference_live_preview", args)
      setReview({ scope, args, interval: Number(seconds) })
    })
  }

  function approve(connection: Review) {
    void action.run(async () => {
      const { id } = await call<{ id: string }>("start_inference_live",
        { ...connection.args, stamp: connection.scope.stamp, approved: true })
      if (alive.current) start({ ...connection, id })
      else closeSession(id)
    })
  }

  if (review) {
    const { scope } = review
    return <section className="grid min-w-0 gap-3 border-y border-border py-4">
      <SectionHeader title="Review connection" description={"Read only · " + (scope.host ? "SSH to " + scope.host : "Direct connection") + " · " + review.interval + " s between samples"} />
      {scope.paths.length > 0 && <div className="grid gap-1">
        <strong className="font-medium">{scope.address}{scope.model ? " · " + scope.model : ""}</strong>
        <code className="text-xs">GET {scope.paths.join(" · ")}</code>
        <span className="text-xs text-muted-foreground">{scope.keyEnv ? "Send the bearer key from " + scope.keyEnv + " to all listed engine paths." : "No authorization header."}</span>
      </div>}
      {scope.gpuQuery && <div className="grid min-w-0 gap-1">
        <strong className="font-medium">Device metrics · {scope.host ?? "This computer"}</strong>
        <code className="text-xs">{scope.gpuQuery}</code>
        {scope.topologyQuery && <>
          <code className="text-xs">{scope.topologyQuery}</code>
          <span className="text-xs text-muted-foreground">Read GPU paths on this host, refreshed after one minute or an inventory change. NIC names and CPU affinity are discarded.</span>
        </>}
        {scope.dcgmPort && <code className="text-xs">GET http://127.0.0.1:{scope.dcgmPort}/metrics · No credentials</code>}
      </div>}
      <p className="text-muted-foreground">The last 120 samples stay in this view. Leaving stops collection. A read already in progress may finish.</p>
      <ProblemNote problem={action.problem} />
      <div className="flex flex-wrap gap-2">
        <Button size="sm" disabled={action.going} onClick={() => approve(review)}>Start monitoring</Button>
        <Button size="sm" variant="outline" disabled={action.going} onClick={() => { setReview(undefined); action.clear() }}>Edit connection</Button>
      </div>
    </section>
  }
  return <section className="grid min-w-0 gap-4 border-y border-border py-4">
    <SectionHeader title="Connect a server" description="Check vLLM, SGLang, Triton Inference Server, TGI or llama.cpp. For Triton use the metrics port, usually 8002. No prompts are sent." />
    <ProblemNote problem={problem} />
    <fieldset disabled={action.going} className="grid min-w-0 gap-4">
      <div className="flex min-w-0 flex-wrap items-end gap-3">
        <div className="grid min-w-0 flex-1 basis-48 gap-1">
          <span>Connection</span>
          <Select value={destination} disabled={action.going} onValueChange={value => {
            choose(value); setAuth(false); setVariable(""); setGpu(false); setTopology(false); setDcgm(false); setOnly(false); setModel(""); action.clear()
          }}>
            <SelectTrigger aria-label="Connection"><SelectValue /></SelectTrigger>
            <SelectContent>
              {!available && <SelectItem value={destination} disabled>{data || problem ? "Unavailable connection" : "Loading connection…"}</SelectItem>}
              <SelectItem value="local">This computer</SelectItem>
              {data?.servers.map(s => <SelectItem key={s.id} value={s.id}>{s.name} · Saved server</SelectItem>)}
              {data?.computers.map(c => <SelectItem key={c.name} value={"ssh:" + c.name}>{c.name} · SSH</SelectItem>)}
            </SelectContent>
          </Select>
        </div>
        {available && !server && !gpuOnly && <>
          <label className="grid w-28 gap-1">Server port<Input type="number" min="1" max="65535" value={port} onChange={e => setPort(e.target.value)} /></label>
          <label className="grid min-w-0 flex-1 basis-44 gap-1">Model filter<Input placeholder="Auto" value={model} onChange={e => setModel(e.target.value)} /></label>
        </>}
        <div className="grid gap-1">
          <span>Interval</span>
          <Select value={seconds} onValueChange={setSeconds} disabled={action.going}>
            <SelectTrigger aria-label="Interval"><SelectValue /></SelectTrigger>
            <SelectContent>{[2, 5, 10, 30].map(s => <SelectItem key={s} value={String(s)}>{s} seconds</SelectItem>)}</SelectContent>
          </Select>
        </div>
      </div>
      {data && !available && <p role="alert" className="text-warning">The imported connection is no longer available. Choose another server or computer.</p>}
      {server && !gpuOnly && <p>{server.address} · {server.model}</p>}
      {ssh && !gpuOnly && <label className="grid max-w-sm gap-1">Key variable (optional)
        <Input placeholder="YOOMI_GPU_KEY" autoComplete="off" value={variable} onChange={e => { setVariable(e.target.value); setAuth(false) }} />
      </label>}
      {keyEnv && !gpuOnly && <Check label={"Send " + keyEnv + " to the engine metrics and metadata paths"} checked={auth} change={setAuth} />}
      {server && !server.local ? <p className="text-xs text-muted-foreground">To measure GPUs behind a hosted URL, connect to the worker over SSH.</p> :
        <div className="grid gap-2">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <Check label="GPU metrics" checked={gpu} change={next => { setGpu(next); if (!next) setTopology(false) }} />
            {gpu && <>
              <Check label="GPU only" checked={only} change={setOnly} />
              <Check label="GPU topology" checked={topology} change={setTopology} />
              <Check label="DCGM profiling" checked={dcgm} change={setDcgm} />
              {dcgm && <label className="flex items-center gap-2">Exporter port<Input size="sm" className="w-24" type="number" min="1" max="65535" value={exporter} onChange={e => setExporter(e.target.value)} /></label>}
            </>}
          </div>
          <p className="text-xs text-muted-foreground">{ssh ? "Read device-wide metrics on the SSH host." :
            "GPU metrics use nvidia-smi on this computer. For a forwarded model port, select the SSH computer to read its GPUs."}
            {gpu && " Enable DCGM for SM occupancy, tensor, DRAM and link traffic counters when exported."}</p>
        </div>}
    </fieldset>
    <ProblemNote problem={action.problem} />
    <div className="flex flex-wrap items-center gap-3">
      <Button size="sm" onClick={preview} disabled={action.going || !available}>Review connection</Button>
      {!windows && <>
        <Button size="sm" variant="ghost" asChild><a href={at("agents")}>Model servers</a></Button>
        <Button size="sm" variant="ghost" asChild><a href={at("computers")}>SSH computers</a></Button>
      </>}
    </div>
  </section>
}

function Monitoring({ project, monitor, edit }: { project: string | null; monitor: Monitor; edit: () => void }) {
  const { id, scope, interval } = monitor
  const [samples, setSamples] = useState<LiveSample[]>([])
  const [analysis, setAnalysis] = useState<Analysis>()
  const [windowId, newWindow] = useState(0)
  const selected = useRef<string | undefined>(undefined)
  const [stopped, setStopped] = useState(false)
  const [error, setError] = useState("")
  useEffect(() => {
    if (stopped) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout>
    async function tick() {
      try {
        const { analysis, ...sample } = await call<LiveSample & { analysis: Analysis }>("inference_live_sample", { id, device: selected.current })
        if (cancelled) return
        if (analysis.reset) {
          selected.current = undefined
          newWindow(n => n + 1)
        }
        setSamples(rows => analysis.reset ? [sample] : [...rows.slice(-119), sample])
        setAnalysis(analysis)
        timer = setTimeout(tick, interval * 1000)
      } catch (e) {
        if (cancelled) return
        setError(e instanceof Error ? e.message : "Monitoring interrupted.")
        setStopped(true)
      }
    }
    timer = setTimeout(tick, 0)
    return () => { cancelled = true; clearTimeout(timer); closeSession(id) }
  }, [id, interval, stopped])

  const last = samples.at(-1)
  const hasEngine = Object.values(last?.engine?.metrics ?? {}).some(value => value != null)
  const hasGpu = !!last?.host?.devices.length
  const partial = (last?.engine && !hasEngine) || (last?.host && !hasGpu)
  const status = stopped ? "Stopped" : !last ? "Connecting…" : !hasEngine && !hasGpu ? "No readings · retrying" :
    partial ? "Live · partial readings" : "Live"
  return <>
    <PageHeader title="Live monitor" description={<span role="status" className="inline-flex flex-wrap items-center gap-2">
      <span className={"size-2 rounded-full " + (stopped ? "bg-muted-foreground" : last && !partial ? "bg-success" : "bg-warning")} />
      {status} · {interval} s interval{last && " · Last sample " + new Date(last.at).toLocaleTimeString("en-GB")}
    </span>} actions={stopped ? <Button size="sm" variant="outline" onClick={edit}>New connection</Button> :
      <Button size="sm" variant="outline" onClick={() => setStopped(true)}><Square />Stop monitoring</Button>} />
    {error && <p role="alert" className="text-warning">{error}</p>}
    {windowId > 0 && !stopped && <p className="text-xs text-muted-foreground">The engine, GPU inventory or reading interval changed. Charts restarted and any agent watch ended.</p>}
    {last && <LiveDashboard project={project} key={windowId} scope={scope} samples={samples} interval={interval} analysis={analysis}
      session={id} stopped={stopped} target={monitor.args.target} selectDevice={uuid => { selected.current = uuid }} />}
  </>
}

export function LiveInference({ initialService, project }: { initialService?: LiveService; project: string | null }) {
  const [monitor, setMonitor] = useState<Monitor>()
  return <>
    {monitor ? <Monitoring project={project} monitor={monitor} edit={() => setMonitor(undefined)} /> : <>
      <PageHeader title="Live monitor" description="Follow requests from the serving engine to the GPU, or inspect a saved CUDA profile."
        actions={<Button variant="ghost" size="sm" asChild><a href={at("inference")}><ArrowLeft />Inference</a></Button>} />
      <Connect start={setMonitor} initial={initialService} />
      <Button className="justify-self-start" asChild size="sm" variant="outline"><a href={at("tools", "prometheus", "inference")}>Prometheus history</a></Button>
      <GpuCatalog />
    </>}
    <CudaProfile />
  </>
}
