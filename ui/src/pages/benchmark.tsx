import { PlanWithTeam } from "@/parts/team-launch"
import { ReadingOutcome } from "@/parts/reading-advisor"
import { useEffect, useState } from "react"
import { ArrowLeftRight, ArrowRight, ChevronRight, FolderOpen, FolderPlus, Square, Trash2, Workflow } from "lucide-react"
import { call, ended, useAction, useCall } from "@/api"
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger } from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { clearSweep, currentSweep, observedEndpoint, proposedLevels, type SweepDraft } from "@/lib/diagnosis-sweep"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"
import { BenchmarkResults, type Summary } from "@/parts/benchmark-results"
import { VllmReport } from "@/parts/vllm-report"
import { InferenceWalkthrough } from "@/parts/inference-walkthrough"
import { GpuReadings, type Samples, type SweepExample, OptimizationResults, VerificationResults, type Optimization, type OptimizationView, type Verification } from "@/parts/optimization-results"
import { defaultPlan, invalidLimit, LevelButtons, Numeric, OptimizationSetup, PlanSummary, sampleHosts, type Plan } from "@/parts/optimization-setup"
import { ProjectResearch } from "@/parts/project-research"
import { ReadingLoopResults, ReadingLoopReview, type ReadingLoop } from "@/parts/reading-loop"
import { MethodSource, type MethodInput } from "@/parts/reading-source"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

type Target = { cards?: { name: string; memory?: number; driver?: string }[]; name: string; transport: "server" | "ssh"; model: string; address: string; host: string | null; port: number | null; keyEnv: string | null }
type Options = {
  servers: (Target & { id: string; ready: boolean })[]
  computers: { name: string; host: string; cards: { name: string }[] }[]
  versions: { version: string; cases: number; sample?: boolean }[]
}
type Destination = { server: string } | { computer: string; port: number; model: string; keyEnv?: string | null }
type Side = {
  servingNote?: string; target: Destination; maxTokens: number; temperature: number; quantization?: string
  inputPrice?: number | null; outputPrice?: number | null; hourlyPrice?: number | null
}
type Config = {
  gpuReference?: string
  gpuHypothesis?: string
  gpuSignals?: string[]
  before: Side; after: Side; version: string | null; repeats: number; warmup: number
  concurrency: number; timeout: number; optimization?: Plan; confirmOf?: string; refineOf?: string
}
type Preview = {
  stamp: string; cases: { name: string; prompt: string }[]; requests: number; maxOutputTokens: number
  before: Target; after: Target; warnings: string[]; verification?: { choice: NonNullable<Optimization["recommendation"]> }
}
type ReadingMethod = { id: string; baseline: string; original: number; concurrency: number; excerpt: MethodInput }
type Result = {
  readingMethod?: ReadingMethod
  readingLoop?: ReadingLoop
  id: string; state: "waiting" | "running" | "done" | "cancelled" | "failed"
  createdAt: string; reason: string; done: number; total: number; names: string[]; stale: boolean; warnings: string[]
  config: Config; before: Target; after: Target; summary: (Summary & Record<"before" | "after", { gpu?: Samples | null }>) | null; optimization?: Optimization | null; verification?: Verification
}
type Props = { project: string | null; id?: string; copyId?: string; optimize?: boolean; onProject?: (which: "new" | "open") => void }

const titles = { before: "Baseline", after: "Candidate" }
const sides = ["before", "after"] as const
const section = "grid min-w-0 gap-3 border-t border-border pt-4"
const field = "grid min-w-0 gap-1.5 text-xs text-muted-foreground"
const columns = "grid min-w-0 grid-cols-1 gap-x-7 gap-y-4 sm:grid-cols-2"
const link = "rounded-sm text-action-ink underline-offset-2 focus-ring hover:underline"

function Endpoint({ title, side, options, update, optimize }: {
  title: string; side: Side; options: Options; update: (patch: Partial<Side>) => void; optimize: boolean
}) {
  const { target } = side
  const ssh = "computer" in target ? target : null
  const machine = options.computers.find(c => c.name === ssh?.computer)
  const server = "server" in target && options.servers.find(s => target.server === s.id)
  function replace(next: Destination) {
    update({ target: next, inputPrice: null, outputPrice: null, servingNote: "", ...(optimize && { hourlyPrice: null, quantization: "" }) })
  }
  function choose(value: string) {
    replace(value.startsWith("ssh/") ? { computer: value.slice(4), port: 8000, model: "" } : { server: value.slice(7) })
  }
  return <section className="col-span-full grid min-w-0 grid-cols-1 items-start gap-2 @2xl:grid-cols-subgrid @2xl:gap-x-4">
    <h3 className="flex items-center font-medium @2xl:min-h-control-md">{title}</h3>
    <div className={field}>
      <Select value={server ? "server/" + server.id : machine ? "ssh/" + machine.name : ""} onValueChange={choose}>
        <SelectTrigger aria-label={title + " endpoint"} className="min-w-0 text-foreground"><SelectValue placeholder="Choose endpoint" /></SelectTrigger>
        <SelectContent position="popper" className="max-w-[min(25rem,85vw)]">
          {options.servers.map(s => <SelectItem key={s.id} value={"server/" + s.id} disabled={!s.ready}>
            <span className="truncate">{s.name} · {s.model}{!s.ready && " · Missing key"}</span>
          </SelectItem>)}
          {options.computers.map(c => <SelectItem key={c.name} value={"ssh/" + c.name}>
            <span className="truncate">SSH · {c.name}</span>
          </SelectItem>)}
        </SelectContent>
      </Select>
      {server && <p>{server.address}{!server.ready && " · Missing key variable"}</p>}
      {machine && <p>{machine.host}{machine.cards.length > 0 && " · " + machine.cards.map(c => c.name).join(", ")}</p>}
    </div>
    <div className={"grid min-w-0 items-end gap-3 @2xl:contents @2xl:[&>label>span]:sr-only " + (optimize ? "grid-cols-3" : "grid-cols-2")}>
      <Numeric prefix={title} label="Output limit" min={1} max={4096} value={side.maxTokens} set={maxTokens => update({ maxTokens })} />
      <Numeric prefix={title} label="Temperature" max={2} step="any" value={side.temperature} set={temperature => update({ temperature })} />
      {optimize && <label className={field}><span>Quantization</span>
        <Input size="sm" aria-label={title + " quantization"} maxLength={48} placeholder="Optional" spellCheck={false}
          value={side.quantization ?? ""} onChange={e => update({ quantization: e.target.value })} />
      </label>}
    </div>
    {ssh && <div className="grid min-w-0 gap-3 @2xl:col-start-2 @2xl:col-end-[-1] @2xl:grid-cols-[3fr_2fr]">
      <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_6rem] gap-3">
        <label className={field}>Model ID
          <Input size="sm" className="text-foreground" required aria-label={title + " model ID"} maxLength={256} spellCheck={false}
            placeholder="team/model" value={ssh.model} onChange={e => replace({ ...ssh, model: e.target.value })} />
        </label>
        <Numeric prefix={title} label="Port" value={ssh.port} min={1} max={65535} set={port => replace({ ...ssh, port })} />
      </div>
      <label className={field}>Key variable (optional)
        <Input size="sm" className="text-foreground" aria-label={title + " key variable"} autoCapitalize="none" spellCheck={false}
          pattern="(?:YOOMI|BLUEFOLD|POMI|LOOPOMI)_GPU_[A-Z0-9_]+" title="Enter a variable name starting with YOOMI_GPU_" maxLength={128}
          placeholder="YOOMI_GPU_KEY" value={ssh.keyEnv ?? ""} onChange={e => update({ target: { ...ssh, keyEnv: e.target.value || null } })} />
      </label>
    </div>}
  </section>
}

function Settings({ config, data, pairedLoad }: { config: Config; data: Preview | Result; pairedLoad?: ReadingMethod }) {
  const plan = config.optimization
  const shared = pairedLoad ?? ("readingMethod" in data ? data.readingMethod : undefined)
  return <section className={section}>
    <div className={shared ? "grid min-w-0" : columns}>{(shared ? sides.slice(0, 1) : sides).map(key => {
      const t = data[key], side = config[key]
      return <div key={key} className="grid min-w-0 content-start gap-1">
        <h3 className="text-xs text-muted-foreground">{shared ? "Shared endpoint" : titles[key]} · {t.name}</h3>
        <p className="font-medium">{t.model}{side.quantization && " · " + side.quantization}</p>
        <p>{t.transport === "ssh" ? "SSH · " + t.host + " → 127.0.0.1:" + t.port + "/v1" : t.address}</p>
        {!!t.cards?.length && <p className="text-xs text-muted-foreground">Last known GPUs on this host · {t.cards.map(c =>
          [c.name, c.memory && c.memory + " MiB", c.driver && "driver " + c.driver].filter(Boolean).join(" · ")).join(", ")}</p>}
        {side.servingNote && <p className="text-xs text-muted-foreground">Serving note · {side.servingNote}</p>}
        {t.keyEnv && <p className="text-xs text-muted-foreground">Key variable · {t.keyEnv}</p>}
        <p className="text-xs text-muted-foreground">Output limit {side.maxTokens} tokens · Temperature {side.temperature}</p>
        <p className="text-xs text-muted-foreground">{side.hourlyPrice != null ? "$" + side.hourlyPrice + " per hour of active batch time" :
          side.inputPrice != null && side.outputPrice != null ?
          "$" + side.inputPrice + " input · $" + side.outputPrice + " output per million tokens" : "Pricing unknown"}</p>
      </div>
    })}</div>
    <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
      <span>{config.version ?? "Refund example"}</span>
      <span>Concurrency {shared ? shared.original + " → " + shared.concurrency : plan ? plan.levels.join(" → ") : config.concurrency}</span>
      <span>{config.repeats}× per case{plan && " at each level"}</span>
      <span>{count(config.warmup, "warmup")} {shared ? "per load" : plan ? "per endpoint at each level" : "per endpoint"}</span>
      <span>Timeout {config.timeout} s</span>
    </p>
    {plan && <PlanSummary plan={plan} baseline={shared?.original} hosts={sampleHosts(shared ? [data.before] : [data.before, data.after])} />}
  </section>
}

function ResearchLink({ method }: { method: ReadingMethod }) {
  return <section aria-label="Research method" className="grid min-w-0 gap-1.5 border-l-2 border-action-ink pl-3">
    <p className="font-medium">Concurrent requests · {method.original} → {method.concurrency}</p>
    <p className="text-xs text-muted-foreground">Same endpoint and prompts at both loads.{" "}
      <a className={link} href={at("benchmark", method.baseline)}>Original benchmark</a>
    </p>
    <MethodSource excerpt={method.excerpt} />
  </section>
}

function Review({ project, config, preview, edit, method }: {
  project: string; config: Config; preview: Preview; edit: () => void; method?: ReadingMethod
}) {
  const start = useAction()
  const [automatic, setAutomatic] = useState(false)
  const canAdjust = method && preview.requests <= 250 && (method.concurrency > method.original
    ? Math.min(8, preview.cases.length) - method.original >= 2 : method.original >= 3)
  const choice = preview.verification?.choice
  const [approved, approve] = useState(false)
  function run() {
    if (!approved || start.going) return
    approve(false)
    const from = location.hash
    void start.run(async () => {
      const { id } = await call<{ id: string }>("run_benchmark", { project, config, stamp: preview.stamp, approved: true, reading_draft: method?.id })
      if (location.hash === from) go("benchmark", id)
    })
  }
  return <>
    <PageHeader title={choice ? "Review verification" : config.refineOf ? "Review next load" : "Review requests"} description={count(preview.requests, "request") + " including warmup · Up to " + count(preview.maxOutputTokens, "output token") + (automatic ? " per round" : "")}
      actions={<Button variant="outline" disabled={start.going} onClick={edit}>{method ? "All experiments" : choice || config.refineOf ? "Back to results" : "Edit settings"}</Button>} />
    {method && <ResearchLink method={method} />}
    {config.refineOf && <p>Test an intermediate load against the original baseline and both neighboring loads. This sweep creates a separate result.</p>}
    {choice && <p>Check <strong>{titles[choice.side]} at concurrency {choice.level}</strong> against the baseline.
      Yoomi will repeat the full sweep with the same prompts, endpoints and prices under the reviewed limits.</p>}
    <Settings config={config} data={preview} pairedLoad={method} />
    <section className={section}>
      <SectionHeader title={count(preview.cases.length, "prompt")} description={method
        ? "Only the prompts go to this endpoint. The passage and reference answers stay here. Yoomi checks exact matches locally."
        : "Only the prompts go to both endpoints. Yoomi checks exact matches locally. Reference answers stay here. Tools and external checks will not run."} />
      <ol aria-label="Prompts to send" className="max-h-60 min-w-0 divide-y divide-border overflow-y-auto border-y border-border">
        {preview.cases.map((item, i) => <li key={i} className="grid gap-1 py-2">
          <span className="text-xs text-muted-foreground">{i + 1} · {item.name}</span>
          <p className="whitespace-pre-wrap">{item.prompt}</p>
        </li>)}
      </ol>
      {config.warmup > 0 && <p className="text-xs text-muted-foreground">Warmups repeat the first prompt. Charges can apply even though these replies are excluded from measurements.</p>}
      {preview.warnings.map(w => <p className="text-warning" key={w}>{w}</p>)}
    </section>
    {method && (canAdjust ? <label className="flex items-start gap-2">
      <input className="mt-1 shrink-0" type="checkbox" checked={automatic} disabled={start.going}
        onChange={e => { setAutomatic(e.target.checked); approve(false); start.clear() }} />
      <span>Automatically adjust concurrency after each comparison</span>
    </label> : <p className="text-xs text-muted-foreground">Automatic comparisons require two candidate loads in this direction and at most 250 requests per round.</p>)}
    {automatic && method ? <ReadingLoopReview project={project} method={method} cases={preview.cases.length}
      requests={preview.requests} timeout={config.timeout} gpu={!!config.optimization?.gpu} action={start} /> : <>
      <label className="flex items-start gap-2">
        <input type="checkbox" checked={approved} disabled={start.going || !!start.problem} onChange={e => approve(e.target.checked)} className="mt-1 shrink-0" />
        <span>I approve sending these prompts to {method ? "the same endpoint at both loads" : "both endpoints"}{config.optimization?.gpu && " and running nvidia-smi on the listed hosts"}. Providers may charge for requests. Yoomi saves benchmark replies locally.</span>
      </label>
      <ProblemNote problem={start.problem}>{method ? "Reopen the draft in Experiments to check the workload and endpoint again." : choice || config.refineOf ? "Go back and review the sweep again." : "Edit settings and preview the requests again before retrying."}</ProblemNote>
      <Button className="justify-self-start" disabled={!approved || !!start.problem} loading={start.going} onClick={run}>
        {method ? "Run comparison" : choice ? "Run verification" : config.optimization ? "Run optimization" : "Run benchmark"}
      </Button>
    </>}
  </>
}

function SweepBrief({ suggestion }: { suggestion: SweepDraft }) {
  const home = suggestion.source === "home"
  const source = home ? "Ask Yoomi" : "Live monitor"
  return <section aria-label={"Experiment from " + source} className="grid min-w-0 gap-1.5 border-l-2 border-chart-4 pl-3 leading-5">
    <h2 className="font-medium">{source} · {home ? "Proposed " + suggestion.goal + " test · Concurrency " + suggestion.levels.join(" → ") : suggestion.title}</h2>
    <p>{!home && suggestion.evidence + " · "}{suggestion.experiment}</p>
    <p className="text-xs text-muted-foreground">Check · {suggestion.guardrail}</p>
    {!home && suggestion.gpuReference && <p className="text-xs text-muted-foreground">Enable Sample NVIDIA GPUs on the matched endpoint to check the host GPU on a repeat. Sampling covers the entire device.
      {suggestion.gpuHypothesis && " Yoomi will compare the lowest and highest loads in both sweeps to check whether the predicted pattern repeats."}</p>}
    <p className="text-xs text-muted-foreground">{home ?
      "Choose both endpoints and review the workload and limits. Only the goal and concurrency levels carry over from chat." : suggestion.tp ?
      "Use two existing endpoints with the same model and different tensor parallel settings. Yoomi cannot change or validate worker placement. Inspect both endpoints at each matched load, then repeat with Verify recommendation." :
      "This sweep varies client concurrency only. Compare graded requests at each load, then use Verify recommendation to repeat the sweep. Server settings stay unchanged."}</p>
  </section>
}

function tpNote(width: number) {
  return "Live monitor · Planned TP " + width + " · Confirm deployment and rank mapping separately"
}

function destinationKey(target: Destination, options: Options) {
  if ("server" in target) return options.servers.find(s => s.id === target.server)?.address
  const host = options.computers.find(c => c.name === target.computer)?.host
  return host && "ssh://" + host + ":" + target.port
}

function initial(options: Options, optimize: boolean, suggestion?: SweepDraft): Config {
  const servers = options.servers.filter(s => s.ready)
  const side = (index: number): Side => {
    if (suggestion?.source === "home") return { target: { server: "" }, maxTokens: 64, temperature: 0 }
    if (suggestion?.tp) return {
      target: index ? { server: "" } : observedEndpoint(suggestion, options), maxTokens: 64, temperature: 0,
      servingNote: tpNote(index ? suggestion.tp.after : suggestion.tp.before),
    }
    if (suggestion) return {
      target: observedEndpoint(suggestion, options), maxTokens: 64, temperature: 0,
      servingNote: ("Live monitor · " + suggestion.title + " · " + suggestion.evidence + " · Test client concurrency").slice(0, 240),
    }
    const selected = servers[index] ?? servers[0]
    const target = selected ? { server: selected.id } : { computer: options.computers[0].name, port: 8000, model: "" }
    return { target, maxTokens: 64, temperature: 0 }
  }
  const plan = suggestion?.source === "home"
    ? { ...defaultPlan, levels: suggestion.levels, goal: suggestion.goal }
    : suggestion ? { ...defaultPlan, levels: proposedLevels(suggestion), goal: suggestion.goal, stream: suggestion.goal === "latency" }
    : defaultPlan
  return { before: side(0), after: side(1), version: null, repeats: 1, concurrency: plan.levels[0], warmup: 1, timeout: 60,
    ...(optimize && { optimization: plan }) }
}

function Setup({ project, options, copy, optimize, suggestion }: {
  project: string; options: Options; copy?: Config; optimize: boolean; suggestion?: SweepDraft
}) {
  const [config, set] = useState<Config>(() => copy ? { ...copy, confirmOf: undefined, refineOf: undefined, gpuReference: undefined, gpuHypothesis: undefined, gpuSignals: undefined } : initial(options, optimize, suggestion))
  const live = suggestion?.source === "home" ? undefined : suggestion
  const tp = live?.tp
  const shared = !!live && !tp
  const fields = shared ? (["before"] as const) : sides
  const label = (key: keyof typeof titles) => shared ? "Shared" : titles[key]
  const [preview, show] = useState<{ packet: Preview; config: Config }>()
  const action = useAction()
  const { before, after, version, repeats, warmup, concurrency, timeout, optimization: plan } = config
  const selected = options.versions.find(v => v.version === version)
  const samples = version == null ? 8 : selected?.cases
  const requests = samples && 2 * (samples * repeats + warmup) * (plan?.levels.length ?? 1)
  const over = !!samples && (samples > 100 || !!requests && requests > 500)
  const hosts = sampleHosts(sides.map(k => {
    const t = config[k].target
    return "computer" in t ? options.computers.find(c => c.name === t.computer) : options.servers.find(s => s.id === t.server)
  }))
  const missing = sides.some(k => {
    const t = config[k].target
    return "computer" in t ? !options.computers.some(c => c.name === t.computer) : !options.servers.some(s => s.id === t.server && s.ready)
  })
  const partial = sides.some(k => (config[k].inputPrice == null) !== (config[k].outputPrice == null))
  const needPrices = plan?.goal === "cost" && sides.some(k => config[k].hourlyPrice == null && config[k].inputPrice == null)
  const invalidPrice = [before.hourlyPrice, after.hourlyPrice].some(n => n != null && n <= 0)
  const invalidLevels = plan && (plan.levels.length < 2 || plan.levels.some(n => n > (samples ?? 0)))
  const duplicate = tp && !missing && destinationKey(before.target, options) === destinationKey(after.target, options)
  const blocked = !!(duplicate || missing || !samples || over || partial || needPrices || invalidPrice || invalidLevels ||
    plan && (invalidLimit(plan) || plan.gpu && !hosts.length))
  const ssh = sides.some(k => "computer" in config[k].target)
  const same = JSON.stringify(before.target) === JSON.stringify(after.target) && before.maxTokens === after.maxTokens && before.temperature === after.temperature
  function update(patch: Partial<Config>) {
    action.clear()
    set({ ...config, ...patch })
  }
  function changePlan(optimization: Plan) {
    const match = live && observedEndpoint(live, options)
    const sameTarget = match && JSON.stringify(match) === JSON.stringify(before.target)
    const gpuReference = optimization.gpu && sameTarget ? live?.gpuReference : undefined
    update({ optimization, concurrency: optimization.levels[0] ?? 1,
      gpuReference, gpuSignals: gpuReference ? live?.gpuSignals : undefined, gpuHypothesis: gpuReference ? live?.gpuHypothesis : undefined })
  }
  function change(key: keyof typeof titles, patch: Partial<Side>) {
    // Consent to host-wide monitoring does not carry over to a different endpoint.
    const side = { ...config[key], ...patch }
    if (tp && patch.target) side.servingNote = tpNote(tp[key])
    const next = { before, after, [key]: side }
    if (tp) {
      // Only the deployment should vary across the two arms.
      const other = key === "before" ? "after" : "before"
      next[other] = { ...next[other], maxTokens: side.maxTokens, temperature: side.temperature, quantization: side.quantization }
    }
    update({ ...(shared ? { before: side, after: side } : next),
      ...(plan?.gpu && patch.target && { optimization: { ...plan, gpu: false }, gpuReference: undefined, gpuHypothesis: undefined, gpuSignals: undefined }) })
  }
  function previewRequests() {
    if (blocked || action.going) return
    void action.run(async () => {
      const result = await call<Preview>("benchmark_preview", { project, config })
      show({ packet: result, config })
      window.scrollTo(0, 0)
    })
  }
  if (preview) return <Review project={project} config={preview.config} preview={preview.packet} edit={() => { show(undefined); window.scrollTo(0, 0) }} />
  return <>
    <PageHeader title={plan ? "Inference optimization" : "Inference benchmark"} description={shared ?
      "Run the same model twice at each load. Choose a workload that represents the observed traffic." : plan ?
      "Compare two endpoints at several concurrency levels." :
      "Compare two models or serving configurations on the same prompts."}
      actions={<>
        <Button variant="ghost" size="sm" asChild><a href={at("inference")}>Back to inference</a></Button>
        <Button variant="outline" size="sm" asChild>{plan ? <a href={at("benchmark")}>Single benchmark</a> :
          <a href={at("benchmark", "optimize")}>Optimize</a>}</Button>
      </>} />
    {suggestion && <SweepBrief suggestion={suggestion} />}
    <form onSubmit={e => { e.preventDefault(); previewRequests() }} autoComplete="off" className="grid min-w-0 grid-cols-1 gap-5">
      {plan && <fieldset className="grid min-w-0 gap-3" disabled={action.going}>
        <OptimizationSetup plan={plan} update={changePlan} hosts={hosts} />
      </fieldset>}
      <fieldset className={section} disabled={action.going}>
        <SectionHeader title={shared ? "Shared endpoint" : "Endpoints"} actions={!live && <Button variant="ghost" size="sm" type="button"
          onClick={() => update({ before: after, after: before })}><ArrowLeftRight />Swap endpoints</Button>} />
        <div className={"grid min-w-0 grid-cols-1 gap-4 @2xl:gap-y-2 " + (plan ?
          "@2xl:grid-cols-[6rem_minmax(0,2fr)_repeat(3,minmax(0,1fr))]" :
          "@2xl:grid-cols-[6rem_minmax(0,2fr)_repeat(2,minmax(0,1fr))]")}>
          <div aria-hidden className="col-span-full hidden grid-cols-subgrid gap-4 text-xs text-muted-foreground @2xl:grid">
            <span className="col-start-2">Server</span><span>Output limit</span><span>Temperature</span>{plan && <span>Quantization</span>}
          </div>
          {fields.map(k => <Endpoint key={k} title={label(k)} options={options} side={config[k]} optimize={!!plan} update={patch => change(k, patch)} />)}
        </div>
        {tp && <p className="text-xs text-muted-foreground">Baseline TP {tp.before} · Candidate TP {tp.after}. Output limit, temperature and quantization labels are linked across both endpoints.</p>}
        {duplicate && <p className="text-warning">Select a separate endpoint for the candidate tensor parallel setting.</p>}
        {missing && <p className="text-warning">{tp ?
          "Choose two running endpoints. The candidate is never selected automatically." : suggestion?.source === "home" ?
          "Choose a baseline and a candidate endpoint to preview requests." : live ?
          "Choose the monitored server or SSH computer. No unique ready profile matched the connection." :
          "An endpoint is missing or unavailable. Choose a configured endpoint for each side."}</p>}
        {ssh && <p className="text-xs text-muted-foreground">Yoomi opens a temporary SSH tunnel to a running chat server on the remote computer. Enter only the name of a local key variable. Never paste a secret.</p>}
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <a className={link} href={at("agents")}>Add model server</a>
          <a className={link} href={at("computers")}>Connect SSH computer</a>
          <span>Output limits use tokens.</span>
          {plan && <span>Quantization labels describe existing deployments.</span>}
        </div>
        <div className="flex min-w-0 flex-wrap gap-x-6 gap-y-3 [&>details]:min-w-0 [&>details[open]]:w-full">
          <details>
            <summary className="w-fit cursor-pointer rounded-sm focus-ring">Serving details</summary>
            <p className="my-2 text-xs text-muted-foreground">Optional notes stay in this project. Record the GPU, model revision or cache settings. Leave out credentials.</p>
            <div className={columns}>{fields.map(k => <label key={k} className={field}>{label(k)}
              <Input size="sm" className="text-foreground" aria-label={label(k) + " serving note"} maxLength={240}
                value={config[k].servingNote ?? ""} onChange={e => change(k, { servingNote: e.target.value })} />
            </label>)}</div>
          </details>
          <details>
            <summary className="w-fit cursor-pointer rounded-sm focus-ring">{plan ? "Pricing" : "Token pricing"}</summary>
            <p className="my-2 text-xs text-muted-foreground">{plan ?
              "Enter USD per host hour or both prices per million tokens. Hourly estimates use active batch time. Clear a value to change pricing methods." :
              "Optional USD per million tokens. Enter both prices for an endpoint or leave both blank."} Changing a model or endpoint clears its prices.</p>
            <div className={columns}>{fields.map(k => <div key={k} className={"grid items-end gap-3 " + (plan ? "grid-cols-3" : "grid-cols-2")}>
              <h3 className="col-span-full font-medium">{label(k)}</h3>
              {plan && <Numeric prefix={label(k)} label="Hourly price" step="any" max={1000000} optional value={config[k].hourlyPrice}
                disabled={config[k].inputPrice != null || config[k].outputPrice != null}
                set={n => change(k, { hourlyPrice: Number.isFinite(n) ? n : null })} />}
              <Numeric prefix={label(k)} label="Input price" disabled={config[k].hourlyPrice != null} step="any" max={1000000} optional value={config[k].inputPrice}
                set={n => change(k, { inputPrice: Number.isFinite(n) ? n : null })} />
              <Numeric prefix={label(k)} label="Output price" disabled={config[k].hourlyPrice != null} step="any" max={1000000} optional value={config[k].outputPrice}
                set={n => change(k, { outputPrice: Number.isFinite(n) ? n : null })} />
            </div>)}</div>
          </details>
        </div>
        {partial && <p className="text-warning">Fill in the missing input or output price under {plan ? "Pricing" : "Token pricing"}.</p>}
        {invalidPrice && <p className="text-warning">Enter a positive hourly price under Pricing.</p>}
        {needPrices && !partial && <p className="text-warning">Enter prices for both endpoints under Pricing to compare cost per pass.</p>}
      </fieldset>
      <fieldset className={section} disabled={action.going}>
        <div className="grid min-w-0 items-center gap-2 @sm:grid-cols-[auto_minmax(0,1fr)] @sm:gap-6">
          <h2 className="text-section font-semibold">Workload</h2>
          <Select disabled={action.going} value={version == null ? "example" : selected ? "version/" + version : ""} onValueChange={v => update({ version: v === "example" ? null : v.slice(8) })}>
            <SelectTrigger aria-label="Workload" className="min-w-0"><SelectValue placeholder="Choose a workload" /></SelectTrigger>
            <SelectContent position="popper" className="max-w-[min(36rem,85vw)]">
              <SelectItem value="example">Refund example · 8 synthetic cases</SelectItem>
              {options.versions.map(v => <SelectItem key={v.version} value={"version/" + v.version}>
                <span className="truncate">{v.version} · {count(v.cases, "case")}{v.sample && " · Sample"}</span>
              </SelectItem>)}
            </SelectContent>
          </Select>
        </div>
        {!samples && <p className="text-warning">This workload is unavailable. Choose another to continue.</p>}
        <div className={"grid items-end gap-y-3 " + (plan ? "gap-x-7 sm:grid-cols-2" : "gap-x-3 grid-cols-2 sm:grid-cols-4")}>
          {plan && <LevelButtons plan={plan} update={changePlan} samples={samples} />}
          <div className={plan ? "grid grid-cols-3 gap-3" : "contents"}>
            <Numeric label="Repeats" min={1} max={5} value={repeats} set={repeats => update({ repeats })} />
            {!plan && <Numeric label="Concurrency" min={1} max={8} value={concurrency} set={concurrency => update({ concurrency })} />}
            <Numeric label="Warmup" max={3} value={warmup} set={warmup => update({ warmup })} />
            <Numeric label="Timeout" min={5} max={120} value={timeout} set={timeout => update({ timeout })} />
          </div>
        </div>
        <p className="text-xs text-muted-foreground">Repeats per case · Warmup per endpoint{plan && " and level"} · Timeout in seconds per request</p>
        {invalidLevels && <p className="text-warning">Choose at least two levels within the workload size. Each level needs that many distinct cases.</p>}
        {over && <p className="text-warning">Use at most 100 cases and 500 requests including warmups.</p>}
        {same && (!suggestion || suggestion.source === "home" && !missing) && <p>Both sides use the same settings. This tests repeatability.</p>}
        {suggestion && (version == null || selected?.sample) && <p className="text-xs text-muted-foreground">This sample tests the setup. Select a recorded workload to evaluate your own cases.</p>}
      </fieldset>
      <ProblemNote problem={action.problem} />
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
        <span className="text-xs text-muted-foreground">{requests && Number.isFinite(requests) ? count(requests, "request") + " · " : ""}Preview stays local.</span>
        <Button type="submit" loading={action.going} disabled={blocked}>Preview requests<ArrowRight /></Button>
      </div>
    </form>
  </>
}

function OfflineLinks() {
  return <div className="flex flex-wrap gap-3 border-t pt-3">
    <Button size="sm" variant="outline" asChild><a href={at("benchmark", "example")}>Explore example</a></Button>
    <Button size="sm" variant="outline" asChild><a href={at("benchmark", "vllm")}>Analyze vLLM report</a></Button>
  </div>
}

function Example() {
  const windows = useNativeWindows()
  const [view, setView] = useState<OptimizationView>({})
  const [playing, play] = useState(false)
  const { data, problem } = useCall<SweepExample>("benchmark_example", { limits: { goal: "goodput" } })
  if (playing && data) return <>
    <PageHeader title="Inference investigation" description="Offline walkthrough · Simulated traffic · Receipt 8B" />
    <InferenceWalkthrough sample={data} close={() => play(false)} />
  </>
  return <>
    <PageHeader title="Inference example" description="Simulated refund service · Eight tasks · No model requests or saved results."
      actions={<>
        <Button size="sm" variant="ghost" asChild><a href={at("inference")}>Back to inference</a></Button>
        <Button size="sm" disabled={!data} onClick={() => play(true)}>Watch investigation</Button>
        {!windows && <Button size="sm" variant="outline" asChild><a href={at("benchmark", "optimize")}>Optimize inference<ArrowRight /></a></Button>}
      </>} />
    <ProblemNote problem={problem} />
    {data && <OptimizationResults view={view} setView={setView} busy={false} warmup={0} id="example" project=""
      data={data.optimization} names={data.names} repeats={data.repeats} before={data.before} after={data.after} stale={false} />}
  </>
}

function Create({ project, copyId, optimize, suggestion }: { project: string; copyId?: string; optimize: boolean; suggestion?: SweepDraft }) {
  const { data, problem, reload } = useCall<Options>("benchmark_options", { project })
  const copy = useCall<Result>(copyId ? "benchmark_result" : null, { project, id: copyId })
  if (problem || copy.problem) return <ProblemNote problem={problem ?? copy.problem}>
    <Button variant="outline" size="sm" onClick={() => { reload(); copy.reload() }}>Try again</Button>
  </ProblemNote>
  if (!data || (copyId && !copy.data)) return <p role="status">Loading benchmark settings…</p>
  if (data.computers.length || data.servers.some(s => s.ready)) return <Setup project={project} options={data} copy={copy.data?.config} optimize={optimize} suggestion={suggestion} />
  return <>
    <PageHeader title={optimize || copy.data?.config.optimization ? "Inference optimization" : "Inference benchmark"}
      description="Choose how to reach an OpenAI-compatible chat server. You can use the same model on both sides." />
    {suggestion && <SweepBrief suggestion={suggestion} />}
    {data.servers.length > 0 && <p className="text-warning">The saved servers need keys. Check their environment variables and restart Yoomi.</p>}
    <section className={section}>
      <SectionHeader title="Model server" description="Use an HTTPS endpoint or a local server on loopback."
        actions={<Button asChild><a href={at("agents")}>Add model server<ArrowRight /></a></Button>} />
    </section>
    <section className={section}>
      <SectionHeader title="Remote GPU over SSH" description="Start a model server on the remote computer. Yoomi can open a temporary tunnel to its local port."
        actions={<Button asChild variant="outline"><a href={at("computers")}>Connect SSH computer<ArrowRight /></a></Button>} />
    </section>
    <p className="text-xs text-muted-foreground">Return here after setup to choose your endpoints and review the prompts.</p>
    <OfflineLinks />
  </>
}

function ReadingDraft({ project, id }: { project: string; id: string }) {
  type Draft = { result: string } | { config: Config; preview: Preview; readingMethod: ReadingMethod }
  const { data, problem, reload } = useCall<Draft>("review_reading_inference", { project, id })
  if (problem) return <ProblemNote problem={problem}>
    <Button variant="outline" size="sm" onClick={reload}>Refresh</Button>
    <Button variant="ghost" size="sm" asChild><a href={at("experiments", "inference")}>All experiments</a></Button>
  </ProblemNote>
  if (!data) return <p role="status">Checking the saved benchmark draft…</p>
  if ("result" in data) return <Saved project={project} id={data.result} />
  return <Review project={project} config={data.config} preview={data.preview} method={data.readingMethod}
    edit={() => go("experiments", "inference")} />
}

function Saved({ project, id }: { project: string; id: string }) {
  const windows = useNativeWindows()
  const { data, problem, reload } = useCall<Result>("benchmark_result", { project, id }, r => r && ended(r.state) ? undefined : 1000)
  const action = useAction()
  const [stopping, stop] = useState(false)
  const [showSettings, setShowSettings] = useState(false)
  const [view, setView] = useState<OptimizationView>({})
  const [review, preview] = useState<{ packet: Preview; config: Config }>()
  if (problem) return <ProblemNote problem={problem}><Button variant="outline" size="sm" onClick={reload}>Refresh</Button></ProblemNote>
  if (!data) return <p role="status">Loading benchmark…</p>
  if (review) return <Review project={project} config={review.config} preview={review.packet} edit={() => preview(undefined)} />
  const active = !ended(data.state)
  const reviewSweep = (optimization: Plan, refine = false) => {
    const config = { ...data.config, optimization, confirmOf: refine ? undefined : id, refineOf: refine ? id : undefined }
    void action.run(async () => {
      const packet = await call<Preview>("benchmark_preview", { project, config })
      preview({ packet, config })
    })
  }
  const optimizing = !!data.config.optimization && !data.readingMethod
  function cancel() {
    void action.run(async () => {
      await call("cancel_benchmark", { project, id })
      stop(true)
      reload()
    })
  }
  function remove() {
    const from = location.hash
    void action.run(async () => {
      await call("remove_benchmark", { project, id })
      if (from === location.hash) go("inference")
    })
  }
  return <>
    <PageHeader title={active ? (optimizing ? "Running optimization" : "Running benchmark") :
      (optimizing ? "Optimization results" : "Benchmark results")}
      description={(data.config.version ?? "Refund example") + " · " + count(data.names.length, data.config.version == null ? "synthetic case" : "case") + " · " + new Date(data.createdAt).toLocaleString("en")}
      actions={<>
        {!active && data.done > 0 && <Button size="sm" variant="outline" asChild>
          <a href={at("inference", "flow", id)}><Workflow />Inference flow</a>
        </Button>}
        {!active && <Button size="sm" variant="ghost" aria-expanded={showSettings} aria-controls="benchmark-settings"
          onClick={() => setShowSettings(!showSettings)}>
          <ChevronRight aria-hidden className={showSettings ? "rotate-90" : undefined} />Run settings
        </Button>}
        <Button size="sm" variant="ghost" asChild><a href={at("experiments", "inference")}>All experiments</a></Button>
        {!active && !data.stale && <PlanWithTeam intent={{ area: "inference", sourceId: data.id,
          goal: (data.state !== "done" ? "Diagnose the interrupted benchmark and propose a reproducible retry."
            : data.summary?.regressed ? "Recover the regressed answers before tuning throughput."
            : "Reduce P95 latency and improve successful requests per second without reducing answer quality.") +
            " Retest with the same workload, concurrency and warmup." }} />}
        {!windows && data.state === "done" && !data.stale && <ProjectResearch project={project} lane="inference" baseline={data.id} />}
        {!windows && !active && !data.readingMethod && <Button size="sm" variant="outline" asChild><a href={at("benchmark", "copy", id)}>Run again</a></Button>}
      </>} />
    {data.readingMethod && <ResearchLink method={data.readingMethod} />}
    <ProblemNote problem={action.problem} />
    {active ? <>
      <section className={section}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p role="status">{stopping ? "Stopping after active requests…" : data.reason} · {data.done} of {count(data.total, "request")}</p>
          {!windows && <Button variant="outline" size="sm" disabled={stopping} loading={action.going} onClick={cancel}><Square />Cancel benchmark</Button>}
        </div>
        <Progress value={data.done} max={data.total} aria-label="Benchmark progress" />
        <p className="text-xs text-muted-foreground">You can reopen this benchmark in Experiments. After cancellation, requests already sent may still finish and incur charges.</p>
      </section>
      {data.readingLoop && data.readingMethod && <ReadingLoopResults project={project} id={id} loop={data.readingLoop} done={data.done}
        names={data.names} original={data.readingMethod.original} repeats={data.config.repeats} active stale={data.stale} />}
      <Settings config={data.config} data={data} />
    </> : <>
      {data.state !== "done" && <p className="text-warning">{data.state === "cancelled" ? "Cancelled" : "Failed"} · {data.reason}</p>}
      {data.stale && <p className="text-warning">The source cases changed or are unavailable. These results describe the earlier workload. Run again to review current inputs.</p>}
      <div id="benchmark-settings" hidden={!showSettings}><Settings config={data.config} data={data} /></div>
      {!!data.warnings.length && <p className="text-xs leading-5 text-muted-foreground">{data.warnings.join(" ")}</p>}
      {data.verification && data.config.confirmOf && <VerificationResults check={data.verification}
        source={data.config.confirmOf} names={data.names} reference={data.config.concurrency} />}
      {data.state === "done" && data.readingMethod && !data.stale && <ReadingOutcome project={project} lane="inference" id={id} />}
      {data.readingLoop && data.readingMethod ? <ReadingLoopResults project={project} id={id} loop={data.readingLoop} done={data.done}
        names={data.names} original={data.readingMethod.original} repeats={data.config.repeats} active={false} stale={data.stale} />
        : data.optimization ? <OptimizationResults view={view} setView={setView} reviewSweep={windows ? undefined : reviewSweep} warmup={data.config.warmup} busy={action.going} project={project} id={id} data={data.optimization} names={data.names}
        repeats={data.config.repeats} before={data.before.model} after={data.after.model} stale={data.stale} /> :
        data.summary && <BenchmarkResults project={project} id={id} summary={data.summary} names={data.names}
        repeats={data.config.repeats}
        before={data.readingMethod ? "Concurrency " + data.readingMethod.original : data.before.model}
        after={data.readingMethod ? "Concurrency " + data.readingMethod.concurrency : data.after.model} />}
      {!data.readingLoop && data.readingMethod && data.config.optimization?.gpu && data.summary && <GpuReadings summary={data.summary} />}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-3">
        <span className="text-xs text-muted-foreground">Saved locally in this project.</span>
        <AlertDialog>
          <AlertDialogTrigger asChild><Button size="sm" variant="ghost" disabled={action.going}><Trash2 />Delete benchmark</Button></AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Delete this benchmark?</AlertDialogTitle>
              <AlertDialogDescription>This removes the saved results and replies from this project. The original cases stay intact. You cannot undo this.</AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter><AlertDialogCancel>Keep</AlertDialogCancel><AlertDialogAction variant="destructive" onClick={remove}>Delete</AlertDialogAction></AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      </div>
    </>}
  </>
}

export default function BenchmarkPage({ project, id, copyId, onProject, optimize = false }: Props) {
  const windows = useNativeWindows()
  const title = optimize ? "Inference optimization" : "Inference benchmark"
  // Opening a first project remounts this page. Leave the handoff available
  // until then, but never reuse it when switching between existing projects.
  const [suggestion] = useState(() => optimize && !windows && !id && !copyId ? currentSweep() : undefined)
  useEffect(() => { if (project && suggestion) clearSweep() }, [project, suggestion])
  const results = id && id !== "example" && id !== "vllm"
  return <div className={cn("@container mx-auto grid w-full min-w-0 grid-cols-1 pb-6 text-xm [overflow-wrap:anywhere]",
    results ? "gap-3" : "max-w-workspace gap-4")}>
    {id === "example" ? <Example /> : id === "vllm" ? <VllmReport /> :
      !project ? <><PageHeader title={title} description="Open a project to keep benchmark settings, measurements and replies together."
      actions={onProject && <>
        <Button onClick={() => onProject("new")}><FolderPlus />New project</Button>
        <Button variant="outline" onClick={() => onProject("open")}><FolderOpen />Open folder</Button>
      </>} />{suggestion && <SweepBrief suggestion={suggestion} />}<OfflineLinks /></>
      : id?.startsWith("reading-") ? <ReadingDraft key={project + "/" + id} project={project} id={id} />
      : id ? <Saved key={project + "/" + id} project={project} id={id} />
      : windows ? <PageHeader title={title} description="Use WSL 2 to run new benchmarks on Windows. Open existing results in Experiments." />
      : <Create project={project} copyId={copyId} optimize={optimize} suggestion={suggestion} />}
  </div>
}
