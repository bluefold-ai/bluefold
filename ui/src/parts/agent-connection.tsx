import { useEffect, useRef, useState } from "react"
import { Activity, ArrowRight, Bot, ChevronRight, FolderOpen, Plug, Radio, Square } from "lucide-react"
import { call, useAction, useCall, type Project } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { Input } from "@/components/ui/input"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { useNativeWindows } from "@/platform"
import { count } from "@/lib/words"
import { useCodeLaunch } from "@/parts/code-launch"
import { AutoImprove } from "@/parts/auto-improve"
import { AgentMap } from "@/parts/agent-map"
import { Approval } from "@/parts/agent-approval"
import { useAgentChoice } from "@/parts/agent-switcher"
import { ProblemNote } from "@/parts/state"
import { Overview, type Snapshot } from "@/parts/trace"

declare global {
  interface Window { bluefoldChooseAgentFolder?: () => Promise<string | null> }
}

const adapters = {
  langchain: "LangGraph / LangChain",
  "openai-agents": "OpenAI Agents SDK",
  otel: "OpenTelemetry SDK",
  custom: "Python process only"
}
type Adapter = keyof typeof adapters
type ProjectInfo = {
  frameworks: string[]; languages: string[]; telemetry: string[]; entries: string[]; entryAdapters: Adapter[]
  scanned: number; truncated: boolean; stamp: string; root: string; detected: Adapter
}
type Hint = { adapter: Adapter; entry: string | null; reason: string }
type Preview = { interpreter: string; packages: string[]; approval: string }
type Symbols = Record<string, string>
type Capture = {
  lines?: Record<string, number>; symbols?: Symbols; preview?: number
  id: string; phase: "waiting" | "preparing" | "running" | "finished"; project: string | null
  saved: string[]; external: boolean; problem: string | null; snapshot: Snapshot | null; traceCount: number
  key?: string; url?: string; binary?: boolean; version: string; rejected: number
}
type Props = { project?: Project; onSaved: (folder: string, id?: string) => void }
type Target = { root: string; entry: string; project?: string }
type Improve = (target: Target, selection?: Selection) => void
type Started = (result: Capture, path?: string, target?: Target) => void
type Destination = { project?: string; version: string }

function Assistant({ path, apply, cancel }: { path: string; apply: (hint: Hint) => void; cancel: () => void }) {
  const { data, problem } = useCall<{ prompt: string; stamp: string }>("setup_preview", { path })
  const action = useAction()
  const { ask } = useAgentChoice()
  return <div className="grid min-w-0 gap-3 border-t border-border pt-3">
    <h3 className="font-medium">Review the setup request</h3>
    <p className="text-muted-foreground">Only the summary below is shared. Your assistant can recommend an entry point and adapter. You review the run separately.</p>
    {data && <pre className="max-h-44 overflow-auto rounded bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{data.prompt}</pre>}
    <Approval label="Setup" action="Suggest a connection" description="Send this summary to" busy={action.going} ready={!!data}
      send={agent => void action.run(async () => {
        apply(await ask<Hint>("suggest_setup", { path, stamp: data!.stamp, approved: true }, agent))
      })} />
    <ProblemNote problem={action.problem ?? problem} />
    <Button className="justify-self-start" size="sm" variant="ghost" disabled={action.going} onClick={cancel}>Cancel</Button>
  </div>
}

function Plan({ info, path, destination, started, receive, improve }: {
  info: ProjectInfo; path: string; destination: Destination; started: Started; improve: Improve; receive: () => void
}) {
  const editCode = useCodeLaunch()
  const [entry, setEntry] = useState(info.entries[0])
  const [adapter, setAdapter] = useState<Adapter>(info.detected)
  const windows = useNativeWindows()
  const [localNames, setLocalNames] = useState(false)
  const [prepare, setPrepare] = useState(true)
  const [asking, setAsking] = useState(false)
  const [hint, setHint] = useState<Hint>()
  const action = useAction()
  const args = { path, entry, adapter, stamp: info.stamp, prepare, local_names: adapter !== "custom" && localNames }
  const {data: plan, problem} = useCall<Preview>(entry ? "capture_preview" : null, args)
  const detected = [...info.languages, ...info.frameworks, ...info.telemetry]
  return <div className="grid min-w-0 gap-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="min-w-0">
        <p className="font-medium">{detected.join(" · ") || "No known framework detected"}</p>
        <p className="text-xs text-muted-foreground">{count(info.scanned, "file")} inspected{info.truncated && " · Partial scan. Choose a smaller folder to narrow the search."}</p>
      </div>
      {!windows && !asking && <Button type="button" variant="outline" size="sm" disabled={action.going} onClick={() => editCode({ source: info.root })}>Edit code</Button>}
      {!windows && !asking && <Button type="button" variant="outline" size="sm" disabled={action.going} onClick={() => setAsking(true)}><Bot />Ask my agent</Button>}
    </div>
    {asking && <Assistant path={path} apply={suggestion => {
      setHint(suggestion)
      if (suggestion.entry && info.entries.includes(suggestion.entry)) setEntry(suggestion.entry)
      setAdapter(suggestion.adapter); setAsking(false)
    }} cancel={() => setAsking(false)} />}
    {hint && <p className="rounded-md bg-muted p-3 [overflow-wrap:anywhere]">Assistant recommendation · {hint.reason}</p>}
    {entry ? <>
      <div className="grid min-w-0 gap-3 @xl:grid-cols-2">
        <label className="grid min-w-0 gap-1.5">Entry point
          <Select value={entry} disabled={action.going} onValueChange={v => {
            setEntry(v); setAdapter(info.entryAdapters[info.entries.indexOf(v)] ?? info.detected); setHint(undefined)
          }}>
            <SelectTrigger aria-label="Entry point" className="w-full min-w-0"><SelectValue /></SelectTrigger>
            <SelectContent>{info.entries.map(f => <SelectItem key={f} value={f}>{f}</SelectItem>)}</SelectContent>
          </Select>
        </label>
        <label className="grid min-w-0 gap-1.5">Tracing
          <Select value={adapter} disabled={action.going} onValueChange={v => { setAdapter(v as Adapter); setHint(undefined) }}>
            <SelectTrigger aria-label="Tracing" className="w-full min-w-0"><SelectValue /></SelectTrigger>
            <SelectContent>{Object.entries(adapters).map(([k, label]) => <SelectItem key={k} value={k}>{label}</SelectItem>)}</SelectContent>
          </Select>
        </label>
      </div>
      {!windows && <div className="flex flex-wrap items-center gap-2">
        <Button variant="outline" size="sm" disabled={action.going || asking}
          onClick={() => improve({root: info.root, entry, project: destination.project}, {path, info})}>Auto improve</Button>
        <span className="text-xs text-muted-foreground">Test a Python function on real inputs, review a fix and check for regressions.</span>
      </div>}
      {adapter === "custom" && <p className="text-muted-foreground">Only process duration and exit status are available. To see internal calls, instrument the app or receive its existing traces.</p>}
      {adapter === "otel" && <p className="text-muted-foreground">The Python observer listens to SDK spans created by your app. If it exports to a collector, you can also use Receive traces.</p>}
      {["langchain","otel"].includes(adapter) && <label className="flex items-start gap-2">
        <input type="checkbox" checked={prepare} disabled={action.going} className="mt-1 accent-foreground" onChange={e => setPrepare(e.target.checked)} />
        <span>Download missing tracing packages with uv into a temporary folder.
          {!!plan?.packages.length && <span className="mt-0.5 block text-xs text-muted-foreground [overflow-wrap:anywhere]">{plan.packages.join(" · ")}</span>}
        </span>
      </label>}
      {adapter !== "custom" && <label className="flex items-start gap-2">
        <input type="checkbox" checked={localNames} disabled={action.going} className="mt-1 accent-foreground" onChange={e => setLocalNames(e.target.checked)} />
        <span>Show matching function names and lines from this script in this view only. Saved runs use aliases.</span>
      </label>}
      {plan && <div className="grid min-w-0 gap-1.5 border-t border-border pt-3">
        <h3 className="font-medium">Review one test run</h3>
        <p className="font-mono text-xs [overflow-wrap:anywhere]">{plan.interpreter} · {info.root}/{entry}</p>
        <p className="leading-5 text-muted-foreground">Run only trusted code. The script runs without arguments as you for up to 5 minutes, with access to files and environment credentials. It can change data, contact services, incur charges and send traces to existing providers.</p>
      </div>}
      <ProblemNote problem={problem ?? action.problem} />
      <Button className="justify-self-start" loading={action.going} disabled={!plan || asking || !destination.version.trim()}
        onClick={() => void action.run(async () => {
          if (plan) started(await call<Capture>("run_agent_capture", { ...args, ...destination, approval: plan.approval, approved: true }), path, {root: info.root, entry, project: destination.project})
        })}><Plug />Run and capture</Button>
    </> : <div className="grid gap-2">
      <p>No runnable Python script found. Choose an entry file directly or connect your app’s OTLP exporter.</p>
      <Button variant="outline" onClick={receive} className="justify-self-start">Connect an exporter<ArrowRight /></Button>
    </div>}
  </div>
}

type Selection = { path: string; info?: ProjectInfo }
function Source({ destination, started, receive, improve, initial }: {
  destination: Destination; started: Started; improve: Improve; receive: () => void; initial?: Selection
}) {
  const [text, setText] = useState(initial?.path ?? "")
  const [info, setInfo] = useState<ProjectInfo | undefined>(initial?.info)
  const action = useAction()
  const pick = window.bluefoldChooseAgentFolder
  async function detect(path: string) {
    setInfo(undefined)
    setText(path)
    setInfo(await call<ProjectInfo>("inspect_agent_project", { path }))
  }
  // Only a handoff from the project overview supplies a path without a detection.
  const pendingPath = useRef(initial?.info ? undefined : initial?.path)
  useEffect(() => {
    const path = pendingPath.current
    if (!path) return
    pendingPath.current = undefined
    void action.run(() => detect(path))
  }, [action.run])
  return <>
    <form className="grid min-w-0 gap-1.5" onSubmit={e => { e.preventDefault(); if (!action.going && text.trim()) void action.run(() => detect(text.trim())) }}>
      <label htmlFor="agent-folder">Source folder or Python script</label>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <Input className="min-w-40 flex-1" id="agent-folder" disabled={action.going} autoComplete="off" spellCheck={false}
          value={text} onChange={e => { setText(e.target.value); setInfo(undefined); action.clear() }} placeholder="~/work/my-agent" />
        {pick && <Button type="button" variant="outline" disabled={action.going} onClick={() => void action.run(async () => {
          const folder = await pick()
          if (folder) await detect(folder)
        })}><FolderOpen />Choose folder</Button>}
        <Button type="submit" variant={info ? "outline" : "default"} loading={action.going} disabled={!text.trim()}>Detect</Button>
      </div>
      <p className="text-xs leading-5 text-muted-foreground">Detection reads source files and dependencies locally. It does not run or edit your code.</p>
    </form>
    <ProblemNote problem={action.problem} />
    {info && <Plan info={info} path={text} destination={destination} started={started} improve={improve} receive={receive} />}
  </>
}

// Resolve anonymous aliases in this window only. The backend never saves these names.
function localView(run: Capture, symbols?: Symbols) {
  const trace = run.snapshot
  if (!trace || !symbols || !run.lines) return trace
  const match = (alias: string) => {
    const line = run.lines?.[alias]
    return line && symbols[line] ? { name: symbols[line], line } : undefined
  }
  const workflow = trace.workflow
  return {
    ...trace,
    events: trace.events.map(event => {
      const ref = event.alias && match(event.alias)
      return ref ? { ...event, alias: ref.name, definition: ref.line } : event
    }),
    workflow: workflow && {
      ...workflow,
      nodes: workflow.nodes.map(n => ({ ...n, label: match(n.label)?.name ?? n.label }))
    }
  }
}

function Results({ run, onSaved, done, symbols, retry, improve }: {
  run: Capture; onSaved: Props["onSaved"]; done: (selection?: Selection) => void; symbols?: Symbols; retry?: string; improve?: () => void
}) {
  const action = useAction()
  const final = run.phase === "finished"
  const trace = localView(run, symbols)
  const observed = trace?.events.some(e => ["model","tool","agent","retrieval"].includes(e.kind))
  const title = final ? run.saved.length ? observed ? "Run captured" : "Limited capture" : "Capture ended" :
    run.external ? trace ? "Receiving completed spans" : "Waiting for a trace" : run.phase === "preparing" ? "Preparing the adapter…" : "Capturing a test run"
  return <section className="grid min-w-0 gap-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex items-center gap-2"><Activity className="size-4 text-muted-foreground" /><h2 className="text-sm font-medium">{title}</h2>
        <span className="text-xs text-muted-foreground">{run.version}</span></div>
      {!final ? <Button variant="outline" size="sm" disabled={action.going} loading={action.going} onClick={() => void action.run(async () => {
        await call("stop_agent_capture", { id: run.id })
      })}><Square />{run.external ? "Finish and save" : "Stop capture"}</Button> :
        <div className="flex flex-wrap gap-2">
          {improve && <Button variant="outline" size="sm" disabled={action.going} onClick={improve}>Auto improve</Button>}
          {retry && <Button variant="outline" size="sm" loading={action.going} onClick={() => void action.run(async () => {
            const info = await call<ProjectInfo>("inspect_agent_project", { path: retry })
            done({ path: retry, info })
          })}>Review next run</Button>}
          <Button variant="outline" size="sm" disabled={action.going} onClick={() => done()}>New connection</Button>
        </div>}
    </div>
    {!final && run.external && <div className="grid min-w-0 gap-2">
      <p>Set these environment variables in your app, then run a task. In a POSIX shell, prefix each line with <code>export</code>. This temporary endpoint accepts OTLP/HTTP {run.binary ? "Protobuf or JSON" : "JSON"} on this computer. Keep its write key private.</p>
      <CodeBlock label="OTLP environment" title="Trace exporter settings" wrap code={[
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="+run.url,
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL="+(run.binary ? "http/protobuf" : "http/json"),
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS=Authorization=Bearer%20"+run.key
      ].join("\n")} />
      <p className="text-xs leading-5 text-muted-foreground">{count(run.traceCount, "trace")} received. Preview shows the latest trace. Finish to save all traces. The receiver closes after 10 idle minutes or one hour.</p>
    </div>}
    {!final && !run.external && !trace && <p role="status" className="text-muted-foreground">Waiting for the first step. You can stop at any time.</p>}
    {run.rejected > 0 && <p role="alert">{count(run.rejected, "payload")} rejected. Results may be incomplete.</p>}
    {run.problem && <p role="alert" className="text-destructive">{run.problem}</p>}
    <ProblemNote problem={action.problem} />
    {trace && <>
      <Overview trace={trace} />
      {trace.notes.map((note,i)=><p className="text-xs text-muted-foreground" key={i}>{note}</p>)}
      <AgentMap key={run.id + "/" + (run.preview ?? 0)} trace={trace} live={!final} />
    </>}
    {final && run.saved.length > 0 && run.project && <>
      <div className="flex flex-wrap items-center gap-3">
        <Button onClick={() => onSaved(run.project!,run.saved.at(-1))}>Inspect saved run<ChevronRight /></Button>
        {run.saved.length > 1 && <Button variant="outline" onClick={() => onSaved(run.project!)}>View all {run.saved.length} runs</Button>}
        <span className="text-xs text-muted-foreground">Task unverified · Add a label or a separate check.</span>
      </div>
    </>}
  </section>
}

export function AgentConnection({ project, onSaved, onCreated, initialSource }: Props & { onCreated: () => void; initialSource?: string }) {
  const [source, setSource] = useState("app")
  const [version,setVersion] = useState("Local")
  const [active, setActive] = useState<{ id: string; path?: string; symbols?: Symbols; target?: Target }>()
  const [target, setTarget] = useState<Target>()
  const [selection, setSelection] = useState<Selection | undefined>(initialSource ? { path: initialSource } : undefined)
  const [dismissed,setDismissed] = useState("")
  const action = useAction()
  const { data: run, problem, reload } = useCall<Capture | null>("agent_capture", {}, r =>
    r === undefined ? 2500 : r && r.phase !== "finished" ? r.external ? 650 : 240 : undefined)
  const created = !project && run?.saved.length ? run.project ?? undefined : undefined
  useEffect(() => { if (created) onCreated() }, [created, onCreated])
  const destination = { project: project?.folder ?? created, version: version.trim() }
  const improve: Improve = (next, source) => { setTarget(next); setSelection(source) }
  const started: Started = (result, path, target) => {
    setActive({ id: result.id, path, symbols: result.symbols, target })
    setSelection(undefined)
    reload()
  }
  const session = active?.id === run?.id ? active : undefined
  if (target) return <AutoImprove {...target} close={() => setTarget(undefined)} onSaved={onSaved} onCreated={onCreated} />
  return <div className="grid min-w-0 gap-3 border-t border-border pt-4 text-xm">
    <ProblemNote problem={problem} />
    {problem ? <Button variant="outline" className="justify-self-start" onClick={reload}>Refresh capture</Button> :
    initialSource && run === undefined ? <p role="status">Checking for an active capture…</p> :
    run && run.id !== dismissed && (run.phase !== "finished" || session || (!initialSource && (run.project === destination.project || !project))) ?
      <Results run={run} onSaved={onSaved}
        improve={session?.target ? () => improve({ ...session.target!, project: run.project ?? session.target!.project }) : undefined} symbols={session?.symbols} retry={session?.path} done={next => {
        setSelection(next)
        setDismissed(run.id)
        setActive(undefined)
        action.clear()
      }} /> : <>
      <SegmentedControl aria-label="App connection" value={source} onValueChange={setSource}>
        <SegmentedControlItem value="app"><FolderOpen />My app</SegmentedControlItem>
        <SegmentedControlItem value="receiver"><Radio />Receive traces</SegmentedControlItem>
      </SegmentedControl>
      <div className="flex flex-wrap items-center justify-between gap-2 text-muted-foreground">
        <p className="min-w-0 [overflow-wrap:anywhere]">{project ? "Save to " + project.name : created ? "Save to " + created.split(/[\\/]/).pop() : "A new Yoomi project will hold the first capture."}</p>
        <label className="flex items-center gap-2">Capture version<Input className="w-32 text-foreground" value={version} maxLength={40} onChange={e=>setVersion(e.target.value)} /></label>
      </div>
      {source === "app" ? <Source initial={selection} destination={destination} started={started} improve={improve} receive={() => setSource("receiver")} /> :
        <div className="grid min-w-0 gap-2">
          <h3 className="font-medium">Already using OpenTelemetry?</h3>
          <p className="leading-5 text-muted-foreground">Start a temporary receiver for an instrumented app or collector. Raw spans may contain sensitive data and stay in memory until you finish. Only structural evidence is saved. Filter sensitive fields before exporting.</p>
          <Button className="justify-self-start" disabled={!version.trim()} loading={action.going} onClick={() => void action.run(async () => {
            started(await call<Capture>("receive_agent_traces", { ...destination, approved: true }))
          })}><Radio />Start receiver</Button>
          <ProblemNote problem={action.problem} />
        </div>}
    </>}
  </div>
}
