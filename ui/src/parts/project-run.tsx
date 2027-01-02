import { useImperativeHandle, useLayoutEffect, useRef, useState, type Ref } from "react"
import { ChevronDown, Play, RotateCw, Square } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { runSummary, type LaunchOption, type LocalRun, type RunPreview } from "@/lib/project-run"
import { ProblemNote } from "./state"

type Source = { project: string; root: string }
type Request = { started?: (job: LocalRun) => void; diagnose?: (draft: string) => void }

// Window-local and opt-in. A project file, the model and a restored draft
// cannot grant permission or start a process. Only user actions call these.
const remembered = new Map<string, string>()
const keyFor = ({ project, root }: Source) => JSON.stringify([project, root])

async function startOption(source: Source, option: LaunchOption, remember = false) {
  const { command, directory, stamp } = option
  const run = await call<LocalRun>("start_project_run", { ...source, command, directory, stamp, approved: true })
  if (remember && option.permission) remembered.set(keyFor(source), option.permission)
  return run
}

export async function startRemembered(source: Source) {
  const permission = remembered.get(keyFor(source))
  if (!permission) return
  const live = await call<LocalRun | null>("project_run_status", source)
  if (live?.active) return live
  const plan = await call<RunPreview>("project_run_preview", source)
  const option = plan.options.find(item => item.permission === permission)
  if (option) return startOption({ project: source.project, root: plan.root }, option)
  remembered.delete(keyFor(source))
}

function location({root, directory}: {root: string; directory: string}) {
  return directory === "." ? root : root + "/" + directory
}

function RunOutput({ run }: { run: LocalRun }) {
  const log = useRef<HTMLPreElement>(null)
  const follow = useRef(true)
  useLayoutEffect(() => {
    if (follow.current && log.current) log.current.scrollTop = log.current.scrollHeight
  }, [run.output])
  return <div className="grid min-w-0 gap-2 text-xs">
    <div className="flex flex-wrap items-center gap-2">
      <span className="mr-auto text-muted-foreground">Local output · Last 32 KiB</span>
      {run.exitCode != null && <span>Exit {run.exitCode}</span>}
      {run.output && <CopyButton size="icon-xs" label="Copy output" value={() => run.output}/>}
    </div>
    <pre ref={log} role="log" aria-label="Project output" tabIndex={0} dir="ltr"
      onScroll={event => {
        const el = event.currentTarget
        follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 30
      }}
      className="max-h-[36dvh] min-h-20 overflow-auto rounded-md border bg-muted/50 p-3 font-mono leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]">
      {run.output || (run.active ? "Waiting for output…" : "No output")}
    </pre>
  </div>
}

function ReviewRun({ project, root, start, close }: Source & { start: (run: LocalRun) => void; close: () => void }) {
  const { data, problem, reload } = useCall<RunPreview>("project_run_preview", { project, root })
  const action = useAction()
  const [index, select] = useState(0)
  const [command, edit] = useState("")
  const key = keyFor({ project, root })
  const [saved, setSaved] = useState(remembered.has(key))
  const option = data?.options[index]
  const manual = !!data && !data.options[index]
  const setup = data?.options.findIndex(item => item.setup && item.directory === option?.directory) ?? -1
  function launch(remember = false) {
    if (!data) return
    void action.run(async () => {
      const choice = manual ? (await call<RunPreview>("project_run_preview", {
        project, root: data.root, command: command.trim(),
      })).options[0] : option
      if (!choice) return
      start(await startOption({ project, root: data.root }, choice, remember))
    })
  }
  return <>
    <DialogHeader>
      <DialogTitle>Run project</DialogTitle>
      <DialogDescription>Runs locally in your original folder.</DialogDescription>
    </DialogHeader>
    <div className="grid min-h-0 gap-3 overflow-auto text-xm [overflow-wrap:anywhere]">
      <code className="text-xs text-muted-foreground">{location({ root: data?.root ?? root, directory: option?.directory ?? "." })}</code>
      {!data && !problem && <p>Looking for startup commands…</p>}
      {data && <>
        {data.options.length ? <label className="grid gap-1.5 font-medium">Command
          <select aria-label="Startup command" className="h-control-md w-full min-w-0 truncate rounded-md border border-input bg-field-surface px-2 font-mono text-xm focus-ring"
            disabled={action.going} value={index} onChange={e => { select(Number(e.target.value)); action.clear() }}>
            {data.options.map((item, i) => <option key={i} value={i}>{item.command}{item.directory !== "." && " · " + item.directory}</option>)}
            <option value={data.options.length}>Custom command…</option>
          </select>
        </label> : <p>No startup script detected. Enter the command you normally use.</p>}
        {manual && <div className="grid gap-1.5">
          <Input aria-label="Custom command" disabled={action.going} value={command} maxLength={1000} autoComplete="off" spellCheck={false}
            onKeyDown={e => { if (e.key === "Enter") e.preventDefault() }}
            placeholder="python3 -m http.server 8000" onChange={e => { edit(e.target.value); action.clear() }}/>
          <p className="text-xs text-muted-foreground">Program and arguments only. No shell expansion or credentials.</p>
        </div>}
        {option?.script && option.script !== option.command.split(" ").at(-1) && <pre className="max-h-32 overflow-auto rounded-md bg-muted/60 p-2.5 text-xs whitespace-pre-wrap">{option.script || option.command}</pre>}
        {option?.missing && setup >= 0 && <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-warning">No node_modules in this folder.</p>
          <Button type="button" variant="outline" size="sm" disabled={action.going}
            onClick={() => { select(setup); action.clear() }}>Review install</Button>
        </div>}
        {option?.setup && <p className="text-warning">Downloads packages and may run install scripts.</p>}
        {!option?.setup && data.scheduler && <p role="alert" className="rounded-md border border-warning/40 p-2.5 text-warning">
          Scheduled jobs may send messages or change external data.
        </p>}
        <p className="text-xs text-muted-foreground">Scripts can change files and access the network.{option?.permission && " Saved commands expire when you close this window."}</p>
        {saved && <Button type="button" variant="link" size="sm" className="w-fit px-0" onClick={() => {
          remembered.delete(key)
          setSaved(false)
        }}>Forget saved command</Button>}
      </>}
      <ProblemNote problem={problem ?? action.problem}/>
    </div>
    <DialogFooter>
      <Button type="button" variant="ghost" disabled={action.going} onClick={close}>Cancel</Button>
      {(problem || action.problem) && <Button type="button" variant="outline" onClick={() => {
        action.clear(); select(0); reload()
      }}><RotateCw />Refresh</Button>}
      {option?.permission && <Button type="button" variant="outline" disabled={action.going || !!action.problem}
        onClick={() => launch(true)}>Run &amp; remember</Button>}
      <Button type="button" disabled={(!option && !(manual && command.trim())) || !!problem || !!action.problem}
        loading={action.going} onClick={() => launch()}><Play />{option?.setup ? "Install dependencies" : "Start project"}</Button>
    </DialogFooter>
  </>
}

type RunDialogProps = Request & { close: () => void } & (Source | { id: string })

export function ProjectRunDialog(props: RunDialogProps) {
  const [source, setSource] = useState<Source>()
  const [id, setId] = useState("id" in props ? props.id : undefined)
  const [review, setReview] = useState(false)
  const args = source ?? ("root" in props ? { project: props.project, root: props.root } : undefined)
  const { data: run, reload, problem } = useCall<LocalRun | null>(review ? null : "project_run_status", id ? { id } : args,
    data => data?.active ? 700 : undefined)
  const action = useAction()
  // Pin a reconnected run, so stopping it leaves its final output visible.
  useLayoutEffect(() => {
    if (!id && run?.active) setId(run.id)
  }, [id, run?.active, run?.id])
  function start(job: LocalRun) {
    if (props.started) return props.started(job)
    setId(job.id)
    setReview(false)
  }
  return <Dialog open onOpenChange={open => { if (!open) props.close() }}>
    <DialogContent className="flex flex-col sm:max-w-xl" onClick={event => event.stopPropagation()}>
      {args && (review || run === null || (!id && run && !run.active)) ? <ReviewRun {...args} start={start} close={props.close}/> : run ? <>
        <DialogHeader>
          <DialogTitle>{runSummary(run)}</DialogTitle>
          <DialogDescription className="break-all">{location(run)}</DialogDescription>
        </DialogHeader>
        <div className="grid min-h-0 gap-3 overflow-y-auto text-xm">
          <code className="whitespace-pre-wrap [overflow-wrap:anywhere]">$ {run.command}</code>
          {run.active && run.ports?.map(port => <div key={port} className="flex items-center gap-2">
            <code className="text-xs">localhost:{port}</code>
            <CopyButton label={"Copy port " + port} size="icon-xs" value={() => "localhost:" + port}/>
          </div>)}
          {run.state === "running" && <p className="text-xs text-muted-foreground">{run.ports === null ? "Port detection unavailable." : "No listening TCP ports yet."}</p>}
          {run.problem && <p role="alert" className="text-destructive">{run.problem}</p>}
          <RunOutput run={run}/>
          <ProblemNote problem={action.problem ?? problem}/>
        </div>
        <DialogFooter>
          <Button type="button" variant="ghost" onClick={props.close}>{run.active ? "Run in background" : "Close"}</Button>
          {run.active ? <Button type="button" variant="destructive" disabled={run.state === "stopping"} loading={action.going}
            onClick={() => void action.run(async () => { await call("stop_project_run", { id: run.id }); reload() })}>
            <Square />{run.state === "stopping" ? "Stopping…" : "Stop project"}
          </Button> : <>
            {run.problem && props.diagnose && <Button type="button" variant="outline" onClick={() => {
              props.diagnose?.(["Diagnose this startup failure and suggest one fix.", run.command, run.problem, run.output.slice(-1600)].join("\n"))
              props.close()
            }}>Draft question with logs</Button>}
            <Button type="button" onClick={() => { setSource({ project: run.project, root: run.root }); setReview(true) }}>
              <RotateCw/>Run options
            </Button>
          </>}
        </DialogFooter>
      </> : <>
        <DialogHeader><DialogTitle>Project run</DialogTitle><DialogDescription>Checking local status…</DialogDescription></DialogHeader>
        <ProblemNote problem={problem}/>
        {problem && <Button type="button" onClick={reload}>Reconnect</Button>}
      </>}
    </DialogContent>
  </Dialog>
}

export type RunHandle = {
  open: () => void
  options: () => void
  launch: (root: string, option: LaunchOption) => void
}

// While the user is typing, inspect files only. A button click is bound to
// the displayed command. A keyboard shortcut can only reuse a saved choice.
export function ChatRun({ project, root, controls, disabled }: Source & {
  controls: React.RefObject<RunHandle | null>; disabled: boolean
}) {
  const { data, problem } = useCall<RunPreview>("project_run_preview", { project, root })
  const saved = remembered.get(keyFor({ project, root }))
  const option = (saved && data?.options.find(item => item.permission === saved)) || data?.options[0]
  if (problem?.code === "not_ready") return <Button size="sm" onClick={() => controls.current?.options()}>Show run</Button>
  if (!option || !data || option.setup || option.missing) return <>
    <span className="mr-auto text-xs text-muted-foreground">{problem ? "Local project" : !data ? "Checking startup files…" :
      option?.missing ? "Dependencies may need installing" : "Choose a command"}</span>
    <Button size="sm" disabled={disabled} onClick={() => controls.current?.options()}>Run options</Button>
  </>
  const folder = location({root: data.root, directory: option.directory})
  return <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2 text-xs">
    <button type="button" onClick={() => controls.current?.options()} aria-label="Run options"
      title={folder + (option.script ? "\n" + option.script : "")}
      className="mr-auto flex min-w-0 max-w-full items-center gap-1 rounded-sm text-action-ink focus-ring hover:underline">
      <span className="truncate text-muted-foreground">{option.directory === "." ? data.root.split("/").at(-1) : option.directory}</span>
      <code className="truncate">$ {option.command}</code><ChevronDown className="size-3.5 shrink-0"/>
    </button>
    {data.scheduler && <span className="text-warning">Scheduled jobs may send messages or change external data.</span>}
    <Button type="button" size="sm" disabled={disabled} title="Run locally with file and network access"
      onClick={() => controls.current?.launch(data.root, option)}>
      <Play/>Start project
    </Button>
  </div>
}

export function RunProject({ project, root, ref, started, diagnose, watch = true }: Source & Request & {
  ref?: Ref<RunHandle>; watch?: boolean
}) {
  const [target, setTarget] = useState<Source | { id: string }>()
  const action = useAction()
  const source = { project, root }
  const key = keyFor(source)
  const [launched, setLaunched] = useState<string>()
  const { data, reload, problem } = useCall<LocalRun | null>((watch || launched === key) && root && !target ? "project_run_status" : null, source,
    run => run?.active ? 1000 : undefined)
  const saved = remembered.has(key)
  const monitored = data?.active || data?.state === "failed" ? data : undefined
  function background(job: LocalRun) {
    setLaunched(key)
    setTarget(undefined)
    reload()
    started?.(job)
  }
  function open() {
    if (action.going || !root) return
    if (!saved) { setTarget(source); return }
    void action.run(async () => {
      const job = await startRemembered(source)
      if (job) background(job)
      else setTarget(source)
    })
  }
  useImperativeHandle(ref, () => ({
    open,
    options: () => setTarget(source),
    launch: (folder, option) => {
      if (action.going) return
      void action.run(async () => {
        background(await startOption({ project, root: folder }, option))
      })
    },
  }))
  return <>
    <Button type="button" variant="outline" size="sm" disabled={!root} loading={action.going} onClick={monitored ? () => setTarget({ id: monitored.id }) : open}>
      <Play/>{monitored ? runSummary(monitored) : "Run project"}{monitored && <ChevronDown/>}
    </Button>
    {data?.active && <Button type="button" size="icon-sm" variant="ghost" aria-label="Stop project" title="Stop project"
      disabled={action.going || data.state === "stopping"} onClick={() => void action.run(async () => {
        await call("stop_project_run", { id: data.id })
        reload()
      })}><Square/></Button>}
    {saved && !data?.active && <Button size="icon-sm" variant="ghost" type="button" aria-label="Saved run options" title="Run options"
      onClick={() => setTarget(source)}><ChevronDown/></Button>}
    <ProblemNote problem={action.problem ?? problem}/>
    {target && <ProjectRunDialog {...target} started={background} diagnose={diagnose} close={() => setTarget(undefined)}/>}
  </>
}
