import { useState } from "react"
import { ArrowRight, Split, Trash2 } from "lucide-react"
import { call, ended, useAction, useCall, useTask, useWhenEnded, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"
import { ReplaySteps, type StepComparison } from "@/parts/replay-steps"
import { ProblemNote } from "@/parts/state"
import { elapsed, StatusBadge, type Event, type HarnessPatch, type Trace } from "@/parts/trace"
import { issues, type PairEvidence } from "@/parts/verification-evidence"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Ref = { id: string; revision: number }
type Run = Ref & { createdAt: string; name: string; stale: boolean; paired: boolean; status: keyof typeof results }
type Options = { matches: (Ref & { version: string })[]; history: Run[]; excluded: number }
type Outcome = Trace["outcome"]
type Seen = {
  answerOnly?: boolean; promptTrial?: boolean; events: Event[]; actual: string; status: Trace["status"]; verdict?: Outcome
  durationMs?: number | null; toolCalls?: number; toolErrors?: number; toolCallsReported?: boolean; toolErrorsReported?: boolean
  stateSource?: Trace["stateSource"]; inputTokens?: number | null; outputTokens?: number | null; costUsd?: number
}
type Comparison = PairEvidence & { before: Outcome; after: Outcome; comparable: boolean; sameAnswer: boolean; steps: StepComparison }
type Result = Run & {
  instruction?: string; patch?: HarnessPatch
  control: Seen; candidate?: Seen; originalComparison?: Comparison; changeComparison?: Comparison; effect?: keyof typeof effects
}
type Props = { project: string; trace: Trace; preferred?: string; initialPage?: Page; savedTest?: string; onChange?: () => void }
type Page = "Compare runs" | "Run again" | "Run history"
const pages: Page[] = ["Compare runs", "Run again", "Run history"]
const picker = "min-w-0 max-w-full truncate rounded-md border border-border bg-background px-2 py-1 text-xm"
const results = {
  reproduced: "Failure reproduced", not_reproduced: "Failure did not recur", different_failure: "A different failure occurred",
  inconclusive: "Reproduction inconclusive", passed: "Passed again", new_failure: "Previously passing task failed",
}
const effects = {
  passed_retest: "Passed with the change", still_fails: "Still failing", still_passes: "Still passing",
  regressed: "Failed with the change", inconclusive: "Change inconclusive",
}

function Observation({ label, value, grade }: { label: string; value: Seen; grade: Outcome }) {
  const measured = [
    value.durationMs != null && elapsed(value.durationMs),
    !value.answerOnly && value.toolCallsReported !== false && value.toolCalls != null && count(value.toolCalls, "tool call"),
    !value.answerOnly && value.toolErrorsReported !== false && value.toolErrors != null && count(value.toolErrors, "error"),
    value.inputTokens != null && value.outputTokens != null && `${value.inputTokens + value.outputTokens} tokens`,
    value.costUsd != null && `$${value.costUsd}`,
  ].filter(Boolean)
  return <div className="grid min-w-0 content-start gap-1.5">
    <div className="flex flex-wrap items-center justify-between gap-1"><strong className="font-medium">{label}</strong><StatusBadge value={grade} task /></div>
    <p className="max-h-24 overflow-auto whitespace-pre-wrap">{value.actual || "No answer recorded"}</p>
    <p className="text-xs text-muted-foreground">{value.promptTrial ? "Prompt simulation" : value.answerOnly ? "Answer only" : `Runtime ${value.status}`}{value.verdict && ` · Check ${value.verdict}`}{value.stateSource && ` · ${value.stateSource}`}</p>
    {!!measured.length && <p className="text-xs text-muted-foreground tabular-nums">{measured.join(" · ")}</p>}
  </div>
}

function Pair({ a, b, left, right, comparison: c }: { a: Seen; b: Seen; left: string; right: string; comparison: Comparison }) {
  const issue = c.evidenceReason && issues[c.evidenceReason]
  const facts = [c.sameAnswer ? "Same answer" : "Different answers",
    c.checkComparison && { same: "Same check", changed: "Check changed", unknown: "Unknown check", none: "" }[c.checkComparison],
    c.stateComparison && { same: "Same state", different: "Different state", unknown: "Unknown state", none: "" }[c.stateComparison],
  ].filter(Boolean)
  return <div className="grid min-w-0 gap-3">
    <div className="grid min-w-0 grid-cols-2 gap-5 border-y border-border py-2.5">
      <Observation label={left} value={a} grade={c.before} /><Observation label={right} value={b} grade={c.after} />
    </div>
    <p className="text-xs text-muted-foreground">{facts.join(" · ")}</p>
    {!c.comparable && <p className="text-warning">{issue ? issue.join(". ") : "One or both outcomes are unverified."}</p>}
    <ReplaySteps comparison={c.steps} before={a.events} after={b.events} beforeLabel={left} afterLabel={right} />
  </div>
}

function Saved({ project, trace, preferred, options }: Props & { options: Options }) {
  const [choice, choose] = useState(preferred)
  const other = options.matches.find(t => t.id === choice) ?? options.matches[0]
  const { data, problem } = useCall<{ other: Seen; comparison: Comparison }>(other ? "replay_case" : null,
    { project, id: trace.id, revision: trace.revision, other_id: other?.id, other_revision: other?.revision })
  return <>
    <p className="text-muted-foreground">Playback reads saved steps only. It never calls a tool or contacts your agent.</p>
    {other ? <label className="flex min-w-0 items-center gap-3">Compare with
      <select className={picker} value={other.id} onChange={e => choose(e.target.value)}>
        {options.matches.map(t => <option key={t.id} value={t.id}>{t.version}</option>)}
      </select>
    </label> : <p>No matching version yet. Choose Run again or import another run with the same case ID, input and reference.</p>}
    {!!options.excluded && <p className="text-xs text-muted-foreground">Excluded {options.excluded} with a different task, reference or sample origin.</p>}
    <ProblemNote problem={problem} />
    {data && other && <Pair key={other.id} a={trace} b={data.other} left={trace.version} right={other.version} comparison={data.comparison} />}
  </>
}

function History({ project, trace, options, latest, refresh }: Props & { options: Options; latest: string; refresh: () => void }) {
  const [choice, choose] = useState(latest)
  const [remove, confirm] = useState(false)
  const [original, showOriginal] = useState(false)
  const action = useAction()
  const selected = choice ? options.history.find(r => r.id === choice) : options.history[0]
  const args = { project, id: trace.id, revision: trace.revision, run: selected?.id }
  const { data, problem } = useCall<Result>(selected ? "reproduction_result" : null, args)
  if (choice && !selected) return <p className="text-muted-foreground">This saved test is no longer available. <Button size="sm" variant="link" onClick={() => choose("")}>View history</Button></p>
  if (!selected) return <p className="text-muted-foreground">No tests saved for this case. Use Run again to retest it.</p>
  return <>
    <div className="flex min-w-0 items-center gap-2">
      <select aria-label="Saved test" className={cn(picker, "flex-1")} value={selected.id}
        onChange={e => { choose(e.target.value); confirm(false); showOriginal(false); action.clear() }}>
        {options.history.map((r, index) => <option key={r.id} value={r.id}>
          #{options.history.length - index} · {r.name} · {new Date(r.createdAt).toLocaleString("en-US")} · {r.paired ? "Paired" : "One run"}{r.stale ? " · Earlier revision" : ""}
        </option>)}
      </select>
      <Button size="icon-sm" variant="ghost" aria-label="Remove saved test" onClick={() => confirm(true)}><Trash2 /></Button>
    </div>
    {remove && <div className="flex flex-wrap items-center gap-2">Delete this test and its recorded answers?
      <Button variant="outline" size="sm" onClick={() => confirm(false)}>Cancel</Button>
      <Button variant="destructive" size="sm" loading={action.going} onClick={() => void action.run(async () => {
        await call("remove_reproduction", args); confirm(false); choose(""); showOriginal(false); refresh()
      })}>Delete test</Button>
    </div>}
    <ProblemNote problem={action.problem ?? problem} />
    {data && <>
      {data.stale && <p className="text-warning">Earlier revision. The case or plan has since changed. These results only apply to the earlier test.</p>}
      <div className="grid gap-1" role="status">
        <h3 className="text-sm font-medium">{results[data.status]}{data.effect && ` · ${effects[data.effect]}`}</h3>
        <p className="text-xs text-muted-foreground">One task only. These results stay outside the regression suite.</p>
      </div>
      {data.instruction && <details className="min-w-0 text-xs text-muted-foreground">
        <summary className="w-fit cursor-pointer">Tested instruction</summary>
        <p className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap text-foreground">{data.instruction}</p>
        {data.patch && <code>{JSON.stringify(data.patch)}</code>}
      </details>}
      {data.candidate && data.originalComparison && <div className="flex flex-wrap gap-1">
        <Button size="sm" variant={original ? "secondary" : "ghost"} aria-pressed={original} onClick={() => showOriginal(true)}>Original vs rerun</Button>
        <Button size="sm" variant={!original ? "secondary" : "ghost"} aria-pressed={!original} onClick={() => showOriginal(false)}>Rerun vs change</Button>
      </div>}
      {data.candidate && data.changeComparison && (!original || !data.originalComparison)
        ? <Pair key={data.id + "change"} a={data.control} b={data.candidate} left="Rerun" right="With change" comparison={data.changeComparison} />
        : data.originalComparison ? <Pair key={data.id} a={trace} b={data.control} left="Original" right="Rerun" comparison={data.originalComparison} />
          : <p className="whitespace-pre-wrap">Saved answer · {data.control.actual || "No answer recorded"}</p>}
    </>}
  </>
}

type Preview = { name: string; calls: number; task: string; instruction: string; patch?: HarnessPatch; stamp: string }

function RunAgain({ project, trace, start }: Props & { start: (id: string) => void }) {
  const windows = useNativeWindows()
  const list = useCall<{ id: string; name: string; harness?: boolean }[]>(windows ? null : "workflows")
  const [choice, choose] = useState("")
  const [paired, pair] = useState(!!trace.changeKind)
  const [packet, review] = useState<Preview>()
  const [approved, approve] = useState(false)
  const action = useAction()
  const options = list.data?.filter(w => !paired || !trace.changeHarness || w.harness)
  const workflow = options?.find(w => w.id === choice)?.id ?? options?.[0]?.id
  const args = { project, id: trace.id, revision: trace.revision, workflow, with_change: paired }
  if (windows) return <p>Use WSL 2 to execute a workflow. You can compare saved runs and review test history here.</p>
  if (!list.data && !list.problem) return <p>Checking workflows…</p>
  return <>
    <ProblemNote problem={action.problem ?? list.problem} />
    {!packet ? <>
      <p>Send this task to your current workflow without a change. Yoomi checks the new answer against the original reference.</p>
      {trace.changeKind && <label className="flex items-start gap-2">
        <input type="checkbox" className="mt-0.5" checked={paired} onChange={e => { pair(e.target.checked); action.clear() }} />
        <span>Test saved change<span className="mt-1 block text-xs text-muted-foreground">Run the task a second time with your saved instruction{trace.changeHarness && " and harness patch"}.</span></span>
      </label>}
      {workflow ? <>
        <label className="grid min-w-0 gap-1.5">Workflow
          <select className={picker} value={workflow} onChange={e => { choose(e.target.value); action.clear() }}>
            {options?.map(w => <option key={w.id} value={w.id}>{w.name} · {w.id}</option>)}
          </select>
        </label>
        <Button className="w-fit" loading={action.going} onClick={() => void action.run(async () =>
          review(await call<Preview>("reproduction_preview", args)))}>Review inputs</Button>
      </> : <>
        <p>{paired && trace.changeHarness ? "Select a workflow with harness support." : "Add a trusted test program to your local workflows file."} Use absolute paths in <code>~/.bluefold/workflows.json</code>.</p>
        <pre className="overflow-x-auto whitespace-pre-wrap rounded-md bg-muted p-3 text-xs">{JSON.stringify({
          test: { name: "Local test", command: ["/path/to/python", "/path/to/workflow.py"], harness: paired && trace.changeHarness ? true : undefined }
        }, null, 2)}</pre>
        <p className="text-xs text-muted-foreground">Read task and instruction from standard input as JSON. Return a JSON response with optional steps and check evidence. See examples/reproduce-save in the repository.</p>
        <Button variant="outline" size="sm" className="w-fit" onClick={list.reload}>Refresh workflows</Button>
      </>}
    </> : <>
      <div className="flex flex-wrap items-center justify-between gap-2"><h3 className="font-medium">{packet.name} · {packet.calls === 2 ? "Two executions" : "One execution"}</h3>
        <Button variant="link" size="sm" disabled={action.going} onClick={() => { review(undefined); approve(false); action.clear() }}>Edit setup</Button>
      </div>
      <dl className="grid min-w-0 gap-1.5">
        <dt className="text-xs text-muted-foreground">Task input</dt>
        <dd className="max-h-36 overflow-auto whitespace-pre-wrap">{packet.task}</dd>
        <dt className="mt-1 text-xs text-muted-foreground">First run · Empty instruction</dt>
        {paired && <><dt className="text-xs text-muted-foreground">Second run · Saved instruction</dt>
          <dd className="max-h-28 overflow-auto whitespace-pre-wrap">{packet.instruction}</dd></>}
        {packet.patch && <><dt className="text-xs text-muted-foreground">Second run · Harness patch</dt>
          <dd className="max-h-28 overflow-auto font-mono text-xs">{JSON.stringify(packet.patch)}</dd></>}
      </dl>
      <p>The reference and earlier answers stay local. Each run starts a new process. Your program must reset external state between runs.</p>
      <p className="text-muted-foreground">Use a trusted test environment. A workflow can access files, contact services, change data and incur charges. Yoomi saves the answers, steps and any tested instruction or patch in this project.</p>
      <label className="flex items-start gap-2"><input type="checkbox" className="mt-0.5" checked={approved} disabled={action.going} onChange={e => approve(e.target.checked)} />
        Run {packet.name} {packet.calls === 2 ? "twice" : "once"} on this task
      </label>
      <Button className="w-fit" disabled={!approved || action.going} loading={action.going} onClick={() => void action.run(async () => {
        approve(false)
        const job = await call<Task>("run_reproduction", { ...args, stamp: packet.stamp, approved })
        start(job.id)
      })}>Run test</Button>
    </>}
  </>
}

type Running = { job: string; task: ReturnType<typeof useTask<{ run: string }>> }

function Progress({ job, task, done, reset }: Running & { done: (run: string) => void; reset: () => void }) {
  const { data, problem } = task
  const action = useAction()
  useWhenEnded(data?.state, () => { if (data?.result) done(data.result.run) })
  return <>
    <ProblemNote problem={problem ?? action.problem} />
    <p role="status">{data?.reason || "Starting workflow…"} · {data?.done ?? 0} / {data?.total ?? "—"}</p>
    {data && ended(data.state)
      ? <Button className="w-fit" variant="outline" onClick={reset}>Back to setup</Button>
      : <Button className="w-fit" variant="outline" loading={action.going} onClick={() => void action.run(async () => { await call("cancel", { id: job }) })}>Cancel test</Button>}
    <p className="text-xs text-muted-foreground">Closing this window leaves the test running. Completed results appear in Run history.</p>
  </>
}

function Contents({ job, task, start, close, ...props }: Props & Running & { start: (id: string) => void; close: () => void }) {
  const { project, trace } = props
  const { data, problem, reload } = useCall<Options>("replay_options", { project, id: trace.id, revision: trace.revision })
  const [choice, choose] = useState<Page | undefined>(props.initialPage)
  const [latest, setLatest] = useState(props.savedTest ?? "")
  const page = job ? "Run again" : choice ?? (data?.matches.length ? "Compare runs" : data?.history.length ? "Run history" : "Run again")
  return <DialogContent className="min-w-0 grid-cols-[minmax(0,1fr)] gap-2.5 p-4 text-xm [overflow-wrap:anywhere] sm:max-w-[min(51rem,calc(100vw-3rem))] sm:px-6 sm:py-4">
    <DialogHeader className="pr-8">
      <DialogTitle>Replay &amp; reproduce</DialogTitle>
      <DialogDescription>{trace.name} · {trace.version}{trace.example && " · Sample task"}</DialogDescription>
    </DialogHeader>
    <ProblemNote problem={problem} />
    {data && <>
      <div className="flex min-w-0 flex-wrap gap-x-4 border-b border-border">
        {pages.map(name => <button key={name} type="button" disabled={!!job} aria-pressed={name === page}
          className="cursor-pointer border-b-2 border-transparent py-2 text-muted-foreground focus-ring hover:text-foreground aria-pressed:border-foreground aria-pressed:font-medium aria-pressed:text-foreground"
          onClick={() => choose(name)}>{name}</button>)}
      </div>
      {job ? <Progress job={job} task={task} reset={() => start("")} done={run => {
        setLatest(run); choose("Run history"); start(""); reload()
      }} /> : page === "Compare runs" ? <Saved {...props} options={data} /> :
        page === "Run again" ? <RunAgain {...props} start={start} /> :
        <History {...props} options={data} latest={latest} refresh={() => { reload(); props.onChange?.() }} />}
      {!job && <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-3">
        <span className="max-w-[32rem] text-xs text-muted-foreground">A single case helps investigate a failure. Check the full suite for regressions.</span>
        <Button variant="outline" size="sm" asChild><a href={trace.changeKind ? at("regression", "case-" + trace.id) : at("eval", trace.id, "plan", "workflow")}
          onClick={close}>{trace.changeKind ? "Verify full suite" : "Plan a change"}<ArrowRight /></a></Button>
      </div>}
    </>}
  </DialogContent>
}

export function Reproduce(props: Props) {
  const [open, setOpen] = useState(!!props.savedTest)
  const changeOpen = (next: boolean) => {
    setOpen(next)
    if (!next && props.savedTest) location.replace(at("eval", props.trace.id))
  }
  const [job, start] = useState("")
  // Keep the diagnosis up to date even if the dialog closes during a test.
  const task = useTask<{ run: string }>(job && (open || props.onChange) ? job : null)
  useWhenEnded(task.data?.state, () => { if (task.data?.result) props.onChange?.() })
  return <>
    <Button variant="ghost" size="sm" onClick={() => setOpen(true)}><Split />Replay &amp; reproduce</Button>
    <Dialog open={open} onOpenChange={changeOpen}>
      {open && <Contents {...props} job={job} task={task} start={start} close={() => changeOpen(false)} />}
    </Dialog>
  </>
}
