import { useLayoutEffect, useState } from "react"
import { ChevronRight, History, SearchCheck, Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Spinner } from "@/components/ui/spinner"
import { count, moment, time } from "@/lib/words"
import { Approval } from "./agent-approval"
import { AgentFields, agentLabel, type useTaskAgent } from "./agent-switcher"
import { Measurements, sourceLink, type Source, type Sweep } from "./home-evidence"
import { ProblemNote } from "./state"

type Scope = { run: string; project?: string }
type Limits = { requests: number; tools: number; seconds: number }
type Preview = { id: string; stamp: string; limits: Limits; snapshot: Sweep; tools: Record<string, string> }
type Investigation = {
  id: string; question: string; agent: string; model: string | null; startedAt: string; requests: number; toolCalls: number; limits: Limits
  state: "running" | "done" | "failed" | "cancelled" | "interrupted"; reason: string
  corrections: { request: number; reason: string }[]
  steps: { id: string; request: number; tool: string; purpose: string; summary: string; data: object }[]
  result: { verdict: "keep_baseline" | "consider_candidate" | "insufficient"; summary: string; evidence: string[]; nextStep?: string } | null
}
type Props = {
  source: Source; project: string | null; task: ReturnType<typeof useTaskAgent>; question: string; disabled: boolean
}

const verdicts = { keep_baseline: "Keep the baseline", consider_candidate: "Consider the candidate", insufficient: "Insufficient evidence" }
const statuses = { running: "Investigating", done: "Investigation complete", failed: "Investigation failed", cancelled: "Investigation stopped", interrupted: "Investigation interrupted" }
const toolLabels: Record<string, string> = { quality: "Quality", performance: "Performance", ranking: "Ranking" }

function DataDetails({ label, data }: { label: string; data: object }) {
  return <details className="min-w-0 text-xs text-muted-foreground">
    <summary className="flex w-fit cursor-pointer items-center gap-1 rounded-xs py-1 focus-ring [details[open]>&>svg]:rotate-90">
      <ChevronRight className="size-3.5" />{label}
    </summary>
    <pre className="mt-1 max-h-52 overflow-auto rounded-md bg-muted p-3 whitespace-pre-wrap">{JSON.stringify(data, null, 2)}</pre>
  </details>
}

function Review({ scope, task, question, action, started, close }: Pick<Props, "task" | "question"> & {
  scope: Scope; action: ReturnType<typeof useAction>; started: (run: Investigation) => void; close: () => void
}) {
  const { active, selected } = task
  const args = { ...scope, question, agent: active?.agent, model: active?.model, effort: active?.effort, account: selected?.profile?.id }
  const preview = useCall<Preview>(active ? "preview_agent_run" : null, args)
  const packet = preview.data
  return <>
    <div className="grid min-w-0 gap-1">
      <p dir="auto" className="max-h-28 overflow-auto text-sm leading-relaxed whitespace-pre-wrap">{question}</p>
      <AgentFields task={task} label="Investigation" disabled={action.going} />
    </div>
    {!packet && !preview.problem && (active || task.looking ? <Spinner /> : <p>Choose an agent to review what it can see.</p>)}
    {packet && <>
      <div className="grid min-w-0 gap-1">
        <h3 className="font-medium">Benchmark metrics · {count(packet.snapshot.cases, "case")} × {count(packet.snapshot.repeats, "attempt")}</h3>
        <Measurements data={packet.snapshot} />
        <DataDetails label="All shareable fields and available checks" data={{ metrics: packet.snapshot, checks: packet.tools }} />
      </div>
      <div className="grid gap-1.5 border-t pt-3">
        <h3 className="font-medium tabular-nums">Up to {packet.limits.requests} model requests · {packet.limits.tools} local checks · {time(packet.limits.seconds)}</h3>
        <p>The agent can check {new Intl.ListFormat("en").format(Object.keys(packet.tools))} once each and share the results in follow-up requests. Total cost is unknown.</p>
        <p className="text-xs text-muted-foreground">Chat history and attachments stay out of the investigation. No new benchmark or project edits. The question and results are saved on this device.</p>
      </div>
    </>}
    <ProblemNote problem={preview.problem ?? action.problem} />
    {packet && <Approval key={packet.id} selection={task} label="Investigation" ready busy={action.going} back={close}
      description="Send this question and benchmark metrics in multiple requests to" action="Start investigation"
      send={() => action.run(async () => {
        const run = await call<Investigation>("start_agent_run", { ...args, id: packet.id, stamp: packet.stamp, approved: true })
        started(run)
      })} />}
  </>
}

function Progress({ scope, initial, close }: { scope: Scope; initial: Investigation; close: () => void }) {
  const args = { ...scope, id: initial.id }
  const action = useAction()
  const [deleting, confirm] = useState(false)
  const [stopped, setStopped] = useState<Investigation>()
  const status = useCall<Investigation>(!stopped && initial.state === "running" ? "agent_run_status" : null,
    args, run => run && run.state !== "running" ? undefined : 650)
  const run = stopped ?? status.data ?? initial
  const { state, limits, requests, steps, result } = run
  const running = state === "running"
  const title = result ? verdicts[result.verdict] : statuses[state]
  const summary = result?.summary ?? run.reason
  return <>
    <div className="grid gap-1">
      <p dir="auto" className="max-h-28 overflow-auto text-sm whitespace-pre-wrap">{run.question}</p>
      <p className="text-xs text-muted-foreground tabular-nums">
        {agentLabel(run.agent)}{run.model && " · " + run.model} · {moment(run.startedAt)} · {requests}/{limits.requests} model requests · {run.toolCalls}/{limits.tools} local checks
      </p>
    </div>
    <div role="status" className="grid gap-1">
      <h3 className="flex items-center gap-2 text-base font-semibold">
        {running && <Spinner />}{title}
      </h3>
      <p>{summary.startsWith(title + ". ") ? summary.slice(title.length + 2) : summary}</p>
      {result && <p className="text-xs text-muted-foreground">Verified by Yoomi against {result.evidence.join(", ")}</p>}
      {result?.nextStep && <p className="mt-1"><span className="font-medium">Suggested next step · Not run</span><br />{result.nextStep}</p>}
    </div>
    {run.corrections.map(item => <p key={item.request} className="text-xs text-warning">
      Request {item.request} · Yoomi rejected an earlier decision. {item.reason}
    </p>)}
    {steps.length > 0 && <ol aria-label="Investigation checks" className="grid min-w-0 divide-y border-y">
      {steps.map(step => <li key={step.id} className="grid min-w-0 gap-1 py-2.5">
        <h4 className="font-medium"><span className="text-muted-foreground">{step.id} · {toolLabels[step.tool] ?? step.tool} · Request {step.request} · </span><span>{step.purpose}</span></h4>
        <p>{step.summary}</p>
        <DataDetails label="View evidence" data={step.data} />
      </li>)}
    </ol>}
    <ProblemNote problem={action.problem ?? status.problem} />
    {running ? <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="text-xs text-muted-foreground">Closing this window keeps the investigation running.</p>
      <Button variant="secondary" loading={action.going} onClick={() => action.run(async () => {
        const response = await call<Investigation>("stop_agent_run", args)
        if (response.state !== "running") setStopped(response)
      })}>Stop investigation</Button>
    </div> : deleting ? <div className="flex flex-wrap items-center justify-end gap-2">
      <span className="mr-auto">Delete this local question and all its checks?</span>
      <Button variant="ghost" disabled={action.going} onClick={() => confirm(false)}>Cancel</Button>
      <Button variant="destructive" loading={action.going} onClick={() => action.run(async () => {
        await call("delete_agent_run", args)
        close()
      })}>Delete</Button>
    </div> : <div className="flex flex-wrap items-center justify-between gap-2">
      <Button variant="ghost" size="sm" className="text-muted-foreground" onClick={() => confirm(true)}><Trash2 />Delete investigation</Button>
      <Button variant="secondary" onClick={close}>Done</Button>
    </div>}
  </>
}

export function BenchmarkInvestigation({ source, project, task, question, disabled }: Props) {
  const scope = { run: source.run, project: project ?? undefined }
  const [view, show] = useState<"review" | Investigation>()
  const start = useAction()
  // A hidden Home pane must never retain an approved preview.
  useLayoutEffect(() => () => show(undefined), [])
  const latest = useCall<Investigation | null>("latest_agent_run", scope, run => !view && run?.state === "running" ? 1500 : undefined)
  const previous = latest.data
  const running = previous?.state === "running"
  function close() {
    show(undefined)
    latest.reload()
  }
  return <div className="flex flex-wrap items-center gap-2">
    <Button type="button" variant="outline" size="sm" disabled={disabled || start.going || running || Array.from(question).length > 1200}
      onClick={() => { start.clear(); show("review") }}><SearchCheck />Investigate</Button>
    {previous ? <Button type="button" variant="ghost" size="sm" disabled={disabled || start.going} onClick={() => show(previous)}>
      {running ? <Spinner /> : <History />}{running ? "View investigation" : "Latest investigation"}
    </Button> : <span className="text-xs text-muted-foreground">Check whether the candidate preserves correct answers and meets the benchmark goal.</span>}
    <ProblemNote problem={latest.problem ?? (!view ? start.problem : null)} />
    <Dialog open={!!view} onOpenChange={open => { if (!open) close() }}>
      {view && <DialogContent className="grid-cols-1 gap-4 p-4 text-xm leading-5 [overflow-wrap:anywhere] sm:max-w-xl sm:p-6">
        <DialogHeader>
          <DialogTitle>Benchmark investigation</DialogTitle>
          <DialogDescription>
            {source.run === "example" ? "Simulated" : "Saved"} · <a href={sourceLink(source)} className="text-action-ink underline-offset-4 hover:underline focus-ring">{source.label}</a>
          </DialogDescription>
        </DialogHeader>
        {view === "review" ?
          <Review task={task} question={question || "Is the candidate worth using without losing correct answers?"} scope={scope} close={close}
            action={start} started={run => { show(old => old === "review" ? run : old); latest.reload() }} />
          : <Progress initial={view} scope={scope} close={close} />}
      </DialogContent>}
    </Dialog>
  </div>
}
