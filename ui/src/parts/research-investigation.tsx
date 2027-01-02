import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Spinner } from "@/components/ui/spinner"
import { moment, time } from "@/lib/words"
import { Approval } from "./agent-approval"
import { AgentFields, agentLabel, type useTaskAgent } from "./agent-switcher"
import type { Answer, Passage } from "./research-compare"
import { locationLabel } from "./research-questions"
import { ProblemNote } from "./state"

const hint = "text-xs leading-5 text-muted-foreground"
const statuses = { running: "Investigating", done: "Investigation complete", failed: "Investigation failed", cancelled: "Investigation stopped", interrupted: "Investigation interrupted" }
export type ResearchSummary = { id: string; question: string; agent: string; startedAt: string; state: keyof typeof statuses }
type Limits = { requests: number; tools: number; seconds: number }
type Recipient = { name: string; kind: "program" | "server"; origin: string | null; model: string | null; profile: string | null }
type Preview = { recipient: Recipient; id: string; stamp: string; limits: Limits; snapshot: { passages: (Passage & { work: string })[] }; tools: Record<string, string> }
type Investigation = ResearchSummary & {
  model: string | null; effort: string | null; limits: Limits; requests: number; toolCalls: number; reason: string
  corrections: { request: number; reason: string }[]
  steps: { id: string; request: number; purpose: string; summary: string; data: Pick<Passage, "id" | "title" | "text"> }[]
  events?: { seq: number; kind: string; request: number; tool?: string }[]
  result: Pick<Answer, "findings" | "limitations" | "passages"> & { verdict: "supported" | "insufficient" } | null
}
type Props = {
  initial: "review" | "history"; task: ReturnType<typeof useTaskAgent>; runs: ReturnType<typeof useCall<ResearchSummary[]>>
  args: { topic: string; question_id?: string | null; refs: string[]; excerpt_ids: string[] }
  close: () => void; children: (answer: Answer) => ReactNode
}

function Review({ args, task, close, started }: Pick<Props, "args" | "task" | "close"> & { started: (run: Investigation) => void }) {
  const action = useAction()
  const { active, selected } = task
  const request = { ...args, agent: active?.agent, model: active?.model, effort: active?.effort, account: selected?.profile?.id }
  const preview = useCall<Preview>(active ? "preview_research_run" : null, request)
  const packet = preview.data
  const recipient = packet?.recipient
  const changed = recipient && (recipient.kind !== selected?.kind || recipient.name !== selected.name ||
    recipient.profile !== (selected.profile?.name ?? null))
  return <>
    <div className="grid min-w-0 gap-1">
      <p dir="auto" className="text-sm whitespace-pre-wrap">{args.topic}</p>
      <AgentFields task={task} label="Investigation" disabled={action.going} />
    </div>
    {!packet && !preview.problem && (active || task.looking ? <Spinner /> : <p>Choose an agent to review what it can see.</p>)}
    {changed && <p role="alert">The recipient changed. Refresh the agent list and review this request again.</p>}
    {packet && !changed && <>
      <div className="grid gap-1.5 border-y py-3">
        <h3 className="font-medium tabular-nums">Up to {packet.limits.requests} model requests · {packet.limits.tools} passage reads · {time(packet.limits.seconds)}</h3>
        <p className="font-medium">{[packet.recipient.name, packet.recipient.origin ?? "Agent program", packet.recipient.profile, packet.recipient.model].filter(Boolean).join(" · ")}</p>
        <p>The first request shares your question, passage IDs, titles and anonymous work IDs. The agent can open one new passage per request. Follow-ups can include all text it has read. Total cost is unknown.</p>
        <p className={hint}>The agent must read at least two different works from this list to conclude. Yoomi excludes private notes from these requests. Yoomi saves your question, evidence and results locally.</p>
      </div>
      <ul className="grid min-w-0 divide-y">
        {packet.snapshot.passages.map(p => <li key={p.id} className="grid min-w-0 gap-1 py-2">
          <h4 className="font-medium">{p.id} · {p.title}</h4>
          <p className={hint}>{p.work} · {locationLabel(p.excerpt)}{p.saved && " · Saved excerpt"}</p>
          <blockquote className="whitespace-pre-wrap">{p.text}</blockquote>
        </li>)}
      </ul>
    </>}
    <ProblemNote problem={preview.problem ?? action.problem}>
      <Button size="xs" variant="outline" onClick={() => { action.clear(); preview.reload() }}>Refresh preview</Button>
    </ProblemNote>
    {packet && !changed && <Approval key={packet.id} selection={task} label="Investigation" ready busy={action.going} back={close}
      description="Share this question and the selected passages in multiple requests with" action="Start investigation"
      send={() => action.run(async () => {
        const run = await call<Investigation>("start_research_run", { ...request, id: packet.id, stamp: packet.stamp, approved: true })
        started(run)
      })} />}
  </>
}

function Progress({ id, initial, close, children }: Pick<Props, "close" | "children"> & { id: string; initial?: Investigation }) {
  const action = useAction()
  const [deleting, confirm] = useState(false)
  const [stopped, setStopped] = useState<Investigation>()
  const args = { run: "research", id }
  const status = useCall<Investigation>(!stopped && (!initial || initial.state === "running") ? "agent_run_status" : null,
    args, row => row?.state === "running" ? 650 : undefined)
  const run = stopped ?? status.data ?? initial
  const statusError = <ProblemNote problem={status.problem}>
    <Button size="xs" variant="outline" onClick={status.reload}>Refresh status</Button>
  </ProblemNote>
  if (!run) return status.problem ? statusError : <Spinner />
  const { state, limits, result } = run
  const running = state === "running"
  const title = result?.verdict === "insufficient" ? "Insufficient evidence" : statuses[state]
  return <>
    <div role="status" className="grid gap-1">
      <h3 className="flex items-center gap-2 text-base font-semibold">{running && <Spinner />}{title}</h3>
      <p className={hint}>{run.requests}/{limits.requests} model requests · {run.toolCalls}/{limits.tools} passage reads · {time(limits.seconds)} limit</p>
      {!result && <>
        <p dir="auto" className="text-sm whitespace-pre-wrap">{run.question}</p>
        <p className={hint}>{agentLabel(run.agent)}{run.model && " · " + run.model} · {moment(run.startedAt)}</p>
        <p>{run.reason.startsWith(title + ". ") ? run.reason.slice(title.length + 2) : run.reason}</p>
      </>}
    </div>
    {running && <div className="flex flex-wrap items-center justify-between gap-2">
      <p className={hint}>Closing this window keeps the investigation running.</p>
      <Button variant="secondary" loading={action.going} onClick={() => action.run(async () => {
        const response = await call<Investigation>("stop_agent_run", args)
        if (response.state !== "running") setStopped(response)
      })}>Stop investigation</Button>
    </div>}
    {result && children({ ...result, id, topic: run.question, createdAt: run.startedAt, agent: run.agent, model: run.model, effort: run.effort })}
    {run.corrections.map(item => <p key={item.request} className="text-xs text-warning">
      Request {item.request} · Yoomi rejected an earlier decision. {item.reason}
    </p>)}
    {!!run.steps.length && <ol aria-label="Investigation checks" className="grid min-w-0 divide-y border-y">
      {run.steps.map(step => <li key={step.id} className="grid min-w-0 gap-1 py-2.5">
        <h4 className="font-medium"><span className="text-muted-foreground">{step.id} · Request {step.request} · </span>{step.purpose}</h4>
        <p>{step.summary}</p>
        <details><summary className="w-fit cursor-pointer focus-ring">View evidence · {step.data.id}</summary>
          <p className="mt-2 font-medium">{step.data.title}</p>
          <blockquote className="whitespace-pre-wrap">{step.data.text}</blockquote>
        </details>
      </li>)}
    </ol>}
    {!!run.events?.length && <details className={hint}>
      <summary className="w-fit cursor-pointer focus-ring">Run activity</summary>
      <ol>{run.events.map(event => <li key={event.seq}>Request {event.request} · {event.kind.replaceAll("_", " ")}{event.tool && " · " + event.tool.replaceAll("_", " ")}</li>)}</ol>
    </details>}
    {statusError}
    <ProblemNote problem={action.problem} />
    {!running && (deleting ? <div className="flex flex-wrap items-center justify-end gap-2">
      <span className="mr-auto">Delete this investigation and its local copies of the passages?</span>
      <Button variant="ghost" disabled={action.going} onClick={() => confirm(false)}>Cancel</Button>
      <Button variant="destructive" loading={action.going} onClick={() => action.run(async () => {
        await call("delete_agent_run", args)
        close()
      })}>Delete</Button>
    </div> : <div className="flex flex-wrap items-center justify-between gap-2">
      <Button variant="ghost" size="sm" className="text-muted-foreground" onClick={() => confirm(true)}><Trash2 />Delete investigation</Button>
      <Button variant="secondary" onClick={close}>Done</Button>
    </div>)}
  </>
}

export function ResearchInvestigation({ initial, task, args, runs, close, children }: Props) {
  const [view, show] = useState<Props["initial"] | { id: string; run?: Investigation }>(initial)
  const panel = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (typeof view !== "string" && panel.current) {
      panel.current.scrollTop = 0
      panel.current.focus()
    }
  }, [view])
  return <Dialog open onOpenChange={open => { if (!open) close() }}>
    <DialogContent ref={panel} className="grid-cols-1 gap-4 p-4 text-xm leading-5 [overflow-wrap:anywhere] sm:max-w-xl sm:p-6">
      <DialogHeader>
        <DialogTitle>{view === "history" ? "Research investigations" : "Research investigation"}</DialogTitle>
        <DialogDescription>{view === "history" ? "All investigations saved on this device." : view === "review" ? "Review what the agent can read. Nothing sent yet." : "Selected passages · Saved on this device"}</DialogDescription>
      </DialogHeader>
      {view === "history" ? <>
        <ProblemNote problem={runs.problem}>
          <Button size="xs" variant="outline" onClick={runs.reload}>Refresh history</Button>
        </ProblemNote>
        {!runs.data && !runs.problem && <Spinner />}
        {runs.data?.length === 0 && <p className={hint}>No investigations saved yet.</p>}
        {runs.data?.map(row => <button type="button" key={row.id} className="grid gap-1 border-t pt-3 text-left focus-ring"
          onClick={() => show({ id: row.id })}>
          <span className="font-medium">{row.question}</span>
          <span className={hint}>{statuses[row.state]} · {moment(row.startedAt)} · {agentLabel(row.agent)}</span>
        </button>)}
      </> : view === "review" ? <Review task={task} args={args} close={close} started={run => { show({ id: run.id, run }); runs.reload() }} />
        : <Progress id={view.id} initial={view.run} close={close}>{children}</Progress>}
    </DialogContent>
  </Dialog>
}
