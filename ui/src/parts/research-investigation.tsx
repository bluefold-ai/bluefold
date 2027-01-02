import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Spinner } from "@/components/ui/spinner"
import { investigationRouting } from "@/lib/agent-routing"
import { moment, time } from "@/lib/words"
import { Approval } from "./agent-approval"
import { AgentSession, SessionHistory, recipientChanged, recipientName, statuses, type Session, type SessionPreview, type SessionSummary } from "./agent-session"
import { AgentFields, agentLabel, type useTaskAgent } from "./agent-switcher"
import type { Answer, Passage } from "./research-compare"
import { locationLabel } from "./research-questions"
import { ProblemNote } from "./state"

const hint = "text-xs leading-5 text-muted-foreground"
export type ResearchSummary = SessionSummary
type Selection = { passages: (Passage & { work: string })[] }
type Preview = SessionPreview<Selection>
type Investigation = Session & {
  effort: string | null
  steps: { id: string; request: number; purpose: string; summary: string; data: Pick<Passage, "id" | "title" | "text"> }[]
  result: Pick<Answer, "findings" | "limitations" | "passages"> & { verdict: "supported" | "insufficient" } | null
}
type Props = {
  initial: "review" | "history"; task: ReturnType<typeof useTaskAgent>; runs: ReturnType<typeof useCall<ResearchSummary[]>>
  args: { topic: string; question_id?: string | null; refs: string[]; excerpt_ids: string[] }
  close: () => void; children: (answer: Answer) => ReactNode
}

function Passages({ snapshot }: { snapshot: Selection }) {
  return <ul className="grid min-w-0 divide-y">
    {snapshot.passages.map(p => <li key={p.id} className="grid min-w-0 gap-1 py-2">
      <h4 className="font-medium">{p.id} · {p.title}</h4>
      <p className={hint}>{p.work} · {locationLabel(p.excerpt)}{p.saved && " · Saved excerpt"}</p>
      <blockquote className="whitespace-pre-wrap">{p.text}</blockquote>
    </li>)}
  </ul>
}

function Review({ args, task, close, started }: Pick<Props, "args" | "task" | "close"> & { started: (run: Investigation) => void }) {
  const action = useAction()
  const { active, selected } = task
  const request = { ...args, agent: active?.agent, model: active?.model, effort: active?.effort, account: selected?.profile?.id }
  const preview = useCall<Preview>(active ? "preview_research_run" : null, request)
  const packet = preview.data
  const changed = packet && recipientChanged(packet.recipient, selected)
  return <>
    <div className="grid min-w-0 gap-1">
      <p dir="auto" className="text-sm whitespace-pre-wrap">{args.topic}</p>
      <AgentFields task={task} label="Research" disabled={action.going} />
    </div>
    {!packet && !preview.problem && (active || task.looking ? <Spinner /> : <p>Choose an agent to review what it can see.</p>)}
    {changed && <p role="alert">The recipient changed. Refresh the agent list and review this request again.</p>}
    {packet && !changed && <>
      <div className="grid gap-1.5 border-y py-3">
        <h3 className="font-medium tabular-nums">Up to {packet.limits.requests} model requests · {packet.limits.tools} passage reads · {time(packet.limits.seconds)}</h3>
        <p className="font-medium">{recipientName(packet.recipient)}</p>
        <p>The first request shares your question, passage IDs, titles and anonymous work IDs. The agent can open one new passage per request. Follow-ups can include all text it has read. Total cost is unknown.</p>
        <p className={hint}>The agent must read at least two different works from this list to conclude. Yoomi excludes private notes from these requests. Yoomi saves your question, evidence and results locally.</p>
      </div>
      <Passages snapshot={packet.snapshot} />
    </>}
    <ProblemNote problem={preview.problem ?? action.problem}>
      <Button size="xs" variant="outline" onClick={() => { action.clear(); preview.reload() }}>Refresh preview</Button>
    </ProblemNote>
    {packet && !changed && <Approval key={packet.id} selection={task} label="Investigation" ready busy={action.going} back={close}
      description="Share this question and the selected passages in multiple requests with" action="Start investigation"
      send={() => action.run(async () => {
        const run = await call<Investigation>("start_research_run", {
          ...request, ...investigationRouting(active?.routingTask, request.account), id: packet.id, stamp: packet.stamp, approved: true,
        })
        started(run)
      })} />}
  </>
}

function Progress({ run, children }: Pick<Props, "children"> & { run: Investigation }) {
  const { id, state, limits, result } = run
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
      {view === "history" ? <SessionHistory runs={runs} open={id => show({ id })} />
        : view === "review" ? <Review task={task} args={args} close={close} started={run => { show({ id: run.id, run }); runs.reload() }} />
        : <AgentSession<Investigation, Selection> args={{ run: "research", id: view.id }} initial={view.run}
            close={close} reload={runs.reload} snapshot={Passages} deletePrompt="Delete this investigation and its local copies of the passages?">
            {run => <Progress run={run}>{children}</Progress>}
          </AgentSession>}
    </DialogContent>
  </Dialog>
}
