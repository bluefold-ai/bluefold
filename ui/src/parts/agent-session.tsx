import { useEffect, useState, type ComponentType, type ReactNode } from "react"
import { Trash2 } from "lucide-react"
import { call, useAction, useCall, type Agent } from "@/api"
import { Button } from "@/components/ui/button"
import { Spinner } from "@/components/ui/spinner"
import { count, moment, time } from "@/lib/words"
import { agentLabel } from "./agent-switcher"
import { ProblemNote } from "./state"

const hint = "text-xs leading-5 text-muted-foreground"
export const statuses = { running: "Investigating", done: "Investigation complete", failed: "Investigation failed", cancelled: "Investigation stopped", interrupted: "Investigation interrupted" }
export type SessionSummary = { id: string; question: string; agent: string; startedAt: string; state: keyof typeof statuses }
type Limits = { requests: number; tools: number; seconds: number }
type Scope = { id: string; run: string; project?: string }
type Recipient = { name: string; kind: "program" | "server"; origin: string | null; model: string | null; profile: string | null }
export type SessionPreview<S> = { id: string; stamp: string; recipient: Recipient; snapshot: S; tools: Record<string, string>; limits: Limits }
type ResumePreview<S> = SessionPreview<S> & {
  question: string; remaining: Limits; attempt: number; uncertain: boolean
}
export type Session = SessionSummary & {
  model: string | null; limits: Limits; requests: number; toolCalls: number; reason: string; attempt?: number; canResume?: boolean
  corrections: { request: number; reason: string }[]
  events?: { seq: number; kind: string; request: number; tool?: string }[]
}
type Snapshot<S> = ComponentType<Pick<SessionPreview<S>, "snapshot" | "tools">>
type Props<R extends Session, S> = {
  args: Scope; initial?: R; close: () => void; reload: () => void; snapshot: Snapshot<S>
  children: (run: R) => ReactNode; deletePrompt: string
}

export function SessionHistory({ runs, open }: { runs: ReturnType<typeof useCall<SessionSummary[]>>; open: (id: string) => void }) {
  return <>
    <ProblemNote problem={runs.problem}>
      <Button size="xs" variant="outline" onClick={runs.reload}>Refresh history</Button>
    </ProblemNote>
    {!runs.data && !runs.problem && <Spinner />}
    {runs.data?.length === 0 && <p className={hint}>No investigations saved yet.</p>}
    {runs.data?.map(row => <button type="button" key={row.id} className="grid min-w-0 gap-1 border-t pt-3 text-left focus-ring"
      onClick={() => open(row.id)}>
      <span className="font-medium">{row.question}</span>
      <span className={hint}>{statuses[row.state]} · {moment(row.startedAt)} · {agentLabel(row.agent)}</span>
    </button>)}
  </>
}

export function recipientName(recipient: Recipient) {
  return [recipient.name, recipient.origin ?? "Agent program", recipient.profile, recipient.model].filter(Boolean).join(" · ")
}

export function recipientChanged(recipient: Recipient, selected: Agent | undefined) {
  return !recipient || recipient.kind !== selected?.kind || recipient.name !== selected.name ||
    recipient.profile !== (selected.profile?.name ?? null)
}

function ResumeConsent<S>({ packet, snapshot: Snapshot, research, busy, send }: {
  packet: ResumePreview<S>; snapshot: Snapshot<S>; research: boolean; busy: boolean; send: () => void
}) {
  const { remaining, recipient, uncertain } = packet
  const [approved, approve] = useState(false)
  const [expires] = useState(() => Date.now() + remaining.seconds * 1000)
  const [seconds, setSeconds] = useState(remaining.seconds)
  useEffect(() => {
    const timer = setInterval(() => {
      const left = Math.max(0, Math.ceil((expires - Date.now()) / 1000))
      setSeconds(left)
      if (!left) clearInterval(timer)
    }, 1000)
    return () => clearInterval(timer)
  }, [expires])
  return <>
    <div className="grid min-w-0 gap-1">
      <h3 className="text-base font-semibold">Resume investigation · Attempt {packet.attempt + 1}</h3>
      <p dir="auto" className="whitespace-pre-wrap">{packet.question}</p>
      <p className="font-medium">{recipientName(recipient)}</p>
    </div>
    <div className="grid min-w-0 gap-1.5 border-y py-3">
      <p className="font-medium tabular-nums">Remaining · {count(remaining.requests, "model request")} · {count(remaining.tools, research ? "passage read" : "local check")} · {seconds} s</p>
      <p>The original {time(packet.limits.seconds)} limit still applies. Follow-up requests can include saved evidence and new read-only checks. Total cost is unknown.</p>
      {uncertain && <p role="alert" className="text-warning">The last request or check may have completed. It already counts against your limits and may be billed. Resuming will not restore that allowance.</p>}
    </div>
    <Snapshot snapshot={packet.snapshot} tools={packet.tools} />
    {seconds <= 0 ? <p role="alert">The time limit has expired. You can still review the saved evidence.</p> :
      <label className="flex items-start gap-2">
        <input type="checkbox" className="mt-1 shrink-0" checked={approved} disabled={busy} onChange={e => approve(e.target.checked)} />
        <span>Resume this investigation and share this question and evidence with {recipient.name} in further requests. My provider may charge for this.</span>
      </label>}
    <Button className="justify-self-end" disabled={!approved || !seconds || busy} loading={busy}
      onClick={() => { if (approved && !busy && expires > Date.now()) { approve(false); send() } }}>Resume investigation</Button>
  </>
}

function Resume<R extends Session, S>({ args, snapshot, resumed, back, retry }: {
  args: Scope; snapshot: Snapshot<S>; resumed: (run: R) => void; back: () => void; retry: () => void
}) {
  const preview = useCall<ResumePreview<S>>("preview_agent_resume", args)
  const action = useAction()
  const packet = preview.data
  return <>
    <Button size="sm" className="justify-self-start" variant="ghost" autoFocus disabled={action.going} onClick={back}>Back to investigation</Button>
    {!packet && !preview.problem && <Spinner />}
    <ProblemNote problem={preview.problem ?? action.problem}>
      <Button size="xs" variant="outline" onClick={retry}>Refresh preview</Button>
    </ProblemNote>
    {packet && !action.problem && <ResumeConsent key={packet.stamp} packet={packet} snapshot={snapshot} research={args.run === "research"}
      busy={action.going} send={() => action.run(async () => {
        resumed(await call<R>("resume_agent_run", { ...args, stamp: packet.stamp, approved: true }))
      })} />}
  </>
}

function Progress<R extends Session>({ args, initial, close, children, deletePrompt, review }: {
  args: Scope; initial?: R; close: () => void; children: (run: R) => ReactNode; deletePrompt: string; review: () => void
}) {
  const action = useAction()
  const [deleting, confirm] = useState(false)
  const [stopped, setStopped] = useState<R>()
  const status = useCall<R>(!stopped && (!initial || initial.state === "running") ? "agent_run_status" : null,
    args, row => row?.state === "running" ? 650 : undefined)
  const run = stopped ?? status.data ?? initial
  const statusError = <ProblemNote problem={status.problem}>
    <Button size="xs" variant="outline" onClick={status.reload}>Refresh status</Button>
  </ProblemNote>
  if (!run) return status.problem ? statusError : <Spinner />
  return <>
    {children(run)}
    {!!run.events?.length && <details className={hint}>
      <summary className="w-fit cursor-pointer focus-ring">Run activity</summary>
      <ol>{run.events.map(event => <li key={event.seq}>Request {event.request} · {event.kind.replaceAll("_", " ")}{event.tool && " · " + event.tool.replaceAll("_", " ")}</li>)}</ol>
    </details>}
    {statusError}
    <ProblemNote problem={action.problem} />
    {run.state === "running" ? <div className="flex flex-wrap items-center justify-between gap-2">
      <p className={hint}>Closing this window keeps the investigation running.</p>
      <Button variant="secondary" loading={action.going} onClick={() => action.run(async () => {
        const response = await call<R>("stop_agent_run", args)
        if (response.state !== "running") setStopped(response)
      })}>Stop investigation</Button>
    </div> : deleting ? <div className="flex flex-wrap items-center justify-end gap-2">
      <span className="mr-auto">{deletePrompt}</span>
      <Button variant="ghost" disabled={action.going} onClick={() => confirm(false)}>Cancel</Button>
      <Button variant="destructive" loading={action.going} onClick={() => action.run(async () => {
        await call("delete_agent_run", args)
        close()
      })}>Delete</Button>
    </div> : <div className="flex flex-wrap items-center justify-end gap-2">
      <Button variant="ghost" size="sm" className="mr-auto text-muted-foreground" onClick={() => confirm(true)}><Trash2 />Delete investigation</Button>
      <Button variant="secondary" onClick={close}>Done</Button>
      {run.state === "interrupted" && run.canResume && <Button onClick={review}>Review resume</Button>}
    </div>}
  </>
}

export function AgentSession<R extends Session, S>(props: Props<R, S>) {
  const [initial, setInitial] = useState(props.initial)
  const [preview, setPreview] = useState(0)
  // A resume never inherits either consent or a status poll from the previous attempt.
  if (preview) return <Resume<R, S> key={preview} args={props.args} snapshot={props.snapshot}
    back={() => { setInitial(undefined); setPreview(0) }} retry={() => setPreview(preview + 1)}
    resumed={run => { setInitial(run); setPreview(0); props.reload() }} />
  return <Progress {...props} initial={initial} review={() => setPreview(1)} />
}
