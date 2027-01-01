import { useLayoutEffect, useRef, useState } from "react"
import { ArrowDown, ArrowUp, Bot, Check, CornerDownRight, GitCompareArrows, ListPlus, Pause, Play, Square } from "lucide-react"
import { call, Problem, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Textarea } from "@/components/ui/textarea"
import type { TeamEvent, TeamPreview, TurnActivity, Worker } from "@/lib/team"
import { cn } from "@/lib/utils"
import { elapsed, secondsSince } from "@/lib/team-activity"
import { ActivityLog, PendingInstruction, PinnedActivity, TurnStatus } from "./team-activity"
import { MessageQueue, type QueueChange } from "./team-queue"
import { ProblemNote } from "@/parts/state"
import { identity, provider, Review, selectStyle, Sources, type TaskProps, working } from "@/parts/team-common"

type TranscriptActions = { disconnected: boolean; restore?: (text: string) => void }

function Event({ event, agent, files, workerAt, disconnected, restore }: TranscriptActions & {
  event: TeamEvent; agent: string; files: string[]; workerAt?: string
}) {
  if (event.type === "activity") return <ActivityLog key={event.endedAt ?? "live"} entry={event} files={files}
    workerAt={workerAt} disconnected={disconnected}/>
  const { type, text } = event
  const lag = secondsSince(event.requestedAt, event.at)
  if (event.unconfirmed) {
    const [notice, ...lines] = text.split("\n")
    const message = lines.join("\n")
    return <div className="ml-auto max-w-[90%] text-xs text-muted-foreground">
      <p className="flex items-center justify-end gap-1 text-warning">{notice}
        <CopyButton size="icon-xs" label="Copy unconfirmed instruction" value={message}/>
      </p>
      <p className="text-right whitespace-pre-wrap">{message}</p>
      {message && <div className="mt-1 flex justify-end">
        <Button size="xs" variant="outline" disabled={!restore} onClick={() => restore?.(message)}
          title={restore ? "Put this instruction in the composer without sending" : "Keep or clear your current draft first"}>
          Restore to draft
        </Button>
      </div>}
    </div>
  }
  if (type === "user" || type === "steer") return <div className="ml-auto w-fit max-w-[90%] rounded-xl bg-selection px-3 py-2 text-selection-foreground">
    {type === "steer" && <div className="mb-1 flex items-center gap-1 text-xs font-medium"><CornerDownRight className="size-3.5" />Steer
      <Check className="ml-1 size-3.5"/>Confirmed{lag != null && " in " + (lag ? elapsed(lag) : "<1s")}</div>}
    <p className="whitespace-pre-wrap">{text}</p>
  </div>
  if (type === "agent") return <div>
    <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
      <Bot className="size-4" />{agent}<CopyButton size="icon-xs" label="Copy response" value={text} />
    </div>
    <p className="whitespace-pre-wrap">{text}</p>
  </div>
  if (type === "experiment") return <details className="text-xs text-muted-foreground">
    <summary className="cursor-pointer rounded-sm focus-ring">{text.split("\n")[0]}</summary>
    <p className="mt-1">{text.split("\n")[1]}</p>
  </details>
  if (type === "command") return <code className="block text-xs whitespace-pre-wrap">$ {text}</code>
  return <p className={cn("text-xs whitespace-pre-wrap text-muted-foreground", type === "error" && "text-destructive")}>{text}</p>
}

type Controls = { changes: () => void; disconnected: boolean }

function Transcript({ worker, files, changes, disconnected, restore }: TranscriptActions & { worker: Worker; files: string[]; changes: () => void }) {
  const log = useRef<HTMLDivElement>(null)
  const follow = useRef(true)
  const [away, setAway] = useState(false)
  const [above, setAbove] = useState(false)
  const current = worker.events.find((e): e is TurnActivity => e.type === "activity" && !e.endedAt)
  const agent = provider[worker.agent]
  function track() {
    const el = log.current
    if (!el?.clientHeight) return
    follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48
    setAway(!follow.current)
  }
  function latest() {
    follow.current = true
    if (log.current) log.current.scrollTop = log.current.scrollHeight
    setAway(false)
  }
  function showActivity() {
    follow.current = false
    log.current?.querySelector("[data-activity-clock]")?.scrollIntoView({ block: "center" })
  }
  useLayoutEffect(() => {
    const el = log.current!
    const clock = el.querySelector("[data-activity-clock]")
    if (!clock) return
    const observer = new IntersectionObserver(([entry]) => {
      setAbove(!entry.isIntersecting && entry.boundingClientRect.bottom <= (entry.rootBounds?.top ?? 0))
    }, { root: el })
    observer.observe(clock)
    return () => observer.disconnect()
  }, [current?.at, disconnected, worker.state])
  useLayoutEffect(() => {
    const el = log.current!
    const resize = () => {
      if (follow.current) el.scrollTop = el.scrollHeight
      else track()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    observer.observe(el.firstElementChild!)
    resize()
    return () => observer.disconnect()
  }, [])
  return <div className="relative flex min-h-20 flex-1 flex-col">
    <div ref={log} role="log" aria-label="Task activity" className="flex-1 overflow-auto [overflow-wrap:anywhere]"
      onScroll={track}
      onClickCapture={e => {
        if (!(e.target instanceof Element) || !e.target.closest("summary,button[aria-expanded]")) return
        // Let a manually expanded step stay in view as its contents grow.
        follow.current = false
        requestAnimationFrame(track)
      }}>
      <div className="space-y-4 px-5 py-4 text-sm leading-relaxed">
        {worker.events.map((event, i) => i === worker.events.length - 1 && event.type === "system" &&
          event.text === "Review changes" && worker.changed.length && !worker.applied ?
          <Button key={i} size="sm" variant="outline" onClick={changes}>
            <GitCompareArrows/>Review changes · {worker.changed.length} {worker.changed.length === 1 ? "file" : "files"}
          </Button> : <Event key={event.at + i} event={event} agent={agent} files={files}
            workerAt={worker.workerAt} disconnected={disconnected} restore={restore}/>)}
        {worker.stream && <div>
          <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
            <Bot className="size-4"/>{agent} · {worker.pending.length ? "Earlier draft" : "Draft"}
          </div>
          <p className="whitespace-pre-wrap">{worker.stream}</p>
        </div>}
        {!disconnected && working(worker) && (!current || worker.state !== "running") && <TurnStatus worker={worker}/>}
        {worker.pending.map((text, i) => <PendingInstruction key={i} text={text} worker={worker} disconnected={disconnected}/>)}
      </div>
    </div>
    {above && current && !disconnected && worker.state === "running" && <PinnedActivity entry={current} jump={showActivity}/>}
    {away && <Button size="xs" variant="outline" className="absolute bottom-2 left-1/2 -translate-x-1/2 bg-background shadow-sm"
      onClick={latest}><ArrowDown/>Jump to latest</Button>}
  </div>
}

type Turn = { action: "send" | "resume"; preview: TeamPreview; fromWorker?: string; text?: string }

export function Conversation({ project, team, worker, refresh, changes, disconnected }: TaskProps & Controls) {
  const input = useRef<HTMLTextAreaElement>(null)
  const [draft, setDraft] = useState("")
  const [from, setFrom] = useState("")
  const [turn, setTurn] = useState<Turn>()
  const [submitted, setSubmitted] = useState<string>()
  const action = useAction()
  const params = { project, id: team.id, worker: worker.id }
  const running = worker.state === "running" || worker.state === "waiting"
  const changing = worker.state === "pausing" || worker.state === "stopping"
  const busy = disconnected || action.going || (!!submitted && submitted === worker.inboxStamp)
  const blocked = busy || changing || !!worker.terminal?.running || worker.applied
  const results = team.workers.filter(w => w.id !== worker.id && w.state === "done" && !w.terminal?.running)
  const fromWorker = results.find(w => w.id === from)?.id
  const name = identity(worker, worker.accountName)
  const canResume = ["paused", "failed", "stopped"].includes(worker.state)
  const canSend = draft.trim() && !blocked
  function restore(text: string) {
    setDraft(current => current || text)
    input.current?.focus()
  }
  function control(request: QueueChange | { action: "queue" | "steer" | "pause" | "stop" }, done?: () => void) {
    const send = request.action === "queue" || request.action === "steer"
    void action.run(async () => {
      try {
        await call("team_control", { ...params, ...request, stamp: worker.inboxStamp, ...(send && { text: draft.trim(), approved: true }) })
        if (send) setDraft(current => current === draft ? "" : current)
        if (request.action !== "pause" && request.action !== "stop") setSubmitted(worker.inboxStamp)
        done?.()
      } catch (error) {
        if (error instanceof Problem && error.code === "gone") {
          throw new Problem("Could not confirm the change. Check the conversation and queue before trying again.", "interrupted", null, null)
        }
        throw error
      } finally {
        // Always read back authoritative state, including after a stale click or lost response.
        refresh()
      }
    })
  }
  function review(command: "send" | "resume") {
    void action.run(async () => {
      const context = command === "send" ? { fromWorker } : {}
      const preview = await call<Turn["preview"]>("team_context", { ...params, ...context })
      setTurn({ action: command, ...context, preview, text: command === "send" ? draft.trim() : undefined })
    })
  }
  return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="flex flex-wrap items-center gap-1.5 border-b px-4 py-2">
      <details className="min-w-24 flex-1 text-xs">
        <summary className="cursor-pointer truncate text-muted-foreground focus-ring" title={name}>{name} · {worker.edit ? "Can edit" : "Read only"}</summary>
        <p className="max-h-32 overflow-auto pt-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{worker.instruction}</p>
      </details>
      {running && <>
        <Button variant="ghost" size="sm" disabled={busy} title="Interrupt the current request. Resume with a new request."
          onClick={() => control({ action: "pause" })}><Pause />Pause</Button>
        <Button variant="ghost" size="sm" disabled={busy} onClick={() => control({ action: "stop" })}
          title={worker.queue.length ? "Stop this task and clear its queue" : "Stop this task"}>
          <Square />{worker.queue.length ? "Stop & clear queue" : "Stop"}
        </Button>
      </>}
      {canResume && !worker.applied && <Button variant="outline" size="sm" disabled={blocked}
        onClick={() => review("resume")}><Play />Resume</Button>}
    </div>
    <Transcript worker={worker} files={team.files} changes={changes} disconnected={disconnected}
      restore={draft || worker.applied || action.going ? undefined : restore}/>
    <div className="grid shrink-0 grid-cols-1 gap-2 px-4 pb-4">
      <MessageQueue worker={worker} blocked={busy || changing} change={control}/>
      <ProblemNote problem={action.problem} className="max-h-32 overflow-auto" />
      {worker.applied ? <p className="text-xs text-muted-foreground">Changes applied. Undo in Changes to continue this task.</p>
        : <div className="rounded-xl border border-input bg-field-surface focus-within:border-input-focus">
          <Textarea ref={input} aria-label="Follow-up" placeholder={running ? "Adjust this task or queue the next step…" : "Ask for a follow-up…"}
            value={draft} maxLength={4000} disabled={action.going} onChange={e => setDraft(e.target.value)}
            className="max-h-[20dvh] min-h-16 resize-none rounded-xl border-0 bg-transparent focus-visible:ring-0"
            onKeyDown={e => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.nativeEvent.isComposing && canSend && !running) {
                e.preventDefault()
                review("send")
              }
            }} />
          <div className="flex flex-wrap items-center justify-end gap-2 px-2 pb-2">
            {running ? <>
              <span className="mr-auto min-w-32 flex-1 text-xs text-muted-foreground">
                {worker.pending.length ? "Steer pending. Queue adds a separate turn." :
                  worker.canSteer ? "Steer now or queue another turn." : "Queue a new turn after this one."}
              </span>
              <Button size="sm" variant="outline" disabled={!canSend} onClick={() => control({ action: "queue" })}><ListPlus />Queue</Button>
              <Button size="sm" title={worker.canSteer ? "Send to the current turn" : "Live steering is unavailable right now"}
                disabled={!canSend || !worker.canSteer} onClick={() => control({ action: "steer" })}><CornerDownRight />Steer</Button>
            </> : <>
              {results.length > 0 && <div className="mr-auto min-w-36 flex-1">
                <select className={selectStyle} aria-label="Include teammate results" disabled={blocked} value={fromWorker || ""} onChange={e => setFrom(e.target.value)}>
                  <option value="">Include teammate results…</option>
                  {results.map(w => <option key={w.id} value={w.id}>{w.role} · {provider[w.agent]}</option>)}
                </select>
              </div>}
              <Button size="sm" disabled={!canSend} onClick={() => review("send")}>Send<ArrowUp /></Button>
            </>}
          </div>
        </div>}
      {worker.terminal?.running && <p className="text-xs text-muted-foreground">Wait for the command to finish or stop it in {worker.terminal.loop ? "Optimize" : "Terminal"}.</p>}
    </div>
    {turn && <Review title={turn.action === "send" ? "Review follow-up" : "Resume this task?"}
      description={name + " will receive the task context, previous turns and files shown below. This starts a new request and may incur charges."}
      confirm={turn.action === "send" ? "Send follow-up" : "Resume task"} cancel={() => setTurn(undefined)}
      submit={async () => {
        await call("team_control", { ...params, action: turn.action, text: turn.text, fromWorker: turn.fromWorker, stamp: turn.preview.stamp, approved: true })
        if (turn.action === "send") { setDraft(""); setFrom("") }
        setTurn(undefined)
        refresh()
      }}>
      {turn.text && <p className="whitespace-pre-wrap">{turn.text}</p>}
      {!!turn.preview.history?.length && <details>
        <summary className="cursor-pointer font-medium focus-ring">Recent messages · {turn.preview.history.length}</summary>
        {turn.preview.history.map((item, index) => <p key={index} className="mt-2 whitespace-pre-wrap">
          <strong>{item.type === "agent" ? provider[worker.agent] : item.type === "experiment" ? "Yoomi" : "You"}</strong> · {item.text}
        </p>)}
      </details>}
      {!!turn.preview.queue?.length && <div>
        <p className="font-medium">Queued after a successful reply</p>
        <ol className="list-decimal pl-5">{turn.preview.queue.map((text, i) =>
          <li key={i} className="whitespace-pre-wrap">{text}</li>)}</ol>
      </div>}
      {turn.preview.handoff && <div>
        <p className="mb-1 font-medium">Teammate report and changes</p>
        <pre tabIndex={0} className="max-h-48 overflow-auto rounded-lg bg-muted p-3 text-xs whitespace-pre-wrap">{turn.preview.handoff}</pre>
      </div>}
      <Sources preview={turn.preview} />
    </Review>}
  </div>
}
