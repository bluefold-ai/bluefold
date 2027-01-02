import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { ArrowDown, ArrowUp, Bot, Check, ChevronDown, CornerDownRight, GitCompareArrows, ListPlus, Pause, Play, Square, Users } from "lucide-react"
import { call, Problem, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { teammateName } from "@/lib/team-roster"
import { Textarea } from "@/components/ui/textarea"
import type { Team, TeamEvent, TeamPreview, ToolEvent, TurnActivity, Worker } from "@/lib/team"
import { cn } from "@/lib/utils"
import { followUp, followUpShortcut } from "@/lib/team-composer"
import { HomeReplyText } from "./home-reply-text"
import { QuotedReply, TeamReply, type Quote, type ReplyActions } from "./team-reply"
import { elapsed, secondsSince } from "@/lib/team-activity"
import { ActivityLog, PendingInstruction, PinnedActivity, TurnStatus } from "./team-activity"
import { ToolCall, ToolOutput } from "./team-tools"
import { Verification } from "./team-verification"
import { ChatRun, RunProject, type RunHandle } from "@/parts/project-run"
import { wantsProjectRun } from "@/lib/project-run"
import { AskProject } from "./ask-project"
import { MessageQueue, type QueueChange } from "./team-queue"
import { ProblemNote } from "@/parts/state"
import { identity, provider, Review, Sources, SourceTexts, type TaskProps, ToolChoice, working } from "@/parts/team-common"

type TranscriptActions = ReplyActions & { restore?: (text: string) => void }

function Event({ event, agent, files, workerAt, disconnected, restore, reply, openFile }: TranscriptActions & {
  event: Exclude<TeamEvent, ToolEvent>; agent: string; files: string[]; workerAt?: string
}) {
  if (event.type === "activity") return <ActivityLog key={event.endedAt ?? "live"} entry={event} files={files}
    workerAt={workerAt} disconnected={disconnected} openFile={openFile}/>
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
  if (type === "agent") return <TeamReply text={text} agent={agent} files={event.changedFiles}
    disconnected={disconnected} reply={reply} openFile={openFile}/>
  if (type === "experiment") return <details className="text-xs text-muted-foreground">
    <summary className="cursor-pointer rounded-sm focus-ring">{text.split("\n")[0]}</summary>
    <p className="mt-1">{text.split("\n")[1]}</p>
  </details>
  if (type === "system" && text === "Review findings") return null
  if (type === "command") return <code className="block text-xs whitespace-pre-wrap">$ {text}</code>
  return <p className={cn("text-xs whitespace-pre-wrap text-muted-foreground", type === "error" && "text-destructive")}>{text}</p>
}

type Controls = Pick<ReplyActions, "openFile" | "disconnected"> & { changes: () => void; verify?: () => void }

function Transcript({ task, changes, verify, ...actions }: TranscriptActions & { task: TaskProps; changes: () => void; verify?: () => void }) {
  const { worker, team: { files } } = task
  const { disconnected } = actions
  const log = useRef<HTMLDivElement>(null)
  const follow = useRef(true)
  const [away, setAway] = useState(false)
  const [above, setAbove] = useState(false)
  const current = worker.events.find((e): e is TurnActivity => e.type === "activity" && !e.endedAt)
  const agent = provider[worker.agent]
  const last = worker.events.at(-1)
  const reviewing = last?.type === "tool" && last.state === "pending"
  function track() {
    const el = log.current
    if (!el?.clientHeight) return
    follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48
    // Never let the floating shortcut overlap a visible command decision.
    const actions = el.querySelector("[data-command-actions]")
    setAway(!follow.current && (!actions || actions.getBoundingClientRect().top >= el.getBoundingClientRect().bottom))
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
    {/* Keep absolutely positioned status text (e.g. Copy) inside the scrolling transcript. */}
    <div ref={log} role="log" aria-label="Task activity" className="relative flex-1 overflow-auto overscroll-contain [overflow-wrap:anywhere]"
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
          </Button> : event.type === "tool" ? <ToolCall key={event.id} task={task} tool={event}
            disconnected={disconnected} openFile={actions.openFile}/> : <Event key={event.at + i} event={event} agent={agent} files={files}
            workerAt={worker.workerAt} {...actions}/>)}
        {verify && !!worker.changed.length && !worker.applied && !working(worker) && !worker.terminal?.running &&
          <Verification worker={worker} head={task.team.head} verify={verify}/>}
        {worker.terminal?.running && <div className="grid grid-cols-1 gap-1 text-xs">
          <p className="font-medium">{worker.terminal.loop ? "Running experiment" : "Running local check"}</p>
          <ToolOutput text={worker.terminal.output} live={!disconnected}/>
        </div>}
        {worker.stream && <div>
          <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
            <Bot className="size-4"/>{agent} · {worker.pending.length ? "Earlier draft" : "Draft"}
          </div>
          <HomeReplyText text={worker.stream} streaming/>
        </div>}
        {!disconnected && working(worker) && (!current || worker.state !== "running") && <TurnStatus worker={worker}/>}
        {worker.pending.map((text, i) => <PendingInstruction key={i} text={text} worker={worker} disconnected={disconnected}/>)}
      </div>
    </div>
    {above && current && !disconnected && worker.state === "running" && <PinnedActivity entry={current} jump={showActivity}/>}
    {away && <Button size="xs" variant="outline" onClick={latest}
      className={reviewing ? "my-1 shrink-0 self-center" : "absolute bottom-2 left-1/2 -translate-x-1/2 bg-background shadow-sm"}>
      <ArrowDown/>{reviewing ? "Jump to command" : "Jump to latest"}
    </Button>}
  </div>
}

function available(worker: Worker) {
  return worker.state === "done" && !worker.terminal?.running
}

function TeammateResults({ team, worker, selected, change, disabled }: {
  team: Team; worker: Worker; selected: string[]; change: (ids: string[]) => void; disabled: boolean
}) {
  const teammates = team.workers.filter(w => w.id !== worker.id && (available(w) || selected.includes(w.id)))
  if (!teammates.length) return null
  return <DropdownMenu modal={false}>
    <DropdownMenuTrigger asChild>
      <Button type="button" size="sm" variant="ghost" disabled={disabled} aria-label="Include teammate results"
        className={selected.length ? "text-action-ink" : "text-muted-foreground"}>
        <Users/>{selected.length === 0 ? "Results" : selected.length === 1 ? "1 result" : selected.length + " results"}<ChevronDown className="size-3.5"/>
      </Button>
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" side="top" className="w-72 max-w-[calc(100vw-1rem)]">
      <DropdownMenuLabel>Include results from</DropdownMenuLabel>
      {teammates.map(w => {
        const name = teammateName(team.workers, w)
        return <DropdownMenuCheckboxItem key={w.id} checked={selected.includes(w.id)}
          className="h-auto py-2" textValue={name} onSelect={e => e.preventDefault()}
          onCheckedChange={checked => change(checked ? [...selected, w.id] : selected.filter(id => id !== w.id))}>
          <div className="min-w-0 [overflow-wrap:anywhere]">
            <p className="text-xm font-medium">{name}</p>
            <p className="text-xs text-muted-foreground">{provider[w.agent]}{w.account !== "default" && " · " + w.accountName}
              {!available(w) && " · Unavailable"}</p>
          </div>
        </DropdownMenuCheckboxItem>
      })}
      {selected.length > 0 && <>
        <DropdownMenuSeparator/>
        <DropdownMenuItem onSelect={() => change([])}>Clear selection</DropdownMenuItem>
      </>}
    </DropdownMenuContent>
  </DropdownMenu>
}

type Submission = { id: string; draft: string; quote?: Quote; followUp?: boolean; uncertain?: boolean }

type Turn = { action: "send" | "resume" | "send_next"; preview: TeamPreview; fromWorker?: string | string[]; text?: string }

export function Conversation({ project, team, worker, refresh, changes, verify, disconnected, openFile }: TaskProps & Controls) {
  const input = useRef<HTMLTextAreaElement>(null)
  const run = useRef<RunHandle>(null)
  const [draft, setDraft] = useState("")
  const [quote, setQuote] = useState<Quote>()
  const [from, setFrom] = useState<string[]>([])
  const [turn, setTurn] = useState<Turn>()
  const [nextTools, setNextTools] = useState<boolean>()
  const tools = worker.queue.length > 0 || working(worker) ? !!worker.tools : nextTools ?? !!worker.tools
  const [submitted, setSubmitted] = useState<string>()
  const [outgoing, setOutgoing] = useState<Submission>()
  const action = useAction()
  const params = { project, id: team.id, worker: worker.id }
  const running = worker.state === "running" || worker.state === "waiting"
  const changing = worker.state === "pausing" || worker.state === "stopping"
  const busy = disconnected || action.going || (!!submitted && submitted === worker.inboxStamp)
  const blocked = busy || changing || !!worker.terminal?.running || worker.applied
  const fromWorker = from.length > 1 ? from : from[0]
  const missingResult = !running && from.some(id => !team.workers.some(w => w.id === id && available(w)))
  const name = identity(worker, worker.accountName)
  const canResume = ["paused", "failed", "stopped"].includes(worker.state)
  const message = followUp(draft, quote?.text)
  const excess = Array.from(message).length - 4000
  const launch = !quote && !fromWorker && wantsProjectRun(message)
  const canSend = !!message && excess <= 0 && !blocked && !outgoing && !missingResult
  const recorded = outgoing && worker.recentSubmissions?.includes(outgoing.id)

  function accepted(submission: Submission) {
    setDraft(current => current === submission.draft ? "" : current)
    setQuote(current => current === submission.quote ? undefined : current)
    if (submission.followUp) { setNextTools(undefined); setFrom([]) }
    setOutgoing(undefined)
  }
  useEffect(() => {
    // Polling can recover a lost local acknowledgement. Never infer provider
    // delivery from the text, the queue position or an unrelated status change.
    if (recorded && outgoing) accepted(outgoing)
  }, [recorded, outgoing])
  function reply(selected: Quote) {
    setQuote(selected)
    input.current?.focus()
  }
  function restore(text: string) {
    setDraft(current => current || text)
    input.current?.focus()
  }
  type Control = QueueChange | { action: "queue" | "steer" | "pause" | "stop" }
  async function transmit(request: Control | Turn, done?: (updated: Worker) => void) {
    const submission: Submission | undefined = ["queue", "steer", "send"].includes(request.action)
      ? { id: crypto.randomUUID().replaceAll("-", ""), draft, quote, followUp: request.action === "send" } : undefined
    if (submission) setOutgoing(submission)
    const payload = "preview" in request ? {
      action: request.action, text: request.text, fromWorker: request.fromWorker, stamp: request.preview.stamp,
      tools: request.preview.tools, approved: true, includeStartup: !!request.preview.startupFiles,
    } : { ...request, stamp: worker.inboxStamp, ...(submission && { text: message, approved: true }) }
    try {
      const updated = await call<Team>("team_control", { ...params, ...payload, submissionId: submission?.id })
      if (submission) accepted(submission)
      if ("preview" in request) setNextTools(undefined)
      if (request.action !== "pause" && request.action !== "stop") setSubmitted(worker.inboxStamp)
      done?.(updated.workers.find(w => w.id === worker.id)!)
    } catch (error) {
      if (!(error instanceof Problem) || error.code === "gone") {
        if (submission) {
          setOutgoing(current => current?.id === submission.id ? { ...current, uncertain: true } : current)
          return
        }
        throw new Problem("Could not confirm the change. Check the conversation and queue before trying again.", "interrupted", null, null)
      }
      if (submission) setOutgoing(undefined)
      throw error
    } finally {
      refresh()
    }
  }
  function control(request: Control, done?: (updated: Worker) => void) {
    void action.run(() => transmit(request, done))
  }
  function review(command: Turn["action"], inspect = false) {
    if (launch && command === "send" && !inspect) { run.current?.open(); return }
    void action.run(async () => {
      const context = command === "send" ? { fromWorker, text: message } : {}
      const preview = await call<TeamPreview>("team_context", { ...params, ...context, tools })
      const text = command === "send" ? message : command === "send_next" ? preview.queue?.[0] : undefined
      if (command === "send_next" && !text) { refresh(); return }
      const next = { action: command, ...context, preview, text }
      if (command !== "send_next" && !inspect && preview.directSend && preview.inboxStamp === worker.inboxStamp) {
        await transmit(next)
      } else setTurn(next)
    })
  }
  const scope = (enabled: boolean) => {
    const count = team.files.length + (enabled ? team.context?.length ?? 0 : 0)
    return count + (count === 1 ? " file" : " files")
  }
  const reviewFirst = !!fromWorker || tools !== !!worker.tools || !!worker.queue.length
  return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="flex flex-wrap items-center gap-1.5 border-b px-4 py-2">
      <details className="min-w-24 flex-1 text-xs">
        <summary className="cursor-pointer truncate text-muted-foreground focus-ring" title={name}>
          {provider[worker.agent]} · {scope(!!worker.tools)} · {worker.edit ? "Can edit" : "Read only"}{worker.tools && worker.edit && " · Local checks"}
        </summary>
        <p className="pt-2">{name} · {worker.tools ? "Tools on" : "Tools off"}</p>
        <p className="pt-1">Shared files only. Checks time out after 3 minutes. Provider charges may apply.</p>
        {!!worker.allowedCheckCount && <div className="flex flex-wrap items-center gap-1 pt-1">
          {worker.allowedCheckCount} saved command {worker.allowedCheckCount === 1 ? "permission" : "permissions"} for this task
          <Button size="xs" variant="outline" disabled={busy} onClick={() => void action.run(async () => {
            await call("team_control", { ...params, action: "clear_check_permissions" })
            refresh()
          })}>Reset permissions</Button>
        </div>}
        <p className="max-h-32 overflow-auto pt-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{worker.instruction}</p>
      </details>
      <RunProject project={project} root={team.root} ref={run}
        started={() => { if (launch) setDraft(value => value === draft ? "" : value) }}
        diagnose={!draft && !quote && !running && !worker.applied ? setDraft : undefined}/>
      {running && <>
        <Button variant="ghost" size="sm" disabled={busy} title="Interrupt the current request. Resume with a new request."
          onClick={() => control({ action: "pause" })}><Pause /><span className="max-sm:sr-only">Pause</span></Button>
        <Button variant="ghost" size="sm" disabled={busy} onClick={() => control({ action: "stop" })}
          title={worker.queue.length ? "Stop this task and clear its queue" : "Stop this task"}>
          <Square />{worker.queue.length ? "Stop & clear queue" : <span className="max-sm:sr-only">Stop</span>}
        </Button>
      </>}
      {canResume && !worker.applied && <Button variant="outline" size="sm" disabled={blocked}
        onClick={() => review("resume")}><Play />Resume</Button>}
    </div>
    <Transcript task={{ project, team, worker, refresh }} changes={changes} verify={verify} disconnected={disconnected} openFile={openFile}
      reply={worker.applied || action.going ? undefined : reply}
      restore={draft || quote || worker.applied || action.going ? undefined : restore}/>
    <div className="grid shrink-0 grid-cols-1 gap-2 px-4 pb-4">
      <MessageQueue worker={worker} blocked={busy || changing} change={control} runNext={() => review("send_next")}/>
      {outgoing?.uncertain && !recorded && <div role="status" className="flex flex-wrap items-center gap-1 text-xs">
        <span className="mr-auto min-w-40 flex-1 text-warning">Yoomi hasn’t confirmed receipt. Check the conversation and queue before sending again.</span>
        <Button size="xs" variant="outline" onClick={refresh}>Check status</Button>
        <Button size="xs" variant="ghost" onClick={() => setOutgoing(undefined)}>Dismiss</Button>
      </div>}
      {team.manager && draft && !launch && ["working", "reviewing", "repairing", "rechecking"].includes(team.manager.phase) &&
        <p className="text-xs text-muted-foreground">Sending privately ends automatic coordination for this round.</p>}
      <ProblemNote problem={action.problem} className="max-h-32 overflow-auto" />
      {missingResult && <p role="status" className="text-xs text-warning">A selected result is unavailable. Wait or remove it from Results.</p>}
      {worker.applied ? <p className="text-xs text-muted-foreground">Changes applied. Undo in Changes to continue this task.</p>
        : <div className="rounded-xl border border-input bg-field-surface focus-within:border-input-focus">
          {quote && <QuotedReply quote={quote} clear={() => setQuote(undefined)}/>}
          {excess > 0 && <p role="status" className="px-3 pt-1 text-xs text-warning">Remove {excess} characters or shorten the quote.</p>}
          <Textarea ref={input} aria-label="Follow-up" placeholder={running ? "Steer or queue…" : "Follow up…"}
            value={draft} maxLength={4000} disabled={action.going} onChange={e => setDraft(e.target.value)}
            className="max-h-[20dvh] min-h-16 resize-none rounded-xl border-0 bg-transparent focus-visible:ring-0"
            onKeyDown={e => {
              if (e.key === "Escape" && quote && !e.nativeEvent.isComposing) {
                e.preventDefault()
                setQuote(undefined)
                return
              }
              const command = followUpShortcut(running, worker.canSteer, e.nativeEvent)
              if (!command || !canSend) return
              e.preventDefault()
              if (launch) run.current?.open()
              else if (command === "send") review(command)
              else control({ action: command })
            }} />
          <div className="flex flex-wrap items-center justify-end gap-2 px-2 pb-2">
            {!launch && <AskProject project={project} root={team.root} initial={draft} agent={worker.agent} compact/>}
            {launch ? <ChatRun project={project} root={team.root} controls={run} disabled={!canSend}/> : running ? <>
              <span className="mr-auto min-w-0 truncate text-xs text-muted-foreground">
                {outgoing && !outgoing.uncertain && "Sending…"}
              </span>
              <Button size="sm" variant="outline" disabled={!canSend} title="Queue a follow-up (Cmd/Ctrl+Enter)"
                aria-keyshortcuts="Meta+Enter Control+Enter" onClick={() => control({ action: "queue" })}><ListPlus />Queue</Button>
              <Button size="sm" aria-keyshortcuts="Meta+Shift+Enter Control+Shift+Enter"
                title={worker.canSteer ? "Send to the current turn (Cmd/Ctrl+Shift+Enter)" : "Live steering is unavailable right now"}
                disabled={!canSend || !worker.canSteer} onClick={() => control({ action: "steer" })}><CornerDownRight />Steer</Button>
            </> : <>
              <ToolChoice label="Use tools for follow-ups" edit={worker.edit} enabled={tools} change={setNextTools}
                disabled={blocked || !!worker.queue.length || !team.files.length && !team.context?.length && !worker.edit}/>
              <div className="mr-auto">
                {!team.manager && <TeammateResults team={team} worker={worker} selected={from} change={setFrom} disabled={!!blocked || !!outgoing}/>}
              </div>
              {!!message && !reviewFirst && <Button size="xs" variant="ghost" aria-label="Preview message and files"
                disabled={!canSend} onClick={() => review("send", true)}>Preview</Button>}
              <Button size="sm" disabled={!canSend} title="Enter to send, Shift+Enter for a new line" loading={!!outgoing?.followUp && !outgoing.uncertain}
                onClick={() => review("send")}>{reviewFirst ? "Review" : "Send"}<ArrowUp /></Button>
            </>}
          </div>
        </div>}
      {worker.terminal?.running && <p className="text-xs text-muted-foreground">Wait for the command to finish or stop it in {worker.terminal.loop ? "Optimize" : "Terminal"}.</p>}
    </div>
    {turn && <TurnReview turn={turn} worker={worker} cancel={() => setTurn(undefined)}
      submit={async () => { await transmit(turn); setTurn(undefined) }}/>}
  </div>
}

function TurnReview({ turn, worker, cancel, submit }: {
  turn: Turn; worker: Worker; cancel: () => void; submit: () => Promise<void>
}) {
  const { preview, action } = turn
  const extra = preview.startupFiles
  const remaining = preview.queue?.slice(action === "send_next" ? 1 : 0)
  const title = action === "send_next" ? "Send the next queued message?" : action === "resume" ? "Resume this task?" :
    extra ? "Share startup files?" : preview.handoff ? "Include teammate results?" :
    preview.tools !== !!worker.tools ? (preview.tools ? "Turn on tools?" : "Turn off tools?") :
    preview.filesChanged ? "Share updated files?" : "Review message"
  const confirm = action === "send_next" ? "Send next" : action === "resume" ? "Resume task" :
    extra ? "Share and send" : "Send to " + provider[worker.agent]
  const count = Object.keys(preview.sources).length + Object.keys(preview.references ?? {}).length
  return <Review title={title} confirm={confirm} cancel={cancel} submit={submit}
    description={extra ? provider[worker.agent] + " can read these files once. No server will start." :
      identity(worker, worker.accountName) + " will receive the context below."}>
      {turn.text && <p className="max-h-28 overflow-auto whitespace-pre-wrap">{turn.text}</p>}
      {extra && <SourceTexts preview={{ sources: extra }}/>}
      {preview.filesChanged && <p className="text-xs text-warning">Selected files have changed.</p>}
      {preview.tools !== !!worker.tools && <p className="text-xs">
        {preview.tools ? "The agent can read and search selected files on demand." : "The agent will receive the full selected files in one request."}
      </p>}
      {!!remaining?.length && <div>
        <p className="font-medium">{turn.action !== "send_next" && turn.preview.queueHeld ? "Still paused" : "Queued after a successful reply"}</p>
        <ol className="list-decimal pl-5">{remaining.map((text, i) =>
          <li key={i} className="whitespace-pre-wrap">{text}</li>)}</ol>
      </div>}
      {preview.handoff && <div className="min-w-0">
        <p className="mb-1 font-medium">{Array.isArray(turn.fromWorker)
          ? turn.fromWorker.length + " teammate reports and changes" : "Teammate report and changes"}</p>
        {preview.handoffParts && preview.handoffParts.length > 1
          ? <div className="divide-y rounded-lg border">
            {preview.handoffParts.map((part, i) => <details key={i}>
              <summary className="cursor-pointer rounded-lg px-3 py-2 text-sm focus-ring">{part.role}</summary>
              <pre tabIndex={0} className="max-h-48 overflow-auto bg-muted p-3 text-xs whitespace-pre-wrap">{part.text}</pre>
            </details>)}
          </div>
          : <pre tabIndex={0} className="max-h-48 overflow-auto rounded-lg bg-muted p-3 text-xs whitespace-pre-wrap">{preview.handoff}</pre>}
      </div>}
      <details open={!!preview.filesChanged} className="min-w-0">
        <summary className="cursor-pointer rounded-sm text-xs font-medium focus-ring">Task context · {preview.history?.length ?? 0} recent messages · {count} {count === 1 ? "file" : "files"}</summary>
        <div className="mt-2 grid min-w-0 gap-3">
          {preview.history?.map((item, index) => <p key={index} className="whitespace-pre-wrap">
            <strong>{item.type === "agent" ? provider[worker.agent] : item.type === "experiment" ? "Yoomi" : "You"}</strong> · {item.text}
          </p>)}
          <Sources preview={preview}/>
        </div>
      </details>
      <p className="text-xs text-muted-foreground">
        {preview.roleCheck ? <>Up to {2 + (preview.tools ? worker.budget ?? 4 : 0)} provider requests including a role check on {preview.roleCheck}.</>
          : preview.tools ? "Up to " + (1 + (worker.budget ?? 4)) + " provider requests." : "One provider request."} Charges may apply.
        {preview.tools && worker.edit && " Commands need separate approval."}
      </p>
    </Review>
}
