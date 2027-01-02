import { useLayoutEffect, useRef, useState } from "react"
import { ArrowUp, LoaderCircle, RefreshCw, Square, Users } from "lucide-react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { wantsProjectRun } from "@/lib/project-run"
import type { Manager, Team, Worker } from "@/lib/team"
import { followUpShortcut } from "@/lib/team-composer"
import { teammateName } from "@/lib/team-roster"
import { HomeReplyText } from "./home-reply-text"
import { ChatRun, RunProject, type RunHandle } from "./project-run"
import { ProblemNote } from "./state"
import { provider } from "./team-common"
import { ManagerChecks } from "./team-manager-checks"
import { TeamReply } from "./team-reply"

export function TeamManager({ project, team, manager, refresh, open, disconnected }: {
  project: string; team: Team; manager: Manager; refresh: () => void; disconnected: boolean
  open: (worker: Worker, pane: "Conversation" | "Terminal" | "Changes" | "Memory") => void
}) {
  const action = useAction()
  const [draft, setDraft] = useState("")
  const [submitted, setSubmitted] = useState<string>()
  const run = useRef<RunHandle>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const active = ["working", "reviewing", "repairing", "rechecking", "summarizing", "answering"].includes(manager.phase)
  const ready = manager.phase === "complete"
  const busy = disconnected || action.going || submitted === manager.stamp
  const message = draft.trim()
  const launch = wantsProjectRun(message)
  const canSend = !busy && ready && !!message
  useLayoutEffect(() => {
    const el = log.current
    if (el) el.scrollTop = el.scrollHeight
  }, [manager.events.length])
  useLayoutEffect(() => {
    const el = log.current
    if (el && manager.stream && el.scrollHeight - el.scrollTop - el.clientHeight < 96) el.scrollTop = el.scrollHeight
  }, [manager.stream])
  function send(command: "ask" | "run" | "retry" | "stop") {
    if (busy) return
    const withText = command === "ask" || command === "run"
    void action.run(async () => {
      try {
        await call("team_manager_control", { project, id: team.id, action: command, stamp: manager.stamp,
          text: withText ? message : "", approved: command !== "stop" })
        setSubmitted(manager.stamp)
        if (withText) setDraft("")
      } finally { refresh() }
    })
  }
  return <section aria-label="Yoomi Manager" className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div ref={log} className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-5 px-5 py-5 text-xm [overflow-wrap:anywhere]">
        {manager.events.map((entry, i) => entry.type === "agent"
          ? <TeamReply key={i} text={entry.text} agent="Yoomi Manager" disconnected={disconnected}
              openFile={() => open(team.workers[0], "Changes")}/>
          : <p key={i} className="ml-auto w-fit max-w-[90%] rounded-xl bg-selection px-3 py-2 whitespace-pre-wrap text-selection-foreground">{entry.text}</p>)}
        {manager.stream && <HomeReplyText text={manager.stream} streaming/>}
        {!ready && <div className="space-y-2">
          <div className="flex items-center gap-2 text-sm">
            {active && <LoaderCircle className="size-4 text-action-ink motion-safe:animate-spin"/>}
            <span role="status">{manager.reason}</span>
            {active && <Button size="xs" variant="ghost" className="ml-auto" disabled={busy} onClick={() => send("stop")}>
              <Square/>Stop
            </Button>}
            {manager.canRetry && <Button size="xs" variant="outline" disabled={busy} onClick={() => send("retry")}>
              <RefreshCw/>Retry report
            </Button>}
          </div>
          {manager.phase !== "answering" && team.workers.map(w => {
            const last = w.events.at(-1)
            const pending = last?.type === "tool" && last.state === "pending" && w.state === "running"
            return <button key={w.id} type="button" onClick={() => open(w, "Conversation")}
              className="flex w-full items-center gap-3 rounded-md py-1.5 text-left text-xs hover:bg-muted focus-ring">
              <span className="min-w-0 flex-1 truncate">{teammateName(team.workers, w)}</span>
              {pending ? <span className="font-medium text-action-ink">Review command</span>
                : <span className="max-w-[60%] truncate text-muted-foreground">{w.state === "done" ? "Done" : w.reason}</span>}
            </button>
          })}
        </div>}
        {ready && !!manager.openFindings && <details className="text-sm">
          <summary className="cursor-pointer text-warning">
            {manager.openFindings} unresolved review {manager.openFindings === 1 ? "finding" : "findings"}
          </summary>
          {manager.findings?.map((issue, i) => <div key={i} className="mt-3 space-y-1 border-l pl-3">
            <button type="button" className="text-left text-action-ink hover:underline focus-ring"
              onClick={() => open(team.workers[issue.member - 1], "Changes")}>
              {teammateName(team.workers, team.workers[issue.member - 1])} · {issue.path}
            </button>
            <p>{issue.case}</p>
            <p><strong>Expected</strong> {issue.expected}</p>
            <p><strong>Reported</strong> {issue.observed}</p>
          </div>)}
        </details>}
        <div inert={disconnected}><ManagerChecks project={project} team={team} refresh={refresh} open={open}
          draft={ready && !draft && !busy ? text => { setDraft(text); input.current?.focus() } : undefined}/></div>
      </div>
    </div>
    <div className="mx-auto w-full max-w-3xl shrink-0 px-4 pb-3">
      <ProblemNote problem={action.problem}/>
      <div className="flex items-center justify-between gap-2 py-1.5 text-xs text-muted-foreground">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2">
          <span>Round {manager.round} · {provider[team.workers[0].agent]}</span>
          {!!manager.requestLimit && <span className="tabular-nums" title="Work requests this round including tools and the report. Role checks appear in Plan.">
            {manager.requestsUsed ?? 0} / {manager.requestLimit} requests
          </span>}
          {(ready || manager.canRetry) && team.expertise?.manager && team.expertise.manager.status !== "passed" &&
            <span>The next manager request includes one extra role check.</span>}
          {!!manager.revisions && <span>{manager.revisions} {manager.revisions === 1 ? "revision" : "revisions"}</span>}
        </div>
        <RunProject project={project} root={team.root} ref={run}
          started={() => { if (launch) setDraft("") }} diagnose={ready && !draft ? setDraft : undefined}/>
      </div>
      {(ready || active) && <div className="rounded-xl border bg-background focus-within:border-action">
        <Textarea ref={input} aria-label="Message Yoomi Manager" placeholder={!ready ? "Draft a follow-up…" :
          manager.canRun ? "Ask about the results or give the team a new instruction…" : "Ask about the saved report…"}
          value={draft} maxLength={4000} disabled={action.going} onChange={e => setDraft(e.target.value)}
          className="max-h-[20dvh] min-h-16 resize-none rounded-xl border-0 bg-transparent focus-visible:ring-0"
          onKeyDown={e => {
            if (!canSend || followUpShortcut(false, false, e.nativeEvent) !== "send") return
            e.preventDefault()
            if (launch) run.current?.open()
            else send("ask")
          }}/>
        <div className="flex flex-wrap items-center justify-end gap-2 px-2 pb-2">
          {launch ? <ChatRun project={project} root={team.root} controls={run} disabled={!canSend}/> : <>
            {manager.canRun && <Button variant="outline" size="sm" disabled={!canSend} onClick={() => send("run")}
              title="Send to all members with the same assignments, permissions and review stages"><Users/>Run team</Button>}
            <Button size="sm" disabled={!canSend} onClick={() => send("ask")} title="Ask the manager without starting another round">
              Ask manager<ArrowUp/>
            </Button>
          </>}
        </div>
      </div>}
    </div>
  </section>
}
