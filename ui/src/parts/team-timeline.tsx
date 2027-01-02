import { ArrowRight, Check, Clock3, CircleAlert, FileCode2, ListTree, LoaderCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { TeamEvent, Worker, TurnActivity } from "@/lib/team"
import { elapsed, retryCountdown, secondsSince, statistics, workerHealth } from "@/lib/team-activity"
import { cn } from "@/lib/utils"
import { useClock } from "./team-activity"
import { working, provider } from "./team-common"
import { PairEvidence } from "./team-verification"

const names = { read_file: "Read file", search: "Search", list_files: "Browse files", dependencies: "Trace imports",
  find_symbol: "Find symbol", run_command: "Command", compare_versions: "Compare versions" }
const kinds = { user: "Request", steer: "Steer confirmed", system: "Update", agent: "Reply", command: "Local command",
  error: "Problem", experiment: "Experiment", output: "Command result" }

function Turn({ activity, now }: { activity: TurnActivity; now: number }) {
  const total = secondsSince(activity.at, activity.endedAt ?? now)
  return <details className="grid min-w-0 gap-1">
    <summary className="cursor-pointer rounded-sm focus-ring">
      {activity.text} · {activity.steps.length + (activity.omitted ?? 0)} steps{total != null && " · " + elapsed(total)}
    </summary>
    {activity.steps.map((s, i) => {
      const end = activity.steps[i+1]?.at ?? activity.endedAt
      const duration = secondsSince(s.at, end ?? now)
      return <div key={i} className="grid grid-cols-[auto_1fr_auto] items-baseline gap-2 py-1 text-muted-foreground">
        <time className="tabular-nums">{new Date(s.at).toLocaleTimeString("en-GB")}</time>
        <span>{s.text}</span>
        <span className="tabular-nums">{duration != null && (duration ? elapsed(duration) : "<1s")}</span>
      </div>
    })}
    {!!activity.omitted && <p>{activity.omitted} earlier steps omitted</p>}
    <p className="text-muted-foreground">{statistics(activity)}</p>
  </details>
}

function Entry({ event, patch, now, jump, openFile }: {
  event: TeamEvent; patch?: string | null; now: number; jump: (tool: string) => void; openFile: (path: string) => void
}) {
  if (event.type === "activity") return <Turn activity={event} now={now}/>
  if (event.type !== "tool") return <>
    <p className="font-medium">{kinds[event.type]}</p>
    <p className="line-clamp-3 whitespace-pre-wrap text-muted-foreground">{event.text}</p>
    {event.changedFiles?.map(path => <button key={path} onClick={() => openFile(path)} className="mr-3 rounded-sm text-action-ink hover:underline focus-ring">
      <FileCode2 className="mr-1 inline size-3.5"/>{path}</button>)}
  </>
  const pending = event.state === "pending"
  const spent = secondsSince(event.at, event.endedAt ?? now)
  const stale = event.startedAt && event.endedAt && event.diffStamp !== patch
  return <>
    <div className="flex flex-wrap items-center gap-2">
      <strong className="mr-auto font-medium">{names[event.name]}</strong>
      <span className="text-muted-foreground tabular-nums">{spent != null && (spent ? elapsed(spent) : "<1s")}</span>
    </div>
    <p className="text-muted-foreground">{event.text}</p>
    <code className="block max-h-16 overflow-auto whitespace-pre-wrap">{event.argument}</code>
    <div className="flex flex-wrap items-center justify-between gap-1">
      <span className={cn(pending || stale ? "text-warning" : "text-muted-foreground")}>
        {event.result ?? event.state}{stale && " · Earlier patch"}
      </span>
      <Button size="xs" variant={pending ? "outline" : "ghost"} onClick={() => jump(event.id)}>
        {pending ? "Go to approval" : "Show in chat"}<ArrowRight/></Button>
    </div>
    {event.evidence && !stale && <PairEvidence pair={event.evidence}/>}
  </>
}

export function TeamTimeline({ worker, jump, openFile, offline }: {
  worker: Worker; jump: (id: string) => void; openFile: (path: string) => void; offline: boolean
}) {
  const busy = working(worker) || !!worker.terminal?.running
  const now = useClock(busy && !offline)
  const current = worker.events.find((e): e is TurnActivity => e.type === "activity" && !e.endedAt)
  const latest = worker.events.at(-1)
  const approval = latest?.type === "tool" && latest.state === "pending"
  const health = current && !offline && workerHealth(worker.workerAt, now)
  const retry = current && retryCountdown(current, now)
  const reason = worker.terminal?.running ? worker.terminal.loop ? "Running experiment" : "Running local check" : worker.reason
  const seconds = current && secondsSince(current.updatedAt, now)
  return <section className="flex min-h-0 min-w-0 flex-1 flex-col text-xs" aria-label="Execution timeline">
    <header className="grid gap-2 border-b px-4 py-3">
      <h2 className="flex items-center gap-2 text-xm font-medium"><ListTree className="size-4"/>Timeline · {provider[worker.agent]}</h2>
      <p className={cn("flex items-center gap-2", approval && "text-warning")}>
        {offline ? "Showing last known state" : <>{approval ? <Clock3 className="size-4"/> : busy ?
          <LoaderCircle className="size-4 motion-safe:animate-spin"/> : null}{reason}</>}
      </p>
      <p className="text-muted-foreground">{[health, !offline && retry, !offline && seconds != null && "Last update " + elapsed(seconds) + " ago",
        worker.tools && current && (current.toolCount ?? 0) + "/" + (worker.budget ?? 4) + " tools"].filter(Boolean).join(" · ")}</p>
      {!!worker.pending.length && <p className="text-warning">Waiting for {provider[worker.agent]} to confirm your instruction.</p>}
      {worker.queue.length > 0 && <p>{worker.queue.length} queued{worker.queueHold && " · On hold"}</p>}
    </header>
    <ol className="min-h-0 flex-1 overflow-y-auto px-4 py-3 [overflow-wrap:anywhere]" aria-label="Latest events first">
      {worker.events.slice(-120).reverse().map((event, i) => {
        const live = (event.type === "activity" || event.type === "tool") && !event.endedAt
        const problem = event.type === "error" || event.type === "tool" && (event.state === "failed" || event.evidence?.verdict === "regression")
        const Icon = problem ? CircleAlert : live ? Clock3 : Check
        return <li key={worker.events.length-i} className="relative ml-2 grid min-w-0 gap-1 border-l pb-4 pl-4 last:border-transparent">
          <Icon className={cn("absolute top-0 -left-2 size-4 rounded-full bg-background text-muted-foreground", live && "text-action-ink", problem && "text-destructive")}/>
          <time className="text-muted-foreground tabular-nums" title={new Date(event.at).toLocaleString("en-US")}>{new Date(event.at).toLocaleTimeString("en-GB")}</time>
          <Entry event={event} patch={worker.patchStamp} jump={jump} openFile={openFile} now={now}/>
        </li>
      })}
      {worker.events.length > 120 && <li>Earlier events are available in Conversation.</li>}
    </ol>
  </section>
}
