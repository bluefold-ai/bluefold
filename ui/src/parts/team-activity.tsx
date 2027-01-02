import { useEffect, useId, useState } from "react"
import { ArrowUp, Check, ChevronDown, ChevronRight, CircleAlert, Clock3, CornerDownRight, LoaderCircle, Pause, Square } from "lucide-react"
import { elapsed, phase, receipt, retryCountdown, secondsSince, statistics, workerHealth } from "@/lib/team-activity"
import type { TurnActivity, Worker } from "@/lib/team"
import { cn } from "@/lib/utils"
import { provider } from "./team-common"

export function useClock(active: boolean) {
  const [now, tick] = useState(Date.now)
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => tick(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [active])
  return now
}

const endLabels = { failed: "Failed", stopped: "Stopped", paused: "Paused", done: "Finished" }
const endIcons = { failed: CircleAlert, stopped: Square, paused: Pause, done: Check }

export function ActivityLog({ entry, files, workerAt, disconnected, openFile }: {
  entry: TurnActivity; files: string[]; workerAt?: string; disconnected: boolean; openFile: (path: string) => void
}) {
  const active = !entry.endedAt
  const [open, toggle] = useState(false)
  const label = useId()
  const now = useClock(active && !disconnected)
  const health = active && !disconnected ? workerHealth(workerAt, now) : undefined
  const retry = retryCountdown(entry, now)
  const stats = open && statistics(entry)
  const duration = secondsSince(entry.at, entry.endedAt ?? now)
  const quiet = active && !disconnected ? secondsSince(entry.updatedAt, now) : undefined
  const count = entry.steps.length + (entry.omitted ?? 0)
  const Chevron = open ? ChevronDown : ChevronRight
  const End = entry.state && endIcons[entry.state]
  const approval = entry.text === "Waiting for command approval"
  const stalled = quiet != null && quiet >= 30 && !approval && !retry
  const heading = entry.state ? endLabels[entry.state] : disconnected ? "Disconnected" : open ? "Activity" : entry.text
  const Status = End ?? (disconnected || stalled ? CircleAlert : approval || retry ? Clock3 : LoaderCircle)
  return <div className="max-w-full text-xs text-muted-foreground">
    <button type="button" aria-expanded={open} aria-label={active ? "Current turn activity" : "Past turn activity"}
      aria-describedby={label} data-activity-clock={active && !disconnected ? "" : undefined}
      className="flex max-w-full items-center gap-1.5 rounded-sm py-1 text-left focus-ring hover:text-foreground"
      onClick={() => toggle(!open)}>
      <Chevron className="size-3.5 shrink-0"/>
      <Status aria-hidden className={cn("size-3.5 shrink-0", Status === LoaderCircle && "text-action-ink motion-safe:animate-spin",
        entry.state === "failed" && "text-destructive", active && (approval || stalled || disconnected) && "text-warning")}/>
      <span id={label} className={cn("truncate font-medium", active && "text-foreground")} title={heading}>{heading}</span>
    </button>
    {open && <div className="ml-6 flex flex-wrap items-center gap-2 tabular-nums">
      <span>{count} {count === 1 ? "step" : "steps"}</span>
      {!!entry.toolCount && <span>{entry.toolCount} {entry.toolCount === 1 ? "tool call" : "tool calls"}</span>}
      {duration != null && <span aria-live="off" className="flex items-center gap-1"><Clock3 className="size-3.5"/>{elapsed(duration)}</span>}
    </div>}
    {open && <ol aria-label="Turn steps" className="ml-1.5 mt-1">
      {entry.steps.map((step, i) => {
        const last = i === entry.steps.length - 1
        const Icon = !last ? Check : End ?? (approval ? Clock3 : LoaderCircle)
        const took = secondsSince(step.at, entry.steps[i+1]?.at ?? entry.endedAt ?? now)
        return <li key={i} className="relative flex gap-2.5 py-1.5 pl-5">
          {!last && <span className="absolute top-5 bottom-0 -left-px border-l"/>}
          <Icon aria-hidden className={cn("absolute top-1.5 -left-2 size-3.5", last && active && !approval && !disconnected && "text-action-ink motion-safe:animate-spin", last && approval && "text-warning",
            last && entry.state === "failed" && "text-destructive")}/>
          <div className="min-w-0">
            {i === 0 && files.length ? <details>
              <summary className="cursor-pointer rounded-sm focus-ring hover:text-foreground">{step.text}</summary>
              <ul className="mt-1 space-y-0.5 font-mono">{files.map(path => <li key={path}>
                <button type="button" disabled={disconnected} aria-label={"Open " + path + " in Files"}
                  className="rounded-sm py-0.5 text-left text-action-ink focus-ring hover:underline" onClick={() => openFile(path)}>{path}</button>
              </li>)}</ul>
            </details> : <span className={cn(last && active && "font-medium text-foreground")}>{step.text}</span>}
            {i === 0 && !!entry.omitted && <p className="mt-1">{entry.omitted} earlier steps omitted</p>}
          </div>
          <time dateTime={step.at} className="ml-auto shrink-0 tabular-nums" title={new Date(step.at).toLocaleString("en-US")}>
            {took != null && <span aria-live="off" className={cn("mr-2", last && active && "text-foreground")}>{took ? elapsed(took) : "<1s"}</span>}
            <span className="hidden sm:inline">{new Date(step.at).toLocaleTimeString("en-GB")}</span>
          </time>
        </li>
      })}
    </ol>}
    {stats && <p className="mt-1 ml-6 leading-relaxed tabular-nums" aria-live="off">{stats}</p>}
    {open && quiet != null && <div className="mt-1 ml-6 leading-relaxed tabular-nums" aria-live="off">
      {health && <span>{health}</span>}
      {health && !stalled && " · "}
      {approval ? "Review the command below" : retry ? <span className="text-foreground">{retry}</span> :
        !stalled && <>Last update {quiet < 2 ? "just now" : elapsed(quiet) + " ago"}</>}
    </div>}
    {stalled && <p className="mt-1 ml-6 text-warning tabular-nums" aria-live="off">
      No new activity for {elapsed(quiet)}. Wait or pause this turn.
    </p>}
  </div>
}

export function PinnedActivity({ entry, jump }: { entry: TurnActivity; jump: () => void }) {
  const now = useClock(true)
  const quiet = secondsSince(entry.updatedAt, now)
  const notice = retryCountdown(entry, now) ??
    (quiet != null && quiet >= 30 && entry.text !== "Waiting for command approval" ? "Quiet for " + elapsed(quiet) : undefined)
  return <button type="button" aria-label="Show current activity" onClick={jump}
    className="absolute inset-x-0 top-0 flex items-center gap-2 border-b bg-background px-5 py-2 text-xs text-muted-foreground focus-ring-inset hover:text-foreground">
    <ArrowUp className="size-3.5 shrink-0"/>
    <span className="truncate">{entry.text}</span>
    {notice && <span aria-live="off" className="ml-auto shrink-0 tabular-nums">{notice}</span>}
  </button>
}

export function PendingInstruction({ worker, text, disconnected }: { worker: Worker; text: string; disconnected: boolean }) {
  const { label, seconds, help } = receipt(worker, provider[worker.agent], useClock(!disconnected))
  return <div className="ml-auto w-fit max-w-[90%]">
    <div className="ml-auto w-fit rounded-xl bg-selection px-3 py-2 text-selection-foreground">
      <div className="mb-1 flex items-center gap-1 text-xs font-medium"><CornerDownRight className="size-3.5"/>Steer</div>
      <p className="whitespace-pre-wrap">{text}</p>
    </div>
    <div className="mt-1.5 text-right text-xs text-muted-foreground">
      <p className="flex items-center justify-end gap-1.5"><Clock3 className="size-3.5 shrink-0"/>
        <span>{disconnected ? "Delivery status unavailable" : label}</span>
        {!disconnected && seconds != null && <span aria-live="off" className="shrink-0 tabular-nums">· {elapsed(seconds)}</span>}
      </p>
      {!disconnected && help && <p className="mt-1 max-w-md">{help}</p>}
    </div>
  </div>
}

export function TurnStatus({ worker }: { worker: Worker }) {
  return <p className="flex items-center gap-2 text-xs text-muted-foreground">
    <LoaderCircle className="size-3.5 motion-safe:animate-spin"/>{phase(worker)}
  </p>
}
