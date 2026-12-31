import { useEffect, useState } from "react"
import { Check, ChevronDown, ChevronRight, CircleAlert, Clock3, CornerDownRight, LoaderCircle, Pause, Square } from "lucide-react"
import { elapsed, phase, receipt, secondsSince } from "@/lib/team-activity"
import type { TurnActivity, Worker } from "@/lib/team"
import { cn } from "@/lib/utils"
import { provider } from "./team-common"

function useClock(active: boolean) {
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

export function ActivityLog({ entry, files }: { entry: TurnActivity; files: string[] }) {
  const active = !entry.endedAt
  const [open, toggle] = useState(active)
  const now = useClock(active)
  const duration = secondsSince(entry.at, entry.endedAt ?? now)
  const quiet = active ? secondsSince(entry.updatedAt, now) : undefined
  const count = entry.steps.length + (entry.omitted ?? 0)
  const Chevron = open ? ChevronDown : ChevronRight
  const End = entry.state && endIcons[entry.state]
  const heading = entry.state ? endLabels[entry.state] : open ? "Activity" : entry.text
  return <div className="max-w-full text-xs text-muted-foreground">
    <button type="button" aria-expanded={open} aria-label={active ? "Current turn activity" : "Past turn activity"}
      className="flex max-w-full items-center gap-2 rounded-sm py-1 text-left focus-ring hover:text-foreground"
      onClick={() => toggle(!open)}>
      <Chevron className="size-3.5 shrink-0"/>
      <span className={cn("min-w-0 font-medium", active && "text-foreground")}>{heading}</span>
      <span className="shrink-0">{count} {count === 1 ? "step" : "steps"}</span>
      {duration != null && <span aria-live="off" className="flex shrink-0 items-center gap-1 tabular-nums"><Clock3 className="size-3.5"/>{elapsed(duration)}</span>}
    </button>
    {open && <ol aria-label="Turn steps" className="ml-1.5 mt-1">
      {entry.steps.map((step, i) => {
        const last = i === entry.steps.length - 1
        const Icon = !last ? Check : End ?? LoaderCircle
        return <li key={i} className="relative flex gap-2.5 py-1.5 pl-5">
          {!last && <span className="absolute top-5 bottom-0 -left-px border-l"/>}
          <Icon aria-hidden className={cn("absolute top-1.5 -left-2 size-3.5", last && active && "text-action-ink motion-safe:animate-spin",
            last && entry.state === "failed" && "text-destructive")}/>
          <div className="min-w-0">
            {i === 0 && files.length ? <details>
              <summary className="cursor-pointer rounded-sm focus-ring hover:text-foreground">{step.text}</summary>
              <ul className="mt-1 space-y-0.5 font-mono">{files.map(path => <li key={path}>{path}</li>)}</ul>
            </details> : <span className={cn(last && active && "font-medium text-foreground")}>{step.text}</span>}
            {i === 0 && !!entry.omitted && <p className="mt-1">{entry.omitted} earlier steps omitted</p>}
          </div>
          <time dateTime={step.at} className="ml-auto shrink-0 tabular-nums" title={new Date(step.at).toLocaleString()}>
            {new Date(step.at).toLocaleTimeString("en-GB")}
          </time>
        </li>
      })}
    </ol>}
    {quiet != null && quiet < 30 && <p aria-live="off" className="mt-1 ml-6 tabular-nums">
      Last update {quiet < 2 ? "just now" : elapsed(quiet) + " ago"}
    </p>}
    {quiet != null && quiet >= 30 && <p className="mt-1 ml-6 leading-relaxed">
      No new activity for <span aria-live="off" className="tabular-nums">{elapsed(quiet)}</span>. You can keep waiting or pause this turn.
    </p>}
  </div>
}

export function PendingInstruction({ worker, text }: { worker: Worker; text: string }) {
  const { label, seconds, help } = receipt(worker, provider[worker.agent], useClock(true))
  return <div className="ml-auto w-fit max-w-[90%]">
    <div className="ml-auto w-fit rounded-xl bg-selection px-3 py-2 text-selection-foreground">
      <div className="mb-1 flex items-center gap-1 text-xs font-medium"><CornerDownRight className="size-3.5"/>Steer</div>
      <p className="whitespace-pre-wrap">{text}</p>
    </div>
    <div className="mt-1.5 text-right text-xs text-muted-foreground">
      <p className="flex items-center justify-end gap-1.5"><Clock3 className="size-3.5 shrink-0"/>
        <span>{label}</span>
        {seconds != null && <span aria-live="off" className="shrink-0 tabular-nums">· {elapsed(seconds)}</span>}
      </p>
      {help && <p className="mt-1 max-w-md">{help}</p>}
    </div>
  </div>
}

export function TurnStatus({ worker }: { worker: Worker }) {
  const now = useClock(true)
  const start = [...worker.events].reverse().find(e => e.type === "user")?.at
  const duration = secondsSince(start, now)
  return <p className="flex items-center gap-2 text-xs text-muted-foreground">
    <LoaderCircle className="size-3.5 motion-safe:animate-spin"/>{phase(worker)}
    {duration != null && <span aria-live="off" className="tabular-nums">· {elapsed(duration)}</span>}
  </p>
}
