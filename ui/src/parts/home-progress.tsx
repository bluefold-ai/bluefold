import { useEffect, useState } from "react"
import { CornerDownLeft, Pencil, Square, X } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Spinner } from "@/components/ui/spinner"
import { ProblemNote } from "./state"

type Phase = "waiting" | "agent" | "tool" | "closed"

export function HomeProgress({ id, since, agent }: { id: string; since: number; agent: string }) {
  const [elapsed, tick] = useState(0)
  const [stopping, setStopping] = useState(false)
  const stop = useAction()
  const { data } = useCall<{ state: Phase }>("home_agent_status", { request_id: id }, 1000)
  useEffect(() => {
    const timer = setInterval(() => tick(Math.floor((Date.now() - since) / 1000)), 1000)
    return () => clearInterval(timer)
  }, [since])
  const state = stopping ? "Stopping…" : data?.state === "tool" ? "Checking locally…" :
    data?.state === "agent" ? "Waiting for " + agent : "Working…"
  return <div className="grid min-w-0 gap-1">
    <div className="flex min-w-0 items-center gap-2 text-xm text-muted-foreground">
      <Spinner className="size-4 shrink-0 text-action-ink" />
      <span role="status" className="truncate" title={state}>{state}</span>
      <span className="shrink-0 text-xs tabular-nums">{Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}</span>
      <Button variant="secondary" size="sm" className="ml-auto" aria-label="Stop response" title="Stop response. Your provider may still charge for this request."
        disabled={stopping || stop.going} onClick={() => stop.run(async () => {
          const reply = await call<{ cancelled: boolean }>("stop_home_agent", { request_id: id })
          if (!reply.cancelled) throw new Error("The agent isn’t ready to stop. Try again if it’s still running.")
          setStopping(true)
        })}><Square className="size-3 fill-current" />Stop</Button>
    </div>
    <ProblemNote problem={stop.problem} />
  </div>
}

export function FollowUps({ queue, disabled, review, edit, remove }: {
  queue: string[]; disabled: boolean; review?: (index: number) => void; edit: (index: number) => void; remove: (index: number) => void
}) {
  return <div className="min-w-0 text-xs">
    <div className="mb-1 text-muted-foreground">Queued for review · {queue.length}</div>
    <ul aria-label="Queued follow-ups" className="max-h-[16dvh] divide-y overflow-y-auto">
      {queue.map((text, i) => <li key={i} className="flex min-w-0 items-center gap-1 py-0.5">
        <span className="mr-auto truncate" dir="auto" title={text}>{text}</span>
        {review && <Button size="xs" variant="outline" disabled={disabled} onClick={() => review(i)}>Review<CornerDownLeft /></Button>}
        <Button size="icon-sm" variant="ghost" aria-label="Edit queued question" title="Edit queued question" disabled={disabled} onClick={() => edit(i)}><Pencil /></Button>
        <Button size="icon-sm" variant="ghost" aria-label="Remove queued question" title="Remove queued question" disabled={disabled} onClick={() => remove(i)}><X /></Button>
      </li>)}
    </ul>
  </div>
}
