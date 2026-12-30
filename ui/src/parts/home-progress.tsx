import { useEffect, useState } from "react"
import { Square } from "lucide-react"
import { call, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Spinner } from "@/components/ui/spinner"
import { toast } from "@/components/ui/toast"

type Phase = "waiting" | "agent" | "tool" | "closed"

export function StopResponse({ id, stopping, stopped }: { id: string; stopping?: boolean; stopped: () => void }) {
  const [busy, setBusy] = useState(false)
  async function stop() {
    setBusy(true)
    try {
      const reply = await call<{ cancelled: boolean }>("stop_home_agent", { request_id: id })
      if (reply.cancelled) stopped()
      else toast.error("The agent isn’t ready to stop. Try again if it’s still running.")
    } catch (e) {
      toast.error(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }
  return <Button variant="secondary" size="sm" aria-label="Stop response"
    title="Stop response. Your provider may still charge for this request."
    disabled={stopping || busy} onClick={stop}><Square className="size-3 fill-current" />Stop</Button>
}

export function HomeProgress({ id, since, agent, stopping }: { id: string; since: number; agent: string; stopping?: boolean }) {
  const [elapsed, tick] = useState(0)
  const { data } = useCall<{ state: Phase }>("home_agent_status", { request_id: id }, 1000)
  useEffect(() => {
    const timer = setInterval(() => tick(Math.floor((Date.now() - since) / 1000)), 1000)
    return () => clearInterval(timer)
  }, [since])
  const state = stopping ? "Stopping…" : data?.state === "tool" ? "Checking locally…" :
    data?.state === "agent" ? "Waiting for " + agent : "Working…"
  return <div className="flex min-w-0 items-center gap-2 text-xm text-muted-foreground">
    <Spinner className="size-4 shrink-0 text-action-ink" />
    <span role="status" className="truncate" title={state}>{state}</span>
    <span className="shrink-0 text-xs tabular-nums">{Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}</span>
  </div>
}
