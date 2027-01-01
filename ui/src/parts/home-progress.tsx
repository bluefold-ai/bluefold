import { useEffect, useState } from "react"
import { Square } from "lucide-react"
import { call } from "@/api"
import { Button } from "@/components/ui/button"
import { Spinner } from "@/components/ui/spinner"
import { toast } from "@/components/ui/toast"

import { HomeReplyText } from "./home-reply-text"

export type Pending = {
  id: string; question: string; agent: string; since: number; stopping?: boolean
  phase?: "agent" | "tool" | "thinking"; text: string
}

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

export function HomeProgress({ since, agent, stopping, phase, text }: Pending) {
  const [elapsed, tick] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => tick(Math.floor((Date.now() - since) / 1000)), 1000)
    return () => clearInterval(timer)
  }, [since])
  const state = stopping ? "Stopping…" : phase === "tool" ? "Checking locally…" :
    text ? "Responding…" : phase === "agent" ? "Waiting for " + agent : "Working…"
  return <div className="grid min-w-0 grid-cols-1 gap-3">
    <div className="flex min-w-0 items-center gap-2 text-xm text-muted-foreground">
      <img className="size-5" src="/icon.svg" alt="" />
      <span className="font-semibold text-foreground">Yoomi</span>
      <Spinner className="size-3.5 shrink-0" />
      <span role="status" className="truncate" title={state}>{state}</span>
      <span className="shrink-0 text-xs tabular-nums">{Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}</span>
    </div>
    {text && <div dir="auto" aria-live="off" aria-busy="true" data-streaming
      className="min-w-0 text-[0.9375rem] leading-relaxed"><HomeReplyText text={text} streaming /></div>}
  </div>
}
