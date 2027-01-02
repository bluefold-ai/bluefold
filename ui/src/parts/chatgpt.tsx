import { useEffect, useState } from "react"
import { call, type Agent } from "@/api"
import { Button } from "@/components/ui/button"

type Login = { state: "idle" | "waiting" | "done" | "failed" | "cancelled"; message: string }

export function ChatGPTConnection({ agents, discover }: { agents: Agent[]; discover: (refresh: boolean) => void }) {
  const [waiting, wait] = useState<boolean>()
  const [busy, setBusy] = useState(false)
  const [message, show] = useState("")
  const profiles = agents.filter(a => a.chatgpt)

  useEffect(() => {
    if (waiting === false) return
    let stopped = false
    let timer: number
    async function poll() {
      try {
        const result = await call<Login>("chatgpt_login")
        if (stopped) return
        if (waiting || result.state === "waiting") show(result.message)
        if (result.state === "done" && waiting) discover(true)
        wait(result.state === "waiting")
        if (result.state === "waiting") timer = window.setTimeout(poll, 1000)
      } catch (error) {
        if (stopped) return
        show((error as Error).message)
        wait(false)
      }
    }
    void poll()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [waiting, discover])

  async function act(action: "start" | "cancel" | "disconnect" | "refresh", account?: string) {
    setBusy(true)
    show("")
    try {
      if (action === "disconnect") {
        const result = await call<{ revoked: boolean }>("chatgpt_sign_out", { account })
        show(result.revoked ? "Signed out." : "Signed out locally. Check connected apps in ChatGPT to revoke access.")
        discover(true)
      } else if (action === "refresh") {
        await call("agent_choices", { agent: account, refresh: "all" })
        discover(true)
        show("Models refreshed.")
      } else {
        const result = await call<Login>("chatgpt_login", { action, account })
        show(result.message)
        wait(result.state === "waiting")
      }
    } catch (error) {
      show((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return <section aria-label="ChatGPT" className="grid gap-2 text-xs text-muted-foreground">
    <div className="flex flex-wrap items-center gap-3">
      <Button size="sm" variant="outline" disabled={busy || waiting === undefined} onClick={() => void act(waiting ? "cancel" : "start")}>
        {waiting ? "Cancel sign-in" : "Continue with ChatGPT"}
      </Button>
      <p className="flex-1 min-w-48">Requests you send with ChatGPT go to OpenAI and count toward your plan. No CLI required.</p>
    </div>
    {profiles.map(a => <div key={a.id} className="flex flex-wrap items-center gap-2">
      <span className="break-all">{a.account}</span>
      {a.signedIn && <Button size="sm" variant="ghost" disabled={busy || waiting} onClick={() => void act("refresh", a.id)}>Refresh models</Button>}
      <Button size="sm" variant="ghost" disabled={busy || waiting} onClick={() => void act("start", a.id)}>{a.signedIn ? "Reconnect" : "Sign in again"}</Button>
      {a.signedIn && <Button size="sm" variant="ghost" disabled={busy || waiting} onClick={() => void act("disconnect", a.id)}>Sign out</Button>}
    </div>)}
    {message && <p role="status">{message}</p>}
  </section>
}
