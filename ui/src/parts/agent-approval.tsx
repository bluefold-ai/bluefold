import { useEffect, useState, type Ref } from "react"
import { Button } from "@/components/ui/button"
import type { Choice } from "@/parts/agent-choice"
import { AgentFields, profileName, useTaskAgent } from "@/parts/agent-switcher"

type Selection = Choice & { agent: string }

// Each preview owns its approval. Changing agent, model, effort or payload requires a fresh choice.
export function Approval({ label, action, description, ready, busy, send, back, selection, sendRef }: {
  label: string; action: string; description: string; ready: boolean; busy: boolean
  selection?: ReturnType<typeof useTaskAgent>
  sendRef?: Ref<HTMLButtonElement>
  back?: () => void
  /** `name` is the same label the person approved. */
  send: (agent: Selection, name: string) => void
}) {
  const own = useTaskAgent(label)
  const task = selection ?? own
  const { active, title, names } = task
  const [approved, setApproved] = useState(false)
  const name = [title, profileName(task.selected), names.model, names.effort].filter(Boolean).join(" · ")
  useEffect(() => setApproved(false), [active?.agent, task.selected?.profile?.id, active?.model, active?.effort, ready])
  return <div className={"grid min-w-0 gap-3" + (sendRef ? " border-t pt-3" : "")}>
    <label className="flex items-start gap-2">
      <input type="checkbox" className="mt-1 shrink-0" checked={approved} disabled={!ready || !active || busy}
        onChange={e => setApproved(e.target.checked)} />
      <span>{description} {active ? name : "the selected agent"}. My provider may charge for this.</span>
    </label>
    <div className={"flex min-w-0 flex-wrap items-center gap-2" + (sendRef ? " justify-between" : "")}>
      {back && <Button variant="ghost" disabled={busy} onClick={back}>Back to editing</Button>}
      {!selection && <AgentFields task={task} label={label} disabled={busy} />}
      <Button ref={sendRef} aria-keyshortcuts={sendRef ? "Control+Enter Meta+Enter" : undefined} disabled={!approved || !ready || !active || busy} loading={busy}
        onClick={() => { if (active && approved && ready && !busy) { setApproved(false); send({ agent: active.agent, model: active.model, effort: active.effort, ...(active.routingTask && { routingTask: active.routingTask }) }, name) } }}>
        {action}
        {sendRef && <kbd aria-hidden className="ml-1 hidden font-sans text-xs @md:inline">{navigator.userAgent.includes("Macintosh") ? "⌘" : "Ctrl"} Enter</kbd>}
      </Button>
    </div>
  </div>
}
