import { useState } from "react"
import { ArrowDown, ArrowUp, Pencil, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Textarea } from "@/components/ui/textarea"
import type { Worker } from "@/lib/team"

export type QueueChange = {
  action: "edit_queued" | "remove_queued" | "move_earlier" | "move_later" | "steer_queued" | "discard_queue" | "hold_queue" | "resume_queue"
  position?: number
  text?: string
  approved?: boolean
}

type Edit = { position: number; text: string; hold: string; before?: string }

export function MessageQueue({ worker, blocked, change, runNext }: {
  worker: Worker
  blocked: boolean
  runNext: () => void
  change: (request: QueueChange, done?: (updated: Worker) => void) => void
}) {
  const [edit, setEdit] = useState<Edit>()
  const { queue, inboxStamp, queueHold } = worker
  const running = worker.state === "waiting" || worker.state === "running"
  function startEdit(position: number) {
    const text = queue[position]
    if (queueHold) return setEdit({ position, text, hold: queueHold })
    // Only open the editor once automatic dispatch has stopped on the worker.
    change({ action: "hold_queue" }, updated => {
      if (updated.queueHold) setEdit({ position, text, hold: updated.queueHold, before: inboxStamp })
    })
  }
  // The original job may finish without changing the held queue. Only a
  // different queue (or another window releasing it) invalidates the edit.
  if (edit) {
    const stale = edit.hold !== queueHold && (!edit.before || edit.before !== inboxStamp)
    function cancel() { setEdit(undefined) }
    return <div className="grid min-w-0 gap-1 border-t pt-2 text-xs">
      <div className="flex items-center justify-between gap-1">
        <span>Editing queued message {edit.position + 1}</span>
        <div className="flex items-center gap-1">
          {stale && <CopyButton label="Copy unsaved edit" size="icon-xs" value={edit.text}/>}
          <Button size="xs" variant="ghost" onClick={cancel}>Cancel</Button>
          <Button size="xs" disabled={blocked || stale || !edit.text.trim()}
            onClick={() => change({ action: "edit_queued", position: edit.position, text: edit.text.trim(), approved: true },
              () => setEdit(current => current === edit ? undefined : current))}>Save</Button>
        </div>
      </div>
      {stale ? <p role="status" className="text-warning">The queue changed. Copy your edit before closing.</p>
        : <p className="text-muted-foreground">The queue stays paused until you resume it.</p>}
      <Textarea autoFocus aria-label="Queued message" className="max-h-[14dvh] min-h-12 resize-none" maxLength={4000}
        value={edit.text} onChange={e => setEdit({ ...edit, text: e.target.value })}
        onKeyDown={e => { if (e.key === "Escape" && !e.nativeEvent.isComposing) cancel() }}/>
    </div>
  }
  if (!queue.length) return null
  return <div className="min-w-0 border-t pt-1.5 text-xs">
    <div className="flex items-center justify-between gap-1">
      <span className="mr-auto">{queueHold ? "Queue paused" : running ? "Queued for the next turn" : "Waiting for review"}</span>
      {running && inboxStamp && <Button variant="outline" size="xs" disabled={blocked} onClick={() =>
        change(queueHold ? { action: "resume_queue", approved: true } : { action: "hold_queue" })}>
        {queueHold ? "Resume queue" : "Pause queue"}
      </Button>}
      {!running && inboxStamp && <Button variant="outline" size="xs" disabled={blocked || !!worker.terminal?.running || worker.applied}
        onClick={runNext}>Review next</Button>}
      {(queue.length > 1 || !inboxStamp) && <Button size="xs" variant="ghost" disabled={blocked}
        onClick={() => change({ action: "discard_queue" })}>Clear queue</Button>}
    </div>
    <ol aria-label="Queued follow-ups" className="mt-1 max-h-28 overflow-auto">
      {queue.map((text, position) => {
        const n = position + 1
        return <li key={position} className="flex items-start gap-1 py-0.5">
          <span className="w-4 shrink-0 pt-1 text-muted-foreground tabular-nums">{n}.</span>
          <details className="group min-w-0 flex-1 pt-1 text-muted-foreground open:text-foreground">
            <summary className="cursor-pointer list-none truncate rounded-sm focus-ring-inset group-open:whitespace-pre-wrap group-open:[overflow-wrap:anywhere] hover:text-foreground"
              title={text}>{text}</summary>
          </details>
          {inboxStamp && <div className="flex shrink-0 items-center">
            {worker.canSteer && <Button size="xs" variant="outline" disabled={blocked}
              aria-label={"Steer now with queued message " + n} onClick={() => change({ action: "steer_queued", position, approved: true })}>Steer now</Button>}
            {queue.length > 1 && <>
              <Button size="icon-xs" variant="ghost" disabled={blocked || !position} title="Move earlier"
                aria-label={"Move queued message " + n + " earlier"} onClick={() => change({ action: "move_earlier", position })}><ArrowUp/></Button>
              <Button size="icon-xs" variant="ghost" disabled={blocked || n === queue.length} title="Move later"
                aria-label={"Move queued message " + n + " later"} onClick={() => change({ action: "move_later", position })}><ArrowDown/></Button>
            </>}
            <Button size="icon-xs" variant="ghost" disabled={blocked} title="Edit" aria-label={"Edit queued message " + n}
              onClick={() => startEdit(position)}><Pencil/></Button>
            <Button size="icon-xs" variant="ghost" disabled={blocked} title="Remove" aria-label={"Remove queued message " + n}
              onClick={() => change({ action: "remove_queued", position })}><X/></Button>
          </div>}
        </li>
      })}
    </ol>
  </div>
}
