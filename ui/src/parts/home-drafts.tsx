import { useState } from "react"
import { NotebookPen, Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { ago } from "@/lib/words"
import { ProblemNote } from "./state"
import type { Source } from "./home-evidence"

type TextDraft = { question: string; source: Source | null; queue: string[] }
export type SavedDraft = TextDraft & { id: string; chatId: string | null; updated: string }
type Props = {
  project: string | null; current?: string; payload: TextDraft
  canRestore: boolean; restore: (draft: SavedDraft) => Promise<void>
}

export function Drafts(props: Props) {
  const [open, show] = useState(false)
  return <Dialog open={open} onOpenChange={show}>
    <DialogTrigger asChild>
      <Button variant="ghost" size="icon-sm" title="Save or reopen a draft" aria-label="Saved drafts"><NotebookPen /></Button>
    </DialogTrigger>
    {open && <DraftList {...props} close={() => show(false)} />}
  </Dialog>
}

function DraftList({ project, current, payload, restore, canRestore, close }: Props & { close: () => void }) {
  const { data, reload, problem } = useCall<SavedDraft[]>("list_home_drafts", { project })
  const action = useAction()
  const [deleting, choose] = useState("")
  const [saved, mark] = useState(false)
  return <DialogContent>
    <DialogHeader>
      <DialogTitle>Saved drafts</DialogTitle>
      <DialogDescription>Save a copy of your message and queue on this device. Text is stored without encryption. Files and approvals are excluded.</DialogDescription>
    </DialogHeader>
    {(payload.question.trim() || payload.queue.length > 0) && <Button variant="outline" disabled={action.going || saved}
      onClick={() => action.run(async () => {
        await call("save_home_draft", { project, chat_id: current, payload })
        mark(true)
        reload()
      })}>{saved ? "Draft saved" : "Save a copy"}</Button>}
    {!canRestore && !!data?.length && <p className="text-xs text-muted-foreground">Open an empty editor to restore a saved draft.</p>}
    <ul className="max-h-[45dvh] divide-y overflow-auto">
      {data?.map(item => <li key={item.id} className="flex min-w-0 items-center gap-1 py-1">
        <button className="min-w-0 flex-1 rounded-md p-2 text-left hover:bg-control-hover focus-ring-inset disabled:opacity-60"
          disabled={!canRestore || action.going} onClick={() => action.run(async () => { await restore(item); close() })}>
          <span className="block truncate text-sm">{item.question || item.queue[0]}</span>
          <span className="text-xs text-muted-foreground">{ago(item.updated)} · {item.queue.length} queued {item.source && "· " + item.source.label}</span>
        </button>
        {deleting === item.id ? <>
          <Button size="xs" variant="ghost" onClick={() => choose("")}>Cancel</Button>
          <Button size="xs" variant="destructive" disabled={action.going} onClick={() => action.run(async () => {
            await call("delete_home_draft", { project, draft_id: item.id })
            reload()
          })}>Delete draft</Button>
        </> : <Button size="icon-sm" variant="ghost" aria-label="Delete saved draft" onClick={() => choose(item.id)}><Trash2 /></Button>}
      </li>)}
    </ul>
    {data?.length === 0 && <p className="text-sm text-muted-foreground">No saved drafts in this project.</p>}
    <ProblemNote problem={action.problem || problem} />
  </DialogContent>
}
