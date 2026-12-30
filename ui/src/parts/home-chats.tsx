import { useState } from "react"
import { History, Pencil, Search, Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { ago } from "@/lib/words"
import { ProblemNote } from "./state"

export type ChatSummary = { id: string; title: string; updatedAt: string; count: number }
type Props = {
  project: string | null; current?: string; disabled: boolean
  resume: (chat: ChatSummary) => void; deleted: (id: string) => void
}

export function ChatHistory(props: Props) {
  const [open, show] = useState(false)
  return <Dialog open={open} onOpenChange={show}>
    <DialogTrigger asChild>
      <Button variant="ghost" size="sm" className="px-1.5 text-muted-foreground" disabled={props.disabled}
        aria-label="Chat history" title="Chat history"><History /><span className="hidden @md:inline">History</span></Button>
    </DialogTrigger>
    {open && <HistoryList {...props} close={() => show(false)} />}
  </Dialog>
}

function HistoryList({ project, current, resume, deleted, close }: Props & { close: () => void }) {
  const { data: chats, problem, reload } = useCall<ChatSummary[]>("list_home_chats", { project })
  const [query, search] = useState("")
  const [mode, change] = useState<{ chat: ChatSummary; action: "rename" | "delete" }>()
  const [title, edit] = useState("")
  const action = useAction()
  const results = chats?.filter(chat => chat.title.toLowerCase().includes(query.trim().toLowerCase()))

  function save() {
    if (!mode || action.going) return
    const chat_id = mode.chat.id
    void action.run(async () => {
      if (mode.action === "rename") {
        await call("rename_home_chat", { project, chat_id, title: title.trim() })
        search("")
      } else {
        await call("delete_home_chat", { project, chat_id })
        deleted(chat_id)
      }
      change(undefined)
      reload()
    })
  }

  return <DialogContent className="gap-4 p-5 sm:max-w-[32rem]" onEscapeKeyDown={event => {
    if (mode) {
      event.preventDefault()
      if (!action.going) { change(undefined); action.clear() }
    }
  }}>
    <DialogHeader>
      <DialogTitle>{mode ? mode.action === "rename" ? "Rename chat" : "Delete chat?" : "Chat history"}</DialogTitle>
      <DialogDescription className="[overflow-wrap:anywhere]">
        {mode?.action === "delete" ? <>“{mode.chat.title}” will be deleted from this device.
          {mode.chat.id === current && " This also clears the current draft and queue."} This can’t be undone.</>
          : mode ? "Use a name you can search for later." :
            project ? "Chats saved on this device for the current project." : "Chats saved on this device without a project."}
      </DialogDescription>
    </DialogHeader>
    {mode ? <form className="grid gap-4" onSubmit={e => { e.preventDefault(); save() }}>
      {mode.action === "rename" && <Input autoFocus aria-label="Chat name" value={title} disabled={action.going}
        onChange={e => edit(e.target.value)} onFocus={e => e.currentTarget.select()} />}
      {Array.from(title.trim()).length > 100 && mode.action === "rename" && <p role="status" className="text-xs text-destructive">Use up to 100 characters.</p>}
      <div className="flex justify-end gap-2">
        <Button autoFocus={mode.action === "delete"} type="button" variant="ghost" disabled={action.going}
          onClick={() => { change(undefined); action.clear() }}>Cancel</Button>
        <Button type="submit" variant={mode.action === "delete" ? "destructive" : "default"} loading={action.going}
          disabled={mode.action === "rename" && (!title.trim() || Array.from(title.trim()).length > 100)}>
          {mode.action === "rename" ? "Save name" : "Delete chat"}
        </Button>
      </div>
    </form> : <>
      <div className="relative">
        <Search aria-hidden className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
        <Input type="search" aria-label="Search chats" placeholder="Search by title" className="pl-8" value={query} onChange={e => search(e.target.value)} />
      </div>
      {results?.length ? <ul className="-mx-2 max-h-[min(50dvh,24rem)] divide-y overflow-y-auto">
        {results.map(chat => <li key={chat.id} className="group flex min-w-0 items-center gap-1 py-0.5">
          <button type="button" className="min-w-0 flex-1 rounded-md px-2 py-2 text-left focus-ring-inset hover:bg-control-hover"
            aria-label={chat.title} aria-current={chat.id === current || undefined} title={chat.title}
            onClick={() => { close(); resume(chat) }}>
            <span dir="auto" className="block truncate text-sm font-medium">{chat.title}</span>
            <span className="text-xs text-muted-foreground">
              {chat.id === current && <span className="text-action-ink">Current · </span>}
              {chat.count} {chat.count === 1 ? "turn" : "turns"} · {ago(chat.updatedAt)}
            </span>
          </button>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground" aria-label={"Rename " + chat.title} title="Rename chat"
            onClick={() => { edit(chat.title); change({ chat, action: "rename" }) }}><Pencil /></Button>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground hover:text-destructive" aria-label={"Delete " + chat.title} title="Delete chat"
            onClick={() => change({ chat, action: "delete" })}><Trash2 /></Button>
        </li>)}
      </ul> : !problem && <p role="status" className="py-6 text-center text-sm text-muted-foreground">
        {!chats ? "Loading…" : chats.length ? "No matching chats." : "Your first saved reply will appear here."}
      </p>}
    </>}
    <ProblemNote problem={action.problem || problem} />
  </DialogContent>
}
