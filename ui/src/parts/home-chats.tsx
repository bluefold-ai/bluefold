import { useEffect, useRef, useState } from "react"
import { Copy, Star, History, Pencil, Search, Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { ago } from "@/lib/words"
import { ProblemNote } from "./state"

export type ChatSummary = { id: string; title: string; updatedAt: string; count: number; favorite?: boolean }
type Props = {
  project: string | null; current?: string; disabled: boolean
  other: (id: string) => boolean
  hasDraft: (id: string) => boolean
  resume: (chat: ChatSummary) => void; deleted: (id: string) => void
}

export function ChatHistory(props: Props) {
  const [open, show] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (!event.ctrlKey || !event.shiftKey || event.altKey || event.metaKey || event.key.toLowerCase() !== "h"
          || event.defaultPrevented || event.isComposing || event.repeat || !trigger.current?.getClientRects().length
          || document.querySelector('[aria-modal="true"], [role="dialog"], [role="alertdialog"], [role="menu"]')) return
      event.preventDefault()
      trigger.current.click()
    }
    window.addEventListener("keydown", shortcut)
    return () => window.removeEventListener("keydown", shortcut)
  }, [])
  return <Dialog open={open} onOpenChange={show}>
    <DialogTrigger asChild>
      <Button variant="ghost" size="sm" className="px-1.5 text-muted-foreground" disabled={props.disabled}
        ref={trigger} aria-label="Chat history" aria-keyshortcuts="Control+Shift+H" title="Chat history (Ctrl+Shift+H)"><History /><span className="hidden @md:inline">History</span></Button>
    </DialogTrigger>
    {open && <HistoryList {...props} close={() => show(false)} />}
  </Dialog>
}

function HistoryList({ project, current, other, hasDraft, resume, deleted, close }: Props & { close: () => void }) {
  const { data: chats, problem, reload } = useCall<ChatSummary[]>("list_home_chats", { project })
  const list = useRef<HTMLUListElement>(null)
  const field = useRef<HTMLInputElement>(null)
  const [query, search] = useState("")
  const [mode, change] = useState<{ chat: ChatSummary; action: "rename" | "delete" }>()
  const [title, edit] = useState("")
  const action = useAction()
  const results = chats?.filter(chat => chat.title.toLowerCase().includes(query.trim().toLowerCase()))

  function choose(chat: ChatSummary) {
    close()
    resume(chat)
  }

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
        {mode?.action === "delete" ? <>“{mode.chat.title}” and its saved drafts will be deleted from this device.
          {hasDraft(mode.chat.id) && " This also discards unsent messages for this chat."} This can’t be undone.</>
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
        <Input ref={field} type="search" onKeyDown={event => {
          if (event.nativeEvent.isComposing || event.keyCode === 229 || !results?.length) return
          if (event.key === "Enter") {
            event.preventDefault()
            const value = event.currentTarget.value.trim().toLowerCase()
            const match = chats?.find(chat => chat.title.toLowerCase().includes(value))
            if (match) choose(match)
          } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault()
            list.current?.children[event.key === "ArrowDown" ? 0 : results.length - 1]?.querySelector("button")?.focus()
          }
        }} aria-label="Search chats" placeholder="Search by title" className="pl-8" value={query} onChange={e => search(e.target.value)} />
      </div>
      {results?.length ? <ul ref={list} className="-mx-2 max-h-[min(50dvh,24rem)] divide-y overflow-y-auto">
        {results.map((chat, index) => <li key={chat.id} className="group flex min-w-0 items-center gap-1 py-0.5">
          <button type="button" className="min-w-0 flex-1 rounded-md px-2 py-2 text-left focus-ring-inset hover:bg-control-hover"
            aria-label={chat.title} aria-current={chat.id === current || undefined} title={chat.title}
            onClick={() => choose(chat)}
            onKeyDown={event => {
              if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return
              event.preventDefault()
              const next = list.current?.children[index + (event.key === "ArrowDown" ? 1 : -1)]
              if (next) next.querySelector("button")?.focus()
              else field.current?.focus()
            }}>
            <span dir="auto" className="block truncate text-sm font-medium">{chat.title}</span>
            <span className="text-xs text-muted-foreground">
              {chat.id === current && <span className="text-action-ink">Current · </span>}
              {hasDraft(chat.id) && <span className="font-medium text-action-ink" title="Unsent messages in this window only">Draft · </span>}
              {chat.count} {chat.count === 1 ? "turn" : "turns"} · {ago(chat.updatedAt)}
            </span>
          </button>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground" disabled={action.going}
            aria-pressed={!!chat.favorite} aria-label={"Star " + chat.title} title={chat.favorite ? "Remove star" : "Star chat"}
            onClick={() => action.run(async () => {
              await call("favorite_home_chat", { project, chat_id: chat.id, favorite: !chat.favorite })
              reload()
            })}><Star className={chat.favorite ? "fill-current text-action-ink" : ""} /></Button>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground" disabled={action.going}
            aria-label={"Duplicate " + chat.title} title="Duplicate chat" onClick={() => action.run(async () => {
              const copy = await call<ChatSummary>("copy_home_chat", { project, chat_id: chat.id })
              choose(copy)
            })}><Copy /></Button>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground" aria-label={"Rename " + chat.title} title="Rename chat"
            onClick={() => { edit(chat.title); change({ chat, action: "rename" }) }}><Pencil /></Button>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground hover:text-destructive" aria-label={"Delete " + chat.title} disabled={other(chat.id)} title={other(chat.id) ? "Close the other view first" : "Delete chat"}
            onClick={() => change({ chat, action: "delete" })}><Trash2 /></Button>
        </li>)}
      </ul> : !problem && <p role="status" className="py-6 text-center text-sm text-muted-foreground">
        {!chats ? "Loading…" : chats.length ? "No matching chats." : "Your first saved reply will appear here."}
      </p>}
    </>}
    {!mode && !!results?.length && <p className="text-xs text-muted-foreground">
      {results.some(chat => hasDraft(chat.id)) ? "Drafts stay in this window until you close it or switch projects." : "↑ ↓ to select · Enter to open"}
    </p>}
    <ProblemNote problem={action.problem || problem} />
  </DialogContent>
}
