import { useCallback, useEffect, useRef, useState } from "react"
import { ArrowLeft, Bell, CheckCheck, CircleAlert, CircleCheck, Info, Megaphone, RefreshCw, Send, Settings2, SquarePen, TriangleAlert, X } from "lucide-react"
import { Popover } from "radix-ui"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { menuPanel } from "@/components/ui/menu-styles"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Textarea } from "@/components/ui/textarea"
import { toast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import { ago, moment } from "@/lib/words"
import { usePreferences } from "@/parts/preferences"
import { AnnouncementToggle, NotificationSettings } from "@/parts/settings"

const sources = { announcement: "Yoomi announcement", local: "Local message", task: "Background task" }
const levels = { info: Info, success: CircleCheck, warning: TriangleAlert, error: CircleAlert }
const tones = { info: "text-action-ink", success: "text-success", warning: "text-warning", error: "text-destructive" }
type Notice = {
  id: string; source: keyof typeof sources; level: keyof typeof levels
  title: string; body: string; createdAt: string; read: boolean
}
type Inbox = { revision: string; items: Notice[] | null; checkedAt: string | null; failed: boolean }
type View = "Notifications" | "New local message" | "Notification settings"

function useInbox() {
  const { prefs, saving, error } = usePreferences()
  const [items, setItems] = useState<Notice[]>()
  const [failed, setFailed] = useState(false)
  const [checked, setChecked] = useState<string | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const revision = useRef<string | undefined>(undefined)
  const sequence = useRef(0)
  // Poll only this computer. Other windows, the CLI and workers share the same inbox.
  const refresh = useCallback(async () => {
    const request = ++sequence.current
    try {
      const result = await call<Inbox>("notification_inbox", { revision: revision.current })
      if (request !== sequence.current) return
      revision.current = result.revision
      if (result.items) setItems(result.items)
      setChecked(result.checkedAt)
      setFailed(result.failed)
      setUnavailable(false)
    } catch {
      if (request === sequence.current) setUnavailable(true)
    }
  }, [])
  useEffect(() => {
    void refresh()
    const timer = window.setInterval(refresh, 5000)
    window.addEventListener("focus", refresh)
    return () => {
      sequence.current++
      clearInterval(timer)
      window.removeEventListener("focus", refresh)
    }
  }, [refresh])

  // The local service enforces consent and the interval across concurrent windows.
  const automatic = prefs.automaticAnnouncements && !saving && !error
  useEffect(() => {
    if (!automatic) return
    let closed = false
    let timer: number
    async function check() {
      try { await call("check_announcements", { automatic: true }) }
      catch { /* The inbox shows a quiet retry instead of interrupting work. */ }
      if (closed) return
      void refresh()
      timer = window.setTimeout(check, 15 * 60 * 1000)
    }
    void check()
    return () => { closed = true; clearTimeout(timer) }
  }, [automatic, refresh])
  return { items, checked, failed, unavailable, refresh }
}

function Message({ item, expanded, onOpen, onDismiss }: {
  item: Notice; expanded: boolean; onOpen: () => void; onDismiss: () => void
}) {
  const Icon = item.source === "announcement" ? Megaphone : levels[item.level]
  return <li className="relative">
    <button type="button" onClick={onOpen} aria-expanded={expanded}
      className="focus-ring-inset block w-full rounded-md py-3 pr-3 pl-9 text-left hover:bg-ghost-hover">
      <Icon aria-hidden className={cn("absolute top-3.5 left-2 size-4", tones[item.level])} />
      <span className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
        <span>{sources[item.source]}</span>
        <time dateTime={item.createdAt} title={moment(item.createdAt)} className="ml-auto">{ago(item.createdAt)}</time>
        {!item.read && <span className="size-1.5 rounded-full bg-action"><span className="sr-only">Unread</span></span>}
      </span>
      <span className={cn("mt-1 block text-xm font-medium wrap-anywhere", !expanded && "line-clamp-2")}>{item.title}</span>
      <span className={cn("mt-0.5 block text-xm leading-5 whitespace-pre-wrap wrap-anywhere", !expanded && "line-clamp-2 text-muted-foreground")}>{item.body}</span>
    </button>
    {expanded && <div className="flex justify-end px-2 pb-2">
      <Button variant="ghost" size="xs" onClick={onDismiss}><X />Dismiss</Button>
    </div>}
  </li>
}

export function NotificationCenter() {
  const { prefs, error, retry } = usePreferences()
  const { items, checked, failed, unavailable, refresh } = useInbox()
  const [open, setOpen] = useState(false)
  const [view, setView] = useState<View>("Notifications")
  const [filter, setFilter] = useState("All")
  const [expanded, expand] = useState("")
  const [title, setTitle] = useState("")
  const [body, setBody] = useState("")
  const action = useAction()
  const check = useAction()
  const seen = useRef<Set<string> | null>(null)
  const unread = items?.filter(row => !row.read) ?? []
  const visible = filter === "Unread" ? items?.filter(row => !row.read || row.id === expanded)
    : filter === "Official" ? items?.filter(row => row.source === "announcement") : items
  const toRead = visible?.filter(row => !row.read).map(row => row.id) ?? []
  const inbox = view === "Notifications"

  useEffect(() => {
    if (!items) return
    const previous = seen.current
    seen.current = new Set(items.map(item => item.id))
    // Never replay a backlog on launch or toast over an open inbox or focused reader.
    if (!previous || !prefs.notificationBanners || open || !document.hasFocus() || document.body.hasAttribute("data-reading-focus")) return
    const incoming = items.filter(item => !item.read && !previous.has(item.id))
    if (!incoming.length) return
    const first = incoming[0]
    toast[first.level](incoming.length === 1 ? first.title : incoming.length + " new notifications", {
      description: incoming.length === 1 ? sources[first.source] : "Across your projects",
      action: { label: "Open inbox", onClick: () => { setFilter("All"); setView("Notifications"); setOpen(true) } },
    })
  }, [items, open, prefs.notificationBanners])

  function show(page: View) {
    setView(page)
    action.clear()
    check.clear()
  }
  function change(name: string, args: object, then?: () => void) {
    void action.run(async () => {
      await call(name, args)
      then?.()
      await refresh()
    })
  }
  function sync() {
    void check.run(async () => {
      try { await call("check_announcements") }
      finally { await refresh() }
    })
  }
  const label = unread.length ? "Notifications, " + unread.length + " unread" : "Notifications"
  return <Popover.Root open={open} onOpenChange={value => {
    setOpen(value)
    if (value) { show("Notifications"); setFilter("All"); expand(""); void refresh() }
  }}>
    <Popover.Trigger asChild>
      <Button size="icon" variant="ghost" title={label} aria-label={label} className="relative text-muted-foreground hover:text-foreground">
        <Bell className="size-4" />
        {!!unread.length && <span aria-hidden className="absolute -top-0.5 -right-0.5 min-w-3.5 rounded-full bg-action px-0.5 text-center text-[10px] leading-3.5 font-semibold text-white">
          {unread.length > 99 ? "99+" : unread.length}
        </span>}
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content aria-label="Notifications" align="end" sideOffset={6} collisionPadding={8}
        className={cn(menuPanel, "flex max-h-[min(36rem,var(--radix-popover-content-available-height))] w-96 max-w-[calc(100vw-1rem)] flex-col bg-popover p-0")}>
        <header className="flex items-center gap-1 border-b border-border px-3 py-2.5">
          {!inbox && <Button size="icon-sm" variant="ghost" aria-label="Back to notifications" onClick={() => show("Notifications")}><ArrowLeft /></Button>}
          <h2 className="mr-auto ml-1 text-sm font-semibold">{view}</h2>
          {inbox && <>
            <Button variant="ghost" size="icon-sm" aria-label="New local message" title="New local message" onClick={() => show("New local message")}><SquarePen /></Button>
            <Button variant="ghost" size="icon-sm" aria-label="Notification settings" title="Notification settings" onClick={() => show("Notification settings")}><Settings2 /></Button>
          </>}
          <Popover.Close asChild><Button variant="ghost" size="icon-sm" aria-label="Close notifications"><X /></Button></Popover.Close>
        </header>
        {view === "Notification settings" && <div className="divide-y divide-border overflow-auto px-4 py-1"><NotificationSettings /></div>}
        {view === "New local message" && <form className="grid gap-3 overflow-auto p-4" onSubmit={e => {
          e.preventDefault()
          if (action.going || !title.trim() || !body.trim()) return
          change("send_notification", { title, body }, () => {
            setTitle(""); setBody(""); setFilter("All"); expand(""); show("Notifications")
          })
        }}>
          <p className="text-xm text-muted-foreground">Visible in all projects using this Yoomi profile. This message stays on this computer.</p>
          <Input autoFocus required maxLength={100} placeholder="Title" aria-label="Message title" value={title} onChange={e => setTitle(e.target.value)} />
          <Textarea required maxLength={1000} className="max-h-44 min-h-24" placeholder="Message" aria-label="Message body" value={body} onChange={e => setBody(e.target.value)} />
          <div className="flex items-center justify-end gap-2">
            <Button type="button" variant="ghost" size="sm" onClick={() => { setTitle(""); setBody(""); show("Notifications") }}>Cancel</Button>
            <Button type="submit" size="sm" loading={action.going} disabled={!title.trim() || !body.trim()}><Send />Send locally</Button>
          </div>
        </form>}
        {inbox && <>
          <div className="flex flex-wrap items-center justify-between gap-1 px-3 pt-3">
            <SegmentedControl aria-label="Filter notifications" value={filter} onValueChange={value => { setFilter(value); expand("") }}>
              {["All", "Unread", "Official"].map(name => <SegmentedControlItem key={name} value={name} className="px-2 text-xs">{name}</SegmentedControlItem>)}
            </SegmentedControl>
            {!!toRead.length && <Button size="xs" variant="outline" disabled={action.going}
              onClick={() => change("mark_notifications_read", { ids: toRead }, () => expand(""))}><CheckCheck />{filter === "Official" ? "Mark read" : "Mark all read"}</Button>}
          </div>
          <div className="min-h-0 overflow-y-auto overscroll-contain p-2">
            {filter === "Official" && <div className="mx-2 border-b border-border"><AnnouncementToggle /></div>}
            {unavailable && <div role="alert" className="flex items-center justify-between p-2 text-xm">Could not load notifications.<Button size="xs" onClick={refresh}>Retry</Button></div>}
            {visible?.length ? <ul className="divide-y divide-border">
              {visible.map(row => <Message key={row.id} item={row} expanded={expanded === row.id}
                onOpen={() => {
                  expand(expanded === row.id ? "" : row.id)
                  if (!row.read) change("mark_notifications_read", { ids: [row.id] })
                }}
                onDismiss={() => change("dismiss_notification", { id: row.id }, () => expand(""))} />)}
            </ul> : !unavailable && <div className="grid justify-items-center gap-1 px-4 py-8 text-center">
              <Bell className="mb-2 size-5 text-muted-foreground" />
              <p role="status" className="text-xm font-medium">{!items ? "Loading…" : filter === "Unread" ? "You're all caught up" : filter === "Official" ? "No active announcements" : "No notifications yet"}</p>
              {filter === "All" && <p className="text-xs leading-5 text-muted-foreground">Announcements and messages from all projects appear here.</p>}
            </div>}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-1 border-t border-border px-3 py-2">
            <span className="text-xs text-muted-foreground">{checked ? "Checked " + ago(checked) : "Official news from GitHub"}</span>
            <Button size="xs" variant="ghost" disabled={check.going} onClick={sync} aria-label="Check for announcements">
              <RefreshCw className={check.going ? "animate-spin" : ""} />{check.going ? "Checking…" : "Check now"}
            </Button>
            {(failed || check.problem) && <p role="status" className="w-full px-1 py-1 text-xs text-muted-foreground">
              {check.problem?.message ?? "Last check failed. Check your connection and try again."}
            </p>}
          </div>
        </>}
        {error && (view === "Notification settings" || inbox && filter === "Official") && <p role="alert" className="px-4 py-2 text-xs">
          {error} <Button size="xs" onClick={retry}>Retry</Button>
        </p>}
        {action.problem && <p role="alert" className="p-3 text-xs text-destructive">{action.problem.message}</p>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
