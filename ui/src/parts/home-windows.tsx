import { Activity, useCallback, useState, type ReactNode } from "react"
import { PanelsTopLeft, Plus, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Spinner } from "@/components/ui/spinner"

type State = { title: string; chatId?: string; running: boolean; failed: boolean; dirty: boolean }
type Window = State & { key: number; unread?: boolean }
export type WindowControls = {
  visible: boolean; update: (state: State) => void; switchTo: (key: number) => void
  windows: Window[]; current: number; create: () => void; close: () => void
}

const blank = (key: number): Window => ({ key, title: "New chat", running: false, failed: false, dirty: false })

// Only the visible pane owns effects and keyboard handlers. The approved POST
// belongs to the individual pane and can finish while its effects are hidden.
export function ChatWindows({ children }: { children: (controls: WindowControls) => ReactNode }) {
  const [state, set] = useState({ current: 0, next: 1, windows: [blank(0)] })
  const switchTo = (current: number) => set(s => ({ ...s, current,
    windows: s.windows.map(w => w.key === current ? { ...w, unread: false } : w) }))
  const create = () => set(s => ({ current: s.next, next: s.next + 1, windows: [...s.windows, blank(s.next)] }))
  const close = () => set(s => {
    const windows = s.windows.filter(w => w.key !== s.current)
    return windows.length ? { ...s, windows, current: windows[windows.length - 1].key } : s
  })
  const update = useCallback((key: number, value: State) => {
    set(s => ({ ...s, windows: s.windows.map(w => w.key !== key ? w : { ...w, ...value,
      unread: s.current !== key && (w.unread || w.running && !value.running) }) }))
  }, [])
  return state.windows.map(w =>
    <Activity key={w.key} mode={w.key === state.current ? "visible" : "hidden"}>
      {children({ ...state, visible: w.key === state.current, create, close, switchTo,
        update: value => update(w.key, value) })}
    </Activity>)
}

export function WindowMenu({ controls, busy }: { controls: WindowControls; busy: boolean }) {
  const { windows, current, switchTo, close, create } = controls
  const active = windows.find(w => w.key === current)!
  if (windows.length === 1 && !busy) return null
  const unread = windows.some(w => w.key !== current && w.unread)
  return <DropdownMenu>
    <DropdownMenuTrigger asChild>
      <Button size="sm" variant="ghost" aria-label="Open chats" title="Open chats" className="relative px-1.5">
        <PanelsTopLeft />{windows.length}
        {unread && <span className="absolute top-0 right-0 size-2 rounded-full bg-action-ink" aria-label="New reply" />}
      </Button>
    </DropdownMenuTrigger>
    <DropdownMenuContent align="end" className="max-h-[60dvh] w-80 overflow-y-auto max-w-[calc(100vw-2rem)]">
      {windows.map(w => <DropdownMenuItem key={w.key} disabled={w.key === current} onSelect={() => switchTo(w.key)}>
        {w.running && <Spinner className="size-3 shrink-0" />}
        <span dir="auto" title={w.title} className="line-clamp-2 min-w-0 flex-1 [overflow-wrap:anywhere]">{w.title}</span>
        <span className="text-xs text-muted-foreground">{w.running ? "Running" : w.failed ? "Failed" : w.unread ? "New reply" : w.key === current ? "Current" : w.dirty ? "Draft" : ""}</span>
      </DropdownMenuItem>)}
      <DropdownMenuItem onSelect={create}><Plus />Open new chat</DropdownMenuItem>
      {windows.length > 1 && !busy && !active.dirty && <DropdownMenuItem onSelect={close}><X />Close this view</DropdownMenuItem>}
    </DropdownMenuContent>
  </DropdownMenu>
}
