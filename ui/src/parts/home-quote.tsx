import { useEffect, useRef, useState, type RefObject } from "react"
import { flushSync } from "react-dom"
import { TextQuote } from "lucide-react"
import { Button } from "@/components/ui/button"
import { toast } from "@/components/ui/toast"
import { quoteDraft } from "@/lib/home-quote"

function selectedReply(log: HTMLElement) {
  const selection = document.getSelection()
  if (!selection || selection.isCollapsed || selection.rangeCount !== 1) return
  const range = selection.getRangeAt(0)
  const node = range.commonAncestorContainer
  const root = (node instanceof Element ? node : node.parentElement)?.closest("[data-quotable]")
  if (!root || !log.contains(root)) return
  // Selection.toString() preserves rendered line breaks between paragraphs and table rows.
  for (const control of root.querySelectorAll("button, [role=button], .sr-only")) {
    if (control.textContent?.trim() && range.intersectsNode(control)) return
  }
  const text = selection.toString()
  if (!text.trim()) return
  const box = log.getBoundingClientRect()
  const lines = Array.from(range.getClientRects()).filter(r => r.width && r.height &&
    r.bottom > box.top && r.top < box.bottom && r.right > box.left && r.left < box.right)
  const first = lines[0], last = lines.at(-1)
  if (!first || !last) return
  const above = first.top - box.top >= 40
  const anchor = above ? first : last
  const x = anchor.left + anchor.width / 2 - box.left
  const top = above ? first.top - box.top - 6 : Math.min(last.bottom - box.top + 6, box.height - 36)
  const transform = `translate(clamp(4px, ${x}px - 50%, ${box.width - 4}px - 100%), ${above ? "-100%" : "0"})`
  return { text, style: { top, transform } }
}

export function HomeQuote({ thread, input, question, edit, disabled }: {
  thread: RefObject<HTMLDivElement | null>; input: RefObject<HTMLTextAreaElement | null>
  question: string; edit: (value: string) => void; disabled: boolean
}) {
  const button = useRef<HTMLButtonElement>(null)
  const [quote, show] = useState<ReturnType<typeof selectedReply>>()
  useEffect(() => {
    const log = thread.current
    if (disabled || !log) { show(undefined); return }
    const events = new AbortController()
    const { signal } = events
    let dragging = false
    const update = () => {
      if (!dragging && document.activeElement !== button.current) show(selectedReply(log))
    }
    document.addEventListener("selectionchange", update, { signal })
    document.addEventListener("pointerdown", e => {
      if (button.current?.contains(e.target as Node)) return
      dragging = log.contains(e.target as Node)
      show(undefined)
    }, { signal })
    function finish() {
      if (!dragging) return
      dragging = false
      update()
    }
    window.addEventListener("pointerup", finish, { signal })
    window.addEventListener("pointercancel", finish, { signal })
    const reposition = () => { if (button.current) show(selectedReply(log)) }
    log.addEventListener("scroll", reposition, { signal, capture: true })
    const observer = new ResizeObserver(reposition)
    observer.observe(log)
    if (log.firstElementChild) observer.observe(log.firstElementChild)
    document.addEventListener("keydown", e => {
      if (!button.current || e.defaultPrevented || e.isComposing) return
      if (e.key === "Escape") {
        if (document.activeElement === button.current) log.focus({ preventScroll: true })
        show(undefined)
      } else if (e.key === "Tab" && !e.shiftKey && (document.activeElement === document.body || log.contains(document.activeElement))) {
        e.preventDefault()
        button.current.focus({ preventScroll: true })
      }
    }, { signal })
    return () => { events.abort(); observer.disconnect() }
  }, [thread, disabled])

  if (!quote || disabled) return null
  return <Button ref={button} type="button" size="sm" variant="secondary" style={quote.style}
    className="absolute left-0 z-10 border bg-card text-xs shadow-sm"
    onMouseDown={e => e.preventDefault()} onBlur={() => show(undefined)} onClick={() => {
      const draft = quoteDraft(question, quote.text)
      if (!draft) return toast.error("Select a shorter passage or shorten your draft. Questions can have up to 1,200 characters.")
      document.getSelection()?.removeAllRanges()
      flushSync(() => { show(undefined); edit(draft) })
      const box = input.current
      if (!box) return
      box.focus({ preventScroll: true })
      box.setSelectionRange(draft.length, draft.length)
      box.scrollTop = box.scrollHeight
    }}><TextQuote className="size-3.5" />Quote in reply</Button>
}
