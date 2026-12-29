import "@/styles/reading-annotations.css"
import { useEffect, useImperativeHandle, useRef, useState, type RefObject } from "react"
import { FlaskConical, Highlighter, LocateFixed, Pencil, Trash2, X } from "lucide-react"
import { Popover } from "radix-ui"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { menuPanel } from "@/components/ui/menu-styles"
import { Textarea } from "@/components/ui/textarea"
import { toast } from "@/components/ui/toast"
import { captureExcerpt, locateExcerpt, readerMarks, readerScroller, revealPassage, sourceRoot, type ExcerptInput } from "@/parts/excerpt"
import type { Paper, Post } from "@/parts/research"
import { ProblemNote } from "@/parts/state"

type Exchange = { question: string; answer: string; by: string }
type HighlightInput = (excerpt: ExcerptInput, turn?: Exchange) => void
type Source = { source: Paper | Post; container: RefObject<HTMLElement | null>; mode: ExcerptInput["mode"] }
type Saved = { id: string; revision: number; excerpt: ExcerptInput; note: string; exchanges: Exchange[] }
type Selection = { excerpt: ExcerptInput; turn?: Exchange }
const changed = "bluefold-reading-annotations"
const key = "reader-highlights"
const location = (e: ExcerptInput) => e.page ? "Page " + e.page : e.section || "Passage"
const same = (a: ExcerptInput, b: ExcerptInput) => a.page === b.page && a.offset === b.offset && a.quote === b.quote

function find(view: HTMLElement, excerpt: ExcerptInput) {
  const root = sourceRoot(view, excerpt)
  return root && locateExcerpt(root, excerpt)
}

function reveal(range: Range) {
  const scroller = readerScroller(range.startContainer.parentElement!)
  if (scroller) revealPassage(scroller, range)
}

// CSS highlights belong to the document. Only remove ranges created by this
// reader, so repainting PDF.js text layers cannot erase a neighbouring reader.
function useMarks({ container }: Source, items: Saved[] | undefined) {
  const waiting = useRef<Saved | null>(null)
  useEffect(() => {
    const view = container.current
    if (!view || !items?.length) return
    const ranges = new Map<string, Range>()
    let frame = 0
    const paint = () => {
      readerMarks(key, view, Array.from(ranges.values()))
      const marks = CSS.highlights?.get(key)
      if (marks) marks.priority = -1 // Do not obscure an active search or conversation.
    }
    const draw = () => {
      frame = 0
      let repaint = false
      for (const item of items) {
        let range = ranges.get(item.id)
        if (!range || range.collapsed || !view.contains(range.commonAncestorContainer)) {
          if (ranges.delete(item.id)) repaint = true
          range = find(view, item.excerpt) ?? undefined
          if (!range) continue
          ranges.set(item.id, range)
          repaint = true
        }
        if (waiting.current?.id === item.id) {
          waiting.current = null
          reveal(range)
        }
      }
      if (repaint) paint()
    }
    draw()
    // Text, article HTML and PDF layers can all arrive after their toolbars.
    const observer = new MutationObserver(() => {
      if (!frame) frame = requestAnimationFrame(draw)
    })
    observer.observe(view.querySelector(".reading-scroll,.pdfViewer") ?? view, { subtree: true, childList: true })
    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      ranges.clear()
      paint()
      waiting.current = null
    }
  }, [items, container])

  return (item: Saved) => {
    waiting.current = null
    const view = container.current
    if (!view) return
    const range = find(view, item.excerpt)
    if (range) return reveal(range)
    const page = item.excerpt.page && view.querySelector(`.pdfViewer [data-page-number="${item.excerpt.page}"]`)
    if (page && !page.querySelector(".textLayer span")) {
      waiting.current = item
      page.scrollIntoView({ block: "start" })
    } else toast.warning("Could not locate this passage in the current copy. Your highlight is unchanged.")
  }
}

function Editor({ selection, items, close, cancel }: {
  selection: Selection; items: Saved[]; close: () => void; cancel: () => void
}) {
  const { excerpt, turn } = selection
  // Keep this revision while editing. A refresh should never overwrite a draft.
  const [initial] = useState(() => items.find(item => same(item.excerpt, excerpt)))
  const [note, setNote] = useState(initial?.note ?? "")
  const [exchanges, setExchanges] = useState(initial?.exchanges ?? [])
  const [include, setInclude] = useState(!!turn)
  const action = useAction()
  const extra = turn && !exchanges.some(e => e.by === turn.by && e.question === turn.question && e.answer === turn.answer)
  return <form className="grid min-w-0 gap-3" onSubmit={e => {
    e.preventDefault()
    if (action.going) return
    void action.run(async () => {
      await call("save_reading_annotation", {
        excerpt: { ...excerpt, context: "" }, note: note.trim(), revision: initial?.revision,
        exchanges: extra && include ? [...exchanges, turn] : exchanges,
      })
      window.dispatchEvent(new Event(changed))
      document.getSelection()?.removeAllRanges()
      close()
    })
  }}>
    <div className="text-xs text-muted-foreground">{location(excerpt)}</div>
    <blockquote dir="auto" className="max-h-32 overflow-auto border-l-2 border-amber-500 pl-3 whitespace-pre-wrap">{excerpt.quote}</blockquote>
    <Textarea aria-label="Private annotation" maxLength={4000} placeholder="Add a private note…" dir="auto"
      value={note} disabled={action.going} onChange={e => setNote(e.target.value)} className="max-h-40 min-h-20" />
    {exchanges.map((exchange, i) => <div key={i} className="flex min-w-0 items-start gap-2">
      <details className="min-w-0 flex-1"><summary>{exchange.question}</summary>
        <p className="mt-1 text-xs text-muted-foreground">{exchange.by}</p>
        <p dir="auto" className="whitespace-pre-wrap">{exchange.answer}</p>
      </details>
      <Button type="button" size="icon-xs" variant="ghost" aria-label="Remove exchange" title="Remove exchange"
        disabled={action.going} onClick={() => setExchanges(exchanges.filter((_, n) => n !== i))}><X /></Button>
    </div>)}
    {extra && <div className="grid gap-1">
      <label className="flex items-center gap-2 font-medium"><input type="checkbox" checked={include} disabled={action.going}
        onChange={e => setInclude(e.target.checked)} />Include this exchange</label>
      <div className="max-h-40 overflow-auto text-muted-foreground">
        <p dir="auto">{turn.question}</p>
        <p className="mt-1 whitespace-pre-wrap" dir="auto">{turn.by} · {turn.answer}</p>
      </div>
    </div>}
    <ProblemNote problem={action.problem} />
    <div className="flex items-center justify-end gap-2">
      <Button type="button" variant="ghost" size="sm" disabled={action.going} onClick={cancel}>Cancel</Button>
      <Button type="submit" size="sm" loading={action.going}>Save highlight</Button>
    </div>
  </form>
}

function Highlights({ reader, edit, plan }: { reader: Source; edit: RefObject<HighlightInput | null>; plan: (excerpt: ExcerptInput) => void }) {
  const { source, container, mode } = reader
  const kind = "ref" in source ? "paper" : "post"
  const { data, reload, problem } = useCall<Saved[]>("reading_annotations", { kind, id: source.id, mode })
  const show = useMarks(reader, data)
  const action = useAction()
  const [open, setOpen] = useState(false)
  const [selected, setSelected] = useState<ExcerptInput>()
  const [editing, setEditing] = useState<Selection>()
  const [removing, setRemoving] = useState<string>()
  useEffect(() => {
    window.addEventListener(changed, reload)
    return () => window.removeEventListener(changed, reload)
  }, [reload])

  function change(value: boolean) {
    if (value) reload()
    setSelected(value ? captureExcerpt(container.current, source, mode) : undefined)
    action.clear()
    setRemoving(undefined)
    setEditing(undefined)
    setOpen(value)
  }
  function start(excerpt: ExcerptInput, turn?: Exchange) {
    if (editing) return
    if (excerpt.quote.length > 4000) return toast.error("Select a passage of up to 4,000 characters.")
    setEditing({ excerpt, turn: turn && { by: turn.by, question: turn.question, answer: turn.answer } })
    setOpen(true)
  }
  useImperativeHandle(edit, () => start)
  const close = () => change(false)

  return <Popover.Root open={open} onOpenChange={change}>
    <Popover.Trigger asChild>
      <Button type="button" size="icon-sm" variant="ghost" className="relative" aria-label="Highlights"
        title="Highlights" onMouseDown={e => e.preventDefault()}>
        <Highlighter />{!!data?.length && <span aria-hidden className="absolute right-0.5 bottom-0.5 size-1.5 rounded-full bg-amber-500" />}
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content align="end" sideOffset={6} collisionPadding={8} aria-label="Highlights"
        onInteractOutside={e => { if (editing) e.preventDefault() }}
        className={menuPanel + " grid max-h-(--radix-popover-content-available-height) w-96 max-w-[calc(100vw-1rem)] gap-3 bg-popover p-4 text-xm leading-5 [overflow-wrap:anywhere]"}>
        <header className="flex items-center justify-between gap-2">
          <h2 className="font-semibold">{editing ? "Highlight" : "Highlights"}</h2>
          <Button type="button" variant="ghost" size="icon-xs" aria-label="Close highlights" onClick={close}><X /></Button>
        </header>
        <ProblemNote problem={problem ?? action.problem} />
        {!data && !problem && <p role="status">Loading highlights…</p>}
        {data && (editing ? <Editor selection={editing} items={data} close={close} cancel={() => setEditing(undefined)} /> : <>
          {selected && <div className="flex flex-wrap gap-1">
            <Button variant="outline" size="sm" onClick={() => start(selected)}><Highlighter />Highlight selection</Button>
            {selected.quote.length <= 4000 && <Button variant="outline" size="sm" onClick={() => { close(); plan(selected) }}><FlaskConical />Try in project</Button>}
          </div>}
          {!data.length && <p className="text-muted-foreground">Select a passage to save a highlight and add a private note.</p>}
          {data.map(item => <section key={item.id} className="grid min-w-0 gap-1.5 border-t pt-2">
            <div className="flex items-center gap-1">
              <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">{location(item.excerpt)}</span>
              <Button variant="ghost" size="icon-xs" aria-label="Try in project from highlight" title="Try in project from highlight"
                onClick={() => { close(); plan(item.excerpt) }}><FlaskConical /></Button>
              <Button variant="ghost" size="icon-xs" aria-label="Show highlight" title="Show highlight"
                onClick={() => { close(); show(item) }}><LocateFixed /></Button>
              <Button variant="ghost" size="icon-xs" aria-label="Edit highlight" title="Edit highlight"
                onClick={() => start(item.excerpt)}><Pencil /></Button>
              <Button variant="ghost" size="icon-xs" aria-label="Delete highlight" title="Delete highlight"
                onClick={() => setRemoving(item.id)}><Trash2 /></Button>
            </div>
            <blockquote className="line-clamp-3 border-l-2 border-amber-500 pl-3" dir="auto">{item.excerpt.quote}</blockquote>
            {item.note && <p dir="auto" className="whitespace-pre-wrap">{item.note}</p>}
            {item.exchanges.map(({ question, answer, by }, i) => <details key={i}>
              <summary className="cursor-pointer font-medium" dir="auto">{question}</summary>
              <p className="mt-1 text-xs text-muted-foreground">{by}</p>
              <p dir="auto" className="whitespace-pre-wrap">{answer}</p>
            </details>)}
            {removing === item.id && <div className="flex flex-wrap items-center justify-end gap-2">
              <span className="mr-auto text-xs">Delete this highlight and its notes?</span>
              <Button type="button" variant="ghost" size="sm" disabled={action.going} onClick={() => setRemoving(undefined)}>Cancel</Button>
              <Button type="button" variant="destructive" size="sm" loading={action.going} onClick={() => void action.run(async () => {
                await call("remove_reading_annotation", { id: item.id, revision: item.revision })
                setRemoving(undefined)
                window.dispatchEvent(new Event(changed))
              })}>Delete</Button>
            </div>}
          </section>)}
        </>)}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

export function useReadingAnnotations(reader: Source, plan: (excerpt: ExcerptInput) => void) {
  const edit = useRef<HighlightInput>(null)
  return {
    trigger: <Highlights key={reader.source.id + ":" + reader.mode} reader={reader} edit={edit} plan={plan} />,
    onHighlight: (excerpt: ExcerptInput, turn?: Exchange) => edit.current?.(excerpt, turn),
  }
}
