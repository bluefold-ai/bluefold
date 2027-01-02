import { passageIntent, PlanWithTeam } from "@/parts/team-launch"
import "@/styles/reading-assistant.css"
import { lazy, Suspense, useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type RefObject } from "react"
import { AlignLeft, ArrowUp, BookPlus, Bot, ChevronDown, Ellipsis, FlaskConical, Highlighter, Languages, LocateFixed, MessageSquareText, NotebookPen, RotateCcw, TextQuote, X } from "lucide-react"
import { Problem } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Textarea } from "@/components/ui/textarea"
import { toast } from "@/components/ui/toast"
import { AgentFields, profileName, useTaskAgent } from "@/parts/agent-switcher"
import { needsPassages } from "@/lib/reading-context"
import type { ReadingLane } from "@/lib/reading-method"
import { Investigate, ReaderActions, ResearchTrial, type ActionDraft, type ReaderAction } from "@/parts/reading-actions"
import { ReadingAgent } from "@/parts/reading-advisor"
import { LiveTurn, TurnInput } from "@/parts/turn-input"
import { activePane } from "@/parts/reading-desk"
import { BilingualButton, BilingualPanel } from "@/parts/bilingual"
import { useReadingAnnotations } from "@/parts/reading-annotations"
import { captureExcerpt, locateExcerpt, readerMarks, readerScroller, revealPassage, sourceRoot, type EvidenceProps, type ExcerptInput } from "@/parts/excerpt"
import { usePreferences } from "@/parts/preferences"
import { DocumentControl, SharedSources, useReaderDocument, type ReaderSource, type ReadingScope, type SharedDocument } from "@/parts/reading-document"
import { ReadingProblem } from "@/parts/reading-problem"
import { useWorkspaceField } from "@/parts/workspace-memory"
import { useNativeWindows } from "@/platform"

type Source = ReaderSource & Pick<EvidenceProps, "onClip"> & {
  project: string | null
  savedSource?: boolean
  onNote?: (text: string) => boolean
}
type Turn = { question: string; answer: string; by: string; recipient: string; context?: SharedDocument }
type Tab = "notes" | "agent" | "bilingual" | null
type Passage = ExcerptInput & { parts?: ExcerptInput[] }
type Conversation = { excerpt?: Passage; turns: Turn[] }
type Thread = Conversation & { other?: Conversation; draft: string; asking?: string; live?: LiveTurn; problem?: Problem }
const empty: Thread = { draft: "", turns: [] }
const ReadingExperiment = lazy(() => import("@/parts/reading-experiment"))
let visiblePanels = 0

// The reader owns each view's conversation, including answers that arrive
// while looking at a different format of the same paper.
export function useReadingAssistant(options: Source, initialNotes = false) {
  const windows = useNativeWindows()
  const [tab, select] = useState<Tab>(initialNotes ? "notes" : null)
  const { project, mode } = options
  const task = useTaskAgent(project ?? undefined)
  const id = JSON.stringify([project, "ref" in options.source ? "paper" : "post", options.source.id])
  const [sessions, setSessions] = useState<{ id: string; detached: boolean; threads: Partial<Record<Source["mode"], Thread>> }>({ id, detached: false, threads: {} })
  if (sessions.id !== id) setSessions({ id, detached: false, threads: {} })
  const thread = sessions.threads[mode] ?? empty
  function update(changes: Partial<Thread>) {
    setSessions(current => {
      const previous = current.threads[mode] ?? empty
      // A late answer must still belong to this exact selection.
      if (current.id !== id || previous.excerpt !== thread.excerpt) return current
      return { ...current, threads: { ...current.threads, [mode]: { ...previous, ...changes } } }
    })
  }
  const [method, setMethod] = useState<{ project: string | null; excerpt: ExcerptInput; area?: ReadingLane }>()
  if (method && method.project !== project) setMethod(undefined)
  const plan = (excerpt: ExcerptInput, area?: ReadingLane) => setMethod({ project, area, excerpt: { ...excerpt, context: "" } })
  const annotations = useReadingAnnotations(options, plan)
  const visible = tab === "agent"
  const [selected, setSelected] = useState(false)
  const input = useRef<HTMLTextAreaElement>(null)
  const askTrigger = <Button size="sm" variant={selected && !visible ? "outline" : "ghost"}
    aria-label="Ask agent" title={selected ? "Ask about selection" : "Understand, investigate, apply or reproduce"}
    aria-pressed={visible} onMouseDown={e => e.preventDefault()} onClick={() => {
      select(visible ? null : "agent")
      // A deliberate click can focus the composer. Auto-open must leave Copy working.
      if (!visible) requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
    }}>
    <MessageSquareText /><span className="reader-label">{selected && !visible ? "Ask about selection" : "Ask agent"}</span>
  </Button>
  // Place save notifications away from the composer or translation action.
  // Either side of a split reader can keep its panel open independently.
  const panelOpen = !windows && (visible || tab === "bilingual")
  useLayoutEffect(() => {
    if (!panelOpen) return
    visiblePanels++
    document.body.setAttribute("data-reading-assistant", "")
    return () => {
      if (--visiblePanels === 0) document.body.removeAttribute("data-reading-assistant")
    }
  }, [panelOpen])
  return {
    details: tab === "notes",
    setDetails: (value: boolean) => select(value ? "notes" : null),
    trigger: <>{annotations.trigger}
      {method && method.project === project && <ReadingAgent.Provider value={task}>
        <Suspense><ReadingExperiment project={project} excerpt={method.excerpt} initialArea={method.area} close={() => setMethod(undefined)} /></Suspense>
      </ReadingAgent.Provider>}
      {!windows && <>
        <BilingualButton open={tab === "bilingual"} toggle={() => select(tab === "bilingual" ? null : "bilingual")} />
        {askTrigger}
      </>}
    </>,
    assistant: !windows && <>
      <BilingualPanel key={JSON.stringify([project, mode, "translation"])} {...options} task={task}
        open={tab === "bilingual"} close={() => select(null)} excerpt={thread.excerpt?.mode === mode ? thread.excerpt : undefined} />
      <Assistant key={id + mode} {...options} onHighlight={annotations.onHighlight} plan={plan}
        detached={sessions.detached} toggleDocument={() => setSessions(s => ({ ...s, detached: !s.detached }))}
        tab={tab} select={select} thread={thread} update={update} task={task} input={input} onSelection={setSelected} />
    </>,
  }
}

const limit = 4000
const same = (a: Passage, b: Passage) => a.quote === b.quote && a.mode === b.mode && a.page === b.page && a.parts?.at(-1)?.page === b.parts?.at(-1)?.page && a.offset === b.offset

// Saved evidence needs one stable page anchor. A chat can also quote text
// spanning consecutive PDF pages, without including links or viewer controls.
function selectedPassage({ container, source, mode }: Source): Passage | undefined {
  const picked = captureExcerpt(container.current, source, mode)
  if (picked || mode !== "pdf" || !("ref" in source)) return picked
  const selection = document.getSelection()
  const viewer = container.current?.querySelector(".pdfViewer")
  if (!viewer || !selection || selection.isCollapsed || selection.rangeCount !== 1) return
  const range = selection.getRangeAt(0)
  if (!viewer.contains(range.commonAncestorContainer)) return
  const layers = Array.from(viewer.querySelectorAll(".textLayer")).filter(el => range.intersectsNode(el))
  if (!layers.length) return
  const pages = layers.map(el => Number(el.closest("[data-page-number]")?.getAttribute("data-page-number")))
  if (pages.some((page, i) => !page || page !== pages[0] + i)) return
  const parts = layers.map((layer, i): ExcerptInput => {
    const part = document.createRange()
    part.selectNodeContents(layer)
    if (layer.contains(range.startContainer)) part.setStart(range.startContainer, range.startOffset)
    if (layer.contains(range.endContainer)) part.setEnd(range.endContainer, range.endOffset)
    const prefix = document.createRange()
    prefix.selectNodeContents(layer)
    prefix.setEnd(part.startContainer, part.startOffset)
    // PDF.js uses br elements to mark line endings. Range.toString() drops them.
    const text = part.cloneContents()
    for (const br of text.querySelectorAll("br")) br.replaceWith("\n")
    return { kind: "paper", sourceId: source.id, title: source.title, url: "https://arxiv.org/abs/" + source.id,
      mode, quote: text.textContent?.trim() ?? "", context: "", section: "", page: pages[i], offset: prefix.toString().length }
  }).filter(part => part.quote)
  if (parts.length <= 1) return parts[0]
  return { ...parts[0], quote: parts.map(part => part.quote).join("\n\n"), parts }
}

// Wait until a drag finishes. Changing the available width mid-drag would move
// the words beneath the pointer. Keyboard and touch selections settle on a timer.
function useSelection(source: Source, open: boolean, accept: (input?: Passage) => void) {
  const capture = useEffectEvent(() => {
    // Radix keeps a closed menu in the DOM for its exit animation. It must
    // not swallow a selection made immediately after jumping to a section.
    if (document.querySelector(':is([role="dialog"],[role="alertdialog"],[role="menu"]):not([hidden],[data-state="closed"])')) return
    accept(selectedPassage(source))
  })
  // A toolbar click can happen before the delayed selection, or while Notes is open.
  useLayoutEffect(() => { if (open) capture() }, [open])
  useEffect(() => {
    let down = false, changed = false
    let timer: ReturnType<typeof setTimeout>
    function start() {
      clearTimeout(timer)
      down = true
      changed = false
    }
    function schedule() {
      clearTimeout(timer)
      if (down) changed = true
      else timer = setTimeout(capture, 160)
    }
    function finish() {
      down = false
      if (changed) {
        changed = false
        clearTimeout(timer)
        capture()
      }
    }
    const events = new AbortController()
    const signal = events.signal
    document.addEventListener("selectionchange", schedule, { signal })
    document.addEventListener("pointerdown", start, { capture: true, signal })
    window.addEventListener("pointerup", finish, { capture: true, signal })
    window.addEventListener("pointercancel", finish, { signal })
    window.addEventListener("blur", finish, { signal })
    return () => { clearTimeout(timer); events.abort() }
  }, [])
}

// Keep the quote attached to its own reader. A PDF page can be repainted,
// removed from the render cache, or still be a placeholder when we jump.
function usePassage(container: Source["container"], excerpt: Passage | undefined, fresh: RefObject<ExcerptInput | undefined>, pending: boolean) {
  const show = useRef<() => void>(null)
  // React restores an inactive tab's ancestor refs after child layout effects.
  // Bind once the reader ref is attached, including on return from another tool.
  useEffect(() => {
    const view = container.current
    if (!excerpt || !view) return
    const scroll = readerScroller(view.querySelector(".pdfViewer, .reading-scroll") ?? view)
    if (!scroll) return
    const parts = excerpt.parts ?? [excerpt]
    let opening = !pending && fresh.current === excerpt
    fresh.current = undefined
    let follow = false
    let first: Range | undefined
    let frame = 0
    let waiting = 0
    let flash = 0

    const visible = (range: Range) => {
      const rect = range.getBoundingClientRect()
      const top = rect.top - scroll.getBoundingClientRect().top
      return top >= 0 && top + Math.min(rect.height, 80) <= scroll.clientHeight
    }
    const missed = () => {
      clearTimeout(waiting)
      waiting = 0
      toast.warning("Could not locate this passage. Try searching for the quoted text.")
    }
    const draw = () => {
      const found = parts.map(part => {
        const root = sourceRoot(view, part)
        return root && locateExcerpt(root, part)
      })
      first = found[0] ?? undefined
      const ranges = found.filter((r): r is Range => !!r)
      if (waiting && first?.getClientRects().length) {
        clearTimeout(waiting)
        waiting = 0
        revealPassage(scroll, first)
        // Give visible feedback even if the passage was already on screen.
        clearTimeout(flash)
        scroll.setAttribute("data-show-passage", "")
        flash = window.setTimeout(() => {
          flash = 0
          scroll.removeAttribute("data-show-passage")
          if (pending) readerMarks("reader-passage", view)
        }, 1600)
      } else if (opening && first?.getClientRects().length) {
        if (!visible(first)) revealPassage(scroll, first)
        follow = true
      }
      opening = false
      readerMarks("reader-passage", view, pending && !flash ? [] : ranges)
    }
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw() })
    }
    show.current = () => {
      clearTimeout(waiting)
      waiting = window.setTimeout(missed, 5000)
      draw()
      if (!waiting) return
      const page = excerpt.page && view.querySelector(`.pdfViewer [data-page-number="${excerpt.page}"]`)
      if (!page || page.querySelector(".textLayer:not([hidden]) span")) return missed()
      // Bring the placeholder into view, then finish the jump once PDF.js
      // supplies its text. A normal repaint never initiates a second jump.
      scroll.scrollTop += page.getBoundingClientRect().top - scroll.getBoundingClientRect().top
    }

    // Let ReadingPane restore its anchor before checking the selected lines.
    schedule()
    const observer = new MutationObserver(schedule)
    const pages = parts.map(part => part.page && view.querySelector(`.pdfViewer [data-page-number="${part.page}"]`))
    const watch = (node: Element) => observer.observe(node, { subtree: true, childList: true, attributeFilter: ["hidden"] })
    if (pages.every((page): page is Element => !!page)) pages.forEach(watch)
    else watch(scroll)
    const moved = () => { follow = !!first && visible(first) }
    const resized = new ResizeObserver(() => {
      if (follow && first && !visible(first)) revealPassage(scroll, first)
    })
    if (!excerpt.page) {
      resized.observe(scroll)
      scroll.addEventListener("scroll", moved, { passive: true })
    }
    return () => {
      show.current = null
      cancelAnimationFrame(frame)
      clearTimeout(waiting)
      clearTimeout(flash)
      observer.disconnect()
      resized.disconnect()
      scroll.removeEventListener("scroll", moved)
      readerMarks("reader-passage", view)
      scroll.removeAttribute("data-show-passage")
    }
  }, [container, excerpt, fresh, pending])
  return show
}

function Assistant(props: Source & {
  detached: boolean; toggleDocument: () => void
  plan: (excerpt: ExcerptInput, area?: ReadingLane) => void
  tab: Tab; select: (tab: Tab) => void; task: ReturnType<typeof useTaskAgent>
  thread: Thread; update: (changes: Partial<Thread>) => void
  input: RefObject<HTMLTextAreaElement | null>; onSelection: (selected: boolean) => void
  onHighlight: (excerpt: ExcerptInput, turn?: Turn) => void
}) {
  const { tab, select, container, onClip, onNote, task, thread, update, input } = props
  const { prefs: { openReadingAssistant }, update: setPreferences } = usePreferences()
  const { excerpt, draft, turns, asking, live, problem, other } = thread
  const [action, setAction] = useState<ReaderAction>("understand")
  const [scope, setScope] = useState<ReadingScope>("auto")
  const [work, setWork] = useState<ActionDraft>({})
  const edit = (changes: ActionDraft) => setWork(previous => ({ ...previous, ...changes }))
  const [pending, setPending] = useState<Passage>()
  const [engaged, setEngaged] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [clipped, setClipped] = useState(false)
  const [width, setWidth] = useWorkspaceField("reading.assistantWidth", 32)
  const quote = useRef<HTMLQuoteElement>(null)
  const fresh = useRef<ExcerptInput>(undefined)
  const picker = useRef<HTMLButtonElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const open = tab === "agent"
  const busy = !!asking
  function replace(next?: Passage) {
    if (next !== excerpt) fresh.current = next
    // Keep direct chat separate from the selected passage, even with the same agent.
    const switching = !!excerpt !== !!next
    const resume = switching && other && (next ? other.excerpt && same(other.excerpt, next) : !other.excerpt)
    update({ excerpt: next, turns: resume ? other.turns : [], problem: undefined,
      other: switching ? { excerpt, turns } : other })
    setPending(undefined)
    setExpanded(false)
  }
  useSelection(props, open, next => {
    props.onSelection(!!next)
    if (!next || tab === "bilingual" || (!open && !openReadingAssistant)) return
    if (!open) setEngaged(false)
    select("agent")
    if (!open) setAction("understand")
    if (excerpt && same(excerpt, next)) setPending(undefined)
    else if (busy || draft.trim() || turns.length) {
      setAction("understand")
      setPending(next)
    }
    else replace(next)
  })

  useLayoutEffect(() => {
    const block = quote.current
    if (!block || expanded) return
    const check = () => setClipped(block.scrollHeight > block.clientHeight + 1)
    check()
    const resize = new ResizeObserver(check)
    resize.observe(block)
    return () => resize.disconnect()
  }, [open, excerpt, expanded, action])
  const showInSource = usePassage(container, open && excerpt?.mode === props.mode ? excerpt : undefined, fresh, !!pending)
  useLayoutEffect(() => {
    const box = log.current
    if (!box) return
    const latest = box.querySelector<HTMLElement>("[data-exchange]:last-child")
    box.scrollTop = problem ? box.scrollHeight : latest ? latest.offsetTop - 12 : 0
  }, [turns, busy, open, problem, excerpt, action])
  useEffect(() => {
    if (!open) return
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape" || !activePane(container.current) || event.defaultPrevented || event.isComposing ||
        document.querySelector('[role="dialog"],[role="alertdialog"],[role="menu"],[role="listbox"]') ||
        event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return
      event.preventDefault()
      select(null)
    }
    window.addEventListener("keydown", escape)
    return () => window.removeEventListener("keydown", escape)
  }, [open, select, container])
  const question = draft.trim()
  const summaryOnly = scope === "summary" || (!!question && !needsPassages(question))
  const share = !excerpt && !props.detached
  const recipient = task.active && JSON.stringify([task.active.agent, task.active.model, task.selected?.profile?.id])
  // Never carry answers across agents, accounts or the document sharing boundary.
  const history: Pick<Turn, "question" | "answer">[] = []
  for (const turn of turns.slice(-3).reverse()) {
    if (turn.recipient !== recipient || !!turn.context !== share) break
    if (summaryOnly && turn.context?.passages.length) break
    history.unshift({ question: turn.question, answer: turn.answer })
  }
  const trial = action === "apply" || action === "reproduce"
  const lookup = trial ? (work.page ? "Page " + work.page : "Summarize") : question
  const { context, searching, notice, full } = useReaderDocument(props, open && share && action !== "investigate",
    lookup, trial ? undefined : history.at(-1)?.question, trial ? "auto" : scope)
  if (!open) return null

  const tooLong = !!excerpt && excerpt.quote.length > limit
  const location = excerpt?.parts ? `Pages ${excerpt.page}–${excerpt.parts.at(-1)?.page}` : excerpt?.page ? "Page " + excerpt.page : excerpt?.section
  const anchored = excerpt && excerpt.mode === props.mode && !excerpt.parts
  const { source } = props
  const paper = "ref" in source
  function toggleDocument() {
    props.toggleDocument()
    update({ problem: undefined })
    input.current?.focus({ preventScroll: true })
  }
  function detach() {
    document.getSelection()?.removeAllRanges()
    replace()
    input.current?.focus({ preventScroll: true })
  }
  function addNote(turn?: Turn) {
    if (!excerpt || !onNote) return
    const passage = (location ? location + "\n" : "") + "“" + excerpt.quote + "”"
    const exchange = turn ? `\n\n${turn.question}\n\nAgent response · ${turn.by}\n${turn.answer}` : ""
    if (onNote(passage + exchange)) select(props.mode === "abstract" ? null : "notes")
  }
  const valid = !tooLong && !busy && !pending && !searching && !!question && question.length <= 1500
  const canSend = valid && !!recipient
  async function send() {
    if (!valid) return
    if (!recipient) {
      picker.current?.click()
      return
    }
    const by = [task.title, profileName(task.selected), task.names.model].filter(Boolean).join(" · ")
    const turn = new LiveTurn(!!task.selected?.profile)
    update({ asking: by, live: turn, problem: undefined })
    try {
      const result = await task.ask<{ answer: string; steers?: string[] }>("ask_reading_passage", {
        quote: excerpt?.quote ?? null, document: context, question, history, request_id: turn.id,
      })
      edit({ index: 0, page: undefined })
      const asked = [question, ...result.steers ?? []].join("\n\n")
      update({ asking: undefined, live: undefined, turns: [...turns, { question: asked, answer: result.answer, by, recipient, context }], draft: turn.remaining(result.steers) })
    } catch (error) {
      update({ asking: undefined, live: undefined, draft: [draft, ...turn.snapshot().delivered, turn.remaining()].filter(Boolean).join("\n\n"),
        problem: error instanceof Problem ? error : new Problem(String(error), "tool_failed", null, null) })
    }
  }
  function suggest(text: string) {
    update({ draft: text, problem: undefined })
    setEngaged(true)
    input.current?.focus({ preventScroll: true })
  }
  const prompts = [
    { label: "Explain", icon: TextQuote, text: "Explain this passage in plain language with a concrete example." },
    { label: "Translate", icon: Languages, text: "Translate this passage into English. Keep the original technical terms alongside the translation." },
    { label: "Summarize", icon: AlignLeft, text: "Summarize the main claim and the evidence for it." },
  ]
  const resize = (n: number) => setWidth(Math.max(25, Math.min(48, Math.round(n))))
  return <aside aria-label="Reading assistant" className="reading-assistant" style={{ width: width + "%" }}>
    <div className="assistant-divider focus-ring-inset" role="separator" aria-label="Assistant width"
      aria-orientation="vertical" aria-valuemin={25} aria-valuemax={48} aria-valuenow={width} tabIndex={0}
      title="Resize assistant · Double-click to reset" onDoubleClick={() => resize(32)}
      onPointerDown={e => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId) }}
      onPointerMove={e => {
        if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
        const box = e.currentTarget.parentElement!.parentElement!.getBoundingClientRect()
        resize(100 * (box.right - e.clientX) / box.width)
      }}
      onKeyDown={e => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
        e.preventDefault()
        resize(width + (e.key === "ArrowLeft" ? 2 : -2))
      }} />
    <header className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
      <MessageSquareText aria-hidden className="size-4 text-muted-foreground" />
      <h2 className="mr-auto text-sm font-semibold">Reading assistant</h2>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="icon-sm" aria-label="Assistant options" title="Assistant options"><Ellipsis /></Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuCheckboxItem checked={openReadingAssistant} onCheckedChange={open => setPreferences({ openReadingAssistant: open })}>
            Open assistant on selection
          </DropdownMenuCheckboxItem>
          {!!turns.length && <DropdownMenuItem disabled={busy} onSelect={() => replace(excerpt)}><RotateCcw />Clear conversation</DropdownMenuItem>}
        </DropdownMenuContent>
      </DropdownMenu>
      <Button variant="ghost" size="icon-sm" aria-label="Close assistant" title="Close assistant (Esc)" onClick={() => select(null)}><X /></Button>
    </header>
    <ReaderActions value={action} change={setAction} disabled={busy || !!pending} />
    {pending && <div role="status" className="flex flex-wrap items-center gap-1 border-b bg-muted/60 px-3 py-1 text-xs">
      <span className="mr-auto min-w-0 basis-32 truncate">“{pending.quote}”</span>
      <Button variant="outline" size="xs" disabled={busy} onClick={() => replace(pending)}>Use new selection</Button>
      <Button variant="ghost" size="xs" onClick={() => {
        // Do not offer the dismissed selection again when the panel is reopened.
        document.getSelection()?.removeAllRanges()
        setPending(undefined)
      }}>Keep current</Button>
    </div>}
    {action !== "understand" && props.detached && !excerpt
      ? <div className="assistant-log"><DocumentControl paper={paper} searching={false} toggle={toggleDocument} /></div>
      : action === "investigate" ? <Investigate {...props} draft={work} edit={edit} />
      : trial ? <ResearchTrial {...props} key={action} task={action} draft={work} edit={edit} context={context}
        searching={searching} notice={notice} excerpt={excerpt} plan={props.plan} last={turns.at(-1)?.context} />
      : <>
    <div className="assistant-log" ref={log} aria-live="polite">
      {!excerpt && !busy && !pending && <div className="grid justify-items-start gap-3">
        {!turns.length && <p className="text-sm text-muted-foreground">{context
          ? full ? "Ask about the text or select a passage. Review the sources below before sending."
            : "This preview includes the title and available summary. Open the full text to explore the evidence."
          : "Ask a general question, or select text to include it."}</p>}
        {other?.excerpt && other.excerpt.quote.length <= limit
          ? <Button size="sm" variant="outline" onClick={() => replace(other.excerpt)}><TextQuote />Return to passage</Button>
          : context && !turns.length && !draft && <div className="flex flex-wrap gap-1">
            <Button size="sm" variant="outline" onClick={() => suggest(`What is this ${context.kind} about?`)}>
              <AlignLeft />{paper ? "Summarize paper" : "Summarize post"}
            </Button>
            {props.pdf && scope === "auto" && <Button size="sm" variant="outline" onClick={() => suggest("Explain this page in plain language. Cite the evidence.")}>
              <LocateFixed />Explain this page
            </Button>}
            {full && <Button size="sm" variant="outline" onClick={() => suggest("What results support the main claim? Identify the baseline, experimental setup and limitations.")}>
              <FlaskConical />Check the evidence
            </Button>}
          </div>}
      </div>}
      {excerpt && <>
        <div className="mb-2 flex items-center gap-1 text-xs text-muted-foreground">
          <span className="min-w-0 flex-1 truncate">{location || "Selected passage"}</span>
          {excerpt.mode === props.mode && <Button variant="ghost" size="icon-xs" aria-label="Show in source" title="Show in source"
            onClick={() => showInSource.current?.()}><LocateFixed /></Button>}
          {anchored && !tooLong && <Button variant="ghost" size="icon-xs" aria-label="Highlight passage" title="Highlight passage"
            onClick={() => props.onHighlight(excerpt)}><Highlighter /></Button>}
          {onClip && !excerpt.parts && !tooLong && <Button variant="ghost" size="icon-xs" aria-label="Save passage as evidence" title="Save passage as evidence"
            onClick={() => onClip(excerpt)}><BookPlus /></Button>}
          {onNote && <Button variant="ghost" size="icon-xs" aria-label="Add passage to notes" title="Add passage to notes"
            onClick={() => addNote()}><NotebookPen /></Button>}
          {(clipped || expanded) && <Button variant="ghost" size="icon-xs" aria-label={expanded ? "Collapse quote" : "Expand quote"} aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}><ChevronDown className={expanded ? "rotate-180" : ""} /></Button>}
          <Button variant="ghost" size="icon-xs" aria-label="Remove passage" title="Chat without this passage"
            disabled={busy || !!pending} onClick={detach}><X /></Button>
        </div>
        <blockquote ref={quote} className="assistant-quote" dir="auto" data-expanded={expanded}>{excerpt.quote}</blockquote>
        {tooLong ? <div className="mt-3">
          <p role="alert" className="text-xm text-warning">This selection is too long. Select up to 4,000 characters.</p>
          <Button size="sm" variant="outline" className="mt-2" disabled={!!pending} onClick={detach}>Ask without passage</Button>
        </div> :
          <div className="mt-3 flex flex-wrap gap-1">
            {!turns.length && !busy && (!question || prompts.some(p => p.text === draft)) && prompts.map(({ label, icon: Icon, text }) => <Button type="button" key={label} variant="outline" size="sm" className="gap-1 px-1.5"
              disabled={!!pending} onClick={() => suggest(text)}><Icon />{label}</Button>)}
            {!excerpt.parts && <Button type="button" variant="outline" size="sm" className="gap-1 px-1.5"
              disabled={!!pending} onClick={() => props.plan(excerpt)}><FlaskConical />Try in project</Button>}
            {props.project && !excerpt.parts && <PlanWithTeam intent={passageIntent(excerpt, !!props.savedSource)} disabled={!!pending} />}
          </div>}
      </>}
      {turns.map(({ question, answer, by, context }, i) => <section key={i} data-exchange className="mt-5 grid gap-2">
        <p dir="auto" className="max-w-[92%] justify-self-end rounded-xl rounded-br-sm bg-(--selection-tint) px-3 py-2 whitespace-pre-wrap">{question}</p>
        <div className="mt-1 flex items-center gap-1.5 text-xs text-muted-foreground">
          <Bot className="size-4 shrink-0" /><span className="mr-auto truncate">{by}</span>
          {anchored && <Button variant="ghost" size="icon-xs" aria-label="Save exchange with highlight" title="Save this exchange with a highlight"
            onClick={() => props.onHighlight(excerpt, turns[i])}><Highlighter /></Button>}
          {onNote && excerpt && <Button variant="ghost" size="icon-xs" aria-label="Add exchange to notes" title="Add passage, question and answer to notes"
            onClick={() => addNote(turns[i])}><NotebookPen /></Button>}
          <CopyButton label="Copy answer" size="icon-xs" value={answer} />
        </div>
        <p className="whitespace-pre-wrap" dir="auto">{answer}</p>
        {context && <SharedSources context={context} pdf={props.pdf} />}
      </section>)}
      {busy && <div data-exchange className="mt-5 grid gap-2">
        <p dir="auto" className="max-w-[92%] justify-self-end rounded-xl rounded-br-sm bg-(--selection-tint) px-3 py-2 whitespace-pre-wrap">{question}</p>
        <p role="status" className="text-xm text-muted-foreground">Asking {asking}…</p>
      </div>}
      {problem && <ReadingProblem problem={problem} task={task} picker={picker} retry={canSend ? send : undefined}
        clear={() => update({ problem: undefined })} />}
    </div>
    {live ? <div className="assistant-footer max-h-[65%] overflow-y-auto">
      <TurnInput turn={live} limit={1500} steerLimit={1500 - question.length} />
    </div> : <div className="assistant-footer">
      {!excerpt && <DocumentControl context={context} idle={!question} scope={full ? scope : undefined} changeScope={setScope} pdf={!!props.pdf} paper={paper} searching={searching} toggle={toggleDocument} />}
      {notice && <p role="status" className="mb-2 text-xs text-muted-foreground">{notice}</p>}
      {question.length > 1500 && <p role="alert" className="mb-1 text-xs text-destructive">Shorten your question to 1,500 characters.</p>}
      <div className="assistant-compose">
        <Textarea ref={input} aria-label={excerpt ? "Ask about this passage" : "Ask a question"} dir="auto"
          placeholder={history.length ? "Ask a follow-up…" : excerpt ? "Ask about this passage…" : context ? `Ask about this ${context.kind}…` : "Ask a question…"}
          maxLength={1500} value={draft} readOnly={busy} onChange={e => update({ draft: e.target.value, problem: undefined })}
          onFocus={() => setEngaged(true)} onKeyDown={e => {
            if (e.key === "Enter" && !e.shiftKey && !e.altKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
              e.preventDefault()
              if (!e.repeat) void send()
            }
          }} />
        <div className="flex min-w-0 items-center justify-between gap-2 px-1.5 pb-1.5">
          <AgentFields triggerRef={picker} task={task} label="Reading" disabled={busy} defer={!engaged} />
          <Button aria-label="Send question" title={recipient ? "Send (Enter) · New line (Shift + Enter)" : "Choose an agent to send"}
            size="icon-sm" className="rounded-full" disabled={!valid} loading={busy} onClick={send}><ArrowUp /></Button>
        </div>
      </div>
      <p className="mt-2 text-xs leading-4 text-muted-foreground">
        {engaged && !recipient && !problem && <span role="status" className="block text-foreground">
          {task.busy ? "Checking agents…" : task.stale ? "Choose an available agent to send." : "Choose an agent to send."}
        </span>}
        {pending ? "Choose a passage above before sending." : tooLong ? "Shorten or remove the passage to send." : <>
          {excerpt ? "Sends this passage and your question" : context ? "Sends your question and the context above" : "Sends your question"}
          {history.length ? ` with ${history.length} prior ${history.length === 1 ? "exchange" : "exchanges"}.` : "."}
          {task.active?.local ? " Local model." : " Usage charges may apply."}
        </>}
      </p>
    </div>}
    </>}
  </aside>
}
