import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react"
import { ArrowUp, ChevronDown, ChevronUp, List, Search, Undo2, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { wordSuggestions } from "@/lib/completion"
import { activePane } from "@/parts/reading-desk"
import { readerMarks, clearEvidence, revealEvidence, type ExcerptInput } from "@/parts/excerpt"
import { ReadingOptions, type useReadingPlace } from "@/parts/reading-tools"
import { useReadingPaper } from "@/parts/reading-background"

type Progress = ReturnType<typeof useReadingPlace>
type Part = { title: string; element: HTMLElement }
type Passage = { fraction: number; block?: HTMLElement; offset: number }

function indexAt(container: HTMLElement, elements: HTMLElement[], line: number) {
  const y = container.getBoundingClientRect().top + line
  let low = 0, high = elements.length
  while (low < high) {
    const mid = (low + high) >> 1
    if (elements[mid].getBoundingClientRect().top <= y) low = mid + 1
    else high = mid
  }
  return low - 1
}

// Both reflow and explicit returns should keep the paragraph at the same height.
function position(container: HTMLElement, blocks: HTMLElement[]): Passage {
  const distance = container.scrollHeight - container.clientHeight
  const fraction = distance ? Math.max(0, Math.min(10000, Math.round(10000 * container.scrollTop / distance))) : 0
  const block = fraction > 0 && fraction < 10000 ? blocks[indexAt(container, blocks, 44)] : undefined
  const offset = block ? block.getBoundingClientRect().top - container.getBoundingClientRect().top : 0
  return { fraction, block, offset }
}

function restorePosition(container: HTMLElement, { block, offset, fraction }: Passage) {
  if (block && container.contains(block)) container.scrollTop += block.getBoundingClientRect().top - container.getBoundingClientRect().top - offset
  else container.scrollTop = (container.scrollHeight - container.clientHeight) * fraction / 10000
}

function Find({ body, remember, close }: { body: RefObject<HTMLDivElement | null>; remember: () => void; close: () => void }) {
  const [term, setTerm] = useState("")
  const [hits, setHits] = useState<Range[]>([])
  const [index, setIndex] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  const jumped = useRef(false)
  useEffect(() => { if (activePane(input.current)) input.current?.focus() }, [])
  // Keep the match list and its Tab completion in sync even when Tab follows the last keystroke immediately.
  useLayoutEffect(() => {
    const matches: Range[] = []
    const needle = term.trim()
    // Search text nodes only. Article markup, footnotes and copy/paste stay intact.
    if (needle && body.current) {
      const words = document.createTreeWalker(body.current, NodeFilter.SHOW_TEXT)
      const pattern = new RegExp(needle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu")
      for (let node = words.nextNode(); node && matches.length < 1000; node = words.nextNode()) {
        for (const match of (node.nodeValue ?? "").matchAll(pattern)) {
          const range = document.createRange()
          range.setStart(node, match.index)
          range.setEnd(node, match.index + match[0].length)
          matches.push(range)
          if (matches.length === 1000) break
        }
      }
    }
    setHits(matches)
    setIndex(0)
    readerMarks("bluefold-results", body, matches)
    return () => { readerMarks("bluefold-results", body) }
  }, [term, body])
  useEffect(() => {
    const match = hits[index]
    if (!match) return
    const box = body.current?.closest(".reading-scroll")
    if (!box) return
    // Treat typing, revising the query and cycling matches as a single detour.
    if (!jumped.current) {
      remember()
      jumped.current = true
    }
    const delta = match.getBoundingClientRect().top - box.getBoundingClientRect().top
    box.scrollTop += delta - box.clientHeight * .35
    if (CSS.highlights) readerMarks("bluefold-current", body, [match])
    else {
      const selection = window.getSelection()
      selection?.removeAllRanges()
      selection?.addRange(match)
    }
    return () => { readerMarks("bluefold-current", body) }
  }, [hits, index, body, remember])
  const move = (by: number) => { if (hits.length) setIndex(i => (i + by + hits.length) % hits.length) }
  return <div className="flex flex-wrap items-center justify-end gap-1 border-b border-border px-3 py-1 text-xs" role="search">
    <Input size="sm" type="text" className="min-w-16 flex-1 sm:max-w-64" ref={input} value={term} aria-label="Find in text"
      suggestions={() => {
        // Reuse matched text nodes to avoid a second walk of the article on each keystroke.
        const lines = new Set(hits.map(hit => hit.startContainer.nodeValue))
        return wordSuggestions([...lines].join("\n"), term)
      }}
      autoComplete="off" spellCheck={false} placeholder="Find in text" onChange={e => setTerm(e.target.value)}
      onKeyDown={e => {
        if (e.key === "Escape") { e.preventDefault(); close() }
        if (e.key === "Enter") move(e.shiftKey ? -1 : 1)
      }} />
    <span role="status" className="min-w-14 text-center text-muted-foreground tabular-nums">{term.trim() ? hits.length ? (index + 1) + " of " + hits.length + (hits.length === 1000 ? "+" : "") : "No match" : ""}</span>
    <Button size="icon-sm" variant="ghost" aria-label="Previous match" disabled={!hits.length} onClick={() => move(-1)}><ChevronUp /></Button>
    <Button size="icon-sm" variant="ghost" aria-label="Next match" disabled={!hits.length} onClick={() => move(1)}><ChevronDown /></Button>
    <Button size="icon-sm" variant="ghost" aria-label="Close search" onClick={close}><X /></Button>
  </div>
}

export function ReadingPane({ title, lead, actions, byline, message, aside, progress, evidence, children }: {
  title: string; lead: ReactNode; actions: ReactNode; byline: ReactNode; message?: ReactNode
  aside?: ReactNode; progress: Progress; evidence?: ExcerptInput; children: ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  const body = useRef<HTMLDivElement>(null)
  const paper = useReadingPaper()
  const [parts, setParts] = useState<Part[]>([])
  const [current, setCurrent] = useState(-1)
  const [percent, setPercent] = useState(0)
  const [minutes, setMinutes] = useState(0)
  const [finding, setFinding] = useState(false)
  const [trail, setTrail] = useState<Passage[]>([])
  const blocks = useRef<HTMLElement[]>([])
  const anchor = useRef<Passage>({ fraction: progress.position.current, offset: 0 })
  const revealed = useRef<ExcerptInput>(undefined)
  const remember = useCallback(() => {
    const place = position(box.current!, blocks.current)
    setTrail(old => [...old.slice(-19), place])
  }, [])
  function back() {
    const last = trail.at(-1)
    if (!last || !box.current) return
    setTrail(trail.slice(0, -1))
    setFinding(false)
    anchor.current = last
    restorePosition(box.current, last)
    box.current.focus({ preventScroll: true })
  }
  const movement = useRef(progress.moved)
  movement.current = progress.moved

  useLayoutEffect(() => {
    const container = box.current!
    const content = body.current!
    if (activePane(container)) container.focus({ preventScroll: true })
    let headings: Part[] = []
    let ready = false
    if (!anchor.current.block?.isConnected) anchor.current = { fraction: progress.position.current, offset: 0 }
    let frame = 0
    function update() {
      anchor.current = position(container, blocks.current)
      const { fraction } = anchor.current
      setPercent(Math.round(fraction / 100))
      setCurrent(indexAt(container, headings.map(h => h.element), 60))
      movement.current(fraction)
    }
    function scroll() {
      if (!ready || !container.clientHeight) return
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(update)
    }
    // Size changes include loading images, opening notes, and changing the font.
    function restore() {
      if (!ready || !container.clientHeight) return
      restorePosition(container, anchor.current)
      scroll()
    }
    function scan() {
      if (!content.querySelector(".post, [data-reading-text]")) return
      headings = Array.from(content.querySelectorAll<HTMLElement>("h1,h2,h3,h4,h5,h6"))
        .map(element => ({ title: element.textContent?.trim() ?? "", element })).filter(item => item.title)
      blocks.current = Array.from(content.querySelectorAll<HTMLElement>("h1,h2,h3,h4,h5,h6,p,li,pre,figure"))
      setParts(headings)
      setMinutes(Math.max(1, Math.round((content.textContent ?? "").split(/\s+/).length / 230)))
      ready = true
      const jump = !!evidence && evidence !== revealed.current
      if (evidence) revealEvidence(content.querySelector(".post, [data-reading-text]"), container, evidence, jump)
      revealed.current = evidence
      if (jump) update() // Pin this passage before an image or font changes the page length.
      else restore()
    }
    const resized = new ResizeObserver(restore)
    resized.observe(content)
    resized.observe(container)
    // Blog extraction and the downloaded reading copy can finish after the pane opens.
    const observer = new MutationObserver(() => { if (!ready) scan() })
    observer.observe(content, { childList: true, subtree: true })
    scan()
    container.addEventListener("scroll", scroll, { passive: true })
    const onKey = (event: KeyboardEvent) => {
      if (!activePane(container) || !(event.metaKey || event.ctrlKey) || event.altKey || event.key.toLowerCase() !== "f" ||
        document.querySelector('[role="dialog"]') || event.target instanceof HTMLTextAreaElement) return
      event.preventDefault()
      setFinding(true)
      container.parentElement?.parentElement?.querySelector<HTMLInputElement>('input[aria-label="Find in text"]')?.select()
    }
    window.addEventListener("keydown", onKey)
    return () => {
      if (evidence) clearEvidence(container)
      observer.disconnect()
      resized.disconnect()
      container.removeEventListener("scroll", scroll)
      cancelAnimationFrame(frame)
      window.removeEventListener("keydown", onKey)
    }
  }, [progress.position, evidence])

  return <>
    <div className="reading-toolbar flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-border px-3 py-1.5">
      <div className="flex min-w-0 flex-auto items-center gap-1">{lead}</div>
      <div className="flex max-w-full flex-wrap items-center gap-1">
        {!!parts.length && <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button size="sm" variant="ghost" title={parts[current]?.title} aria-label="Contents"><List /><span className="hidden sm:inline">Contents</span></Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent className="max-h-[62dvh] w-80 max-w-[calc(100vw-2rem)]" align="end">
            <DropdownMenuItem onSelect={() => {
              if (box.current!.scrollTop > 0) remember()
              box.current!.scrollTop = 0
            }}><ArrowUp />Back to top</DropdownMenuItem>
            {parts.map(({ title, element }, index) => <DropdownMenuItem key={index} aria-current={current === index ? "location" : undefined}
              className="h-auto min-h-menu-item break-words [overflow-wrap:anywhere] aria-[current=location]:bg-accent aria-[current=location]:font-medium"
              onSelect={() => { remember(); element.scrollIntoView({ block: "start" }) }}>{title}</DropdownMenuItem>)}
          </DropdownMenuContent>
        </DropdownMenu>}
        <Button size="icon-sm" variant="ghost" title="Find in text" aria-label="Find in text" aria-pressed={finding} onClick={() => setFinding(!finding)}><Search /></Button>
        <ReadingOptions assistant />
        {actions}
      </div>
    </div>
    {finding && <Find body={body} remember={remember} close={() => { setFinding(false); box.current?.focus({ preventScroll: true }) }} />}
    <div className="reading-layout relative flex min-h-0 flex-1">
      <div {...paper} ref={box} role="region" aria-label={title} tabIndex={0} className="reading-scroll min-w-0 flex-1 overflow-y-auto outline-hidden focus-visible:inset-ring focus-visible:inset-ring-ring/40">
        <article className="reading-column">
          <header className="mb-7 grid gap-3">
            <h1 className="reading-title">{title}</h1>
            <div className="grid gap-1.5 text-xm text-muted-foreground">{byline}</div>
          </header>
          {message}
          <div ref={body} onClickCapture={e => {
            if ((e.target as Element).closest('a[href^="#"]')) remember()
          }}>{children}</div>
        </article>
      </div>
      {aside}
    </div>
    {minutes > 0 && <div className="relative flex min-h-control-xs min-w-0 items-center gap-3 border-t border-border px-4 py-0.5 text-xs text-muted-foreground">
      <div aria-hidden="true" className="absolute -top-px left-0 h-px bg-foreground/60" style={{ width: percent + "%" }} />
      {!!trail.length && <Button size="xs" variant="ghost" onClick={back}><Undo2 />Back to passage</Button>}
      <span className="min-w-0 flex-1 truncate leading-(--control-height-xs)">{parts[current]?.title ?? title}</span>
      <span className="shrink-0 tabular-nums">{Math.max(0, Math.ceil(minutes * (100 - percent) / 100))} min left · {percent}%</span>
    </div>}
  </>
}
