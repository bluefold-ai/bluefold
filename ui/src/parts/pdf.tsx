import "@/lib/pdfjs"
import "@/styles/pdf.css"
import { useEffect, useRef, useState, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { ChevronDown, ChevronUp, List, Minus, Plus, Search, Undo2, X } from "lucide-react"
import { getDocument, GlobalWorkerOptions, type PDFDocumentProxy } from "pdfjs-dist"
import { EventBus, LinkTarget, PDFFindController, PDFLinkService, PDFViewer } from "pdfjs-dist/web/pdf_viewer.mjs"
import workerFile from "pdfjs-dist/build/pdf.worker.min.mjs?url"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuShortcut, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { activePane } from "@/parts/reading-desk"
import { useReadingPaper } from "@/parts/reading-background"
import { ReadingOptions } from "@/parts/reading-tools"
import { PdfCitationPreview } from "@/parts/citation-preview"
import { clearEvidence, revealEvidence, type ExcerptInput } from "@/parts/excerpt"
import { Input } from "@/components/ui/input"
import { wordSuggestions } from "@/lib/completion"

GlobalWorkerOptions.workerSrc = workerFile
const mac = navigator.userAgent.includes("Macintosh")
const desktop = navigator.userAgent.includes("BluefoldDesktop/")
const modifier = mac ? "⌘" : "Ctrl+"
const fits = { auto: "Fit to the window", "page-width": "Fit width", "page-fit": "Fit page", "page-actual": "Actual size" }

type Item = { title: string; dest: string | unknown[] | null; items: Item[] }
type Entry = { title: string; dest: string | unknown[]; depth: number }
type Spot = { pageNumber: number; left: number; top: number }
type ReaderPage = { text: string; page: number; section: string }
export type ReaderPdf = {
  read: (signal: AbortSignal, onlyPage?: number) => Promise<ReaderPage[]>
  goTo: (page: number) => void
  currentPage: () => number
  subscribe: (changed: () => void) => () => void
}

// Read only on demand. Keep the text with the open document so follow-ups
// can reuse it without starting a second PDF.js job or touching rendered pages.
function pageReader(pdf: PDFDocumentProxy, closed: AbortSignal): ReaderPdf["read"] {
  const cache = new Map<number, string>()
  return async (signal, onlyPage) => {
    const pages: ReaderPage[] = []
    let remaining = 2_000_000
    if (onlyPage !== undefined && (onlyPage < 1 || onlyPage > pdf.numPages)) return []
    const last = onlyPage ?? Math.min(pdf.numPages, 300)
    for (let page = onlyPage ?? 1; page <= last && remaining > 0; page++) {
      if (closed.aborted || signal.aborted) break
      let text = cache.get(page)
      if (text === undefined) {
        try {
          const sheet = await pdf.getPage(page)
          if (closed.aborted || signal.aborted) break
          const { items } = await sheet.getTextContent()
          if (closed.aborted || signal.aborted) break
          text = ""
          const limit = Math.min(remaining, 200_000)
          for (const item of items) {
            if (!("str" in item)) continue
            text += item.str
            if (item.hasEOL) text += " "
            if (text.length >= limit) break
          }
          text = text.slice(0, limit).trim()
          if (page <= 300 && onlyPage === undefined) cache.set(page, text)
        } catch { continue } // A damaged page shouldn't hide the rest of the paper.
      }
      if (text) {
        pages.push({ page, text: text.slice(0, remaining), section: "" })
        remaining -= text.length
      }
    }
    return closed.aborted ? [] : pages
  }
}

const flat = (items: Item[], depth = 0): Entry[] => items.flatMap(({ title, dest, items }) => [...dest ? [{ title, dest, depth }] : [], ...depth < 2 ? flat(items, depth + 1) : []])

// A whole-page view should show the page being read, even if a sliver of its predecessor is visible.
function fitPage(viewer: PDFViewer, mode: string) {
  const page = viewer.currentPageNumber
  viewer.currentScaleValue = mode
  if (mode === "page-fit" || viewer.currentPageNumber !== page) viewer.currentPageNumber = page
}

function zoomStep(viewer: PDFViewer, steps: 1 | -1) {
  // A jump scrolls immediately, but PDF.js refreshes its zoom anchor on the next frame.
  viewer.update()
  viewer.updateScale({ steps })
}

/** The pages of a PDF on this computer, with contents, search and zoom. PDF.js draws them. */
export default function Pdf({ url, title, page: start, onPage, onReaderPdf, lead, actions, evidence, children }: {
  url: string; title: string; page: number; onPage: (page: number) => void; lead: ReactNode; actions: ReactNode; evidence?: ExcerptInput; children?: ReactNode
  onReaderPdf?: (pdf: ReaderPdf | undefined) => void
}) {
  const box = useRef<HTMLDivElement>(null)
  const paper = useReadingPaper()
  const sheets = useRef<HTMLDivElement>(null)
  const words = useRef<HTMLInputElement>(null)
  // Where reading goes on when this part of the window is hidden and shown again.
  const last = useRef<{ page: number; zoom: string; spot?: Spot }>({ page: start, zoom: "auto" })
  const destination = useRef(evidence)
  const revealed = useRef<ExcerptInput>(undefined)
  const tell = useRef(onPage)
  tell.current = onPage
  const [open, setOpen] = useState<{ viewer: PDFViewer; links: PDFLinkService; bus: EventBus; pages: number }>()
  const [failed, setFailed] = useState(false)
  const [contents, setContents] = useState<Entry[]>([])
  const [page, setPage] = useState(start)
  const [typed, setTyped] = useState<string>()
  const [percent, setPercent] = useState(100)
  const [mode, setMode] = useState("auto")
  const [trail, setTrail] = useState<Spot[]>([])
  const before = trail.at(-1)
  const [finding, setFinding] = useState(false)
  const [query, setQuery] = useState("")
  const [found, setFound] = useState({ current: 0, total: 0 })

  function search() {
    flushSync(() => setFinding(true)) // the field is there before the next key arrives
    words.current?.focus()
    words.current?.select()
  }

  useEffect(() => {
    const container = box.current!
    if (evidence?.page && destination.current !== evidence) {
      last.current = { page: evidence.page, zoom: last.current.zoom }
      setPage(evidence.page)
    }
    destination.current = evidence
    const over = new AbortController()
    const bus = new EventBus()
    const links = new PDFLinkService({ eventBus: bus, externalLinkTarget: LinkTarget.BLANK, externalLinkRel: "noreferrer", ignoreDestinationZoom: true })
    const viewer = new PDFViewer({
      container, viewer: sheets.current!, eventBus: bus, linkService: links, findController: new PDFFindController({ eventBus: bus, linkService: links }),
      annotationMode: 1, annotationEditorMode: -1, removePageBorders: true, abortSignal: over.signal, // the types leave the signal out
    } as ConstructorParameters<typeof PDFViewer>[0])
    links.setViewer(viewer)
    // The desktop window opens secure addresses only, and older papers still say http.
    const address = links.addLinkAttributes.bind(links)
    links.addLinkAttributes = (link, url, ...more) => address(link, desktop ? url.replace(/^http:/i, "https:") : url, ...more)
    function pushCurrentPosition() {
      const spot = last.current.spot
      if (spot) setTrail(old => [...old.slice(-19), spot])
    }
    links.setHistory({ pushCurrentPosition, push() {}, pushPage() {} })
    // PDF.js normally focuses the destination at its next text-layer render.
    // On an already rendered page that can happen much later, on a zoom after
    // leaving the page. Focus the reader once, when the link is followed.
    links.goToDestination = async dest => {
      const pdf = viewer.pdfDocument
      if (!pdf) return
      let target, pageNumber
      try {
        target = typeof dest === "string" ? await pdf.getDestination(dest) : dest
        if (!Array.isArray(target)) return
        const ref = target[0]
        pageNumber = (Number.isInteger(ref) ? ref : await pdf.getPageIndex(ref)) + 1
      } catch { return } // Ignore broken references in a paper.
      if (over.signal.aborted || pageNumber < 1 || pageNumber > pdf.numPages) return
      pushCurrentPosition()
      viewer.scrollPageIntoView({ pageNumber, destArray: target, ignoreDestinationZoom: true })
      if (activePane(container)) container.focus({ preventScroll: true })
    }
    bus.on("updateviewarea", ({ location }: { location: Spot }) => { last.current.spot = location })
    let ready = false
    let frame = 0
    let measuring = 0
    // Mixed portrait/landscape papers need a new fit after PDF.js has finished navigating.
    function refit() {
      if (!ready || !container.clientWidth || !container.clientHeight) return
      const page = viewer.currentPageNumber
      measuring = viewer.getPageView(page - 1)?.pdfPage ? 0 : page
      const zoom = last.current.zoom
      if (zoom === "auto" || zoom === "page-width" || zoom === "page-fit") fitPage(viewer, zoom)
      viewer.update()
    }
    // On reopening, PDF.js temporarily gives every page the first sheet's dimensions.
    bus.on("pagerendered", ({ pageNumber }: { pageNumber: number }) => {
      if (pageNumber === measuring && pageNumber === viewer.currentPageNumber) refit()
    })
    // Use the text layer of the selected page only, even if a neighbouring page is also visible.
    let located = false
    if (evidence) bus.on("textlayerrendered", ({ pageNumber }: { pageNumber: number }) => {
      if (located || over.signal.aborted || pageNumber !== evidence.page) return
      located = true
      const layer = sheets.current!.querySelector(`[data-page-number="${pageNumber}"] .textLayer`)
      revealEvidence(layer, container, evidence, revealed.current !== evidence)
      revealed.current = evidence
    })
    bus.on("pagesinit", () => {
      const pdf = viewer.pdfDocument
      if (!pdf || over.signal.aborted) return
      const { page, zoom, spot } = last.current
      ready = true
      if (evidence && page > viewer.pagesCount) revealEvidence(null, container, evidence)
      viewer.currentScaleValue = zoom
      if (spot && zoom !== "page-fit") links.goToXY(spot.pageNumber, spot.left, spot.top)
      else viewer.currentPageNumber = Math.min(page, viewer.pagesCount)
      setOpen({ viewer, links, bus, pages: viewer.pagesCount })
      onReaderPdf?.({
        read: pageReader(pdf, over.signal),
        currentPage: () => viewer.currentPageNumber,
        subscribe(changed) {
          bus.on("pagechanging", changed)
          return () => bus.off("pagechanging", changed)
        },
        goTo(page) {
          if (over.signal.aborted || !Number.isInteger(page) || page < 1 || page > pdf.numPages) return
          links.goToPage(page)
          if (activePane(container)) container.focus({ preventScroll: true })
        },
      })
      if (activePane(container)) container.focus({ preventScroll: true })
    })
    bus.on("pagechanging", ({ pageNumber }: { pageNumber: number }) => {
      last.current.page = pageNumber
      setPage(pageNumber)
      tell.current(pageNumber)
      cancelAnimationFrame(frame)
      // Auto follows the window, not each page. Re-scaling a landscape page
      // mid-search can scroll back to the preceding hit in PDF.js.
      if (last.current.zoom === "page-width" || last.current.zoom === "page-fit") {
        frame = requestAnimationFrame(refit)
      }
    })
    bus.on("scalechanging", ({ scale, presetValue }: { scale: number; presetValue?: string }) => {
      last.current.zoom = presetValue ?? String(scale)
      setMode(presetValue ?? "")
      setPercent(Math.round(scale * 100))
    })
    const count = ({ matchesCount }: { matchesCount: { current: number; total: number } }) => setFound(matchesCount)
    bus.on("updatefindmatchescount", count)
    bus.on("updatefindcontrolstate", count)

    // The rules of the server allow no WebAssembly. Scripts beside the window read those images instead, see vite.config.ts.
    const job = getDocument({ url, useWasm: false, wasmUrl: "/pdfjs/wasm/", standardFontDataUrl: "/pdfjs/standard_fonts/" })
    job.promise.then(async pdf => {
      if (over.signal.aborted) return
      links.setDocument(pdf)
      viewer.setDocument(pdf)
      const outline = await pdf.getOutline().catch(() => null)
      if (!over.signal.aborted) setContents(flat(outline ?? []))
    }).catch(() => { if (!over.signal.aborted) setFailed(true) })

    const fit = new ResizeObserver(refit)
    fit.observe(container)
    // A pinch on a trackpad arrives as a wheel with Ctrl. Small steps add up, as PDF.js rounds the zoom to whole percent.
    let pinch = 1
    container.addEventListener("wheel", event => {
      if (!event.ctrlKey) return
      event.preventDefault()
      pinch *= Math.exp(-Math.max(-25, Math.min(25, event.deltaY)) / 100)
      if (Math.abs(pinch - 1) < .02) return
      viewer.updateScale({ scaleFactor: pinch, drawingDelay: 300, origin: [event.clientX, event.clientY] })
      pinch = 1
    }, { passive: false, signal: over.signal })
    addEventListener("keydown", event => {
      if (!ready || !activePane(container) || event.defaultPrevented || event.isComposing || event.altKey || event.target instanceof HTMLTextAreaElement || document.querySelector('[role="dialog"],[role="menu"]')) return
      const command = mac ? event.metaKey : event.ctrlKey
      const reading = container.contains(document.activeElement)
      if (command && !event.shiftKey && event.key.toLowerCase() === "f") {
        event.preventDefault()
        search()
      } else if (reading && !command && last.current.zoom === "page-fit" && (event.key === "PageDown" || event.key === "PageUp")) {
        event.preventDefault()
        const page = viewer.currentPageNumber + (event.key === "PageDown" ? 1 : -1)
        viewer.currentPageNumber = Math.max(1, Math.min(page, viewer.pagesCount))
      } else if (command || reading) {
        if (event.key === "+" || event.key === "=") zoomStep(viewer, 1)
        else if (event.key === "-") zoomStep(viewer, -1)
        else if (event.key === "0") fitPage(viewer, "auto")
        else return
        event.preventDefault()
      }
    }, { signal: over.signal })
    return () => {
      ready = false
      if (evidence) clearEvidence(container)
      cancelAnimationFrame(frame)
      fit.disconnect()
      viewer.setDocument(null)
      links.setDocument(null)
      over.abort()
      onReaderPdf?.(undefined)
      void job.destroy()
      setOpen(undefined)
    }
  }, [url, evidence, onReaderPdf])

  const find = (query: string, type: "" | "again", findPrevious = false) =>
    open?.bus.dispatch("find", { source: null, type, query, findPrevious, highlightAll: true, caseSensitive: false, entireWord: false, matchDiacritics: false })
  function close() {
    setFinding(false)
    open?.bus.dispatch("findbarclose", { source: null })
    box.current?.focus({ preventScroll: true })
  }
  const tool = (name: string, icon: ReactNode, press: () => void, pressed?: boolean, key?: string) =>
    <Button type="button" variant="ghost" size="icon-sm" title={key ? name + " (" + modifier + key + ")" : name} aria-label={name} aria-pressed={pressed} disabled={!open} onClick={press}>{icon}</Button>

  return <>
    <div className="pdf-toolbar border-b border-border">
      <div className="flex min-w-0 items-center gap-1">{lead}</div>
      <div role="group" aria-label="PDF controls" className="pdf-controls flex items-center gap-0.5 text-xm">
        {contents.length > 0 && <DropdownMenu>
          <DropdownMenuTrigger asChild><Button type="button" variant="ghost" size="icon-sm" title="Contents" aria-label="Contents"><List /></Button></DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="max-h-[70dvh] w-80 max-w-[calc(100vw-2rem)] overflow-y-auto">
            {contents.map((entry, i) => <DropdownMenuItem key={i} className="h-auto min-h-menu-item" style={{ paddingLeft: `${.6 + entry.depth * .9}rem` }} onSelect={() => void open?.links.goToDestination(entry.dest as string)}>
              <span className="min-w-0 [overflow-wrap:anywhere]">{entry.title}</span>
            </DropdownMenuItem>)}
          </DropdownMenuContent>
        </DropdownMenu>}
        {tool("Find in this paper", <Search />, () => finding ? close() : search(), finding, "F")}
        <form className="mx-2 flex items-center gap-1.5 whitespace-nowrap text-muted-foreground tabular-nums" onSubmit={event => {
          event.preventDefault()
          const wanted = Number(typed)
          if (open && Number.isInteger(wanted) && wanted >= 1) {
            const destination = Math.min(wanted, open.pages)
            if (destination !== page) open.links.goToPage(destination)
          }
          setTyped(undefined)
          box.current?.focus({ preventScroll: true })
        }}>
          <Input size="sm" className="h-control-sm w-11 px-1 text-center" inputMode="numeric" autoComplete="off" aria-label="Page" disabled={!open} value={typed ?? page}
            onFocus={event => event.target.select()} onChange={event => setTyped(event.target.value)} onBlur={() => setTyped(undefined)}
            onKeyDown={event => { if (event.key === "Escape") box.current?.focus({ preventScroll: true }) }} />
          <span>of {open?.pages ?? "…"}</span>
        </form>
        <div className="flex items-center" role="group" aria-label="Zoom">
          {tool("Zoom out", <Minus />, () => open && zoomStep(open.viewer, -1), undefined, "−")}
          <Button type="button" variant="ghost" size="sm" className="min-w-12 px-1 tabular-nums" title={`Fit to the window (${modifier}0)`} aria-label={`Zoom ${percent}%. Fit to the window`} disabled={!open}
            onClick={() => { if (open) fitPage(open.viewer, "auto") }}>{percent}%</Button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button type="button" size="icon-sm" variant="ghost" className="w-5" disabled={!open} title="Zoom options" aria-label="Zoom options"><ChevronDown className="size-3.5" /></Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="center" className="min-w-44">
              <DropdownMenuRadioGroup value={mode} onValueChange={value => { if (open) fitPage(open.viewer, value) }}>
                {Object.entries(fits).map(([value, label]) => <DropdownMenuRadioItem key={value} value={value}>
                  {label}{value === "auto" && <DropdownMenuShortcut aria-hidden="true">{modifier}0</DropdownMenuShortcut>}
                </DropdownMenuRadioItem>)}
              </DropdownMenuRadioGroup>
            </DropdownMenuContent>
          </DropdownMenu>
          {tool("Zoom in", <Plus />, () => open && zoomStep(open.viewer, 1), undefined, "+")}
        </div>
        <ReadingOptions pdf />
      </div>
      <div className="flex items-center gap-1">{actions}</div>
    </div>
    <div className="reading-layout relative flex min-h-0 flex-1">
      <div className="relative min-w-0 flex-1 bg-muted">
        <div ref={box} data-pdf-scroll="" tabIndex={0} role="region" aria-label={title} className="peer absolute inset-0 overflow-auto overscroll-contain outline-hidden [overflow-anchor:none]">
          <div {...paper} ref={sheets} className="pdfViewer" />
          {open && <PdfCitationPreview sheets={sheets} viewer={open.viewer} />}
        </div>
        <div aria-hidden="true" className="pointer-events-none absolute inset-0 inset-ring-ring/50 peer-focus-visible:inset-ring" />
        {!open && <p role="status" className="absolute inset-x-0 top-8 px-5 text-center text-xm text-muted-foreground">
          {failed ? "This PDF could not be opened. Try the original on arXiv." : "Opening the paper…"}
        </p>}
        {finding && <form role="search" className="absolute top-2 right-2 z-10 flex w-fit max-w-[calc(100%-1rem)] items-center gap-1 rounded-lg border border-border bg-background p-1 shadow-dialog"
          onSubmit={event => { event.preventDefault(); find(query, "again") }} onKeyDown={event => {
            if (event.key === "Escape") { event.preventDefault(); close() }
            if (event.key === "Enter" && event.shiftKey) { event.preventDefault(); find(query, "again", true) }
          }}>
          <Input ref={words} size="sm" className="h-control-sm w-52 min-w-0" autoComplete="off" spellCheck={false} aria-label="Find in this paper" placeholder="Find in this paper" value={query}
            suggestions={() => {
              // Use PDF.js's rendered text only, without fetching or decoding more pages.
              const spans = sheets.current?.querySelectorAll('.textLayer span[role="presentation"]')
              return wordSuggestions(Array.from(spans ?? [], span => span.textContent).join(" "), query)
            }}
            onChange={event => { setQuery(event.target.value); find(event.target.value, "") }} />
          <span role="status" className="min-w-16 px-1 text-center text-xs text-muted-foreground tabular-nums">{!query ? "" : found.total ? `${found.current} of ${found.total}` : "No match"}</span>
          {tool("Previous match", <ChevronUp />, () => find(query, "again", true))}
          {tool("Next match", <ChevronDown />, () => find(query, "again"))}
          {tool("Close search", <X />, close)}
        </form>}
        {before && <Button type="button" size="sm" variant="outline" className="absolute bottom-4 left-1/2 z-10 -translate-x-1/2 shadow-dialog"
          disabled={!open} onClick={() => {
            setTrail(trail.slice(0, -1))
            open?.links.goToXY(before.pageNumber, before.left, before.top)
            box.current?.focus({ preventScroll: true })
          }}><Undo2 />Back to page {before.pageNumber}</Button>}
      </div>
      {children}
    </div>
  </>
}
