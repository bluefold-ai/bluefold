import { useEffect, useMemo, useState, useSyncExternalStore, type RefObject } from "react"
import { ChevronDown, FileText, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { needsPassages, pageQuestion, query, rankPassages, type ReadingPassage } from "@/lib/reading-context"
import type { ExcerptInput } from "@/parts/excerpt"
import type { ReaderPdf } from "@/parts/pdf"
import type { Paper, Post } from "@/parts/research"

export type ReaderSource = {
  source: Paper | Post
  mode: ExcerptInput["mode"]
  container: RefObject<HTMLElement | null>
  pdf?: ReaderPdf
}
export type ReadingScope = "auto" | "overview" | "page" | "summary"
export type SharedDocument = { kind: "paper" | "post"; title: string; summary: string; passages: ReadingPassage[] }

const clip = (text: string, limit: number) =>
  text.replace(/[\p{Cc}\p{Cs}\s]+/gu, " ").slice(0, limit).replace(/[\uD800-\uDBFF]$/, "").trim()

// Only collect the article itself. The surrounding reader can also contain
// private notes, citation popovers, agent answers and controls.
function articleText(root: Element, post: boolean) {
  const parts: ReadingPassage[] = []
  let section = "", left = 2_000_000
  const selector = post ? "h1,h2,h3,h4,h5,h6,p,li,pre,blockquote,figcaption,tr" : ":scope > section > :is(h2,p.reading-copy)"
  for (const el of root.querySelectorAll(selector)) {
    if (el.matches("h1,h2,h3,h4,h5,h6")) {
      section = clip(el.textContent ?? "", 200)
      continue
    }
    if (post && el.querySelector(selector)) continue
    const text = el.textContent?.trim().slice(0, left)
    if (!text) continue
    parts.push({ text, section, page: null })
    left -= text.length
    if (!left || parts.length >= 5000) break
  }
  if (!parts.length && (post || !root.childElementCount)) {
    const text = root.textContent?.trim().slice(0, left)
    if (text) parts.push({ text, section: "", page: null })
  }
  return parts
}

const noPage = () => undefined
const noSubscription = () => noPage

// Never fetch a different rendition on behalf of chat.
// The Assistant is keyed by project, document and view.
export function useReaderDocument({ source, mode, container, pdf }: ReaderSource, enabled: boolean, question: string, previous?: string, scope: ReadingScope = "auto") {
  const paper = "ref" in source
  const title = clip(source.title, 500)
  const summary = clip(paper ? source.abstract : source.summary, 4000)
  const [index, setIndex] = useState<{ pdf?: ReaderPdf; page?: number; parts: ReadingPassage[] }>()
  const [timedOut, setTimedOut] = useState(false)
  const full = mode === "pdf" || mode === "text" || mode === "post"
  const fullPost = mode === "post"
  const active = enabled && (scope === "page" || (scope === "auto" && question)) ? pdf : undefined
  const current = useSyncExternalStore(active?.subscribe ?? noSubscription, active?.currentPage ?? noPage)
  const lookup = scope === "summary" || (question && !needsPassages(question)) ? ""
    : scope === "overview" ? "Summarize"
    : scope === "page" ? "page " + (current ?? 1) + " " + question
    : pageQuestion(question, current)
  const page = active ? query(lookup, previous).page ?? undefined : undefined
  const needed = enabled && full && !!lookup
  const parts = index && index.pdf === pdf && (index.page === page ||
    (index.page === undefined && index.parts.some(p => p.page === page))) ? index.parts : undefined
  useEffect(() => {
    if (!needed || parts) return
    setTimedOut(false)
    const controller = new AbortController()
    let closed = false
    const done = (parts: ReadingPassage[]) => {
      if (!closed) setIndex({ pdf, page, parts })
    }
    let observer: MutationObserver | undefined
    if (mode === "pdf") {
      if (pdf) void pdf.read(controller.signal, page).then(done, () => done([]))
    } else {
      const view = container.current
      const check = () => {
        const root = view?.querySelector(mode === "post" ? ".post" : "[data-reading-text]")
        if (!root?.textContent?.trim()) return
        observer?.disconnect()
        done(articleText(root, mode === "post"))
      }
      if (view) {
        observer = new MutationObserver(check)
        observer.observe(view, { subtree: true, childList: true, characterData: true })
        check()
      }
    }
    // A PDF.js call can outlive its abort signal. Unlock Send independently,
    // and still accept a late article or a partial set of completed pages.
    const timer = window.setTimeout(() => {
      controller.abort()
      setTimedOut(true)
    }, 6000)
    return () => {
      closed = true
      clearTimeout(timer)
      observer?.disconnect()
      controller.abort()
    }
  }, [needed, parts, mode, container, pdf, page])

  const passages = useMemo(() => needed && parts ? rankPassages(parts, lookup, summary, previous, fullPost) : [],
    [needed, parts, lookup, summary, previous, fullPost])
  const context: SharedDocument | undefined = enabled && title
    ? { kind: paper ? "paper" : "post", title, summary, passages } : undefined
  const searching = !!context && needed && !parts && !timedOut
  let notice = ""
  if (context && needed && !searching && !passages.length) {
    const missing = parts?.length ? "No matching passage found." : page !== undefined ? `No readable text on page ${page}.` : fullPost ? "Post text unavailable." : "Paper text unavailable."
    notice = missing + " " + (!summary ? "Using the title only." : fullPost ? "Using the title and feed summary." : "Using the title and abstract.")
  }
  return { context, searching, notice, full }
}

function summaryLabel(doc: SharedDocument) {
  if (!doc.summary) return doc.passages.length ? "Title" : "Title only"
  return doc.kind === "paper" ? "Title & abstract" : "Title & summary"
}

function label(doc: SharedDocument) {
  const head = summaryLabel(doc)
  const count = doc.passages.length
  if (!count) return head
  const pages = doc.passages.map(p => p.page).filter(Boolean)
  return head + " · " + (pages.length ? (pages.length === 1 ? "Page " : "Pages ") + pages.join(", ")
    : count === 1 ? "1 passage" : count + " passages")
}

export function DocumentControl({ context, paper, searching, toggle, scope, changeScope, pdf, idle }: {
  scope?: ReadingScope; changeScope?: (scope: ReadingScope) => void; pdf?: boolean; idle?: boolean
  context?: SharedDocument; paper: boolean; searching: boolean; toggle: () => void
}) {
  if (!context) return <div className="mb-1.5 flex items-center justify-between text-xs text-muted-foreground">
    No document attached
    <Button variant="ghost" size="xs" onClick={toggle}><FileText />{paper ? "Include paper" : "Include post"}</Button>
  </div>
  return <div className="mb-1.5 flex items-start gap-1 text-xs">
    {scope && changeScope && <select className="focus-ring h-6 max-w-[36%] cursor-pointer rounded bg-muted px-1 text-xs field-sizing-content"
      aria-label="Reading scope" value={scope} onChange={e => changeScope(e.target.value as ReadingScope)}>
      <option value="auto">Auto</option>
      <option value="overview">Overview</option>
      {pdf && <option value="page">This page</option>}
      <option value="summary">{!context.summary ? "Title only" : paper ? "Abstract only" : "Summary only"}</option>
    </select>}
    <details className="group min-w-0 flex-1">
      <summary className="focus-ring flex min-h-6 cursor-pointer list-none items-center gap-1.5 rounded px-1 text-muted-foreground hover:bg-muted hover:text-foreground"
        title="Preview what the agent will receive">
        <FileText className="size-3.5 shrink-0" />
        <span aria-live="polite">{searching ? "Finding passages…" : idle && scope === "auto"
          ? (paper ? "Search paper text" : "Search post text") : label(context)}</span>
        <ChevronDown className="size-3.5 shrink-0 group-open:rotate-180" />
      </summary>
      <div className="mt-1 grid max-h-[18dvh] gap-2 overflow-y-auto overscroll-contain rounded-md border p-2 leading-relaxed" aria-label="Document preview">
        {idle && scope === "auto" && <p className="text-muted-foreground">Type a question to preview matching passages alongside the title and summary.</p>}
        <strong dir="auto">{context.title}</strong>
        {context.summary && <p dir="auto">{context.summary}</p>}
        {context.passages.map(({ section, page, text }, i) => <div key={i} className="border-t pt-2">
          <span className="font-medium text-muted-foreground">{page ? "Page " + page : section || "Passage " + (i + 1)}</span>
          <p dir="auto">{text}</p>
        </div>)}
      </div>
    </details>
    <Button variant="ghost" size="icon-xs" aria-label="Remove document" title="Ask without sharing this document" onClick={toggle}><X /></Button>
  </div>
}

export function SharedSources({ context, pdf }: { context: SharedDocument; pdf?: ReaderPdf }) {
  return <div className="flex flex-wrap items-center gap-1 text-xs text-muted-foreground">
    <span>Shared · {summaryLabel(context)}</span>
    {context.passages.map(({ section, page, text }, i) =>
      page && pdf ? <Button key={i} variant="outline" size="xs" title={text} onClick={() => pdf.goTo(page)}>Page {page}</Button>
        : <details key={i} className="min-w-0">
          <summary className="focus-ring cursor-pointer truncate underline underline-offset-2">{page ? "Page " + page : section || "Passage " + (i + 1)}</summary>
          <p dir="auto" className="my-1 max-h-36 overflow-y-auto border-l-2 pl-2 leading-relaxed">{text}</p>
        </details>)}
  </div>
}
