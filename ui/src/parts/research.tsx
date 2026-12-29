import { lazy, memo, Suspense, useId, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { ArrowLeft, ExternalLink, Images, NotebookPen, Quote, Trash2, X } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import { Textarea } from "@/components/ui/textarea"
import { toast } from "@/components/ui/toast"
import { clearEvidence, EvidenceButton, revealEvidence, type EvidenceProps } from "@/parts/excerpt"
import { useTabClose, type TabClose } from "@/parts/reading-desk"
import { useReadingAssistant } from "@/parts/reading-assistant"
import { ReadingPane } from "@/parts/reading-pane"
import { queueReadingWrite, ReadingOptions, useReadingPlace, type ReadingPlace } from "@/parts/reading-tools"
import { useReadingPaper } from "@/parts/reading-background"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"

type Guide = { agent: string; model: string | null; why: string; evidence: string; experiment: string; limitation: string }
export type Paper = {
  id: string; title: string; authors: string[]; abstract: string; published: string; source: string; ref: string; guide?: Guide
}
type Own = { readingPlace: ReadingPlace | null; id: string; notes: string; read: boolean; revision: number; savedAt: string }
export type Saved = Paper & Own & { hasText: boolean; hasPdf: boolean; page: number; topics: string[] }
export type Topic = { id: string; name: string }
export type Post = { id: string; url: string; title: string; source: string; published: string; summary: string; topics: string[]; near?: Near }
export type SavedPost = Post & Own & { hasPage: boolean }
/** The saved paper or post that a new one is closest to. */
type Near = { title: string; score: number } | null
export type ReadingList = { sources: string[]; topics: Topic[]; blogs: number; updatedAt: string | null; failed: string[]; papers: (Paper & { votes: number; topics: string[]; near: Near })[]; posts: Post[] }
type Section = import("@/parts/paper-text").Section
const PaperText = lazy(() => import("@/parts/paper-text").catch(() => ({
  default: memo(({ sections }: { sections: Section[] }) => <div data-reading-text="" className="reading-copy whitespace-pre-wrap">{sections
    .map(s => [s.heading, ...s.paragraphs].join("\n\n")).join("\n\n")}</div>),
})))

// PDF.js and Defuddle are large, so they are only loaded when something is opened. After an update of Yoomi, a window that is still open asks for a file that is gone.
const Pdf = lazy<typeof import("@/parts/pdf").default>(() => import("@/parts/pdf").catch(() => ({
  default: ({ lead }) => <div className="flex items-center gap-1 px-3 py-1.5 text-xm">{lead}<span role="alert" className="shrink-0">Reload the window to read this paper.</span></div>,
})))
const Article = lazy<typeof import("@/parts/post").default>(() => import("@/parts/post").catch(() => ({ default: () => <p role="alert" className="text-xm">Reload the window to read this post.</p> })))

export function ResearchNotice({ local }: { local?: boolean }) {
  return <p className="text-xs leading-5 text-muted-foreground">
    {local ? "Local model." : "Your provider may charge for reviews."} Your agent gets only the topic, titles, IDs, dates and abstracts. Yoomi leaves notes, project files and full articles out of the request.
  </p>
}

export function Citation({ paper, short = false, more = [] }: { paper: Paper; short?: boolean; more?: string[] }) {
  const [expanded, setExpanded] = useState(false)
  const abbreviated = paper.authors.length > (short ? 2 : 5)
  const names = abbreviated && !expanded ? paper.authors[0] + " et al." : paper.authors.join(", ")
  return <span className="block text-xs leading-5 text-muted-foreground [overflow-wrap:anywhere]">
    {paper.published} · {names}
    {!short && abbreviated && <button className="ml-1 rounded-sm underline underline-offset-2 focus-ring" aria-expanded={expanded}
      onClick={() => setExpanded(!expanded)}>{expanded ? "Show fewer" : "All " + paper.authors.length + " authors"}</button>}
    {" · "}arXiv {paper.id}{paper.source !== "arXiv" && " via " + paper.source}{more.map(text => " · " + text)}
  </span>
}

/** Not a topic: what is close to the library. */
export const FOR_YOU = "for-you"

/** The six topics. The empty one stands for all of them. */
export function Topics({ topics, value, onChange, forYou = false }: { topics: Topic[]; value: string; onChange: (id: string) => void; forYou?: boolean }) {
  return <div role="group" aria-label="Topic" className="-ml-1.5 flex flex-wrap gap-x-0.5 gap-y-1">
    {[{ id: "", name: "All topics" }, ...forYou ? [{ id: FOR_YOU, name: "For you" }] : [], ...topics].map(({ id, name }) =>
      <Button key={id} type="button" size="xs" variant="ghost" aria-pressed={value === id} className="not-aria-pressed:text-muted-foreground" onClick={() => onChange(id)}>{name}</Button>)}
  </div>
}

function StudyGuide({ guide }: { guide: Guide }) {
  return <section className="grid gap-3 border-t border-border pt-5 text-sm leading-6">
    <h2 className="reading-heading">Reading guide <span className="ml-1 text-xs font-normal text-muted-foreground">{guide.agent}{guide.model && " · " + guide.model} · Based on the abstract</span></h2>
    <p className="reading-copy">{guide.why}</p>
    <blockquote className="border-l-2 border-border pl-4 text-muted-foreground">“{guide.evidence}”</blockquote>
    <div><h3 className="font-medium">Experiment to try</h3><p className="reading-copy">{guide.experiment}</p></div>
    <div><h3 className="font-medium">What to verify</h3><p className="reading-copy">{guide.limitation}</p></div>
    <p className="text-xs text-muted-foreground">Yoomi checked that the excerpt occurs in the abstract. The agent’s interpretation and proposed experiment need independent verification.</p>
  </section>
}

function ReadingCopy({ id, downloaded }: { id: string; downloaded?: Section[] }) {
  const { data, problem } = useCall<Section[]>(downloaded ? null : "read_paper", { id })
  const [updated, setUpdated] = useState<Section[]>()
  const check = useAction()
  const sections = updated ?? downloaded ?? data
  if (problem) return <ProblemNote problem={problem} />
  if (!sections) return <p role="status" className="text-xm text-muted-foreground">Opening text…</p>
  const legacy = !sections.some(section => section.figures !== undefined)
  return <>
    {legacy && <div className="mb-6 grid gap-2 text-xm text-muted-foreground">
      <div className="flex flex-wrap items-center gap-2">
        <span>This copy was saved without figures.</span>
        <Button variant="outline" size="sm" loading={check.going} disabled={check.going}
          onClick={() => void check.run(async () => {
            const copy = await call<Section[]>("download_paper", { id, figures: true })
            setUpdated(copy)
            if (!copy.some(section => section.figures?.length)) toast.info("No figures found in the arXiv text. Check the PDF.")
          })}><Images />Load figures from arXiv</Button>
      </div>
      <ProblemNote problem={check.problem} />
    </div>}
    <Suspense fallback={<p role="status">Preparing the text…</p>}>
      <PaperText id={id} sections={sections} downloadFigures={!!downloaded || !!updated} />
    </Suspense>
  </>
}

/** Only text deliberately copied into a draft becomes a note. */
function QuoteButton({ insert }: { insert: (text: string) => void }) {
  const trigger = useRef<HTMLSpanElement>(null)
  const [quote, setQuote] = useState("")
  useEffect(() => {
    function selection() {
      const range = document.getSelection()
      const node = range?.anchorNode?.parentElement?.closest(".reading-column,.pdfViewer")
      setQuote(node && trigger.current?.closest(".reading-surface")?.contains(node) && range?.focusNode && node.contains(range.focusNode) ? range.toString().trim() : "")
    }
    document.addEventListener("selectionchange", selection)
    return () => document.removeEventListener("selectionchange", selection)
  }, [])
  if (!quote) return <span hidden ref={trigger} />
  return <span className="contents" ref={trigger}><Button size="sm" variant="ghost" aria-label="Add to notes" title="Add to notes" onMouseDown={e => e.preventDefault()} onClick={() => {
    insert(quote)
    document.getSelection()?.removeAllRanges()
  }}><Quote /><span className="reader-label">Add to notes</span></Button></span>
}

/** The notes on a saved paper or post, and the question before something is lost. */
function useNotes({ kind, saved, work, refresh, leave, dropped, contents }: {
  kind: "paper" | "post"; saved?: Own; work: ReturnType<typeof useAction>; refresh: () => void; leave: () => void; dropped: () => void; contents: string
}) {
  const [notes, setNotes] = useState(saved?.notes ?? "")
  const [read, setRead] = useState(saved?.read ?? false)
  const [confirm, setConfirm] = useState<"leave" | "delete" | null>(null)
  const changed = !!saved && (saved.notes !== notes || saved.read !== read)
  const notesId = useId()
  const editor = useRef<HTMLTextAreaElement>(null)
  function append(text: string) {
    const next = (notes ? notes + "\n\n" : "") + text + "\n"
    if (next.length > 20000) {
      toast.error("This would exceed the 20,000 character limit. Your notes are unchanged.")
      return false
    }
    setNotes(next)
    requestAnimationFrame(() => {
      editor.current?.focus()
      editor.current?.setSelectionRange(next.length, next.length)
    })
    return true
  }
  return {
    onNote: saved ? append : undefined,
    quote: (show: () => void) => saved && <QuoteButton insert={text => {
      if (append("“" + text + "”")) show()
    }} />,
    leave: () => changed ? setConfirm("leave") : leave(),
    bin: saved && <Button size="icon-sm" variant="ghost" disabled={work.going} aria-label="Remove from library" title="Remove from library" onClick={() => setConfirm("delete")}><Trash2 /></Button>,
    fields: (more?: ReactNode) => saved && <section className="grid gap-2 border-t border-border pt-4">
      <div className="flex items-center justify-between text-xm">
        <label htmlFor={notesId} className="font-medium">Private notes</label>
        <label className="flex items-center gap-2"><input type="checkbox" checked={read} onChange={e => setRead(e.target.checked)} />Mark as read</label>
      </div>
      <Textarea ref={editor} id={notesId} className="min-h-28 text-sm leading-6" maxLength={20000} value={notes} onChange={e => setNotes(e.target.value)} placeholder="What would you test in your project?" />
      <div className="flex flex-wrap items-center justify-between gap-2">
        {more ?? <span />}
        <Button size="sm" disabled={!changed || work.going} onClick={() => void work.run(async () => {
          await call("update_" + kind, { id: saved.id, revision: saved.revision, read, notes })
          refresh()
          toast.success("Reading progress saved")
        })}>Save notes</Button>
      </div>
    </section>,
    asking: <Dialog open={confirm !== null} onOpenChange={yes => { if (!yes) setConfirm(null) }}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{confirm === "delete" ? `Remove this ${kind}?` : "Discard unsaved notes?"}</DialogTitle>
          <DialogDescription>{confirm === "delete" ? `${contents} will be removed from this computer. Saved highlights and evidence will remain.` : "Your last saved notes and reading status will remain in the library."}</DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button size="sm" variant="outline" onClick={() => setConfirm(null)}>Cancel</Button>
          <Button size="sm" variant="destructive" onClick={() => {
            const remove = confirm === "delete"
            setConfirm(null)
            if (!remove || !saved) return leave()
            void work.run(async () => {
              await call("remove_" + kind, { id: saved.id, revision: saved.revision })
              refresh()
              dropped()
            })
          }}>{confirm === "delete" ? "Remove" : "Discard"}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>,
  }
}

const panel = "grid w-80 shrink-0 content-start gap-5 overflow-y-auto border-l border-border bg-background p-4 [overflow-wrap:anywhere] max-lg:absolute max-lg:inset-y-0 max-lg:right-0 max-lg:z-20 max-lg:max-w-full max-lg:shadow-dialog"
const pane = "reading-surface flex h-[calc(100dvh-var(--bar-height))] min-w-0 flex-col"

export function Reader({ project, paper, saved, back, refresh, save, anchor, onClip, tabClose }: EvidenceProps & {
  tabClose?: TabClose
  project: string | null; paper: Paper; saved?: Saved; back: () => void; refresh: () => void; save: (papers: Paper[]) => Promise<void>
}) {
  const windows = useNativeWindows()
  const sheet = useReadingPaper()
  const reader = useRef<HTMLDivElement>(null)
  const abstract = useRef<HTMLParagraphElement>(null)
  const overview = useRef<HTMLDivElement>(null)
  const [evidence, setEvidence] = useState(anchor)
  const [mode, setMode] = useState<ReadingPlace["mode"]>(() => {
    if (anchor) {
      if (anchor.mode === "text" && saved?.hasText) return "text"
      if (anchor.mode === "pdf" && saved?.hasPdf) return "pdf"
      return "overview"
    }
    const last = saved?.readingPlace?.mode
    if (last === "text" && saved?.hasText) return "text"
    return last !== "overview" && saved?.hasPdf ? "pdf" : "overview"
  })
  const [fetching, setFetching] = useState<"text" | "pdf">()
  const [downloaded, setDownloaded] = useState<Section[]>()
  const place = useRef(anchor?.page ?? saved?.page ?? 1)
  const [readerPdf, setReaderPdf] = useState<import("@/parts/pdf").ReaderPdf>()
  const targetExcerpt = useRef(anchor)
  useLayoutEffect(() => {
    if (!anchor || targetExcerpt.current === anchor) return
    targetExcerpt.current = anchor
    if (anchor.page) place.current = anchor.page
    setDownloaded(undefined)
    setMode(anchor.mode === "pdf" && saved?.hasPdf ? "pdf" : anchor.mode === "text" && saved?.hasText ? "text" : "overview")
    setEvidence(anchor)
  }, [anchor, saved?.hasPdf, saved?.hasText])
  const guideTask = useTaskAgent(project ?? undefined)
  const [generated, setGenerated] = useState<Paper>()
  const [choosing, setChoosing] = useState(false)
  const [noGuide, setNoGuide] = useState(false)
  const work = useAction()
  const shown = generated ?? (paper.guide ? paper : saved ?? paper)
  const needsSave = !saved || shown.guide && shown.ref !== saved.ref
  const target = encodeURIComponent(paper.id)
  const id = saved?.id
  const pdf = mode === "pdf"
  const progress = useReadingPlace("paper", id, saved?.readingPlace, mode, refresh, !!anchor)

  // Remember the page a moment after it stops changing, and at once when the paper is closed.
  const keep = useRef<ReturnType<typeof setTimeout>>(undefined)
  const kept = useRef(anchor?.page ? undefined : saved?.page ?? 1)
  const store = useRef(async () => {})
  store.current = async () => {
    clearTimeout(keep.current)
    if (!id || kept.current === place.current) return
    const page = place.current
    kept.current = page
    await queueReadingWrite(async () => { await call("keep_place", { id, page }).catch(() => {}) })
  }
  useEffect(() => () => void store.current(), [])
  function turned(page: number) {
    place.current = page
    clearTimeout(keep.current)
    keep.current = setTimeout(() => void store.current(), 1000)
  }
  useLayoutEffect(() => {
    if (evidence?.mode !== "abstract" || !overview.current) return
    const scroll = overview.current
    revealEvidence(abstract.current, scroll, evidence)
    return () => clearEvidence(scroll)
  }, [evidence])
  const { leave, bin, fields, asking, quote, onNote } = useNotes({
    kind: "paper", saved, work, refresh, contents: "The saved abstract, guide, notes and any downloaded text, figures or PDF",
    leave: () => {
      progress.flush()
      if (pdf) void store.current().then(refresh)
      back()
    },
    dropped: () => {
      progress.drop()
      kept.current = place.current // no page to remember any more
      back()
    },
  })
  useTabClose(tabClose, leave, work.going)
  const { details, setDetails, trigger, assistant } = useReadingAssistant({
    project, source: paper, savedSource: saved?.id === paper.id, container: mode === "overview" ? abstract : reader, pdf: pdf ? readerPdf : undefined,
    mode: mode === "overview" ? "abstract" : mode, onClip, onNote,
  }, mode !== "overview" && !!paper.guide && paper.ref !== saved?.ref)
  const leaving = <Button aria-label="Back" variant="ghost" size="sm" disabled={work.going && !fetching} onClick={leave}><ArrowLeft /><span className="reader-label">Back</span></Button>
  const links = <>
    <Button variant="ghost" size="sm" asChild><a href={"https://arxiv.org/abs/" + target} rel="noreferrer" target="_blank">arXiv<ExternalLink /></a></Button>
    <Button variant="ghost" size="sm" asChild><a href={"https://arxiv.org/pdf/" + target} rel="noreferrer" target="_blank">Original PDF<ExternalLink /></a></Button>
    {needsSave && <Button size="sm" variant="outline" disabled={work.going} onClick={() => void work.run(() => save([shown]))}>{saved ? "Save guide" : "Save to library"}</Button>}
    {bin}
  </>
  const top = <header className="grid gap-2">
    <h1 className={mode === "overview" ? "reading-title" : "text-base leading-6 font-semibold"}>{paper.title}</h1>
    <Citation paper={paper} />
  </header>
  const about = <>
    <section className="grid gap-2.5">
      <div className="sticky top-0 flex min-h-control-sm flex-wrap items-center justify-between gap-1 bg-background py-1">
        <h2 className="reading-heading">Abstract</h2>
        <EvidenceButton container={abstract} source={paper} mode="abstract" onClip={onClip} />
      </div>
      <p ref={abstract} className="reading-copy">{paper.abstract}</p>
    </section>
    {shown.guide && <StudyGuide guide={shown.guide} />}
    {!windows && !shown.guide && <details className="text-xm" onToggle={e => {
      setChoosing(e.currentTarget.open)
      if (e.currentTarget.open) setNoGuide(false)
      else guideTask.reset()
    }}>
      <summary className="cursor-pointer font-medium">Create a reading guide with my agent</summary>
      <div className="mt-3 grid justify-items-start gap-2">
        <ResearchNotice local={guideTask.active?.local} />
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
          {choosing && <AgentFields label="Guide" task={guideTask} disabled={work.going} />}
          <Button size="sm" disabled={!guideTask.active || work.going} onClick={() => void work.run(async () => {
            const [guide] = await guideTask.ask<Paper[]>("recommend_papers", { refs: [paper.ref], topic: "Practical applications to agent evaluation and model post-training" })
            setGenerated(guide)
            setNoGuide(!guide)
            if (guide) window.scrollTo(0, 0)
          })}>Review abstract</Button>
        </div>
        {noGuide && <p>No relevant application found in this abstract.</p>}
      </div>
    </details>}
  </>
  function choose(next: ReadingPlace["mode"]) {
    if (work.going || next === mode) return
    work.clear()
    const switchTo = (text?: Section[]) => {
      if (pdf) void store.current()
      setDownloaded(text)
      setEvidence(undefined)
      setMode(next)
      setDetails(false)
      window.scrollTo(0, 0)
    }
    if (next === "overview" || (next === "text" ? saved?.hasText : saved?.hasPdf)) return switchTo()
    void work.run(async () => {
      setFetching(next)
      try {
        if (!saved) await save([shown])
        const text = next === "text" ? await call<Section[]>("download_paper", { id: paper.id }) : undefined
        if (next === "pdf") await call("download_pdf", { id: paper.id })
        refresh()
        switchTo(text)
      } finally { setFetching(undefined) }
    })
  }
  const modes = <div role="group" aria-label="Paper view" className="flex items-center gap-0.5 rounded-lg bg-muted p-0.5">
    {(["overview", "text", "pdf"] as const).map(view => {
      const label = view === "overview" ? "Overview" : view === "pdf" ? "Read PDF" : saved?.hasText ? "Read offline text" : "Read text"
      const cached = view === "text" ? saved?.hasText : saved?.hasPdf
      return <Button key={view} size="xs" variant="ghost" className="rounded-md px-2 font-normal aria-pressed:bg-background aria-pressed:shadow-sm"
        aria-pressed={mode === view} disabled={work.going} loading={fetching === view} aria-label={label}
        title={view === "overview" || cached ? label : label + (saved ? " · Download from arXiv" : " · Save to library and download from arXiv")} onClick={() => choose(view)}>
        {view === "overview" ? "Overview" : view === "text" ? "Text" : "PDF"}
      </Button>
    })}
  </div>
  const status = <>
    <ProblemNote problem={work.problem} />
    {work.going && <p role="status" className="text-xm text-muted-foreground">{fetching ? "Downloading " + (fetching === "text" ? "text" : "PDF") + " from arXiv…" : "Working…"}</p>}
  </>
  const side = <>{assistant}{details && <aside aria-label="Notes and abstract" className={panel}>
    <div className="flex items-center justify-between"><h2 className="font-medium">Notes and abstract</h2>
      <Button size="icon-sm" variant="ghost" aria-label="Close notes" onClick={() => setDetails(false)}><X /></Button>
    </div>
    {status}
    {fields()}
    {top}
    <div className="-ml-2.5 flex flex-wrap items-center gap-1">{links}</div>
    {about}
  </aside>}</>
  const actions = <>
    {trigger}
    {quote(() => setDetails(true))}
    <EvidenceButton container={reader} source={paper} mode={pdf ? "pdf" : "text"} onClip={onClip} />
    <Button variant="ghost" size="sm" aria-label="Notes" title="Notes" aria-pressed={details} onClick={() => setDetails(!details)}><NotebookPen /><span className="reader-label">Notes</span></Button>
  </>
  if (pdf || mode === "text") return <div ref={reader} data-pane="full" className={pane}>
    {!details && (work.problem || work.going) && <div className="px-4 py-2">{status}</div>}
    {pdf ? <Suspense fallback={<div className="flex items-center gap-3 px-3 py-1.5 text-xm text-muted-foreground">{leaving}<span role="status">Opening the paper…</span></div>}>
      <Pdf url={`/papers/${target}.pdf`} title={paper.title} page={place.current} onPage={turned} evidence={evidence} onReaderPdf={setReaderPdf}
        lead={<>{leaving}{modes}<span className="ml-2 hidden min-w-0 truncate text-xm font-medium lg:block" title={paper.title}>{paper.title}</span></>}
        actions={actions}>{side}</Pdf>
    </Suspense> : <ReadingPane evidence={evidence} title={paper.title} lead={<>{leaving}{modes}</>} actions={actions} progress={progress}
      byline={<><Citation paper={paper} />
        <h2 className="sr-only">Reading copy</h2>
        <span className="text-xs">Text from arXiv · See the PDF for the original layout.</span>
      </>} aside={side}>
      <ReadingCopy key={paper.id} id={paper.id} downloaded={downloaded} />
    </ReadingPane>}
    {asking}
  </div>

  return <div data-pane="full" className={pane}>
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-3 py-1.5">
      <div className="flex items-center gap-1">{leaving}{modes}</div>
      <div className="flex flex-wrap items-center gap-1"><ReadingOptions assistant />{trigger}{links}</div>
    </div>
    <div className="reading-layout relative flex min-h-0 flex-1">
      <div {...sheet} ref={overview} data-reader-overview className="min-h-0 min-w-0 flex-1 overflow-y-auto">
        <article className="reading-column grid gap-6">
          {top}
          {status}
          {evidence && evidence.mode !== "abstract" && <p role="status" className="text-xm text-muted-foreground">
            This {evidence.mode === "pdf" ? "PDF" : "text"} is no longer on this computer. The saved excerpt is still in your study.
          </p>}
          {about}
          {(!saved?.hasText || !saved?.hasPdf) && <p className="text-xs leading-5 text-muted-foreground">
            {saved ? "Text and PDF download from arXiv on first use." : "Choosing Text or PDF saves this paper and downloads that format from arXiv."} Downloaded copies open offline.
          </p>}
          {fields()}
        </article>
      </div>
      {assistant}
    </div>
    {asking}
  </div>
}

/** A blog post in the window. The page is downloaded once, and a saved post stays on this computer. */
export function PostReader({ project, post, saved, back, refresh, save, anchor, onClip, tabClose }: EvidenceProps & {
  tabClose?: TabClose
  project: string | null; post: Post; saved?: SavedPost; back: () => void; refresh: () => void; save: (post: Post) => Promise<void>
}) {
  const reader = useRef<HTMLDivElement>(null)
  const summary = useRef<HTMLParagraphElement>(null)
  const [showSummary, setShowSummary] = useState(anchor?.mode === "summary")
  const targetExcerpt = useRef(anchor)
  useLayoutEffect(() => {
    if (targetExcerpt.current === anchor) return
    targetExcerpt.current = anchor
    setShowSummary(anchor?.mode === "summary")
  }, [anchor])
  const [page, setPage] = useState<string>()
  const loading = useAction()
  const work = useAction()
  // A short feed summary must not replace the full article's scroll position.
  const articleProgress = useReadingPlace("post", showSummary ? undefined : saved?.id, saved?.readingPlace, "text", refresh, anchor?.mode === "post")
  const summaryProgress = useReadingPlace("post", undefined, undefined, "text", refresh)
  const progress = showSummary ? summaryProgress : articleProgress
  const cached = anchor?.mode === "post"
  const load = (offline = false) => void loading.run(async () => {
    const result = await call<{ html: string }>("read_post", { id: post.id, cached: offline })
    setPage(result.html)
  })
  useEffect(() => { if (!showSummary && !page) load(cached) }, [showSummary])
  const { leave, bin, fields, asking, quote, onNote } = useNotes({
    kind: "post", saved, work, refresh, contents: "Your notes and the saved page with its pictures",
    leave: () => { progress.flush(); back() }, dropped: () => { progress.drop(); back() },
  })
  useTabClose(tabClose, leave, work.going)
  const { details, setDetails, trigger, assistant } = useReadingAssistant({
    project, source: post, savedSource: saved?.id === post.id, container: showSummary ? summary : reader, mode: showSummary ? "summary" : "post", onClip, onNote,
  })
  return <div ref={reader} data-pane="full" className={pane}>
    <ReadingPane key={showSummary ? "summary" : "post"} title={post.title} progress={progress}
      evidence={showSummary || cached ? anchor : undefined}
      lead={<>
        <Button aria-label="Back" variant="ghost" size="sm" disabled={work.going} onClick={leave}><ArrowLeft /><span className="reader-label">Back</span></Button>
        <span className="w-0 min-w-0 flex-1 truncate text-xm text-muted-foreground" title={post.title}>{post.source}</span>
      </>}
      actions={<>
        <Button variant="ghost" size="sm" asChild><a href={post.url} target="_blank" rel="noreferrer">Original<ExternalLink /></a></Button>
        {trigger}
        {quote(() => setDetails(true))}
        <EvidenceButton container={showSummary ? summary : reader} source={post} mode={showSummary ? "summary" : "post"} onClip={onClip} />
        {saved ? <Button variant="ghost" size="sm" aria-label="Notes" title="Notes" aria-pressed={details} onClick={() => setDetails(!details)}><NotebookPen /><span className="reader-label">Notes</span></Button>
          : <Button variant="outline" size="sm" disabled={work.going} onClick={() => void work.run(() => save(post))}>Save to library</Button>}
      </>}
      byline={<span>{post.published} · {post.source}{showSummary ? " · Summary" : cached ? " · Text only" : ""}</span>}
      message={<>
        {!details && <ProblemNote problem={work.problem} />}
        <ProblemNote problem={loading.problem}><button type="button" className="rounded-sm underline underline-offset-2 focus-ring" onClick={() => load()}>{cached ? "Download from site" : "Try again"}</button></ProblemNote>
        {loading.going && <p role="status" className="text-xm text-muted-foreground">Opening the post…</p>}
      </>}
      aside={<>{assistant}{saved && details && <aside aria-label="Notes" className={panel}>
        <div className="flex items-start justify-between gap-2"><h2 className="text-base leading-6 font-semibold">{post.title}</h2>
          {bin}<Button size="icon-sm" variant="ghost" aria-label="Close notes" onClick={() => setDetails(false)}><X /></Button>
        </div>
        <ProblemNote problem={work.problem} />
        {fields()}
      </aside>}</>}>
      {showSummary && <>
        <p ref={summary} data-reading-text="" className="reading-copy">{post.summary}</p>
        <Button size="sm" className="mt-5" variant="outline" onClick={() => setShowSummary(false)}>Read full post</Button>
      </>}
      {!showSummary && page && <Suspense><Article offline={cached} html={page} id={post.id} url={post.url} failed={<p className="text-sm">Yoomi found no article in this page. Use Original to read it in the browser.</p>} /></Suspense>}
    </ReadingPane>
    {asking}
  </div>
}
