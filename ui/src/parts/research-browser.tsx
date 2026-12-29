import { libraryIntent, PlanWithTeam } from "@/parts/team-launch"
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { Archive, ArchiveRestore, ArrowLeft, BookOpen, Bookmark, BookmarkCheck, ChevronDown, ChevronUp, ExternalLink, FileText, Highlighter, ListPlus, PanelLeftClose, PanelLeftOpen, Rss } from "lucide-react"
import { useWorkspaceField } from "@/parts/workspace-memory"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"
import { useNativeWindows } from "@/platform"
import { EvidenceButton, type ExcerptInput } from "@/parts/excerpt"
import { useReadingAssistant } from "@/parts/reading-assistant"
import { ReadingOptions, progressLabel } from "@/parts/reading-tools"
import { useReadingPaper } from "@/parts/reading-background"
import { Citation, type Paper, type Post, type Saved, type SavedPost } from "@/parts/research"
import "@/styles/research.css"

type Entry = (Paper | Post) & { votes?: number; topics?: string[]; near?: { title: string } | null }
export type SourceGroup = { name?: string; rows: Entry[]; action?: ReactNode }
type Props = {
  project: string | null
  groups: SourceGroup[]; item: string; select: (id: string) => void; controls?: ReactNode; more?: ReactNode
  disabled: boolean; library: boolean; forYou: boolean; dismissed?: boolean; dismiss?: (id: string) => void
  mine: (source: Entry) => Saved | SavedPost | undefined; topics: (ids: string[]) => string
  rate?: (id: string, vote: number) => void; ratings?: Record<string, { vote: number }>
  open: (source: Entry) => void; save: (source: Entry) => void; add: (source: Entry) => void
  clip: (input: ExcerptInput) => void; plan?: (paper: Saved) => void
}

function reason(title: string, vote?: number) {
  if (vote === 1) return "Marked useful for this question"
  if (vote === -1) return "Excluded from this question"
  return "Related to “" + title + "”"
}
const format = (source: Entry) => "ref" in source ? "Paper" : "Blog"
const canAdd = (source: Entry, saved?: Saved | SavedPost) => "ref" in source || !!saved && source.summary.trim().length >= 12
const isSaved = (source: Entry, saved?: Saved | SavedPost) =>
  !!saved && (!("ref" in source) || !source.guide || "ref" in saved && saved.ref === source.ref)

function status(saved: Saved | SavedPost) {
  return [saved.read ? "Read" : "Unread",
    ...("hasPdf" in saved ? [saved.hasPdf && (saved.page > 1 ? "PDF, page " + saved.page : "PDF"), saved.hasText && "Offline text", saved.guide && "Reading guide"]
      : [saved.hasPage && "Offline page"]), saved.notes && "Notes", progressLabel(saved.readingPlace)].filter(Boolean).join(" · ")
}

function Preview({ source, props, back, navigation }: { source: Entry; props: Props; back: () => void; navigation: ReactNode }) {
  const body = useRef<HTMLParagraphElement>(null)
  const sheet = useReadingPaper()
  const windows = useNativeWindows()
  const saved = props.mine(source)
  const vote = props.ratings?.[source.id]?.vote ?? 0
  const paper = "ref" in source
  const mode = paper ? "abstract" : "summary"
  const { trigger, assistant, setDetails } = useReadingAssistant({
    project: props.project, source, savedSource: saved?.id === source.id, container: body, mode, onClip: props.clip,
  })
  const text = paper ? source.abstract : source.summary
  const url = paper ? "https://arxiv.org/abs/" + source.id : source.url
  const label = [source.votes ? count(source.votes, "vote") : "", props.topics(source.topics ?? [])].filter(Boolean)
  return <section className="source-preview reading-surface flex min-h-0 min-w-0 flex-col" aria-label="Source preview">
    <div className="flex flex-wrap items-center gap-1 border-b border-border px-3 py-2">
      <Button variant="ghost" size="sm" className="source-back" onClick={() => { setDetails(false); back() }}><ArrowLeft />List</Button>
      <span className="mr-auto flex items-center gap-2 pl-2 text-xm text-muted-foreground">
        {paper ? <FileText className="size-4" /> : <Rss className="size-4" />}{format(source)}
      </span>
      {navigation}
      <ReadingOptions assistant />
      <Button variant="ghost" size="icon-sm" asChild><a href={url} target="_blank" rel="noreferrer" title="Open the original" aria-label={"Open the original of " + source.title}><ExternalLink /></a></Button>
      {props.dismiss && <Button variant="ghost" size="icon-sm" title={props.dismissed ? "Restore to inbox" : "Dismiss from inbox"} aria-label={props.dismissed ? "Restore to inbox" : "Dismiss from inbox"}
        disabled={props.disabled} onClick={() => props.dismiss?.(source.id)}>{props.dismissed ? <ArchiveRestore /> : <Archive />}</Button>}
    </div>
    <div className="reading-layout relative flex min-h-0 flex-1">
      <div {...sheet} data-reader-overview className="min-h-0 min-w-0 flex-1 overflow-y-auto overscroll-contain">
        <article className="reading-column grid gap-5">
          {paper ? <Citation paper={source} more={label} /> : <p className="text-xs leading-5 text-muted-foreground">{[source.published, source.source, ...label].join(" · ")}</p>}
          <h2 className="reading-title">{source.title}</h2>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" disabled={props.disabled} onClick={() => props.open(source)}><BookOpen />Open reader</Button>
            {!isSaved(source, saved) && <Button variant="outline" size="sm" disabled={props.disabled} onClick={() => props.save(source)}><Bookmark />{saved ? "Save guide" : "Save"}</Button>}
            {canAdd(source, saved) && <Button variant="outline" size="sm" disabled={props.disabled} onClick={() => props.add(source)}><ListPlus />Add to study</Button>}
            {props.project && saved?.id === source.id && text.trim() && !props.plan &&
              <PlanWithTeam disabled={props.disabled} intent={libraryIntent((paper ? "paper:" : "post:") + source.id, text)} />}
            {props.plan && saved && "ref" in saved && <Button variant="outline" size="sm" onClick={() => props.plan?.(saved)}>Use in plan</Button>}
          </div>
          {props.rate && <div className="flex flex-wrap items-center gap-2 border-y border-border py-2 text-xs">
            <span className="mr-auto text-muted-foreground">For this question</span>
            {vote === -1 ? <Button size="xs" variant="outline" disabled={props.disabled} onClick={() => props.rate?.(source.id, 0)}>Restore recommendation</Button> : <>
              <Button size="xs" variant="outline" aria-pressed={vote === 1} disabled={props.disabled} onClick={() => props.rate?.(source.id, vote === 1 ? 0 : 1)}>{vote === 1 ? "Undo useful" : "Useful"}</Button>
              <Button size="xs" variant="ghost" disabled={props.disabled} onClick={() => props.rate?.(source.id, -1)}>Exclude</Button>
            </>}
          </div>}
          <div className="grid gap-2">
            <div className="sticky top-0 flex min-h-9 flex-wrap items-center gap-1 bg-background py-1">
              <h3 className="mr-auto text-sm font-semibold">{paper ? "Abstract" : "Summary"}</h3>
              {trigger}
              <EvidenceButton container={body} source={source} mode={mode} onClip={props.clip} />
            </div>
            <p className="reading-copy whitespace-pre-wrap" hidden={!text} ref={body}>{text}</p>
            {text && <p className="flex items-center gap-2 text-xs leading-5 text-muted-foreground">
              <Highlighter className="size-3.5 shrink-0" />
              {windows ? "Select a passage to save it as evidence." : "Select a passage to ask about it or save it as evidence."}
            </p>}
          </div>
          {!paper && !(saved && "hasPage" in saved && saved.hasPage) && <p className="text-xs text-muted-foreground">Opening the reader downloads this post from {source.source}.</p>}
          {paper && source.guide && <section className="grid gap-2 border-t border-border pt-4 text-sm leading-6">
            <h3 className="font-semibold">Suggested experiment</h3><p>{source.guide.experiment}</p>
            <p className="text-muted-foreground">{source.guide.limitation}</p>
          </section>}
        </article>
      </div>
      {assistant}
    </div>
  </section>
}

export function ResearchBrowser(props: Props) {
  const { groups, item, select, disabled } = props
  const rows = groups.flatMap(group => group.rows)
  const index = Math.max(0, rows.findIndex(source => source.id === item))
  const selected = rows[index]
  const [detail, setDetail] = useState(false)
  const [focus, setFocus] = useState(false)
  const [width, setWidth] = useWorkspaceField("research.sourceWidth", 33)
  const resize = (value: number) => setWidth(Math.min(56, Math.max(23, Math.round(value))))
  const root = useRef<HTMLDivElement>(null)
  const active = useRef<HTMLButtonElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const choose = (source: Entry) => { select(source.id); setDetail(true) }
  useLayoutEffect(() => {
    if (!active.current || !list.current) return
    const row = active.current.getBoundingClientRect(), box = list.current.getBoundingClientRect()
    if (row.top < box.top) list.current.scrollTop += row.top - box.top
    else if (row.bottom > box.bottom) list.current.scrollTop += row.bottom - box.bottom
  }, [selected?.id, detail, focus])
  const browse = (by: number) => { if (rows[index + by]) choose(rows[index + by]) }
  const back = () => {
    setFocus(false)
    setDetail(false)
    requestAnimationFrame(() => active.current?.focus({ preventScroll: true }))
  }
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (!selected || disabled || event.defaultPrevented || event.isComposing || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey ||
        !(event.target instanceof Element) || event.target.closest("input,textarea,select,[contenteditable=true],[role=dialog],[role=menu]") ||
        document.querySelector('[role=dialog],[role=alertdialog],[role=menu],[role=listbox]') || !document.getSelection()?.isCollapsed) return
      if (event.key === "Escape" && root.current?.querySelector(".reading-assistant")) return
      if (event.key === "Escape" && focus) setFocus(false)
      else if (event.key === "Escape" && detail) back()
      if (event.key === "j" || event.key === "k") {
        event.preventDefault()
        browse(event.key === "j" ? 1 : -1)
      }
      if (event.key === "s" && !isSaved(selected, props.mine(selected))) props.save(selected)
    }
    window.addEventListener("keydown", shortcut)
    return () => window.removeEventListener("keydown", shortcut)
  })
  return <div ref={root} className="source-browser min-h-0 flex-1" data-detail={detail && !!selected} data-empty={!selected}
    data-focus={focus && !!selected} style={{ "--source-width": width + "%" } as CSSProperties}>
    <section aria-label="Source list" className="source-list relative flex min-h-0 min-w-0 flex-col">
      {selected && <div className="source-divider absolute inset-y-0 -right-1 z-10 w-2 cursor-col-resize touch-none select-none focus-ring-inset hover:bg-(--selection-tint)"
        role="separator" aria-label="Source list width" aria-orientation="vertical" aria-valuemin={23} aria-valuemax={56} aria-valuenow={width} tabIndex={0}
        title="Resize source list · Double-click to reset"
        onDoubleClick={() => resize(33)} onPointerDown={event => { event.preventDefault(); event.currentTarget.setPointerCapture(event.pointerId) }}
        onPointerMove={event => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
          const box = root.current!.getBoundingClientRect()
          resize((event.clientX - box.left) * 100 / box.width)
        }} onKeyDown={event => {
          if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return
          event.preventDefault()
          resize(width + (event.key === "ArrowRight" ? 3 : -3))
        }} />}
      {props.controls}
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain" ref={list}>
        {groups.map(({ name, rows, action }) => <div key={name ?? "list"}>
          {name && <div className="flex items-center justify-between border-b border-border bg-muted/40 px-4 py-2 text-xs"><h2 className="font-medium">{name}</h2>{action}</div>}
          <ul>{rows.map(source => {
            const saved = props.mine(source), current = source === selected, done = isSaved(source, saved)
            return <li className={cn("source-item group relative flex min-w-0 border-b border-border hover:bg-ghost-hover", current && "is-current")} key={source.id}>
              <button ref={current ? active : undefined} className="grid min-w-0 flex-1 gap-1.5 py-3.5 pr-1 pl-4 text-left focus-ring-inset"
                aria-current={current ? "true" : undefined} disabled={disabled} onClick={() => choose(source)}
                onDoubleClick={() => props.open(source)}>
                <span className="line-clamp-3 text-sm leading-[1.45] font-medium tracking-[-0.01em] [overflow-wrap:anywhere]">{source.title}</span>
                <span className="flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
                  {"ref" in source ? <FileText className="size-3.5 shrink-0" /> : <Rss className="size-3.5 shrink-0" />}
                  <span className="truncate">{"ref" in source ? source.authors[0] || source.source : source.source}</span>
                  <span className="shrink-0">· {source.published}</span>
                </span>
                {props.library && saved && <span className="text-xs leading-5 text-muted-foreground">{status(saved)}</span>}
                {props.forYou && source.near && <span className="text-xs text-muted-foreground [overflow-wrap:anywhere]">{props.rate ? reason(source.near.title, props.ratings?.[source.id]?.vote) : "Similar to “" + source.near.title + "”"}</span>}
              </button>
              <div className="flex flex-col items-end gap-0.5 py-2.5 pr-2">
                {!props.library && (done ? <span className="grid size-control-sm place-items-center text-muted-foreground" title="Saved"><BookmarkCheck className="size-4" aria-label="Saved" /></span> :
                  <Button variant="ghost" size="icon-sm" title={saved ? "Save guide" : "Save to library"} aria-label={"Save " + source.title} disabled={disabled}
                    onClick={() => props.save(source)}><Bookmark /></Button>)}
                {canAdd(source, saved) && <Button size="icon-sm" variant="ghost" disabled={disabled} aria-label={"Add to study · " + source.title} title="Add to study"
                  className="text-muted-foreground sm:opacity-0 sm:group-hover:opacity-100 sm:focus-visible:opacity-100" onClick={() => props.add(source)}><ListPlus /></Button>}
              </div>
            </li>
          })}</ul>
        </div>)}
        {props.more}
      </div>
      {!!selected && <div className="source-shortcuts flex items-center gap-1 border-t border-border px-4 py-2 text-xs text-muted-foreground">
        <kbd>J</kbd><kbd>K</kbd> Browse {!props.library && <><kbd className="ml-2">S</kbd> Save</>}
        <span className="ml-auto tabular-nums">{index + 1} / {rows.length}</span>
      </div>}
    </section>
    {selected && <Preview key={selected.id} source={selected} props={props} back={back} navigation={<>
      <Button variant="ghost" size="icon-sm" className="source-focus" title={focus ? "Show source list" : "Focus on source"}
        aria-label={focus ? "Show source list" : "Focus on source"} aria-pressed={focus} onClick={() => setFocus(!focus)}>
        {focus ? <PanelLeftOpen /> : <PanelLeftClose />}
      </Button>
      <Button variant="ghost" size="icon-sm" title="Previous source (K)" aria-label="Previous source" disabled={disabled || !index} onClick={() => browse(-1)}><ChevronUp /></Button>
      <Button variant="ghost" size="icon-sm" title="Next source (J)" aria-label="Next source" disabled={disabled || index === rows.length - 1} onClick={() => browse(1)}><ChevronDown /></Button>
    </>} />}
  </div>
}
