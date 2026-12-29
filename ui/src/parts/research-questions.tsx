import { lazy, Suspense, useRef, useState } from "react"
import { ArrowUpRight, BookOpen, FileText, Highlighter, Link2, Pencil, Plus, Trash2, Unlink2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import {
  AlertDialog, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { ago, count, moment } from "@/lib/words"
import type { ExcerptInput } from "@/parts/excerpt"
import type { ResearchReport } from "@/parts/research-report"
import { ProblemNote } from "@/parts/state"
import { ResearchCases } from "@/parts/research-cases"
import { StudyExperiments } from "@/parts/study-experiments"

export type QuestionSummary = { id: string; topic: string; updatedAt: string; excerptCount: number; reportIds: string[] }
type Passage = ExcerptInput & { id: string; createdAt: string }
export type Question = QuestionSummary & { excerpts: Passage[] }
type Report = Pick<ResearchReport, "id" | "topic" | "createdAt" | "agent">
type Workspace = {
  questions: QuestionSummary[]; selected?: string; select: (id?: string) => void; reload: () => void
  compare: (question: Question) => void; recommendations: (id: string) => void
  project: string | null; openSource: (excerpt: ExcerptInput) => void; openReport: (id: string) => void
  startStudy: (topic: string, id: string, excerpts: ExcerptInput[]) => void; read: () => void
}

const ReadingExperiment = lazy(() => import("@/parts/reading-experiment"))
const hint = "text-xs leading-5 text-muted-foreground"
const picker = "h-control-md w-full min-w-0 truncate rounded-md border border-input bg-background px-2 text-xm font-normal focus-ring"
const modes = { abstract: "Abstract", summary: "Blog summary", text: "Paper text", pdf: "PDF", post: "Blog post" }

export function locationLabel(row: ExcerptInput) {
  const section = row.mode !== "abstract" && row.mode !== "summary" && row.section
  return [row.kind === "paper" && "arXiv " + row.sourceId, modes[row.mode], row.page && "Page " + row.page, section].filter(Boolean).join(" · ")
}

type FormProps = { close: () => void; saved: (id: string) => void }
type ClipProps = FormProps & { excerpt: ExcerptInput; questions: QuestionSummary[]; selected?: string }
export function ClipDialog(props: ClipProps) {
  return <QuestionForm {...props} />
}

function QuestionForm({ excerpt, questions = [], selected, editing, saved, close }: FormProps & {
  excerpt?: ExcerptInput; questions?: QuestionSummary[]; selected?: string; editing?: QuestionSummary
}) {
  const [target, setTarget] = useState(() => questions.find(q => q.id === selected)?.id ?? questions[0]?.id ?? "")
  const [topic, setTopic] = useState(editing?.topic ?? "")
  const action = useAction()
  const title = excerpt ? "Add as evidence" : editing ? "Rename question" : "New question"
  const ok = target ? questions.some(q => q.id === target) : !!topic.trim() && topic.trim() !== editing?.topic
  return <Dialog open onOpenChange={open => { if (!open && !action.going) close() }}>
    <DialogContent showCloseButton={!action.going}>
      <DialogHeader>
        <DialogTitle>{title}</DialogTitle>
        <DialogDescription>Questions and excerpts stay on this device, shared across projects.</DialogDescription>
      </DialogHeader>
      <form className="grid min-w-0 gap-4 text-xm" onSubmit={event => {
        event.preventDefault()
        if (!ok || action.going) return
        void action.run(async () => {
          // Create a question with its first passage atomically so a stale selection cannot leave an empty question.
          const result = target
            ? await call<Question>("add_research_excerpt", { id: target, excerpt })
            : await call<Question>("save_research_question", { id: editing?.id, topic: topic.trim(), excerpt })
          saved(result.id)
        })
      }}>
        {excerpt && <div className="grid min-w-0 gap-1 [overflow-wrap:anywhere]">
          <p className="line-clamp-2 font-medium">{excerpt.title}</p>
          <p className={hint}>{locationLabel(excerpt)}</p>
          <blockquote className="mt-1 max-h-36 overflow-y-auto border-l-2 border-border pl-3 text-sm leading-relaxed whitespace-pre-wrap">{excerpt.quote}</blockquote>
        </div>}
        {!!questions.length && <label className="grid min-w-0 gap-1.5 font-medium">Save to question
          <select className={picker} disabled={action.going} value={target} onChange={e => { setTarget(e.target.value); action.clear() }}>
            {questions.map(row => <option key={row.id} value={row.id}>{row.topic}</option>)}
            <option value="">New question</option>
          </select>
        </label>}
        {!target && <label className="grid min-w-0 gap-1.5 font-medium">Research question
          <Textarea maxLength={500} disabled={action.going} value={topic} onChange={e => setTopic(e.target.value)}
            placeholder="Can we reduce retries without losing successful tasks?" className="max-h-48 min-w-0 font-normal" />
        </label>}
        <ProblemNote problem={action.problem} />
        <DialogFooter>
          <Button type="button" variant="ghost" disabled={action.going} onClick={close}>Cancel</Button>
          <Button type="submit" loading={action.going} disabled={!ok}>{excerpt ? "Save evidence" : editing ? "Save changes" : "Create question"}</Button>
        </DialogFooter>
      </form>
    </DialogContent>
  </Dialog>
}

function RemoveDialog({ question, passage, close, done }: {
  question: Question; passage?: Passage; close: () => void; done: () => void
}) {
  const action = useAction()
  const title = passage ? "Remove excerpt" : "Delete question"
  return <AlertDialog open onOpenChange={open => { if (!open && !action.going) close() }}>
    <AlertDialogContent>
      <AlertDialogTitle>{title}?</AlertDialogTitle>
      <AlertDialogDescription className="[overflow-wrap:anywhere]">
        {passage ? "This removes the saved passage from “" + passage.title + "” for this question only."
          : "This deletes “" + question.topic + "” and its saved excerpts from this device. Saved answers keep their copies of passages. Your library, reports and experiments will remain."}
      </AlertDialogDescription>
      <ProblemNote problem={action.problem} />
      <AlertDialogFooter>
        <AlertDialogCancel disabled={action.going}>Cancel</AlertDialogCancel>
        <Button variant="destructive" loading={action.going} onClick={() => void action.run(async () => {
          if (passage) await call("remove_research_excerpt", { id: question.id, excerpt_id: passage.id })
          else await call("remove_research_question", { id: question.id })
          done()
        })}>{title}</Button>
      </AlertDialogFooter>
    </AlertDialogContent>
  </AlertDialog>
}

function LinkDialog({ rows, link, close }: { rows: Report[]; link: (id: string) => Promise<void>; close: () => void }) {
  const action = useAction()
  const [filter, setFilter] = useState("")
  const matching = rows.filter(row => (row.topic + " " + row.agent).toLowerCase().includes(filter.trim().toLowerCase()))
  return <Dialog open onOpenChange={open => { if (!open && !action.going) close() }}>
    <DialogContent showCloseButton={!action.going}>
      <DialogHeader>
        <DialogTitle>Link report</DialogTitle>
        <DialogDescription>Choose a saved report to see its experiments in the current project.</DialogDescription>
      </DialogHeader>
      {rows.length > 4 && <Input size="sm" type="search" aria-label="Filter reports" placeholder="Filter by question or agent"
        suggestions={() => rows.flatMap(row => [row.topic, row.agent])}
        autoComplete="off" value={filter} onChange={e => setFilter(e.target.value)} />}
      <ul className="min-w-0 divide-y divide-border">
        {matching.map(row => <li key={row.id} className="flex min-w-0 items-center gap-3 py-2">
          <div className="min-w-0 flex-1 [overflow-wrap:anywhere]">
            <p className="text-sm font-medium">{row.topic}</p>
            <p className={hint}>{row.agent} · {moment(row.createdAt)}</p>
          </div>
          <Button size="sm" variant="outline" disabled={action.going} onClick={() => void action.run(() => link(row.id))}>Link</Button>
        </li>)}
      </ul>
      {!matching.length && <p className={hint}>No saved reports match this search.</p>}
      <ProblemNote problem={action.problem} />
    </DialogContent>
  </Dialog>
}

function Evidence({ row, open, remove, project }: { row: Passage; open: () => void; remove: () => void; project: string | null }) {
  const [expanded, setExpanded] = useState(false)
  const [experiment, setExperiment] = useState<{ project: string | null; excerpt: ExcerptInput }>()
  if (experiment && experiment.project !== project) setExperiment(undefined)
  const { id, createdAt, ...excerpt } = row
  const long = row.quote.length > 450 || row.quote.split("\n").length > 5
  return <li className="grid min-w-0 gap-2 py-4">
    <div className="flex min-w-0 items-start justify-between gap-2">
      <div className="min-w-0">
        <h4 className="text-sm leading-snug font-semibold">{row.title}</h4>
        <p className={cn(hint, "mt-1")}>{locationLabel(row)} · {ago(row.createdAt)}</p>
      </div>
      <Button variant="ghost" size="icon-sm" aria-label="Remove excerpt" title="Remove excerpt" className="text-muted-foreground" onClick={remove}><Trash2 /></Button>
    </div>
    <blockquote className={cn("reading-copy border-l-2 border-border pl-3 whitespace-pre-wrap", long && !expanded && "line-clamp-5")}>{row.quote}</blockquote>
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
      <Button variant="link" size="xs" onClick={open}>Open passage</Button>
      <Button variant="link" size="xs" onClick={() => setExperiment({ project, excerpt: { ...excerpt, context: "" } })}>Try in project</Button>
      {experiment && experiment.project === project && <Suspense>
        <ReadingExperiment {...experiment} close={() => setExperiment(undefined)} />
      </Suspense>}
      {long && <Button variant="link" size="xs" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>{expanded ? "Show less" : "Show full excerpt"}</Button>}
      {row.url.startsWith("https://") && <Button variant="link" size="xs" asChild>
        <a href={row.url} rel="noreferrer" target="_blank">Original<ArrowUpRight /></a>
      </Button>}
    </div>
    {row.context && row.context !== row.quote && <details className={hint}>
      <summary className="w-fit cursor-pointer rounded-sm focus-ring">Saved context</summary>
      <p className="mt-1 whitespace-pre-wrap">{row.context}</p>
    </details>}
  </li>
}

function Reports({ question, project, openReport, refresh }: {
  question: Question; project: string | null; openReport: Workspace["openReport"]; refresh: () => void
}) {
  const history = useCall<Report[]>("research_reports")
  const unlink = useAction()
  const [linking, setLinking] = useState(false)
  const [more, setMore] = useState(false)
  const linked = new Set(question.reportIds)
  const available = history.data?.filter(row => !linked.has(row.id)) ?? []
  // A newly linked report may predate the others. Keep it visible above the fold.
  const byId = new Map(history.data?.map(row => [row.id, row]))
  const reports = question.reportIds.flatMap(id => byId.get(id) ?? [])
  async function update(report_id: string, linked: boolean) {
    await call("link_research_report", { id: question.id, report_id, linked })
    setLinking(false)
    refresh()
  }
  return <section aria-label="Reports and experiments" className="grid min-w-0 gap-2 border-t border-border pt-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="text-sm font-semibold">Reports and experiments</h3>
      {!!available.length && <Button size="sm" variant="outline" disabled={unlink.going} onClick={() => { unlink.clear(); setLinking(true) }}><Link2 />Link report</Button>}
    </div>
    <ProblemNote problem={history.problem ?? unlink.problem} />
    {history.data && !reports.length && <p className={hint}>{available.length
      ? "Link a saved report to track its plans and decisions here."
      : "Create a report in Deep research to track plans and decisions here."}</p>}
    {!!reports.length && !project && <p className={hint}>Open a project to see its plans and decisions.</p>}
    <ul className="divide-y divide-border">
      {reports.slice(0, more ? reports.length : 3).map(row => <li key={row.id} className="grid min-w-0 gap-3 py-3">
        <div className="flex min-w-0 items-center gap-2">
          <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <h4 className="font-medium">{row.topic}</h4>
            <p className={hint}>{row.agent} · {moment(row.createdAt)}</p>
          </div>
          <Button variant="ghost" size="icon-sm" title="Unlink report" aria-label="Unlink report" disabled={unlink.going}
            onClick={() => void unlink.run(() => update(row.id, false))}><Unlink2 /></Button>
        </div>
        <Button size="xs" variant="link" className="justify-self-start" onClick={() => openReport(row.id)}>Open report</Button>
        {project && <StudyExperiments key={project} project={project} reportId={row.id} embedded />}
      </li>)}
    </ul>
    {!more && reports.length > 3 && <Button size="sm" variant="ghost" onClick={() => setMore(true)}>Show all {reports.length} reports</Button>}
    {linking && <LinkDialog rows={available} link={id => update(id, true)} close={() => setLinking(false)} />}
  </section>
}

function QuestionDetail({ id, workspace }: { id: string; workspace: Workspace }) {
  const { data: question, problem, reload } = useCall<Question>("research_question", { id })
  const [dialog, setDialog] = useState<"rename" | "delete" | Passage>()
  const history = useRef<HTMLDivElement>(null)
  const { openReport, openSource, project, startStudy, read } = workspace
  function refresh() {
    setDialog(undefined)
    reload()
    workspace.reload()
  }
  if (problem) return <ProblemNote problem={problem}><Button size="xs" variant="link" onClick={refresh}>Try again</Button></ProblemNote>
  if (!question) return <p role="status" className={hint}>Opening question…</p>
  return <article className="mx-auto grid w-full min-w-0 max-w-2xl content-start gap-5 pb-8 [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className={hint}>Updated {ago(question.updatedAt)}</p>
        {!!question.reportIds.length && <Button size="xs" variant="link" onClick={() => history.current?.focus()}>
          {count(question.reportIds.length, "linked report")}
        </Button>}
      </div>
      <div className="flex gap-1">
        <Button size="icon-sm" variant="ghost" title="Rename question" aria-label="Rename question" onClick={() => setDialog("rename")}><Pencil /></Button>
        <Button size="icon-sm" variant="ghost" title="Delete question" aria-label="Delete question" onClick={() => setDialog("delete")}><Trash2 /></Button>
      </div>
    </div>
    <h2 className="reading-title -mt-3">{question.topic}</h2>
    <div className="flex flex-wrap gap-2">
      <Button size="sm" onClick={read}><BookOpen />Find sources</Button>
      <Button variant="outline" size="sm" onClick={() => workspace.compare(question)}>Compare evidence</Button>
      <Button variant="outline" size="sm" onClick={() => workspace.recommendations(question.id)}>Recommended reading</Button>
      <Button variant="outline" size="sm" title="Prepare a study with this question. Saved excerpts stay on this device." onClick={() => startStudy(question.topic, question.id, question.excerpts)}>Start deep research</Button>
    </div>
    {project && <ResearchCases key={project} project={project} id={id} />}
    <section aria-label="Evidence" className="grid min-w-0 gap-2">
      <h3 className="flex items-center gap-2 text-sm font-semibold"><Highlighter className="size-4" aria-hidden="true" />
        Evidence <span className="font-normal text-muted-foreground">{question.excerptCount}</span>
      </h3>
      {!question.excerpts.length ? <p className={hint}>Select a passage in a paper or blog post and choose Add as evidence.</p> :
        <ul className="divide-y divide-border border-t border-border">
          {question.excerpts.map(row => <Evidence key={row.id} row={row} project={project} open={() => openSource(row)} remove={() => setDialog(row)} />)}
        </ul>}
    </section>
    <div ref={history} tabIndex={-1} className="min-w-0 focus-ring">
      <Reports question={question} project={project} openReport={openReport} refresh={refresh} />
    </div>
    {dialog === "rename" && <QuestionForm editing={question} close={() => setDialog(undefined)} saved={refresh} />}
    {dialog && dialog !== "rename" && <RemoveDialog question={question} passage={dialog === "delete" ? undefined : dialog}
      close={() => setDialog(undefined)} done={() => {
        if (dialog !== "delete") return refresh()
        setDialog(undefined)
        workspace.select(workspace.questions.find(row => row.id !== id)?.id)
        workspace.reload()
      }} />}
  </article>
}

export function QuestionWorkspace(props: Workspace) {
  const { questions, selected, select, reload } = props
  const [creating, setCreating] = useState(false)
  const [search, setSearch] = useState("")
  const results = questions.filter(row => row.topic.toLowerCase().includes(search.trim().toLowerCase()))
  const active = questions.find(q => q.id === selected) ?? questions[0]
  const create = <Button size="sm" variant={active ? "outline" : "default"} onClick={() => setCreating(true)}><Plus />New question</Button>
  return <div className="@container mx-auto w-full min-w-0 max-w-6xl text-xm">
    {!active ? <section className="mx-auto grid max-w-md justify-items-start gap-3 py-10">
      <h2 className="reading-heading">What do you want to improve?</h2>
      <p className="text-sm leading-relaxed text-muted-foreground">Keep excerpts, reports and experiment results together for each research question.</p>
      {create}
    </section> : <div className="grid min-w-0 gap-5 @[44rem]:grid-cols-[minmax(14rem,27%)_minmax(0,1fr)] @[44rem]:gap-8">
      <section aria-label="Questions" className="min-w-0 @[44rem]:border-r @[44rem]:border-border @[44rem]:pr-4">
        <div className="grid min-w-0 gap-3 @[44rem]:sticky @[44rem]:top-[calc(var(--bar-height)+1rem)]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">Questions <span className="ml-1 font-normal text-muted-foreground">{questions.length}</span></h2>
            {create}
          </div>
          <select className={cn(picker, "@[44rem]:hidden")} aria-label="Choose question" value={active.id} onChange={e => select(e.target.value)}>
            {questions.map(row => <option key={row.id} value={row.id}>{row.topic}</option>)}
          </select>
          {questions.length > 1 && <Input size="sm" type="search" aria-label="Filter questions" placeholder="Find a question" value={search}
            suggestions={() => questions.map(q => q.topic)}
            className="hidden @[44rem]:block" onChange={event => setSearch(event.target.value)}
            onKeyDown={event => {
              if (event.key === "Escape") setSearch("")
              if (event.key === "Enter" && !event.nativeEvent.isComposing && results.length) select(results[0].id)
            }} />}
          {!results.length && <p className="hidden text-xs text-muted-foreground @[44rem]:block" role="status">No matching questions.</p>}
          <ul className="hidden max-h-[calc(100dvh-var(--bar-height)-12rem)] min-h-32 overflow-y-auto @[44rem]:block">
            {results.map(row => <li key={row.id}>
              <button type="button" aria-current={row.id === active.id ? "true" : undefined} onClick={() => select(row.id)}
                className={cn("grid w-full min-w-0 gap-1 rounded-md border-l-2 p-3 text-left [overflow-wrap:anywhere] focus-ring",
                  row.id === active.id ? "border-(--action) bg-(--selection-tint)" : "border-transparent hover:bg-ghost-hover")}>
                <span className="line-clamp-2 font-medium">{row.topic}</span>
                <span className={hint}>{count(row.excerptCount, "excerpt")} · {count(row.reportIds.length, "report")}</span>
              </button>
            </li>)}
          </ul>
        </div>
      </section>
      <QuestionDetail key={active.id + active.updatedAt} id={active.id} workspace={props} />
    </div>}
    {creating && <QuestionForm close={() => setCreating(false)} saved={id => {
      setCreating(false)
      setSearch("")
      select(id)
      reload()
    }} />}
  </div>
}
