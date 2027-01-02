import { useEffect, useRef, useState } from "react"
import { ArrowLeft, ArrowRight, Bot, ChevronRight, Plus, Search, Trash2, X } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { toast } from "@/components/ui/toast"
import { Textarea } from "@/components/ui/textarea"
import type { ReaderStudy } from "@/lib/reader-study"
import { ago, count } from "@/lib/words"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import { ReadingOptions } from "@/parts/reading-tools"
import { ChangePlan } from "@/parts/change-plan"
import type { Paper } from "@/parts/research"
import { StudySources, type Candidate } from "@/parts/study-sources"
import { ReportView, type ResearchReport, type SearchLog, type StudySource } from "@/parts/research-report"
import { ProblemNote } from "@/parts/state"
import { Drafts } from "@/parts/study-drafts"
import { StudyExperiments } from "@/parts/study-experiments"
import { taskOutcome, type Trace, type TraceSummary } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

type Step = { question: string; query: string }
type History = Pick<ResearchReport, "id" | "topic" | "createdAt" | "agent">
type QuestionRequest = { topic: string; id: string; refs: string[]; missing: number }
type StudySeed = QuestionRequest | ReaderStudy
export type StudyRequest = { reportId: string } | StudySeed | { source: StudySource; from: "Inbox" | "Library" }
type Props = {
  request?: StudyRequest; consumed: () => void; questionsChanged: () => void; showQuestion: (id: string) => void
  project: string | null; caseId?: string; question: string; keywords: string
  searchTerms: (scope: SearchLog["scope"]) => string[]
  papers: Paper[]; refresh: () => void; openPaper: (paper: Paper) => void
}
const blank = { question: "", query: "" }
const work = (s: StudySource) => s.kind === "paper" ? s.id.replace(/v\d+$/, "") : s.id
const hint = "text-xs leading-5 text-muted-foreground"
const limit = 24
const differs = (paper: Paper, source: StudySource) => paper.title !== source.title || paper.abstract !== source.text
const conflict = "The library has a different title or abstract for this ID. Check the original before citing it."

// Keep the reviewed version when the same work turns up under a second query or index.
function merge(old: Candidate[], batch: StudySource[], query: string, index?: number) {
  const found = new Map(old.map(row => [work(row), row]))
  for (const row of batch) {
    const previous = found.get(work(row))
    const matches = [...new Set([...(previous?.matches ?? []), query])]
    const searchIndexes = index === undefined ? previous?.searchIndexes : [...(previous?.searchIndexes ?? []), index]
    found.set(work(row), { ...(previous ?? row), matches, searchIndexes })
  }
  return Array.from(found.values())
}

function PreviousStudy({ report, id, open }: { report: ResearchReport; id: string; open: () => void }) {
  const [compare, setCompare] = useState(false)
  const { data: old, problem } = useCall<ResearchReport>(compare ? "research_report" : null, { id })
  const before = new Map(old?.sources.map(row => [work(row), row]))
  const after = new Map(report.sources.map(row => [work(row), row]))
  const changes = [
    ...report.sources.flatMap(row => {
      const previous = before.get(work(row))
      return !previous ? ["Added · " + row.title] : previous.ref !== row.ref ? ["Updated · " + row.title] : []
    }),
    ...Array.from(before.values()).filter(row => !after.has(work(row))).map(row => "Removed · " + row.title),
  ]
  return <details className="text-xm" onToggle={event => setCompare(event.currentTarget.open)}>
    <summary className="w-fit cursor-pointer rounded-sm text-muted-foreground focus-ring">Compare with previous report</summary>
    <ProblemNote problem={problem} />
    {old ? <div className="mt-3 grid gap-2 border-l-2 border-border pl-3">
      <p className="font-medium">{old.topic}</p>
      <p>{changes.length ? "Changes to selected sources" : "The selected sources are unchanged."}</p>
      {!!changes.length && <ul className="grid list-disc gap-1 pl-4">{changes.map((item, i) => <li key={i}>{item}</li>)}</ul>}
      <p className="font-medium">Earlier limitations</p>
      <ul className="grid list-disc gap-1 pl-4">{old.limitations.map((item, i) => <li key={i}>{item}</li>)}</ul>
      <Button variant="link" size="xs" className="justify-self-start" onClick={open}>Open previous report</Button>
    </div> : !problem && <p role="status">Opening previous report…</p>}
  </details>
}

function Handoff({ report, project, caseId, papers, refresh, close }: Props & { report: ResearchReport; close: () => void }) {
  const [id, setId] = useState(caseId ?? "")
  const cases = useCall<TraceSummary[]>(project ? "traces" : null, { project })
  const trace = useCall<Trace>(project && id ? "trace" : null, { project, id })
  const experiment = report.experiment
  const paper = report.sources.find(row => row.id === experiment.sourceId && row.kind === "paper")
  const saved = paper && papers.find(p => p.id === paper.id)
  const mismatch = !!(paper && saved && differs(saved, paper))
  const [attach, setAttach] = useState(!!saved && !mismatch)
  const [ready, setReady] = useState(false)
  const action = useAction()
  const active = trace.data
  const related = report.findings.flatMap((row, i) =>
    row.evidence.some(e => e.id === experiment.sourceId) && ["unclear", "contradicts"].includes(report.reviews?.[i] ?? "") ? [i + 1] : [])
  const baseline = cases.data?.filter(row => row.use === "regression" && row.version === active?.version && row.example === active.example) ?? []
  if (ready && project && active && !active.changeKind) {
    return <ChangePlan project={project} trace={active} close={close} reload={() => { close(); go("cycle", "improve", active.id) }}
      suggestion={{ ...experiment, reportId: report.id, paper: attach && paper && !mismatch ? { id: paper.id, title: paper.title } : undefined }} />
  }
  return <section className="grid min-w-0 gap-2 border-t border-border pt-3 text-xm" aria-label="Review experiment">
    {related.length > 0 && <p className="text-warning" role="status">
      You questioned the evidence behind {related.length === 1 ? "finding" : "findings"} {related.join(", ")}. Check the source before testing this idea.
    </p>}
    <label htmlFor="study-case" className="font-medium">Which case should test this change?</label>
    <select className="h-8 min-w-0 max-w-full rounded-md border border-border bg-background px-2" id="study-case" disabled={action.going}
      value={id} onChange={e => setId(e.target.value)}>
      <option value="">Choose a case</option>
      {cases.data?.map(row => <option key={row.id} value={row.id}>{row.name} · {row.version}</option>)}
    </select>
    {!cases.data?.length && cases.data && <a className="underline" href={at("eval")}>Open Monitor to import a trace first.</a>}
    {active && !active.changeKind && <p className={hint}>
      {active.example && "Sample · "}Baseline {active.version} · Task {taskOutcome(active)} · {active.use === "regression"
        ? count(baseline.length, "regression case") + ". Verify on these same cases after applying the change."
        : active.use === "train" ? "Training example. Choose a held-out case for verification."
          : "Label this case for regression before comparing versions."}
    </p>}
    {active?.changeKind && <p>This case already has a plan. <a className="underline" href={at("eval", active.id, "plan")}>Review the existing plan</a> or choose another case.</p>}
    {mismatch && <p className={hint}>{conflict} This source cannot be attached.</p>}
    {paper && !mismatch && <label className="flex items-start gap-2"><input className="mt-1" type="checkbox" checked={attach} disabled={action.going} onChange={e => setAttach(e.target.checked)} />
      {saved ? "Attach the saved paper" : "Save the paper to Library and attach it"} · {paper.title}</label>}
    <p className={hint}>Review and edit the proposal before saving. Yoomi sends no case data in this step and does not run the experiment.</p>
    <ProblemNote problem={action.problem ?? cases.problem ?? trace.problem} />
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="outline" disabled={!active || !!active.changeKind || action.going} onClick={() => void action.run(async () => {
        if (attach && paper && !mismatch) {
          if (!saved) {
            await call("save_papers", { refs: [paper.ref] })
            refresh()
          }
          // Another window may have saved a different abstract under the same ID.
          const current = (await call<Paper[]>("paper_library")).find(p => p.id === paper.id)
          if (!current || differs(current, paper)) {
            refresh()
            throw new Error(current ? conflict : "This paper was removed. Try again.")
          }
        }
        setReady(true)
      })}>Open change plan</Button>
      <Button size="sm" variant="ghost" disabled={action.going} onClick={close}>Cancel</Button>
    </div>
  </section>
}

export default function DeepResearch(props: Props) {
  const windows = useNativeWindows()
  const read = (source: StudySource) => {
    const saved = props.papers.find(p => p.id === source.id)
    if (saved && differs(saved, source)) {
      toast.error(conflict)
      return
    }
    props.openPaper({
      id: source.id, ref: source.ref, title: source.title, published: source.published, source: source.source,
      authors: source.authors ?? [], abstract: source.text,
    })
  }
  const history = useCall<History[]>("research_reports")
  const [filter, setFilter] = useState("")
  const reports = history.data?.filter(item => [item.topic, item.agent].join(" ").toLowerCase().includes(filter.trim().toLowerCase()))
  const [linked, setLinked] = useState<QuestionRequest>()
  const [replace, setReplace] = useState<StudySeed>()
  const [attach, setAttach] = useState(true)
  const [topic, setTopic] = useState(props.question)
  const [steps, setSteps] = useState<Step[]>([{ question: "", query: props.keywords }])
  const [scope, setScope] = useState<SearchLog["scope"]>("public")
  const [sources, setSources] = useState<Candidate[]>([])
  const [selected, select] = useState<string[]>([])
  const [trail, setTrail] = useState<SearchLog[]>([])
  const [failures, setFailures] = useState<string[]>([])
  const [review, setReview] = useState(false)
  // Planning receives a question. Synthesis has a separate recipient and receives selected records.
  const planner = useTaskAgent()
  const writer = useTaskAgent(review ? "review" : "sources")
  const task = review ? writer : planner
  const { active, ask, title, preference, agents, discover, looking, error } = task
  const [previousId, setPreviousId] = useState<string>()
  const [report, setReport] = useState<ResearchReport>()
  const [confirm, setConfirm] = useState(false)
  const [handoff, setHandoff] = useState(false)
  const [status, setStatus] = useState("")
  const [stopping, setStopping] = useState(false)
  const searching = useRef(false)
  const action = useAction()
  const busy = action.going
  const chosen = sources.filter(s => selected.includes(s.ref))
  const queries = [...new Set(steps.map(step => step.query.trim()).filter(Boolean))]
  const local = scope === "library"
  const question = topic.trim()
  const hasDraft = linked || previousId || topic || sources.length || trail.length || steps.length > 1 || steps.some(step => step.query || step.question)
  const available = limit - trail.length
  const suggestions = (scope: SearchLog["scope"]) => [
    ...trail.filter(entry => entry.scope === scope).map(entry => entry.query),
    ...sources.flatMap(s => s.kind === "paper" ? [s.title, s.id] : [s.title]),
    ...props.searchTerms(scope),
  ]
  const change = (index: number, query: string) => setSteps(steps.map((step, i) => i === index ? { ...step, query } : step))
  const start = (message: string, fn: () => Promise<void>) => {
    setStatus(message)
    void action.run(fn)
  }
  const back = () => {
    setReport(undefined)
    setConfirm(false)
    setHandoff(false)
    setReview(false)
    action.clear()
    window.scrollTo(0, 0)
  }
  const reset = () => {
    back()
    setLinked(undefined)
    setReplace(undefined)
    planner.reset()
    setTopic("")
    setFilter("")
    setPreviousId(undefined)
    setScope("public")
    setSteps([blank])
    setSources([])
    select([])
    setTrail([])
    setFailures([])
  }
  const openReport = (id: string) => {
    back()
    start("Opening report…", async () => {
      setReport(await call<ResearchReport>("research_report", { id }))
      window.scrollTo(0, 0)
    })
  }
  function prepare(next: StudySeed) {
    reset()
    setTopic(next.topic)
    if ("terms" in next) {
      setSteps([{ question: "", query: next.terms }])
    } else {
      setLinked(next)
      setAttach(true)
      setScope("library")
    }
    if (!next.refs.length) return
    start("Opening public summaries…", async () => {
      const records = await Promise.allSettled(next.refs.map(ref => call<StudySource>("research_source", { ref })))
      const available = records.flatMap(r => r.status === "fulfilled" ? [r.value] : [])
      const rows = merge([], available, "terms" in next ? "From reader" : "Question sources").slice(0, 8)
      setSources(rows)
      select(rows.map(row => row.ref))
      if (available.length < next.refs.length) toast.error("Some summaries are no longer available. Review the selected sources.")
    })
  }
  const handled = useRef<StudyRequest>(undefined)
  useEffect(() => {
    const request = props.request
    if (!request || busy || handled.current === request) return
    handled.current = request
    props.consumed()
    setReplace(undefined)
    if ("topic" in request) {
      if (report || hasDraft) {
        setReplace(request)
      } else prepare(request)
      return
    }
    if ("reportId" in request) {
      openReport(request.reportId)
      return
    }
    const { source, from } = request
    const previous = sources.find(row => work(row) === work(source))
    if (previous && previous.ref !== source.ref) {
      toast.error("Another version is already in this study. The first version stays selected if you chose it.")
      return
    }
    back()
    if (selected.includes(source.ref)) {
      toast.success("Already selected for this study")
      return
    }
    if (selected.length >= 8) {
      toast.error("Eight sources are selected. Deselect one before adding another.")
      return
    }
    setSources(merge(sources, [source], from))
    select([...selected, source.ref])
    toast.success("Added to study · " + count(selected.length + 1, "source"))
  }, [props.request, busy])

  function search(scope: SearchLog["scope"], terms: string[]) {
    setFailures([])
    setStopping(false)
    searching.current = true
    start("Searching…", async () => {
      for (const [i, query] of terms.entries()) {
        if (!searching.current) break
        setStatus("Searching " + (i + 1) + " of " + terms.length + " · " + (query || "Library"))
        let total = null
        try {
          const batch = await call<StudySource[]>("research_sources", { scope, query })
          total = batch.length
          setSources(old => merge(old, batch, query || "Recent saves", trail.length + i))
        } catch (e) {
          setFailures(old => [...old, (query || "Library") + " · " + (e instanceof Error ? e.message : "Search failed")])
        }
        setTrail(old => [...old, { query, scope, count: total }])
      }
      searching.current = false
      setStopping(false)
    })
  }
  const follow = action.problem?.code === "agent_reply" && action.problem.message.startsWith("Insufficient evidence")
    ? action.problem.detail?.match(/\n\nSuggested search · ([A-Za-z0-9-]+(?: [A-Za-z0-9-]+){0,7})$/)?.[1] : undefined
  const replacement = replace && <div className="grid gap-2 border-y border-border py-3 text-xm" role="status">
    <p>Start a study for “{replace.topic}”? This replaces the current question, search plan and selection. Saved reports and drafts will stay.</p>
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="outline" disabled={busy} onClick={() => prepare(replace)}>Start new study</Button>
      <Button size="sm" variant="ghost" onClick={() => setReplace(undefined)}>Keep current study</Button>
    </div>
  </div>
  const progress = <>
    {busy && <div className="flex flex-wrap items-center gap-2 text-muted-foreground">
      <span role="status">{status}</span>
      {(searching.current || stopping) && <Button size="xs" variant="outline" disabled={stopping} onClick={() => {
        searching.current = false
        setStopping(true)
      }}>{stopping ? "Stopping…" : "Stop after this search"}</Button>}
    </div>}
    <ProblemNote problem={action.problem ?? history.problem}>
      {review && follow && <Button size="xs" variant="outline" onClick={() => {
        back()
        setSteps([{ question: "Check the suggested terms before searching.", query: follow }])
      }}>Review suggested search</Button>}
    </ProblemNote>
  </>

  if (report) return <div className="reading-surface mx-auto grid min-w-0 max-w-[43rem] gap-5 text-xm [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <Button size="sm" variant="ghost" disabled={busy} onClick={back}><ArrowLeft />Back to research</Button>
      <div className="flex items-center gap-1">
        <ReadingOptions report />
        <Button size="sm" variant="outline" disabled={busy} onClick={reset}>New study</Button>
        <Button size="icon-sm" variant="ghost" aria-label="Delete report" title="Delete report" disabled={busy} onClick={() => setConfirm(true)}><Trash2 /></Button>
      </div>
    </div>
    {replacement}
    {confirm && <div className="flex flex-wrap items-center gap-2 border-y border-border py-3">
      <p className="min-w-40 flex-1">Delete this local report and its excerpts? Your library and saved changes will stay.</p>
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => setConfirm(false)}>Cancel</Button>
      <Button size="sm" variant="destructive" disabled={busy} onClick={() => start("Deleting…", async () => {
        await call("remove_research_report", { id: report.id })
        props.questionsChanged()
        history.reload()
        if (previousId === report.id) setPreviousId(undefined)
        back()
      })}>Delete</Button>
    </div>}
    {progress}
    <header className="grid gap-2">
      <h1 className="reading-title">{report.topic}</h1>
      <p className={hint}>Saved locally · {ago(report.createdAt)}</p>
    </header>
    {report.previousReportId && (history.data && !history.data.some(row => row.id === report.previousReportId)
      ? <p className={hint}>The previous report is no longer available.</p>
      : <PreviousStudy key={"previous-" + report.id} id={report.previousReportId} report={report} open={() => openReport(report.previousReportId!)} />)}
    <ReportView key={report.id} report={report} read={read}
      onReviewsChange={reviews => setReport(open => open?.id === report.id ? { ...open, reviews } : open)} onFollowUp={query => {
      if (busy) return
      back()
      setLinked(undefined)
      planner.reset()
      setTopic(report.topic)
      setPreviousId(report.id)
      // The report keeps its history. A follow-up starts a fresh search allowance.
      setTrail([])
      setScope(report.trail.at(-1)?.scope ?? "library")
      setSources(report.sources.map(s => ({ ...s, matches: ["Previous report"] })))
      select(report.sources.map(s => s.ref))
      setFailures([])
      setSteps([{ question: "Review these terms before searching for more evidence.", query }])
    }} onPlan={props.project ? () => { setHandoff(true); setConfirm(false) } : undefined}>
      {handoff && <div ref={element => { if (element) element.scrollIntoView({ block: "nearest" }) }}>
        <Handoff {...props} report={report} close={() => setHandoff(false)} />
      </div>}
      {props.project && <StudyExperiments project={props.project} reportId={report.id} />}
    </ReportView>
  </div>

  if (review) return <div className="grid min-w-0 gap-4 text-xm [overflow-wrap:anywhere]">
    <Button variant="ghost" size="sm" className="justify-self-start" disabled={busy} onClick={() => { setReview(false); action.clear() }}><ArrowLeft />Back to sources</Button>
    {replacement}
    <SectionHeader title="Review sources" description={question} />
    <p>Creating a report sends the question and these {chosen.length} public records to your agent. Expand each to check the fields. The request excludes notes, project files and full articles. Use a program you trust.</p>
    <ul className="divide-y divide-border">
      {chosen.map(row => <li key={row.ref} className="py-2"><details>
        <summary className="cursor-pointer font-medium">{row.title}</summary>
        <p className={hint}>{row.kind} · {row.id} · {row.published}</p>
        <p className="reading-copy mt-2">{row.text}</p>
      </details></li>)}
    </ul>
    {!windows && (agents ? <AgentFields label="Report" task={task} disabled={busy} /> : <div className="flex flex-wrap items-center gap-3">
      <Button size="sm" variant="outline" disabled={busy || looking} onClick={() => discover(true)}><Bot />{looking ? "Checking agents…" : "Choose an agent"}</Button>
      <span className={hint}>Check configured providers without sending the study.</span>
      <ProblemNote problem={error} />
    </div>)}
    {linked && <label className="flex items-start gap-2"><input className="mt-1" type="checkbox" checked={attach} disabled={busy} onChange={e => setAttach(e.target.checked)} />
      Link this report to “{linked.topic}” on this device</label>}
    <p className={hint}>One agent request. Your provider may charge for it. The report, question, search history and selected summaries will be saved locally across projects.</p>
    {progress}
    <Button className="justify-self-start" disabled={busy || !active || windows} onClick={() => start("Comparing sources and checking excerpts…", async () => {
      const output = await ask<ResearchReport>("research_brief", { topic: question, refs: chosen.map(row => row.ref), trail, previous_id: previousId })
      if (linked && attach) {
        try {
          await call("link_research_report", { id: linked.id, report_id: output.id })
          props.questionsChanged()
        } catch {
          toast.error("Report saved. Open Questions to link it manually.")
        }
      }
      setReport(output)
      setReview(false)
      history.reload()
      window.scrollTo(0, 0)
    })}>Create report<ArrowRight /></Button>
  </div>

  return <div className="grid min-w-0 gap-5 text-xm [overflow-wrap:anywhere]">
    {replacement}
    <section className="grid min-w-0 gap-2">
      <div className="flex items-center justify-between gap-2">
        <label className="font-medium" htmlFor="study-question">Study question</label>
        {hasDraft && <Button size="xs" variant="ghost" disabled={busy} onClick={reset}>New study</Button>}
      </div>
      {linked && <div className="grid gap-1 text-xs leading-5 text-muted-foreground">
        <p>Only available public summaries are included, up to eight sources. Saved passages and notes stay on this device.</p>
        {!!linked.missing && <p>{count(linked.missing, "source")} omitted. Check the version or save the source to your library.</p>}
        <Button variant="link" size="xs" className="justify-self-start" onClick={() => props.showQuestion(linked.id)}>Back to question</Button>
      </div>}
      {previousId && <div className={"flex flex-wrap items-center gap-x-3 " + hint}>
        <span>Follow-up · Only the new question and selected sources go to your agent.</span>
        <Button variant="link" size="xs" disabled={busy} onClick={() => openReport(previousId)}>Previous report</Button>
        <Button variant="ghost" size="xs" disabled={busy} onClick={() => setPreviousId(undefined)}>Unlink</Button>
      </div>}
      <Textarea id="study-question" rows={2} maxLength={500} className="min-h-16" value={topic} disabled={busy}
        placeholder="Can we reduce retries without losing successful tasks?" onChange={e => setTopic(e.target.value)} />
      <Drafts plan={{ topic: question, steps, scope }} refs={chosen.map(row => row.ref)} disabled={busy} resume={draft => {
        reset()
        setTopic(draft.topic)
        setSteps(draft.steps)
        setScope(draft.scope)
        setSources(draft.sources.map(s => ({ ...s, matches: ["Saved draft"] })))
        select(draft.sources.map(s => s.ref))
      }} />
      {!windows ? <div className="flex flex-wrap items-center gap-3">
        {agents ? <AgentFields label="Plan" task={task} disabled={busy} /> : <>
          <Button size="sm" variant="outline" disabled={busy || looking} onClick={() => discover(true)}><Bot />{looking ? "Checking agents…" : preference ? "Use " + title : "Choose an agent"}</Button>
          <ProblemNote problem={error} />
        </>}
        <Button size="sm" variant="outline" disabled={busy || !question || !active} onClick={() => start("Planning searches…", async () => {
          setSteps(await ask<Step[]>("research_plan", { topic: question }))
        })}>Plan searches</Button>
        <p className={hint + " min-w-40 flex-1"}>{active ? "Sends only your question to " + title + ". Review the terms before searching." : "Choose an agent to plan searches, or enter terms yourself."}</p>
      </div> : <p className={hint}>Search and read saved reports here. Restart with WSL 2 for agent planning and synthesis.</p>}
    </section>
    <section className="grid min-w-0 gap-3 border-t border-border pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-medium">Search plan</h2>
        <SegmentedControl aria-label="Search scope" value={scope} onValueChange={value => { if (!busy) setScope(value === "library" ? "library" : "public") }}>
          <SegmentedControlItem value="public">Public papers</SegmentedControlItem>
          <SegmentedControlItem value="library">My library</SegmentedControlItem>
        </SegmentedControl>
      </div>
      {steps.map(({ question, query }, i) => <div className="grid min-w-0 gap-1" key={i}>
        {question && <label htmlFor={"search-" + i}>{question}</label>}
        <div className="flex items-center gap-1">
          <Input className="min-w-0 flex-1" id={"search-" + i} size="sm" aria-label={"Search terms " + (i + 1)} value={query} maxLength={180} autoComplete="off" disabled={busy}
            suggestions={() => suggestions(scope)}
            placeholder={local ? "Keywords or leave blank for recent saves" : "Keywords or arXiv ID"} onChange={e => change(i, e.target.value)} />
          {steps.length > 1 && <Button variant="ghost" size="icon-sm" disabled={busy} aria-label={"Remove search " + (i + 1)} onClick={() => setSteps(steps.filter((_, j) => j !== i))}><X /></Button>}
        </div>
      </div>)}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Button size="sm" variant="ghost" disabled={busy || steps.length >= 4} onClick={() => setSteps([...steps, blank])}><Plus />Add search</Button>
        <Button size="sm" disabled={busy || !local && !queries.length || Math.max(1, queries.length) > available} onClick={() => search(scope, queries.length ? queries : [""])}><Search />{local ? "Search library" : "Search papers"}</Button>
      </div>
      <p className={hint}>{local ? "Search saved abstracts and blog summaries on this device. Up to 48 results per query." : "Only the terms above go to arXiv or, if unavailable, Hugging Face Papers. Up to 12 papers per query."} {available < 4 && (available ? available + " searches left." : "Start a new study to search again.")}</p>
      {progress}
      {!!failures.length && <div role="alert" className="text-destructive">{failures.map(text => <p key={text}>{text}</p>)}</div>}
      {!!trail.length && !sources.length && !busy && !failures.length && <p>No matches. Try fewer terms or change the search scope.</p>}
    </section>
    {(!!trail.length || !!sources.length) && <StudySources key={trail.length + "/" + sources.length + "/" + sources[0]?.ref}
      suggestions={suggestions} sources={sources} selected={selected} select={select} trail={trail} limit={limit}
      busy={busy} retry={search} read={read} question={question} review={windows ? undefined : () => {
        setReview(true); action.clear(); window.scrollTo(0, 0)
      }} />}
    {!!history.data?.length && <section className="grid min-w-0 gap-2 border-t border-border pt-4">
      <SectionHeader title="Saved reports" description={<span className={hint}>Available offline across projects</span>} />
      {(history.data.length > 4 || filter) && <Input type="search" size="sm" value={filter} aria-label="Filter saved reports"
        suggestions={() => history.data?.flatMap(item => [item.topic, item.agent]) ?? []}
        onChange={e => setFilter(e.target.value)} placeholder="Filter by question or agent" />}
      {!reports?.length && <p className={hint}>No reports match this filter.</p>}
      <ul className="divide-y divide-border">
        {reports?.map(item => <li key={item.id}>
          <button className="group flex w-full min-w-0 items-center gap-3 rounded-md py-2 text-left focus-ring" disabled={busy}
            onClick={() => openReport(item.id)}>
            <span className="min-w-0 flex-1"><span className="font-medium group-hover:underline">{item.topic}</span>
              <span className={"block " + hint}>{item.agent} · {ago(item.createdAt)}</span></span><ChevronRight className="size-4" />
          </button>
        </li>)}
      </ul>
    </section>}
  </div>
}
