import { lazy, Suspense, useContext, useState } from "react"
import { ArrowRight, BookOpen, BookSearch } from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import type { ReadingLane } from "@/lib/reading-method"
import type { ExcerptInput } from "@/parts/excerpt"
import { OpenReadingSource } from "@/parts/reading-source"
import { ProblemNote } from "@/parts/state"

const ReadingExperiment = lazy(() => import("./reading-experiment"))
type Issue = { lane: ReadingLane; baseline: string; label: string; name: string; evidence: string; signal: string }
type Result = { issue: Issue; hits: { excerpt: ExcerptInput; matched: string[] }[] }
type Props = {
  project: string | null; lane?: ReadingLane; baseline?: string; openSource?: (excerpt: ExcerptInput) => void
}
const lanes = { agent: "Agent", inference: "Inference", training: "Post-training" }
const terms: Record<string, string> = {
  retry: "tool retries or backoff", retrieval: "retrieval or reranking", confirmation: "tool results or confirmations",
  truncation: "truncation or output limits", verification: "verification or answer checks",
  inference: "request concurrency", training: "training steps or early stopping",
}
const key = (row: Issue) => row.lane + "/" + row.baseline

function Suggestions({ project, lane, baseline, openSource, start }: Props & {
  start: (issue: Issue, excerpt: ExcerptInput) => void
}) {
  const [choice, select] = useState("")
  const issues = useCall<Issue[]>("reading_issues", { project, lane })
  const current = issues.data?.find(row => choice ? key(row) === choice : !baseline || row.baseline === baseline)
  const { data, problem } = useCall<Result>(current ? "reading_suggestions" : null,
    { project, lane: current?.lane, baseline: current?.baseline })
  return <>
    <DialogHeader>
      <DialogTitle>Find research</DialogTitle>
      <DialogDescription>Match a project result to passages in your library, saved selections and inbox. Search stays on this device.</DialogDescription>
    </DialogHeader>
    <ProblemNote problem={issues.problem ?? problem} />
    {!issues.problem && !issues.data && <p role="status">Checking project results…</p>}
    {issues.data && !current && <p className="text-muted-foreground">{baseline
      ? "This result no longer supports a new test. Open Find research in Experiments to choose another result."
      : "Start with a failed regression case without a plan, a completed benchmark with two or more cases, or a finished local training run."}</p>}
    {current && <div className="grid min-w-0 gap-1.5">
      <label className="grid gap-1.5 font-medium">Project result
        <select className="h-control-md min-w-0 w-full truncate rounded-md border border-input bg-field-surface px-2 font-normal focus-ring"
          value={key(current)} onChange={e => select(e.target.value)}>
          {Object.entries(lanes).map(([id, label]) => {
            const rows = issues.data?.filter(row => row.lane === id)
            return rows?.length ? <optgroup key={id} label={label}>{rows.map(row =>
              <option key={key(row)} value={key(row)}>{row.label} · {row.name}</option>)}</optgroup> : null
          })}
        </select>
      </label>
      <p className="text-xs leading-5 text-muted-foreground">{(data?.issue ?? current).evidence}</p>
      {!problem && !data && <p role="status">Searching local passages…</p>}
      {data?.hits.length === 0 && <p className="mt-2 border-t border-border pt-3">No local passage mentions {terms[data.issue.signal] ?? terms[current.lane]}. Save a relevant selection in Research and try again.</p>}
    </div>}
    {data && data.hits.map(({ excerpt, matched }) => <article key={excerpt.kind + excerpt.sourceId}
      className="grid min-w-0 gap-2 border-t border-border pt-3">
      <h3 className="font-medium" dir="auto">{excerpt.title}</h3>
      <blockquote dir="auto" className="max-h-32 overflow-auto border-l-2 border-action pl-3 leading-relaxed">{excerpt.quote}</blockquote>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <span className="mr-auto text-xs text-muted-foreground">Matched {matched.join(" · ")}</span>
        {openSource && <Button variant="ghost" size="sm" onClick={() => openSource(excerpt)}><BookOpen />Open in reader</Button>}
        <Button size="sm" variant="outline" onClick={() => start(data.issue, excerpt)}>Try in project<ArrowRight /></Button>
      </div>
    </article>)}
  </>
}

export function ProjectResearch(props: Props) {
  const fromApp = useContext(OpenReadingSource)
  const openSource = props.openSource ?? fromApp
  const [open, show] = useState(false)
  const [draft, setDraft] = useState<{ issue: Issue; excerpt: ExcerptInput; project: string }>()
  const { project } = props
  if (!project) return null
  if (draft?.project === project) return <Suspense fallback={<span role="status">Opening draft…</span>}>
    <ReadingExperiment project={project} excerpt={draft.excerpt} initial={draft.issue} close={() => setDraft(undefined)} />
  </Suspense>
  return <Dialog open={open} onOpenChange={show}>
    <DialogTrigger asChild><Button variant="ghost" size="sm"><BookSearch />Find research</Button></DialogTrigger>
    <DialogContent className="grid-cols-[minmax(0,1fr)] text-xm [overflow-wrap:anywhere] sm:max-w-2xl">
      {open && <Suggestions {...props} key={project} openSource={openSource ? excerpt => { show(false); openSource(excerpt) } : undefined}
        start={(issue, excerpt) => { show(false); setDraft({ project, issue, excerpt }) }} />}
    </DialogContent>
  </Dialog>
}
