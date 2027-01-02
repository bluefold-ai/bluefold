import { useContext } from "react"
import { ArrowRight, BookOpen, CodeXml, FlaskConical, LocateFixed, RotateCw, Search, Users } from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Textarea } from "@/components/ui/textarea"
import { InvestigateReading } from "@/lib/reader-study"
import { readingBrief, readingGoal, type ReadingTask } from "@/lib/reading-brief"
import type { ReadingLane } from "@/lib/reading-method"
import { useCodeLaunch } from "@/parts/code-launch"
import type { ExcerptInput } from "@/parts/excerpt"
import type { ReaderSource, SharedDocument } from "@/parts/reading-document"
import type { StudySource } from "@/parts/research-report"
import { readingArea, TeamLaunch } from "@/parts/team-launch"
import { TeamWorkbench } from "@/parts/team-workbench"

export type ReaderAction = "understand" | "investigate" | ReadingTask
const actions = [
  ["understand", BookOpen, "Understand"],
  ["investigate", Search, "Investigate"],
  ["apply", CodeXml, "Apply to project"],
  ["reproduce", FlaskConical, "Reproduce"],
] as const

export function ReaderActions({ value, change, disabled }: {
  value: ReaderAction; change: (action: ReaderAction) => void; disabled: boolean
}) {
  return <div role="group" aria-label="Research actions" className="assistant-actions">
    {actions.map(([id, Icon, label]) => <button key={id} type="button" aria-label={label} title={label}
      className="focus-ring-inset" aria-pressed={value === id} disabled={disabled} onClick={() => change(id)}>
      <Icon aria-hidden className="size-4" />
      <span>{id === "apply" ? <>Apply<span className="assistant-long"> to project</span></> : label}</span>
    </button>)}
  </div>
}

// In-memory, per document and view. A handoff never inherits chat drafts, notes or earlier answers.
export type ActionDraft = {
  topic?: string
  terms?: string
  refs?: string[]
  lane?: ReadingLane
  goals?: Record<string, string>
  minutes?: string
  index?: number
  page?: number
}
type Props = ReaderSource & {
  savedSource?: boolean
  draft: ActionDraft
  edit: (changes: ActionDraft) => void
}
const field = "grid min-w-0 gap-1.5 text-xm font-medium"
const hint = "text-xs leading-5 text-muted-foreground"
const titleTerms = (title: string) => title.match(/[\p{L}\p{N}]+/gu)?.filter(word =>
  word.length > 2 && !/^(and|for|from|how|into|our|the|that|with|using|this|through|why|what|does|towards)$/i.test(word))
  .slice(0, 5).join(" ").slice(0, 150).replace(/[\uD800-\uDBFF]$/, "") ?? ""

export function Investigate({ source, savedSource, draft, edit }: Props) {
  const start = useContext(InvestigateReading)
  const paper = "ref" in source
  const ref = paper ? source.ref : savedSource && source.summary.trim().length >= 12 ? "post:" + source.id : undefined
  const title = source.title.replace(/\s+/g, " ").slice(0, 300).replace(/[\uD800-\uDBFF]$/, "")
  const topic = draft.topic ?? "Which studies support or challenge the findings in “" + title + "”? Compare their assumptions, baselines and limitations."
  const suggested = titleTerms(title) || title.slice(0, 180).replace(/[\uD800-\uDBFF]$/, "")
  const terms = draft.terms ?? suggested
  const library = useCall<StudySource[]>("research_sources", { scope: "library", query: "" })
  const keywords = suggested.toLowerCase().split(" ").filter(Boolean)
  const score = (row: StudySource) => keywords.filter(word => row.title.toLowerCase().includes(word)).length
  const choices = (library.data ?? []).filter(row => row.kind === "post" ? row.id !== "post:" + source.id
    : row.id.replace(/v\d+$/, "") !== source.id.replace(/v\d+$/, ""))
    .sort((a, b) => score(b) - score(a)).slice(0, 4)
  const identifier = (row: StudySource) => row.kind === "post" ? row.id : row.ref
  const selected = choices.map(identifier).filter(key => draft.refs?.includes(key))
  return <div className="assistant-log">
    <div className="grid gap-4">
      <div>
        <h3 className="font-semibold">Compare sources</h3>
        <p className={hint}>{ref ? "Start with this " + (paper ? "paper’s abstract." : "post’s summary.") : "Start with the title. Save the post with a public summary to include it as evidence."} Add sources in Deep research.</p>
      </div>
      <label className={field}>Research question
        <Textarea rows={4} maxLength={500} dir="auto" value={topic} onChange={e => edit({ topic: e.target.value })} className="font-normal" />
      </label>
      <label className={field}>Search terms
        <Input aria-label="Search terms" maxLength={180} dir="auto" suggestions={() => [suggested, ...choices.map(row => titleTerms(row.title))]}
          value={terms} onChange={e => edit({ terms: e.target.value })} className="font-normal" />
      </label>
      {!!choices.length && <fieldset className="grid gap-2">
        <legend className="mb-2 text-xm font-medium">From your library</legend>
        {choices.map(row => {
          const key = identifier(row)
          return <label key={key} className="flex cursor-pointer items-start gap-2 text-xm">
            <input type="checkbox" className="mt-1 shrink-0" checked={selected.includes(key)}
              onChange={e => edit({ refs: e.target.checked ? [...selected, key] : selected.filter(id => id !== key) })} />
            <span className="line-clamp-2" title={row.title}>{row.title}</span>
          </label>
        })}
      </fieldset>}
      <div className="grid justify-items-start gap-1">
        <Button disabled={!start || !topic.trim() || !terms.trim()} onClick={() =>
          start?.({ topic: topic.trim(), terms: terms.trim(), refs: ref ? [ref, ...selected] : selected })}>
          Open Deep research <ArrowRight />
        </Button>
        <p className={hint}>Review the draft before searching or asking an agent.</p>
      </div>
    </div>
  </div>
}

const lanes = { inference: "Inference", training: "Post-training", agent: "Agent" }
const tests = { inference: "Compare request concurrency", training: "Compare training steps", agent: "Review failures or retries" }
type TrialProps = Props & {
  task: ReadingTask
  project: string | null
  excerpt?: ExcerptInput & { parts?: ExcerptInput[] }
  context?: SharedDocument
  last?: SharedDocument
  searching: boolean
  notice: string
  plan: (excerpt: ExcerptInput, lane: ReadingLane) => void
}

function evidence({ excerpt, context, source, mode, last, draft }: TrialProps): ExcerptInput[] {
  if (excerpt) return [excerpt]
  if (!context) return []
  const paper = "ref" in source
  const base = { sourceId: source.id, kind: context.kind, title: source.title, context: "",
    url: paper ? "https://arxiv.org/abs/" + source.id : source.url }
  // The latest reply can point to a better experiment than an overview.
  // Reuse its original text only. Never use generated answers as evidence.
  const rows: ExcerptInput[] = []
  const passages = last && !draft.page ? [...last.passages, ...context.passages] : context.passages
  for (const { page, section, text } of passages) {
    if (!rows.some(row => row.page === page && row.section === section && row.quote === text))
      rows.push({ ...base, mode, page, section, quote: text })
  }
  if (context.summary) rows.push({ ...base, mode: paper ? "abstract" : "summary", quote: context.summary, section: "", page: null })
  return rows
}

function location(row: ExcerptInput, i: number) {
  if (row.page) return "Page " + row.page
  if (row.mode === "abstract" || row.mode === "summary") return row.mode === "abstract" ? "Abstract" : "Post summary"
  return row.section || "Passage " + (i + 1)
}

export function ResearchTrial(props: TrialProps) {
  const { task, project, draft, edit, excerpt, pdf, searching, notice, plan } = props
  const launch = useContext(TeamLaunch)
  const code = useCodeLaunch()
  const rows = evidence(props)
  const index = draft.index !== undefined && rows[draft.index] ? draft.index : 0
  const row = rows[index]
  const fromAnswer = !excerpt && !draft.page && index < (props.last?.passages.length ?? 0)
  const area = draft.lane ?? readingArea(props.source.title + " " + (row?.quote ?? ""))
  const key = task + area
  const goal = draft.goals?.[key] ?? readingGoal(task, area)
  const reproduce = task === "reproduce"
  const minutes = reproduce ? Number(draft.minutes ?? 30) : undefined
  const timeValid = minutes === undefined || (Number.isInteger(minutes) && minutes >= 1 && minutes <= 1440)
  const brief = (target: "team" | "code") => readingBrief({ task, area, goal, excerpt: row, minutes, target })
  const title = reproduce ? "Reproduce a result" : "Apply to project"
  const issue = excerpt?.parts ? "Select a passage on one page to keep the evidence traceable."
    : excerpt && excerpt.quote.length > 4000 ? "Select up to 4,000 characters."
    : !row ? "Select a passage in the reader to use as evidence." : ""
  const intent = !searching && !issue && timeValid && goal.trim() ? { area, goal: brief("team"),
    sourceId: props.savedSource ? row.kind + ":" + row.sourceId : undefined } : undefined

  return <div className="assistant-log">
    <div className="grid gap-4">
      <div>
        <h3 className="font-semibold">{title}</h3>
        <p className={hint}>{reproduce ? "Match one reported result. Record differences in data, hardware and settings."
          : "Check project fit, then test one change against your baseline."}</p>
      </div>
      <div className="grid gap-2">
        <div className="flex flex-wrap items-center gap-1 text-xm font-medium">
          <span className="mr-auto">{fromAnswer ? "Evidence from last answer" : "Evidence"}</span>
          {pdf && !excerpt && <Button variant="outline" size="xs" onClick={() => edit({ page: draft.page ? undefined : pdf.currentPage(), index: 0 })}>
            {draft.page ? <><RotateCw />Use overview</> : <><LocateFixed />Use this page</>}
          </Button>}
        </div>
        {searching ? <p role="status" className={hint}>Finding passages…</p> : issue ? <p role="status" className={hint}>{issue}</p> : <>
          {rows.length > 1 ? <select aria-label="Evidence passage" value={index} onChange={event => edit({ index: Number(event.target.value) })}
            className="focus-ring h-control-md w-full rounded-md border border-input bg-field-surface px-2 text-xm">
            {rows.map((item, i) => <option key={i} value={i}>{location(item, i)} · {item.quote.slice(0, 64)}</option>)}
          </select> : <span className={hint}>{location(row, 0)}</span>}
          <blockquote dir="auto" tabIndex={0} className="assistant-quote focus-ring max-h-28 overflow-y-auto overscroll-contain text-xm">{row.quote}</blockquote>
        </>}
        {notice && <p className={hint}>{notice}</p>}
      </div>
      {!issue && !searching && <>
        <SegmentedControl aria-label="Project area" className="w-full" value={area} onValueChange={value => edit({ lane: value as ReadingLane })}>
          {Object.entries(lanes).map(([id, label]) => <SegmentedControlItem className="flex-1 px-1" key={id} value={id}>{label}</SegmentedControlItem>)}
        </SegmentedControl>
        <label className={field}>{reproduce ? "Result to reproduce" : "Project goal"}
          <Textarea className="font-normal" dir="auto" maxLength={1000} rows={4} value={goal}
            onChange={e => edit({ goals: { ...draft.goals, [key]: e.target.value } })} />
        </label>
        {reproduce && <label className="flex flex-wrap items-center gap-2 text-xm">
          <span className="mr-auto">Target time (minutes)</span>
          <Input className="w-20" type="number" min={1} max={1440} required aria-invalid={!timeValid} value={draft.minutes ?? "30"}
            onChange={e => edit({ minutes: e.target.value })} />
          <span className={hint}>{timeValid ? "For planning only. No compute is reserved." : "Choose a whole number from 1 to 1,440."}</span>
        </label>}
        <div className="grid gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {!project && intent ? <TeamWorkbench intent={intent} />
              : <Button disabled={!intent} onClick={() => intent && launch(intent)}><Users />{project ? "Plan with team" : "Open team workspace"}</Button>}
            <Button variant="secondary" disabled={!intent} onClick={() =>
              code({ experiment: { workspace: area, name: title, instruction: brief("code") } })}><CodeXml />Open in Code</Button>
            {intent && <CopyButton size="icon-sm" label="Copy team brief" value={intent.goal} />}
          </div>
          <p className={hint}>{project ? "Review the draft before sending. No changes or runs start here." : "Choose or create a project in the team workspace, or draft a code change."}</p>
        </div>
        {project && <div className="grid justify-items-start gap-1 border-t pt-3">
          <span className="text-xm font-medium">Test against a saved baseline</span>
          <Button size="sm" variant="outline" onClick={() => plan(row, area)}><FlaskConical />{tests[area]}<ArrowRight /></Button>
          <p className={hint}>Use just this passage. Choose the test settings in the next step.</p>
        </div>}
      </>}
    </div>
  </div>
}
