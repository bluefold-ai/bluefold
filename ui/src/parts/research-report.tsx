import { useId, useRef, useState, type ReactNode } from "react"
import { Download, ExternalLink } from "lucide-react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { count } from "@/lib/words"
import { changeKinds, changeMetrics } from "@/parts/trace"

export type StudySource = {
  id: string; ref: string; title: string; published: string; text: string; source: string; kind: "paper" | "post"; url: string; authors?: string[]
}
export type SearchLog = { query: string; scope: "public" | "library"; count: number | null }
export type ResearchReport = {
  id: string; topic: string; agent: string; model: string | null; createdAt: string
  sources: StudySource[]; trail: SearchLog[]
  findings: { claim: string; evidence: { id: string; quote: string }[] }[]
  reviews?: string[]; previousReportId?: string
  limitations: string[]; followUp: string
  experiment: { kind: keyof typeof changeKinds; metric: keyof typeof changeMetrics; note: string; target: string; sourceId: string }
}

const basis = "A matching quote alone cannot verify a claim. Check the original source for context."
const verdicts: Record<string, string> = { supports: "Supports claim", unclear: "Unclear", contradicts: "Contradicts claim" }
const heading = "reading-heading font-display"
const metadata = (source: StudySource) =>
  [source.kind === "paper" ? "Abstract" : "Blog summary", source.source, source.published].filter(Boolean).join(" · ")
const historyEntry = (row: SearchLog) =>
  [row.scope === "library" ? "Library" : "Public", row.query, row.count === null ? "Search failed" : count(row.count, "result")].join(" · ")

// Use only the stored source URL. The agent's prose and excerpts stay plain text.
export function original(source: StudySource) {
  try {
    const url = new URL(source.url)
    if (url.protocol === "https:" && !url.username && !url.password) return url.href
  } catch { /* Keep the snapshot readable even if its external link is invalid. */ }
}

function Source({ source, number, quote, read, onToggle }: {
  source: StudySource; number: number; quote?: string; read: (s: StudySource) => void; onToggle?: () => void
}) {
  const href = original(source)
  const start = quote ? source.text.indexOf(quote) : -1
  const passage = useId()
  const [full, setFull] = useState(false)
  // Keep a long abstract from pushing the other evidence several screens away.
  const excerpt = start >= 0 && source.text.length > 420
  const context = full || !excerpt
  return <details className="min-w-0 text-xm" onToggle={event => {
    if (!event.currentTarget.open) setFull(false)
    onToggle?.()
  }}>
    <summary className="w-fit max-w-full cursor-pointer rounded-sm py-1 leading-5 text-muted-foreground focus-ring hover:text-foreground">
      <span className="tabular-nums">Source {number}</span> · <span className="font-medium text-foreground">{source.title}</span>
    </summary>
    <div className="mt-1 mb-4 grid min-w-0 grid-cols-1 gap-2 border-l-2 border-border pl-3 sm:ml-1 sm:pl-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
        <span>{metadata(source)}</span>
        {excerpt && <button type="button" aria-expanded={full} aria-controls={passage}
          className="rounded-sm text-foreground underline underline-offset-2 focus-ring" onClick={() => setFull(!full)}>
          {full ? "Show excerpt only" : source.kind === "paper" ? "Show full abstract" : "Show full summary"}
        </button>}
      </div>
      {quote && start < 0 && <p className="text-destructive">No exact match for this excerpt in the saved text.</p>}
      <blockquote id={passage} className="reading-copy max-w-[72ch] whitespace-pre-wrap">{quote && start >= 0 ? <>
        {context && source.text.slice(0, start)}<mark className="rounded-xs bg-amber-200/60 text-foreground dark:bg-amber-700/50">{quote}</mark>
        {context && source.text.slice(start + quote.length)}
      </> : source.text}</blockquote>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        {source.kind === "paper" && <button type="button" className="rounded-sm underline underline-offset-2 focus-ring" onClick={() => read(source)}>Read paper</button>}
        {href && <a href={href} target="_blank" rel="noreferrer" aria-label={`Open original source ${number}`}
          className="inline-flex items-center gap-1 rounded-sm underline underline-offset-2 focus-ring">
          Open original <ExternalLink className="size-3" aria-hidden="true" />
        </a>}
      </div>
    </div>
  </details>
}

// Keep each untrusted field on one line and escape Markdown links, HTML and formatting.
function plain(value: string) {
  return value.replace(/\s+/g, " ").trim().replace(/[\\`*_[\]!#|~$@]|:(?=\/\/)/g, "\\$&")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replace(/\b(www)\./gi, "$1\\.").replace(/^[-+=]/, "\\$&").replace(/^(\d+)([.)]) /, "$1\\$2 ")
}

function download(report: ResearchReport) {
  const { sources, experiment } = report
  const reference = (id: string) => {
    const index = sources.findIndex(source => source.id === id)
    return index < 0 ? "Source unavailable" : "Source " + (index + 1)
  }
  const lines = [
    "# " + plain(report.topic), "",
    plain([report.agent, report.model, report.createdAt].filter(Boolean).join(" · ")),
    "", "## Findings", "", basis, "",
  ]
  for (const [i, finding] of report.findings.entries()) {
    lines.push(plain(finding.claim), "")
    for (const { id, quote } of finding.evidence) lines.push(`> ${reference(id)} · “${plain(quote)}”`, "")
    const verdict = report.reviews?.[i]
    if (verdict) lines.push("Reader assessment · " + verdicts[verdict], "")
  }
  if (report.limitations.length) lines.push("## Limitations", "", ...report.limitations.map(item => "- " + plain(item)), "")
  lines.push("## Proposed experiment", "", changeKinds[experiment.kind] + " · " + reference(experiment.sourceId),
    "", plain(experiment.note), "", changeMetrics[experiment.metric] + " · " + plain(experiment.target), "")
  if (report.followUp) lines.push("## Follow-up search", "", plain(report.followUp), "")
  lines.push("## Sources", "")
  sources.forEach((source, i) => {
    const url = original(source)
    lines.push(`- Source ${i + 1} · ${plain(source.title)} · ${plain(metadata(source))}${url ? " · <" + url + ">" : ""}`)
  })
  if (report.trail.length) lines.push("", "## Search history", "", ...report.trail.map(row => "- " + plain(historyEntry(row))))
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/markdown;charset=utf-8" }))
  const link = document.createElement("a")
  link.href = url
  link.download = "loopomi-research.md"
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}

export function ReportView({ report, read, onFollowUp, onPlan, onReviewsChange, children }: {
  report: ResearchReport; read: (s: StudySource) => void; onFollowUp: (query: string) => void; onPlan?: () => void
  onReviewsChange?: (reviews: string[]) => void; children?: ReactNode
}) {
  const { sources, findings, limitations, experiment, followUp, trail } = report
  const [reviews, setReviews] = useState(report.reviews ?? [])
  const [reviewing, setReviewing] = useState<number>()
  const review = useAction()
  function assess(index: number, verdict: string) {
    setReviewing(index)
    void review.run(async () => {
      const next = await call<string[]>("review_research_finding", { id: report.id, index, verdict, previous: reviews[index] ?? "" })
      setReviews(next)
      onReviewsChange?.(next)
    })
  }
  const cited = new Set(findings.flatMap(f => f.evidence.map(e => e.id)))
  const basisIndex = sources.findIndex(source => source.id === experiment.sourceId)
  const basisUrl = basisIndex >= 0 && original(sources[basisIndex])
  const remaining = sources.filter(source => !cited.has(source.id))
  const listId = useId()
  const evidenceList = useRef<HTMLDivElement>(null)
  const [expanded, setExpanded] = useState<string>()
  const allOpen = expanded === report.id
  function toggleEvidence() {
    evidenceList.current?.querySelectorAll("details").forEach(item => { item.open = !allOpen })
    setExpanded(allOpen ? undefined : report.id)
  }
  function syncEvidence() {
    setExpanded(evidenceList.current?.querySelector("details:not([open])") ? undefined : report.id)
  }
  function citation(id: string, quote?: string) {
    const index = sources.findIndex(source => source.id === id)
    return index < 0 ? <span className="text-xs text-destructive">Source unavailable</span>
      : <Source source={sources[index]} number={index + 1} quote={quote} read={read} onToggle={quote ? syncEvidence : undefined} />
  }
  return <article key={report.id} aria-label="Research report" className="grid min-w-0 grid-cols-1 gap-6 text-xm leading-5 [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="text-muted-foreground">{[report.agent, report.model,
        `${sources.length - remaining.length} of ${count(sources.length, "source")} cited`].filter(Boolean).join(" · ")}</p>
      <Button type="button" size="sm" variant="outline" disabled={review.going} onClick={() => download({ ...report, reviews })}><Download />Save Markdown</Button>
    </div>
    <section className="grid min-w-0 grid-cols-1 gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <h2 className={heading}>Findings</h2>
          <span role="status" className="text-xs text-muted-foreground tabular-nums">
            {review.going ? "Saving review…" : `${reviews.filter(Boolean).length} of ${findings.length} reviewed`}
          </span>
        </div>
        {!!cited.size && <Button type="button" variant="ghost" size="sm" aria-controls={listId} onClick={toggleEvidence}>
          {allOpen ? "Hide all evidence" : "Show all evidence"}
        </Button>}
      </div>
      <div ref={evidenceList} id={listId} className="grid min-w-0 grid-cols-1 gap-5">
        {findings.map(({ claim, evidence }, i) => <div key={i} className="min-w-0">
          <p className="reading-copy mb-1 max-w-[72ch] whitespace-pre-wrap">{claim}</p>
          {evidence.map(({ id, quote }, j) => <div key={j}>{citation(id, quote)}</div>)}
          <label className="mt-1 flex w-fit flex-wrap items-center gap-2 text-xs text-muted-foreground">
            Your review<span className="sr-only"> of finding {i + 1}</span>
            <select className="h-7 rounded-md border border-border bg-background px-1 text-foreground focus-ring"
              disabled={review.going} value={reviews[i] ?? ""} onChange={e => assess(i, e.target.value)}>
              <option value="">Unreviewed</option>
              {Object.entries(verdicts).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
          {reviewing === i && review.problem && <p role="alert" className="mt-1 text-destructive">{review.problem.message}</p>}
        </div>)}
      </div>
      <p className="text-muted-foreground">{basis} Your reviews are saved locally and included in Markdown exports.</p>
    </section>
    {!!limitations.length && <section className="grid min-w-0 grid-cols-1 gap-2">
      <h2 className={heading}>Limitations</h2>
      <ul className="reading-copy grid max-w-[72ch] list-disc gap-2 pl-5 marker:text-muted-foreground">
        {limitations.map((item, i) => <li key={i}>{item}</li>)}
      </ul>
    </section>}
    <section className="grid min-w-0 grid-cols-1 gap-2 border-t border-border pt-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className={heading}>Proposed experiment</h2>
        {onPlan && <Button type="button" size="sm" disabled={review.going} onClick={onPlan}>Review change</Button>}
      </div>
      <p className="text-muted-foreground">{changeKinds[experiment.kind]}
        {basisUrl && <> · <a className="inline-flex items-center gap-1 rounded-sm underline underline-offset-2 focus-ring"
          href={basisUrl} target="_blank" rel="noreferrer" title={sources[basisIndex].title}>Based on source {basisIndex + 1}
          <ExternalLink className="size-3" aria-hidden="true" /></a></>}
      </p>
      {experiment.kind === "prompt" && <p className="text-muted-foreground">Review this instruction before testing it as the candidate prompt.</p>}
      <p className="reading-copy max-w-[72ch] whitespace-pre-wrap">{experiment.note}</p>
      <p className="reading-copy max-w-[72ch]"><strong className="font-semibold">{changeMetrics[experiment.metric]}</strong> · {experiment.target}</p>
      {!onPlan && <p className="text-muted-foreground">To review this change for a case, select the case in Evaluate and open Research from there.</p>}
    </section>
    {children}
    {followUp && <section className="flex flex-wrap items-center justify-between gap-2">
      <div className="min-w-0 flex-1 basis-52">
        <h2 className="mb-1 font-medium text-muted-foreground">Suggested search</h2>
        <p className="reading-copy max-w-[72ch]">{followUp}</p>
      </div>
      <Button type="button" size="sm" variant="outline" onClick={() => onFollowUp(followUp)}>Review follow-up</Button>
    </section>}
    {(!!trail.length || !!remaining.length) && <details className="border-t border-border pt-3">
      <summary className="w-fit cursor-pointer rounded-sm py-1 text-muted-foreground focus-ring">Search history</summary>
      <ol className="my-2 grid gap-1">{trail.map((row, i) => <li key={i}>{historyEntry(row)}</li>)}</ol>
      {!!remaining.length && <h3 className="mt-3 mb-1 font-medium">Uncited sources</h3>}
      {remaining.map(source => <div key={source.id}>{citation(source.id)}</div>)}
    </details>}
  </article>
}
