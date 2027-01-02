import { useEffect, useRef, useState } from "react"
import { Download, FileCheck2, Save, Undo2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"
import { number } from "@/lib/words"
import { download } from "@/parts/goal-results"
import { matching, NoMatches, PageButtons } from "@/parts/model-review"
import { ProblemNote } from "@/parts/state"
import { VersionInputs, type VersionInput } from "@/parts/version-inputs"
import { at, go } from "@/route"

type Outcome = "passed" | "failed" | "inconclusive"
type Side = {
  pass: number; count: number; unverified: number; passRate: number | null
  p95Ms: number | null; costPerPass: number | null; tokensPerPass: number | null
}
type Check = { id: string; message: string; status: Outcome }
type Case = {
  id: string; change: string; reasons: string[]
  before: string | null; after: string | null; beforeMs: number | null; afterMs: number | null
}
type Review = {
  id?: string; createdAt?: string; stamp?: string; simulated: boolean; version: string
  workspace: VersionInput["workspace"]; sources: { baseline: string; candidate: string }
  report: {
    status: Outcome; exitCode: number; before: Side; after: Side; cases: number; fixed: number
    regressed: number; excluded: number; checks: Check[]
  }
  cases: Case[]; nextStep: string; command: string; policyToml: string; markdown: string
}

const headings = { passed: "Check passed", failed: "Check failed", inconclusive: "Inconclusive" }
const ink = { passed: "text-success", failed: "text-destructive", inconclusive: "text-warning" }
const label = (key: string) => key === "above_p95_limit" ? "Above P95 limit" : key.replaceAll("_", " ")
const metric = (value: number | null, unit = "") => value == null ? "Unknown" : number(value) + unit
const measurements: [string, (side: Side) => string][] = [
  ["Passed", s => s.pass + "/" + s.count], ["Pass rate", s => metric(s.passRate, "%")],
  ["Unverified", s => String(s.unverified)], ["P95 duration", s => metric(s.p95Ms, " ms")],
  ["Tokens per pass", s => metric(s.tokensPerPass)], ["USD per pass", s => metric(s.costPerPass)],
]

function Findings({ report }: Pick<Review, "report">) {
  return <div className="grid min-w-0 items-start gap-6 @3xl:grid-cols-2 @4xl:gap-10">
    <section className="grid min-w-0 gap-2">
      <SectionHeader title="Recorded results" description={report.cases + " matched · " + report.excluded + " excluded"} />
      <table className="w-full table-fixed text-right tabular-nums" aria-label="Recorded results">
        <thead className="text-xs text-muted-foreground"><tr>
          <th className="w-2/5 py-2 text-left font-medium">Measure</th>
          <th className="font-medium">Baseline</th><th className="font-medium">Candidate</th>
        </tr></thead>
        <tbody className="divide-y border-y">{measurements.map(([name, value]) =>
          <tr key={name}><th scope="row" className="py-2 text-left font-normal">{name}</th>
            {[report.before, report.after].map((s, i) =>
              <td key={i} className={cn(value(s) === "Unknown" && "text-xs text-muted-foreground")}>{value(s)}</td>)}</tr>)}</tbody>
      </table>
      <p className="text-xs text-muted-foreground">Per-pass totals include failed attempts. A missing measurement stays unknown.</p>
    </section>
    <section className="grid min-w-0 gap-2">
      <SectionHeader title="Policy checks" description={report.checks.filter(c => c.status === "passed").length + " of " + report.checks.length + " passed"} />
      <ol className="divide-y border-y">{report.checks.map(check =>
        <li key={check.id} className="grid gap-1 py-2">
          <div className="flex flex-wrap justify-between gap-x-3 font-medium">
            <span className="first-letter:uppercase">{label(check.id)}</span>
            <span className={cn("text-xs first-letter:uppercase", ink[check.status])}>{check.status}</span>
          </div>
          <p className="text-xs text-muted-foreground">{check.message}</p>
        </li>)}</ol>
    </section>
  </div>
}

function LocalCases({ cases }: Pick<Review, "cases">) {
  const [query, setQuery] = useState("")
  const [start, setStart] = useState(0)
  const match = matching(query)
  const rows = cases.filter(row => match([row.id, row.change, row.before, row.after, ...row.reasons.map(label)]))
  function search(text: string) { setQuery(text); setStart(0) }
  const size = 12
  if (!cases.length) return null
  return <section className="grid min-w-0 gap-3">
    <SectionHeader title="Case changes and issues" description="Case IDs stay local. Exports contain aggregate results only."
      actions={cases.length > size && <Input size="sm" type="search" aria-label="Find case or issue" placeholder="Find case or issue"
        value={query} onChange={event => search(event.target.value)} />} />
    {!rows.length ? <NoMatches reset={() => search("")} /> :
      <ul aria-label="Case changes and issues" className="divide-y border-y">{rows.slice(start, start + size).map(row =>
        <li key={row.id} className="grid min-w-0 gap-x-4 gap-y-1 py-2 @lg:grid-cols-[1fr_1fr_1.2fr]">
          <span className="font-medium">{row.id}</span>
          <span>{row.before ?? "Missing"} → {row.after ?? "Missing"}
            {(row.beforeMs != null || row.afterMs != null) && <span className="block text-xs text-muted-foreground">
              {metric(row.beforeMs, " ms")} → {metric(row.afterMs, " ms")}</span>}</span>
          <span className={cn("first-letter:uppercase", row.change === "regressed" ? "text-destructive" :
            row.change === "fixed" && !row.reasons.length ? "text-success" : "text-warning")}>
            {Array.from(new Set([...(row.change === "same" ? [] : [row.change]), ...row.reasons])).map(label).join(" · ")}
          </span>
        </li>)}</ul>}
    <PageButtons start={start} size={size} total={rows.length} change={setStart} />
  </section>
}

function Results({ review, edit, busy, save, previous }: {
  review: Review; edit: () => void; busy: boolean; save?: () => void; previous?: Review
}) {
  const { report, id, createdAt, workspace, sources, command, markdown, nextStep } = review
  return <>
    <PageHeader title={headings[report.status]} description={<>
      {workspace === "agent" ? "Agent" : "Inference"} · {review.simulated ? "Simulated data" : "Recorded files"} · CLI exit {report.exitCode}
    </>} actions={<>
      <Button variant="ghost" disabled={busy} onClick={edit}><Undo2 />{id ? "Compare again" : "Edit comparison"}</Button>
      <Button variant="secondary" onClick={() => download("report.json", JSON.stringify(report, null, 2))}>Export JSON</Button>
      <Button variant="secondary" onClick={() => download("review.md", markdown, "text/markdown;charset=utf-8")}><Download />Export Markdown</Button>
      <CopyButton label="Copy Markdown for PR" value={markdown} />
      {save && <Button loading={busy} onClick={save}><Save />Save report</Button>}
    </>} />
    <div className="grid min-w-0 gap-2 border-y py-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold tabular-nums">
          {report.fixed} fixed · <span className={report.regressed ? "text-destructive" : undefined}>{report.regressed} regressed</span>
        </h2>
        {id && <a className="rounded-sm text-action-ink hover:underline focus-ring" href={at("experiments", "all", id)}>Saved in project</a>}
      </div>
      {sources.baseline === sources.candidate && <p role="alert" className="font-medium text-warning">
        Both files have identical contents. Check that you selected two separate runs.
      </p>}
      <p>{nextStep}</p>
      <p className="text-xs text-muted-foreground">{id ? "Saved " + new Date(createdAt!).toLocaleString("en") :
        review.simulated ? "Simulated comparisons stay temporary." : save ?
          "Saving keeps the policy, results, affected case IDs and file fingerprints in this project. Prompts and answers stay out of the report." :
          "Temporary comparison. Export this review before leaving. Open a project before comparing to save a report."}</p>
      {previous && <p className="text-xs">Compared with the saved report · Baseline {sources.baseline === previous.sources.baseline ? "unchanged" : "changed"}
        {" · Candidate "}{sources.candidate === previous.sources.candidate ? "unchanged" : "changed"}
        {" · Policy "}{review.policyToml === previous.policyToml ? "unchanged" : "changed"}</p>}
    </div>
    <Findings report={report} />
    <LocalCases cases={review.cases} />
    <details className="grid min-w-0 gap-2 text-xs">
      <summary className="w-fit cursor-pointer rounded-sm font-medium focus-ring">Reproduce in CLI · Yoomi {review.version}</summary>
      <div className="mt-3 grid gap-2">
        <p>Supply the same files as baseline.jsonl and candidate.jsonl. The command includes the applied rules.</p>
        <div className="flex items-start gap-2"><code className="min-w-0 flex-1 rounded-md bg-muted px-3 py-2">{command}</code>
          <CopyButton value={command} label="Copy CLI command" /></div>
        <p className="text-muted-foreground">Baseline SHA-256 · {sources.baseline}<br />Candidate SHA-256 · {sources.candidate}</p>
      </div>
    </details>
  </>
}

type Props = { project: string | null; reviewId?: string }

export default function VersionReviewPage({ project, reviewId }: Props) {
  const saved = useCall<Review>(project && reviewId ? "version_review" : null, { project, id: reviewId })
  const action = useAction()
  // Keep file contents only while the local editor is mounted. Saving rechecks
  // the same input bytes and policy against the stamp from the preview.
  const [preview, setPreview] = useState<{ input: VersionInput; review: Review }>()
  const [retry, setRetry] = useState(false)
  const active = useRef(true)
  useEffect(() => { active.current = true; return () => { active.current = false } }, [])
  const review = preview?.review ?? (retry ? undefined : saved.data)
  const editor = !reviewId || retry

  function compare(input: VersionInput) {
    void action.run(async () => {
      const result = await call<Review>("compare_versions", { ...input, project })
      if (active.current) { setPreview({ input, review: result }); window.scrollTo(0, 0) }
    })
  }
  function save() {
    if (!preview?.review.stamp || !project) return
    void action.run(async () => {
      const result = await call<Review>("compare_versions", { ...preview.input, project, save_stamp: preview.review.stamp })
      if (active.current && result.id) {
        setPreview(undefined); setRetry(false)
        if (result.id === reviewId) saved.reload()
        else go("experiments", "versions", result.id)
      }
    })
  }
  return <div className="@container mx-auto grid w-full min-w-0 max-w-5xl grid-cols-1 gap-5 text-xm [overflow-wrap:anywhere]">
    {reviewId && <div className="flex flex-wrap items-center justify-between gap-2">
      <a className="rounded-sm text-action-ink hover:underline focus-ring" href={at("experiments")}>All experiments</a>
      {retry && <Button size="sm" variant="secondary" disabled={action.going}
        onClick={() => { action.clear(); setRetry(false); setPreview(undefined) }}><FileCheck2 />Back to saved report</Button>}
    </div>}
    {editor && <div hidden={!!review}>
      <div className="grid min-w-0 gap-5" onChange={action.clear}>
        <PageHeader title="Compare versions" description="Check two recorded JSONL files with the same rules as Yoomi CLI. No model calls or training." />
        <VersionInputs busy={action.going} submit={compare} initialWorkspace={saved.data?.workspace} initialPolicy={saved.data?.policyToml} />
      </div>
    </div>}
    {!editor && !project ? <p>Open the original project to view this report.</p> :
      saved.problem ? <ProblemNote problem={saved.problem}><Button size="sm" onClick={saved.reload}>Retry</Button></ProblemNote> :
        !editor && !review && <p role="status">Loading report…</p>}
    <ProblemNote problem={action.problem} />
    {review && <Results review={review} busy={action.going} previous={preview && saved.data}
      save={preview && project && !review.simulated ? save : undefined} edit={() => {
        action.clear()
        if (review.id) setRetry(true)
        setPreview(undefined)
        window.scrollTo(0, 0)
      }} />}
  </div>
}
