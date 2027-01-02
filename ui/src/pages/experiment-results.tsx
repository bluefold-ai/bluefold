import { useState } from "react"
import { ArrowRight, ChevronRight } from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { InstructionReview } from "@/parts/instruction-review"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"
import { named } from "@/parts/agent-choice"
import { ProblemNote } from "@/parts/state"
import { StatusBadge } from "@/parts/trace"
import { at } from "@/route"

type Answer = { id: string; answer: string; outcome: "pass" | "fail" | "unknown" }
const titles = { regressed: "Regressed", fixed: "Fixed", unknown: "Unverified", same: "Unchanged" }
type Row = { name: string; input: string; expected: string; control: Answer; candidate: Answer; change: keyof typeof titles }
type Experiment = {
  source: string; createdAt: string; agent: string; model: string | null; effort: string | null; version: string; baseline: string
  scope: string; canVerify: boolean; current: string; instruction: string; rows: Row[]
  controlPass: number; candidatePass: number; fixed: number; regressed: number
}

function Comparison({ row }: { row: Row }) {
  const [open, toggle] = useState(false)
  return <li className="min-w-0">
    <button type="button" aria-expanded={open} onClick={() => toggle(!open)}
      className="grid w-full min-w-0 grid-cols-(--columns) items-center gap-2 rounded-sm py-2 text-left focus-ring hover:bg-muted/70">
      <span className="flex min-w-0 items-center gap-1.5 font-medium">
        <ChevronRight className={cn("size-3.5 shrink-0 text-muted-foreground", open && "rotate-90")} />
        <span className="truncate" title={row.name}>{row.name}</span>
      </span>
      <StatusBadge task value={row.control.outcome} />
      <StatusBadge task value={row.candidate.outcome} />
      <span className={cn("text-right text-muted-foreground", row.change === "regressed" && "text-destructive", row.change === "fixed" && "text-success")}>
        {titles[row.change]}
      </span>
    </button>
    {open && <dl className="grid min-w-0 gap-3 py-2 pl-5 sm:grid-cols-2 [&_dd]:mt-1 [&_dd]:max-h-36 [&_dd]:overflow-auto [&_dd]:whitespace-pre-wrap [&_dt]:text-xs [&_dt]:text-muted-foreground">
      <div className="sm:col-span-2"><dt>Input</dt><dd>{row.input}</dd></div>
      <div className="sm:col-span-2"><dt>Expected answer</dt><dd>{row.expected}</dd></div>
      <div><dt>Control answer</dt><dd>{row.control.answer}</dd></div>
      <div><dt>Candidate answer</dt><dd>{row.candidate.answer}</dd></div>
    </dl>}
  </li>
}

export default function ExperimentResults({ project, source, id }: { project: string; source: string; id: string }) {
  const { data, problem } = useCall<Experiment>("experiment_result", { project, id })
  const [changed, setChanged] = useState(false)
  const report = data?.source === source ? data : undefined
  const rows = report ? [...report.rows].sort((a, b) => Object.keys(titles).indexOf(a.change) - Object.keys(titles).indexOf(b.change)) : []
  const visible = changed ? rows.filter(row => row.change !== "same") : rows
  const change = report ? report.candidatePass - report.controlPass : 0
  return <div className="mx-auto grid w-full min-w-0 max-w-workspace gap-5 pb-6 text-xm [overflow-wrap:anywhere]">
    <PageHeader title="Experiment results" description={report && `${report.version} · ${[report.agent, report.model, named(report).effort].filter(Boolean).join(" · ")} · ${new Date(report.createdAt).toLocaleString("en-US")}`}
      actions={<Button asChild size="sm" variant="ghost"><a href={at("cycle", "improve", source)}>Back to Improve</a></Button>} />
    <ProblemNote problem={problem} />
    {!problem && !report && <p role="status">{data ? "This experiment belongs to a different case." : "Checking saved answers…"}</p>}
    {report && <>
      <section aria-label="Paired results" className="grid min-w-0 gap-3">
        <SectionHeader title={change === 0 ? "Same number of passes" : count(Math.abs(change), change > 0 ? "more pass" : "fewer pass", change > 0 ? "more passes" : "fewer passes")}
          description={`${report.scope === "case" ? "One case" : "Full baseline"} · ${report.baseline} · Exact answer match`} />
        <dl className="grid grid-cols-2 gap-3 border-y border-border py-3 sm:grid-cols-4">
          {[["Control", report.controlPass + " / " + rows.length], ["Candidate", report.candidatePass + " / " + rows.length],
            ["Fixed", report.fixed], ["Regressed", report.regressed]].map(([label, value]) =>
            <div key={label}><dt className="text-muted-foreground">{label}</dt>
              <dd className={cn("mt-1 text-[17px] font-medium tabular-nums", label === "Regressed" && report.regressed > 0 && "text-destructive")}>{value}</dd></div>)}
        </dl>
        <p className="text-muted-foreground">Both requests used the same inputs. This text-only test measures answer quality. It cannot establish tool behavior, latency, cost or repeatability.</p>
      </section>
      <section className="grid min-w-0 gap-3">
        <SectionHeader title="Instructions" />
        <InstructionReview current={report.current} candidate={report.instruction} />
      </section>
      <section className="grid min-w-0 gap-1 [--columns:minmax(0,1fr)_4rem_4.5rem_5rem] sm:[--columns:minmax(0,1fr)_7rem_7rem_6rem]">
        <SectionHeader title={`Answers · ${visible.length}`} actions={rows.length > 1 && <Button variant="ghost" size="sm" aria-pressed={changed} onClick={() => setChanged(!changed)}>Hide unchanged</Button>} />
        <div className="grid grid-cols-(--columns) gap-2 py-1 text-xs text-muted-foreground">
          <span>Case</span><span>Control</span><span>Candidate</span><span className="text-right">Change</span>
        </div>
        <ul className="min-w-0 divide-y divide-border border-y border-border">{visible.map(row => <Comparison key={row.name} row={row} />)}</ul>
        {!visible.length && <p className="py-3 text-muted-foreground" role="status">No cases match this filter.</p>}
      </section>
      {report.canVerify ? <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="max-w-[65ch] text-muted-foreground">Compare the candidate with the original recorded answers before keeping or revising the plan.</p>
        <Button asChild><a href={at("regression", "case-" + source, report.version)}>Verify against original <ArrowRight /></a></Button>
      </div> : <p>The source plan or suite has changed. These are historical results. Run a new experiment to verify the current plan.</p>}
    </>}
  </div>
}
