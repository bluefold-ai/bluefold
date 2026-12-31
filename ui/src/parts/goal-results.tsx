import { Download, Undo2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"
import { count, number } from "@/lib/words"

type Source = { similarity: number | null; ageDays: number | null; matched: string[]; reason: string }
type Evidence = {
  projects: number; accepted: number; rejected: number; neutral?: number
  agreement: number | null; trusted: boolean; reason: string
}
export type Plan = {
  cold: string[]; transfer: string[]; minProjects: number; evidence: Record<string, Evidence>
  applicability: {
    decision: "reuse" | "explore"; reason: string; recommended: string[]
    minSimilarity: number; minAgreement: number; maxAgeDays: number; sources: Source[]
  }
}
type Stage = { baseline: number; value: number; targetGap: number | null; failed: string[]; requiredFailed: string[] }
type Comparison = { metrics: Record<string, number>; fixed: string[]; regressed: string[] }
export type Report = {
  goal: { minimums: Record<string, number>; maximums: Record<string, number>; maxIncreasePct: Record<string, number> }
  baseline: Record<string, number>; validation: (Comparison & { baseline: Record<string, number> }) | null
  budget: number; selected: string | null; decision: "review" | "blocked" | "needs_validation" | "keep_baseline"
  reasons: string[]; stop: "goal" | "budget" | "exhausted"; memoryWarning?: string
  progress: { metric: string; development: Stage; validation: Stage | null }
  history: (Comparison & { name: string; accepted: boolean; reasons: string[] })[]
  plan?: Plan; fallback?: { method: string; reasons: string[]; remaining: string[] }
}

const explanations: Record<string, string> = {
  similar_projects: "Similar projects agree", insufficient_support: "Too few independent projects",
  conflicting_results: "Projects disagree", no_similar_projects: "No comparable projects",
  no_history: "No previous results", no_shared_methods: "No comparable trials", poor_track_record: "Poor track record",
  future_date: "Future date",
  eligible: "Eligible", too_old: "Too old", dissimilar: "Too different", different_protocol_or_goal: "Different protocol or goal",
  same_project: "Same project", missing_context: "Missing context", local_failure: "Failed here previously",
}

const explain = (reason: string) => explanations[reason] ?? reason.replaceAll("_", " ")
const percent = (value: number) => value.toLocaleString("en", { style: "percent", maximumFractionDigits: 2 })
const reading = (metric: string, value: number) => metric === "accuracy" ? percent(value / 100) : number(value) + (metric === "ms" ? " ms" : "")
export const measurement = (name: string, value: number) => (name === "ms" ? "" : name + " ") + reading(name, value)
export const attribute = (name: string) => name === "baselineAccuracy" ? "baseline accuracy" : name

export function Priorities({ plan, completed = false }: { plan: Plan; completed?: boolean }) {
  const { decision, reason, minSimilarity, minAgreement, maxAgeDays, sources, recommended } = plan.applicability
  return <div className="grid min-w-0 gap-2 text-xs">
    <p><strong className="font-semibold">{decision === "reuse" ? "Use past results" : "Explore in the original order"}</strong> · {explain(reason)}</p>
    <p className="text-muted-foreground">Requires {count(plan.minProjects, "project")}, {percent(minSimilarity)} similarity and {percent(minAgreement)} agreement {maxAgeDays ? "within " + count(maxAgeDays, "day") : "today"}.</p>
    {sources.length > 0 && <details>
      <summary className="cursor-pointer rounded-sm focus-ring">Project similarity · {sources.filter(source => source.reason === "eligible").length} of {sources.length} eligible</summary>
      <ol className="mt-1 max-h-44 divide-y overflow-y-auto text-muted-foreground">
        {sources.map((source, index) => <li key={index} className="py-1.5">
          <span className="font-medium text-foreground">Project {index + 1}</span>
          {source.similarity != null && " · " + percent(source.similarity) + " similar"}
          {source.ageDays != null && source.ageDays >= 0 && " · " + (source.ageDays ? count(source.ageDays, "day") + " old" : "Today")} · {explain(source.reason)}
          {!!source.matched.length && <p>Matched {source.matched.map(attribute).join(", ")}</p>}
        </li>)}
      </ol>
    </details>}
    <ol aria-label="Planned trial order" className="max-h-60 divide-y overflow-y-auto border-y tabular-nums">
      {plan.transfer.map((method, index) => {
        const row = plan.evidence[method]
        return <li key={method} className="py-2">
          <div className="flex flex-wrap justify-between gap-x-2">
            <span className="text-xm font-medium">{index + 1}. {method}</span>
            <span className={cn("self-center", recommended.includes(method) ? "text-action-ink" : "text-muted-foreground")}>
              {recommended.includes(method) ? "Recommended" : explain(row.reason)}
            </span>
          </div>
          <span className="text-muted-foreground">
            {row.accepted} for · {row.rejected} against{!!row.neutral && " · " + row.neutral + " neutral"}
            {row.agreement != null && " · " + percent(row.agreement) + " in favor"}
          </span>
        </li>
      })}
    </ol>
    {!completed && decision === "reuse" && <p className="text-muted-foreground">If a recommendation falls short, Yoomi tries other local methods before more recommendations, within budget.</p>}
  </div>
}

const titles = { review: "Ready for review", blocked: "Change blocked", needs_validation: "Needs validation", keep_baseline: "Keep the baseline" }
const stops = { goal: "Goal reached on development", budget: "Budget used", exhausted: "All methods tried" }

function limits({ minimums, maximums, maxIncreasePct }: Report["goal"], base: Record<string, number>, values: Record<string, number>) {
  return Object.keys({ ...minimums, ...maximums, ...maxIncreasePct }).filter(name => name !== "requiredFailures").map(name => [
    measurement(name, values[name]),
    Object.hasOwn(minimums, name) && "(min " + reading(name, minimums[name]) + ")",
    Object.hasOwn(maximums, name) && "(max " + reading(name, maximums[name]) + ")",
    Object.hasOwn(maxIncreasePct, name) && "(relative cap " + reading(name, base[name] * (1 + maxIncreasePct[name] / 100)) + ")",
  ].filter(Boolean).join(" ")).join(" · ")
}

function Score({ title, metric, stage, baseline, trial }: {
  title: string; metric: string; stage: Stage; baseline: Record<string, number>; trial?: Comparison
}) {
  const { metrics, fixed, regressed } = trial ?? { metrics: baseline, fixed: [], regressed: [] }
  return <div className="min-w-0 space-y-1 [overflow-wrap:anywhere]">
    <h3 className="font-medium">{title} · {metric}</h3>
    <p className="text-lg font-semibold tabular-nums"><span className="text-muted-foreground">{reading(metric, stage.baseline)} → </span>{reading(metric, stage.value)}</p>
    <p className="text-xs tabular-nums">
      {metric === "accuracy" && <>{baseline.correct}/{baseline.total} → {metrics.correct}/{metrics.total} correct · </>}
      {fixed.length} fixed · <span className={regressed.length ? "text-warning" : undefined}>{regressed.length} regressed</span>
    </p>
    {regressed.length > 0 && (regressed.length <= 4 ?
      <p className="text-xs text-warning">Regressed case IDs · {regressed.join(", ")}</p> :
      <details className="text-xs text-warning">
        <summary className="cursor-pointer rounded-sm focus-ring">Regressed case IDs</summary>
        <p className="mt-1 max-h-32 overflow-y-auto">{regressed.join(", ")}</p>
      </details>)}
    <p className="text-xs text-muted-foreground">{stage.failed.length} failed · {stage.requiredFailed.length} required failures
      {!!stage.targetGap && " · " + (metric === "accuracy" ? number(+stage.targetGap.toFixed(2)) + " points" : number(stage.targetGap)) + " from target"}</p>
    {stage.failed.length > 0 && <details className="text-xs">
      <summary className="cursor-pointer rounded-sm focus-ring">All failed case IDs</summary>
      <p className="mt-1 max-h-32 overflow-y-auto">{stage.failed.join(", ")}</p>
    </details>}
  </div>
}

function save(report: Report) {
  const link = document.createElement("a")
  link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }))
  link.download = "example" in report ? "yoomi-example-experiment.json" : "yoomi-goal-experiment.json"
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
}

export function GoalResults({ report, example, edit }: { report: Report; example: boolean; edit: () => void }) {
  const { decision, selected, history, progress, plan, fallback } = report
  const exported = example ? { ...report, example: true } : report
  return <div className="grid min-w-0 gap-5">
    <PageHeader title={titles[decision]} description={<>{example && "Example · "}{selected ? "Development choice · " + selected : "No new method selected"}. No changes applied.</>}
      actions={<>
        <Button variant="ghost" onClick={edit}><Undo2 />Edit experiment</Button>
        <CopyButton label="Copy report JSON" value={() => JSON.stringify(exported, null, 2)} />
        <Button onClick={() => save(exported)}><Download />Export report</Button>
      </>} />
    {report.memoryWarning && <p role="alert" className="text-warning">{report.memoryWarning}</p>}
    {report.reasons.length > 0 && <p className="text-warning">{report.reasons.join(" · ")}</p>}
    <div className="grid gap-4 border-y py-4 @lg:grid-cols-2">
      <Score title="Development" metric={progress.metric} stage={progress.development} baseline={report.baseline} trial={history.find(row => row.name === selected)} />
      {progress.validation && report.validation ? <div className="min-w-0 space-y-1">
        <Score title="Validation" metric={progress.metric} stage={progress.validation} baseline={report.validation.baseline} trial={report.validation} />
        <p className="text-xs text-muted-foreground">{limits(report.goal, report.validation.baseline, report.validation.metrics)}</p>
      </div> :
        <div><h3 className="font-medium">Validation skipped</h3>
          <p className="mt-1 text-muted-foreground">{decision === "needs_validation" ? "Supply independent cases before relying on this change." : "No change qualified for validation."}</p>
        </div>}
    </div>
    <div className="grid items-start gap-6 @3xl:grid-cols-[1.3fr_1fr]">
      <section className="min-w-0 space-y-3">
        <SectionHeader title="Development trials" description={history.length + " of " + report.budget + " used · " + stops[report.stop]} />
        {fallback && <p className="border-l-2 border-action pl-3">
          Yoomi stopped relying on history after <strong>{fallback.method}</strong> fell short ({fallback.reasons.join(", ")}).
          {fallback.remaining.length > 0 && <span className="block">{history.at(-1)?.name === fallback.method && report.stop === "budget" ?
            "No budget remained for further trials." : "Remaining order · " + fallback.remaining.join(" → ")}</span>}
        </p>}
        <ol aria-label="Development trials" className="divide-y border-y">
          {history.map((row, i) => <li key={row.name} className="grid min-w-0 gap-1 py-2.5">
            <div className="flex flex-wrap justify-between gap-x-2 font-medium">
              <span>{i + 1}. {row.name} · {reading(progress.metric, row.metrics[progress.metric])}</span>
              <span>{row.name === selected ? "Selected" : row.accepted ? "Accepted" : "Rejected"}</span>
            </div>
            <p className="text-xs text-muted-foreground">{row.fixed.length} fixed · {row.regressed.length} regressed
              {row.reasons.length > 0 && " · " + row.reasons.join(" · ")}</p>
            <p className="text-xs text-muted-foreground">{limits(report.goal, report.baseline, row.metrics)}</p>
          </li>)}
        </ol>
        <p className="text-xs text-muted-foreground">Export before leaving. The report includes case IDs and measurements.{progress.validation && " Use fresh validation cases after tuning."}</p>
      </section>
      {plan && <section className="min-w-0 space-y-2 rounded-lg bg-muted/40 p-4">
        <SectionHeader title={example ? "Initial plan · simulated history" : "Initial plan · local history"} description={"Original order · " + plan.cold.join(" → ")} />
        <Priorities plan={plan} completed />
      </section>}
    </div>
  </div>
}
