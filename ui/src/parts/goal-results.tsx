import type { ReactNode } from "react"
import { Download, Undo2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"
import { count, number } from "@/lib/words"
import { explainLimit, ResearchSummary, type Research } from "@/parts/goal-research"
import { decisionTitle, ReportEvidence, type Decision, type Evidence as ReportInfo } from "@/parts/report-evidence"
import { StudySummary, TrainingCoverage, type EvaluationAudit, type Study } from "@/parts/goal-study"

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
type Comparison = { metrics: Record<string, number>; fixed: string[]; regressed: string[]; repair?: Repair }
type Repair = {
  source: string; recovered: string[]; unresolved: string[]; retained: string[]; dropped: string[]; introduced: string[]
}
export type Report = ReportInfo & {
  goal: { direction: "maximize" | "minimize"; target: number | null; minimums: Record<string, number>; maximums: Record<string, number>; maxIncreasePct: Record<string, number> }
  baseline: Record<string, number>; validation: (Comparison & { baseline: Record<string, number> }) | null
  budget: number; selected: string | null; decision: Decision
  reasons: string[]; stop: "goal" | "budget" | "exhausted"; memoryWarning?: string
  progress: { metric: string; development: Stage; validation: Stage | null }
  history: (Comparison & { name: string; accepted: boolean; reasons: string[] })[]
  training?: {
    audit?: EvaluationAudit
    dynamic: boolean; trainer: string; trainingCases: number; hasModel: boolean; exportWarning?: string; baseline: object
    trials: { name: string; config: object; generated: boolean; reason: string }[]
  }
  plan?: Plan; fallback?: { method: string; reasons: string[]; remaining: string[] }
  research?: Research
  study?: Study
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

const stops = { goal: "Goal reached on development", budget: "Budget used", exhausted: "All methods tried" }

function limits({ minimums, maximums, maxIncreasePct }: Report["goal"], base: Record<string, number>, values: Record<string, number>) {
  return Object.keys({ ...minimums, ...maximums, ...maxIncreasePct }).filter(name => name !== "requiredFailures").map(name => [
    measurement(name, values[name]),
    Object.hasOwn(minimums, name) && "(min " + reading(name, minimums[name]) + ")",
    Object.hasOwn(maximums, name) && "(max " + reading(name, maximums[name]) + ")",
    Object.hasOwn(maxIncreasePct, name) && "(relative cap " + reading(name, base[name] * (1 + maxIncreasePct[name] / 100)) + ")",
  ].filter(Boolean).join(" ")).join(" · ")
}

function RepairSummary({ repair }: { repair: Repair }) {
  const { source, recovered, unresolved, retained, dropped, introduced } = repair
  return <p className="text-xs tabular-nums">
    <span className="font-medium">Repair of {source}</span>
    {" · "}<span className={unresolved.length ? "text-warning" : undefined}>{recovered.length}/{count(recovered.length + unresolved.length, "regression")} recovered</span>
    {" · "}<span className={dropped.length ? "text-warning" : undefined}>{retained.length}/{count(retained.length + dropped.length, "fix", "fixes")} kept</span>
    {introduced.length > 0 && <span className="text-warning"> · {count(introduced.length, "new regression")}</span>}
  </p>
}

function RepairCases({ repair }: { repair: Repair }) {
  const groups = [
    ["Recovered passes", repair.recovered], ["Still failing", repair.unresolved],
    ["Fixes kept", repair.retained], ["Fixes lost", repair.dropped], ["New regressions", repair.introduced],
  ] as const
  return <details>
    <summary className="cursor-pointer rounded-sm focus-ring">Repair case IDs</summary>
    <div className="mt-1 max-h-52 space-y-1 overflow-auto">
      {groups.map(([label, ids]) => ids.length > 0 && <p key={label}><span className="font-medium">{label}</span> · {ids.join(", ")}</p>)}
    </div>
  </details>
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
    {trial && metric !== "cost" && baseline.cost != null && metrics.cost != null &&
      <p className="text-xs tabular-nums">Recorded cost · {number(baseline.cost)} → {number(metrics.cost)}</p>}
    {trial?.repair && <RepairSummary repair={trial.repair} />}
    {regressed.length > 0 && (regressed.length <= 4 ?
      <p className="text-xs text-warning">Regressed case IDs · {regressed.join(", ")}</p> :
      <details className="text-xs text-warning">
        <summary className="cursor-pointer rounded-sm focus-ring">Regressed case IDs</summary>
        <p className="mt-1 max-h-32 overflow-y-auto">{regressed.join(", ")}</p>
      </details>)}
    <p className="text-xs text-muted-foreground">{stage.failed.length} failed · {count(stage.requiredFailed.length, "required failure")}
      {!!stage.targetGap && " · " + (metric === "accuracy" ? number(+stage.targetGap.toFixed(2)) + " points" : number(stage.targetGap)) + " from target"}</p>
    {stage.failed.length > 0 && <details className="text-xs">
      <summary className="cursor-pointer rounded-sm focus-ring">All failed case IDs</summary>
      <p className="mt-1 max-h-32 overflow-y-auto">{stage.failed.join(", ")}</p>
    </details>}
  </div>
}

export function download(name: string, body: string, type = "application/json") {
  const link = document.createElement("a")
  link.href = URL.createObjectURL(new Blob([body], { type }))
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
}

export function GoalResults({ report, example, edit, modelButton }: { report: Report; example: boolean; edit?: () => void; modelButton?: ReactNode }) {
  const { decision, selected, history, progress, plan, fallback, training, study } = report
  // A candidate that stops during the pilot never gets a full score.
  const trials = study?.trials ?? history
  const best = training && !selected && history.length > 0 ? history.reduce((leader, row) => {
    const delta = row.metrics[progress.metric] - leader.metrics[progress.metric]
    return (report.goal.direction === "minimize" ? delta < 0 : delta > 0) ? row : leader
  }) : null
  const stop = report.stop === "exhausted" && study?.skipped?.length ? "No eligible candidates left" :
    training?.dynamic && report.stop === "exhausted" ? "No more candidates proposed" : stops[report.stop]
  const exported = example ? { ...report, example: true } : report
  const filename = example ? "yoomi-example-experiment.json" : "yoomi-goal-experiment.json"
  return <div className="grid min-w-0 gap-5">
    <PageHeader title={decisionTitle(report)} description={<>{example && "Example · "}{selected ? "Development choice · " + selected : "No new method selected"}. No changes applied.</>}
      actions={<>
        {edit && <Button variant="ghost" onClick={edit}><Undo2 />{training ? "Back to setup" : "Edit experiment"}</Button>}
        {modelButton}
        <CopyButton label="Copy report JSON" value={() => JSON.stringify(exported, null, 2)} />
        <Button onClick={() => download(filename, JSON.stringify(exported, null, 2))}><Download />Export report</Button>
      </>} />
    <p className="text-xs tabular-nums">
      {report.goal.direction === "maximize" ? "Maximize" : "Minimize"} {progress.metric}
      {report.goal.target != null && " · Target " + reading(progress.metric, report.goal.target)}
      {" · Trial budget "}{report.budget}
    </p>
    <ReportEvidence report={report} mode={training ? "training" : "replay"} example={example} />
    {training?.exportWarning && <p role="alert" className="text-warning">{training.exportWarning}</p>}
    {report.memoryWarning && <p role="alert" className="text-warning">{report.memoryWarning}</p>}
    {report.reasons.length > 0 && <p className="text-warning">{report.reasons.map(explainLimit).join(" · ")}</p>}
    <div className="grid gap-4 border-y py-4 @lg:grid-cols-2">
      <Score title="Development" metric={progress.metric} stage={progress.development} baseline={report.baseline}
        trial={history.find(row => row.name === selected)} />
      {progress.validation && report.validation ? <div className="min-w-0 space-y-1">
        <Score title="Validation" metric={progress.metric} stage={progress.validation} baseline={report.validation.baseline} trial={report.validation} />
        <p className="text-xs text-muted-foreground">{limits(report.goal, report.validation.baseline, report.validation.metrics)}</p>
      </div> :
        <div className="min-w-0 [overflow-wrap:anywhere]"><h3 className="font-medium">Validation skipped</h3>
          <p className="mt-1 text-muted-foreground">{decision === "needs_validation" ? "Supply independent cases before relying on this change." : "No change qualified for validation."}</p>
          {best && <div className="mt-2 space-y-1 text-xs">
            <p className="font-medium">Best trial by {progress.metric} · {best.name} · {reading(progress.metric, best.metrics[progress.metric])}</p>
            <p>{progress.metric === "accuracy" && <>{best.metrics.correct}/{best.metrics.total} correct · </>}{best.fixed.length} fixed · {best.regressed.length} regressed</p>
            <p className="text-warning">{best.reasons.map(explainLimit).join(" · ")}</p>
          </div>}
        </div>}
    </div>
    {study && <StudySummary study={study} />}
    {report.research && <ResearchSummary research={report.research} builtin={training?.trainer === "text-classifier-v1"}
      history={history} selected={selected} />}
    <div className="grid items-start gap-6 @3xl:grid-cols-[1.3fr_1fr]">
      <section className="min-w-0 space-y-3">
        <SectionHeader title="Development trials" description={trials.length + " of " + report.budget + " used · " + stop} />
        {fallback && <p className="border-l-2 border-action pl-3">
          Yoomi stopped relying on history after <strong>{fallback.method}</strong> fell short ({fallback.reasons.map(explainLimit).join(", ")}).
          {fallback.remaining.length > 0 && <span className="block">{trials.at(-1)?.name === fallback.method && report.stop === "budget" ?
            "No budget remained for further trials." : "Remaining order · " + fallback.remaining.join(" → ")}</span>}
        </p>}
        <ol aria-label="Development trials" className="divide-y border-y">
          {trials.map((trial, i) => {
            const config = training?.trials.find(t => t.name === trial.name)
            const row = history.find(t => t.name === trial.name)
            const pilot = "expanded" in trial ? trial : null
            return <li key={trial.name} className="grid min-w-0 gap-1 py-2.5 [overflow-wrap:anywhere]">
              <div className="flex flex-wrap justify-between gap-x-2 font-medium">
                <span>{i + 1}. {trial.name}{row && " · " + reading(progress.metric, row.metrics[progress.metric])}</span>
                <span>{!row ? "Stopped early" : row.name === selected ? "Selected" : row.accepted ? "Accepted" : "Rejected"}</span>
              </div>
              {pilot && <p className="text-xs text-muted-foreground">
                {pilot.checked}/{pilot.total} cases checked · {pilot.reason}
              </p>}
              {config && <div className="space-y-1 text-xs">
                {config.generated ?
                  <p><span className="font-medium text-action-ink">Generated</span> · {config.reason}</p> :
                  <p className="text-muted-foreground">Initial candidate</p>}
                {row?.repair && <>
                  <RepairSummary repair={row.repair} />
                  <RepairCases repair={row.repair} />
                </>}
                <details>
                  <summary className="cursor-pointer rounded-sm focus-ring">{row ? "Configuration and case changes" : "Configuration"}</summary>
                  <div className="mt-1 max-h-52 space-y-1 overflow-auto">
                    <pre className="whitespace-pre-wrap">{JSON.stringify(config.config, null, 2)}</pre>
                    {row && row.fixed.length > 0 && <p>Fixed case IDs · {row.fixed.join(", ")}</p>}
                    {row && row.regressed.length > 0 && <p className="text-warning">Regressed case IDs · {row.regressed.join(", ")}</p>}
                  </div>
                </details>
              </div>}
              {row && <>
                <p className="text-xs text-muted-foreground">{row.fixed.length} fixed · {row.regressed.length} regressed
                  {row.reasons.length > 0 && " · " + row.reasons.map(explainLimit).join(" · ")}</p>
                <p className="text-xs text-muted-foreground">{limits(report.goal, report.baseline, row.metrics)}</p>
              </>}
            </li>
          })}
        </ol>
        <p className="text-xs text-muted-foreground">{report.record ? "Reopen this report in Experiments." : training ? "Reopen this report under Recent training runs." : "Export before leaving."} The report includes case IDs and measurements.{progress.validation && " Use fresh validation cases after tuning."}</p>
      </section>
      <div className="grid min-w-0 gap-4">
        {training && <section className="min-w-0 space-y-2 rounded-lg bg-muted/40 p-4">
          <SectionHeader title="Model training" description={training.trainer === "text-classifier-v1" ? "Text classifier · CPU" : training.trainer} />
          <p>{count(training.trainingCases, "training case")} · Candidate generation {training.dynamic ? "on" : "off"}</p>
          {training.audit && <TrainingCoverage audit={training.audit} />}
          <details className="text-xs">
            <summary className="cursor-pointer rounded-sm focus-ring">Baseline configuration</summary>
            <pre className="max-h-44 overflow-auto whitespace-pre-wrap">{JSON.stringify(training.baseline, null, 2)}</pre>
          </details>
          <p className="text-xs text-muted-foreground">{report.stale ? "Model export is unavailable for historical results." : training.hasModel ? "The exported model may contain information learned from training data." :
            decision === "review" ? "The trainer did not export a model." : "Only models that pass validation can be exported."}</p>
        </section>}
        {plan && <section className="min-w-0 space-y-2 rounded-lg bg-muted/40 p-4">
          <SectionHeader title={example ? "Initial plan · simulated history" : "Initial plan · local history"} description={"Original order · " + plan.cold.join(" → ")} />
          <Priorities plan={study ? { ...plan, transfer: study.order } : plan} completed />
        </section>}
      </div>
    </div>
  </div>
}
