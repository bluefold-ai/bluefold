import { SectionHeader } from "@/components/ui/page-header"
import { count, number } from "@/lib/words"

export type EvaluationAudit = {
  trainingClasses: number | null; developmentClasses: number | null
  missingClasses: number | null; unseenClasses: number | null; minSupport: number | null
  trainingLabelMentions?: number | null; developmentLabelMentions?: number | null
  overlap: number; warnings: string[]
}

export type Study = {
  question: string; reason: string; pilotSize: number; savedPredictions: number
  replay?: boolean; workBudget?: number | null; estimatedWork?: number; order: string[]
  hypotheses: { hypothesis: string; test: string; risk?: string }[]
  trials: { name: string; checked: number; total: number; expanded: boolean; reason: string }[]
  skipped?: { name: string; reason: string }[]
  grader?: { status: string; reason: string }
  verification?: { status: string; reason: string }
  efficiency: {
    validatedImprovements: number; wallSeconds: number; cpuSeconds: number; predictions: number
    secondsPerImprovement: number | null; cpuSecondsPerImprovement: number | null
    costPerImprovement: number | null; costUnit: string | null; cost?: number | null; warning?: string
  }
}

export function TrainingCoverage({ audit }: { audit: EvaluationAudit }) {
  const { trainingClasses, missingClasses, warnings, trainingLabelMentions, developmentLabelMentions } = audit
  const covered = trainingClasses != null && missingClasses != null ? trainingClasses - missingClasses : null
  if (covered == null && !warnings.length) return null
  return <div className="space-y-1 text-xs">
    {covered != null && <p>Development cases cover <strong>{covered} of {trainingClasses}</strong> training labels.</p>}
    {warnings.map((warning, i) => <p key={i} className="text-warning">{warning}</p>)}
    <details className="text-muted-foreground">
      <summary className="cursor-pointer rounded-sm focus-ring">Data checks</summary>
      <div className="mt-1 space-y-1">
        {audit.minSupport != null && <p>Fewest development cases per label · {audit.minSupport}</p>}
        {audit.unseenClasses != null && <p>Development labels absent from training · {audit.unseenClasses}</p>}
        <p>Shared inputs after text normalization · {audit.overlap}</p>
        {trainingLabelMentions != null && developmentLabelMentions != null &&
          <p>Inputs containing their label · {trainingLabelMentions} training · {developmentLabelMentions} development</p>}
      </div>
    </details>
  </div>
}

function duration(seconds: number) {
  return seconds < 1 ? number(+(seconds * 1000).toPrecision(3)) + " ms" : number(+seconds.toFixed(2)) + " s"
}

export function StudySummary({ study }: { study: Study }) {
  const { hypotheses, skipped = [], grader, verification, efficiency: e } = study
  const early = study.trials.filter(t => !t.expanded).length
  const hasPilot = study.trials.some(t => study.pilotSize < t.total)
  return <section aria-label="Experiment plan" className="grid min-w-0 gap-3 [overflow-wrap:anywhere] @2xl:grid-cols-2">
    <div className="min-w-0 space-y-2">
      <SectionHeader title="Experiment plan" description={study.question} />
      <p className="text-xs">{study.reason}</p>
      {hypotheses.length > 0 && <details className="text-xs">
        <summary className="cursor-pointer rounded-sm focus-ring">Hypotheses and tests · {hypotheses.length}</summary>
        <ol className="mt-2 space-y-2 border-l-2 border-action pl-3">
          {hypotheses.map((idea, i) => <li key={i}>
            <p className="font-medium">{idea.hypothesis}</p>
            <p>Test · {idea.test}</p>
            {idea.risk && <p className="text-muted-foreground">Risk · {idea.risk}</p>}
          </li>)}
        </ol>
      </details>}
      {grader && <p className="text-xs">
        <span className="font-medium">Grader controls · {grader.status.replaceAll("_", " ")}</span> · {grader.reason}
      </p>}
      {verification && <p className="text-xs">
        <span className="font-medium">Regression check · {verification.status.replaceAll("_", " ")}</span> · {verification.reason}
      </p>}
      {skipped.length > 0 && <details className="text-xs">
        <summary className="cursor-pointer rounded-sm focus-ring">Skipped before trial · {skipped.length}</summary>
        <ul className="mt-1 space-y-1">{skipped.map(item => <li key={item.name}>{item.name} · {item.reason}</li>)}</ul>
      </details>}
    </div>
    <div className="min-w-0 space-y-2 text-xs tabular-nums">
      <SectionHeader title="Run efficiency" description={count(e.validatedImprovements, "validated improvement")} />
      {study.replay && <p className="text-warning">Timing covers replay only. Original model inference is excluded.</p>}
      {e.validatedImprovements > 0 && e.secondsPerImprovement != null && e.cpuSecondsPerImprovement != null &&
        <p className="font-medium">Per improvement · {duration(e.secondsPerImprovement)} elapsed · {duration(e.cpuSecondsPerImprovement)} CPU
          {e.costPerImprovement != null && e.costUnit && <> · {number(e.costPerImprovement)} {e.costUnit}</>}</p>}
      <p>Run total · {duration(e.wallSeconds)} elapsed · {duration(e.cpuSeconds)} CPU · {count(e.predictions, "prediction")}
        {e.cost != null && e.costUnit && <> · {number(e.cost)} {e.costUnit}</>}</p>
      {study.workBudget != null && study.estimatedWork != null &&
        <p>Work budget · {number(study.estimatedWork)} / {number(study.workBudget)} estimated units</p>}
      {hasPilot && <p>Pilot · {count(study.pilotSize, "case")} · {early} stopped early · {count(study.savedPredictions, "prediction")} skipped</p>}
      <p className="text-muted-foreground">CPU time covers this process only. GPU work and child processes are excluded.</p>
      {e.warning && <p className="text-warning">{e.warning}</p>}
    </div>
  </section>
}
