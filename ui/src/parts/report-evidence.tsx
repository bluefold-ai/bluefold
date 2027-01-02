import { Switch } from "@/components/ui/switch"
import { count } from "@/lib/words"
import { at } from "@/route"

export type ReportRecord = {
  id: string; version: string; mode: "training" | "replay" | "routing"; taskId?: string; createdAt: string; sourceDigest: string
  validation: "unverified" | "reused" | "not_run"; reused: number; checked: number; development: number; budget: number
}

export type Evidence = { record?: ReportRecord; saveWarning?: string; stale?: string; sourceMatches?: boolean }

const titles = { review: "Ready for review", blocked: "Change blocked", needs_validation: "Needs validation", keep_baseline: "Keep the baseline" }
export type Decision = keyof typeof titles

export function decisionTitle({ decision, record, stale }: Evidence & { decision: Decision }) {
  if (stale) return "Historical result"
  return decision === "needs_validation" && record?.validation === "reused" ? "Needs fresh validation" : titles[decision]
}

export function SaveReport({ checked, onChange }: { checked: boolean; onChange: (value: boolean) => void }) {
  return <div className="grid gap-1.5 border-t pt-3">
    <label className="flex items-center justify-between gap-3 font-medium">
      Save report in project
      <Switch checked={checked} onCheckedChange={onChange} />
    </label>
    <p className="text-xs text-muted-foreground">{checked
      ? "Keep results, settings, case IDs and input fingerprints in this project. Yoomi checks for reuse across saved runs."
      : "Skip the project record and reuse check."}</p>
  </div>
}

const sources = { replay: "Recorded predictions", routing: "Recorded routing", training: "Model training" }

export function ReportEvidence({ report, mode, example }: {
  report: Evidence & { validation: object | null; decision: Decision }; mode: ReportRecord["mode"]; example: boolean
}) {
  const { record, saveWarning, stale, decision, validation: checked } = report
  const reused = record?.validation === "reused"
  return <section aria-label="Report evidence" className="grid gap-1.5 text-xs">
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 font-medium">
      <p>{sources[mode]} · {example ? "Example data" : reused ? <span className="text-warning">Previously seen inputs</span> :
        checked ? "Source unverified" : "Development only"}</p>
      {record ? <a className="rounded-sm text-action-ink hover:underline focus-ring" href={at("experiments", "all", record.id)}>Saved in project</a>
        : <span className="text-muted-foreground">{mode === "training" ? "Recent training runs only" : "Temporary report"}</span>}
    </div>
    {saveWarning && <p role="alert" className="text-warning">{saveWarning}</p>}
    {stale && <p role="alert" className="text-warning">{stale} Original decision · {titles[decision]}</p>}
    {!example && checked && <p className="text-muted-foreground">
      {record && reused ? record.reused + " of " + count(record.checked, "validation input") + " already appeared in this project. Test on new cases before adopting the change."
        : "Imported cases cannot establish independent acceptance. Check the change on new tasks from a separate source."}
    </p>}
    {record && <details className="text-muted-foreground">
      <summary className="cursor-pointer rounded-sm focus-ring">Completed {new Date(record.createdAt).toLocaleString("en")} · {count(record.development, "development case")} · {count(record.checked, "validation case")}</summary>
      <p className="mt-1">Yoomi {record.version} · Report ID · {record.id}</p>
      <p>Source JSON fingerprint · {record.sourceDigest}</p>
    </details>}
  </section>
}
