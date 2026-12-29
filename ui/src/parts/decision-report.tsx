import { useState } from "react"
import { Download } from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { Limits, SuiteResult } from "@/parts/agent-scorecard"
import { ProblemNote } from "@/parts/state"
import { ComparisonCounts, type EvidenceCounts } from "@/parts/verification-evidence"
import { EfficiencySummary } from "@/parts/suite-result"

const states = { incomplete: "Incomplete evidence", review: "Ready for human review", blocked: "Blocked" }
type Report = EvidenceCounts & Pick<SuiteResult, "efficiency" | "goal" | "cases" | "fixed" | "regressed" | "excluded"> &
  { status: keyof typeof states; markdown: string; reasons: string[] }
type Props = { project: string; before: string; after: string; plan_id?: string; stamp: string } & Limits

function download(markdown: string) {
  const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown;charset=utf-8" }))
  const link = document.createElement("a")
  link.href = url
  link.download = "loopomi-review.md"
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}

function RegressionCommands({ args }: { args: Props }) {
  const [local, setLocal] = useState(false)
  const limits = [
    args.require_checks && "--require-checks",
    args.deadline_ms != null && "--deadline-ms " + args.deadline_ms,
    args.budget_usd != null && "--budget-usd " + args.budget_usd,
  ].filter(Boolean)
  // Only the local command includes project identifiers. Each argument is
  // one literal POSIX shell word, including version names starting with '-'.
  const quote = (value: string) => "'" + value.replaceAll("'", "'\\''") + "'"
  const command = (local ? [
    "loopomi regression --project .", "--baseline=" + quote(args.before), "--candidate=" + quote(args.after),
    args.plan_id && "--plan-id=" + quote(args.plan_id), "--stamp=" + quote(args.stamp), ...limits,
  ] : [
    "loopomi regression --baseline baseline.jsonl --candidate candidate.jsonl",
    ...limits, "--markdown review.md --junit junit.xml --json > report.json",
  ]).filter(Boolean).join(" ")
  return <details className="min-w-0" onToggle={e => { if (!e.currentTarget.open) setLocal(false) }}>
    <summary className="w-fit cursor-pointer font-medium focus-ring">CLI &amp; CI</summary>
    <div className="mt-2 grid min-w-0 gap-2">
      <p className="text-muted-foreground">{local
        ? "Run in the project folder with a POSIX shell. This command includes local version names and checks the exact snapshot."
        : "Supply two JSONL files with matching IDs, inputs and reference answers. This template uses the applied scoring rules. Project plans and recorded attempts stay local."}</p>
      <pre aria-label="Regression command" tabIndex={0} className="min-w-0 whitespace-pre-wrap rounded-md bg-muted p-3 text-xs [overflow-wrap:anywhere]">{command}</pre>
      <div className="flex flex-wrap items-center gap-2">
        <Button variant="outline" size="sm" onClick={() => setLocal(!local)}>{local ? "Show CI template" : "Show local command"}</Button>
        <CopyButton value={command} label="Copy regression command" />
      </div>
      <p className="text-xs text-muted-foreground">Install the Loopomi CLI separately. Only exit code 0 passes. This command never runs the agent.</p>
    </div>
  </details>
}

export function DecisionReport({ args, disabled }: { args: Props; disabled: boolean }) {
  const [open, show] = useState(false)
  const { data, problem } = useCall<Report>(open ? "decision_report" : null, args)
  return <>
    <Button size="sm" variant="outline" disabled={disabled} onClick={() => show(true)}>Review report</Button>
    <Dialog open={open} onOpenChange={show}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>Change review</DialogTitle>
          <DialogDescription>Local snapshot of the comparison and applied rules. The export excludes task text, answers, identifiers and notes.</DialogDescription>
        </DialogHeader>
        <ProblemNote problem={problem} />
        {!data && !problem && <p role="status" className="text-xm">Checking the evidence…</p>}
        {data && <>
          <section className="grid min-w-0 gap-3 text-xm">
            <h3 className={data.status === "blocked" ? "font-medium text-destructive" : "font-medium"}>{states[data.status]}</h3>
            {data.efficiency && <>
              <EfficiencySummary result={data} />
              <p className="text-xs font-medium">Selected attempt</p>
            </>}
            <dl className="grid grid-cols-4 gap-2 border-y border-border py-3 tabular-nums">
              {[["Matched", data.cases], ["Fixed", data.fixed], ["Regressed", data.regressed], ["Excluded", data.excluded]].map(([k, v]) =>
                <div key={k}><dt className="text-xs text-muted-foreground">{k}</dt><dd className="mt-1 text-base font-medium">{v}</dd></div>)}
            </dl>
            <ComparisonCounts result={data} />
            <ul className="grid list-disc gap-2 pl-4 marker:text-muted-foreground">{data.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
            <RegressionCommands args={args} />
            <details className="min-w-0"><summary className="w-fit cursor-pointer font-medium">Preview Markdown</summary>
              <pre aria-label="Markdown preview" className="mt-2 max-h-60 overflow-auto rounded-md bg-muted p-3 text-xs" tabIndex={0}>{data.markdown}</pre>
            </details>
          </section>
          <DialogFooter>
            <Button variant="ghost" onClick={() => show(false)}>Done</Button>
            <CopyButton value={data.markdown} label="Copy Markdown" />
            <Button onClick={() => download(data.markdown)}><Download />Save Markdown</Button>
          </DialogFooter>
        </>}
      </DialogContent>
    </Dialog>
  </>
}
