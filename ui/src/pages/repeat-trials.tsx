import { useState } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { count } from "@/lib/words"
import { readAnswers } from "@/parts/eval-files"
import { ProblemNote } from "@/parts/state"

type Reliability = {
  k: number; cases: number; eligible: number; missing: number; insufficient: number; unscored: number
  evidenceGaps: number; legacyChecks: number
  trials: number; passes: number; failures: number; unknown: number
  passAt1: number | null; passAtK: number | null; passAllK: number | null
}

const percent = (r: number | null) => r == null ? "—" : r.toLocaleString("en", { style: "percent", maximumFractionDigits: 1 })

function Results({ result: r }: { result: Reliability }) {
  const rates = [
    ["Single attempt", r.passAt1],
    [`At least one of ${r.k}`, r.passAtK],
    [`All ${r.k} attempts`, r.passAllK],
  ] as const
  return <section className="grid gap-3 border-t border-border pt-4 text-sm" aria-label="Repeatability results" aria-live="polite">
    <p>{r.eligible} of {r.cases} cases qualify. {r.trials} trials submitted.</p>
    {r.eligible > 0 && <dl className="grid gap-2">{rates.map(([label, rate]) =>
      <div key={label} className="grid grid-cols-[1fr_auto] gap-x-2 gap-y-1"><dt>{label}</dt><dd className="font-medium tabular-nums">{percent(rate)}</dd>
        {rate != null && <dd aria-hidden className="col-span-2 h-1 overflow-hidden rounded-full bg-track"><div className="h-full bg-primary" style={{width: rate * 100 + "%"}} /></dd>}
      </div>)}</dl>}
    {r.eligible < r.cases && <p className="text-xm text-muted-foreground">
      Excluded cases · {r.missing} missing, {r.insufficient} with too few trials, {r.unscored} with unverified results.
    </p>}
    {r.evidenceGaps > 0 && <p className="text-xs text-warning">
      {count(r.evidenceGaps, "case")} excluded for incomparable evidence. Keep the same check and use fresh live observations.
    </p>}
    {r.legacyChecks > 0 && <p className="text-xs text-warning">
      Rates include {count(r.legacyChecks, "case")} with grades only. The check identity could not be verified.
    </p>}
    <p className="text-xs text-muted-foreground">Each eligible case has equal weight. When more than {r.k} trials are present, the rates average over all groups of {r.k} distinct trials. No agent is run here.</p>
  </section>
}

export function RepeatTrials({ project, baseline, strict, close }: { project: string; baseline: string; strict: boolean; close: () => void }) {
  const [k, setK] = useState("3")
  const [checks, setChecks] = useState(strict)
  const [file, setFile] = useState<File | null>(null)
  const [result, setResult] = useState<Reliability>()
  const suite = useCall<{ stamp: string; inputs: { id: string }[] }>("regression_suite", { project, version: baseline })
  const example = suite.data?.inputs[0] && JSON.stringify({ id: suite.data.inputs[0].id, trial: "1", response: "..." })
  const act = useAction()
  const reset = () => { setResult(undefined); act.clear() }
  return <Dialog open onOpenChange={v => { if (!v && !act.going) close() }}>
    <DialogContent showCloseButton={!act.going}>
      <form className="grid min-w-0 gap-4" onSubmit={e => {
        e.preventDefault()
        if (!file || !suite.data || suite.problem) return
        const stamp = suite.data.stamp
        setResult(undefined)
        void act.run(async () => {
          const trials = await readAnswers(file, true)
          setResult(await call<Reliability>("trace_reliability", { project, baseline, stamp, trials, k: Number(k), require_checks: checks }))
        })
      }}>
        <DialogHeader>
          <DialogTitle>Check repeatability</DialogTitle>
          <DialogDescription className="[overflow-wrap:anywhere]">Use independent runs of one configuration. Reset the environment each time. Loopomi compares each response to the reference in {baseline} without saving your trial file.</DialogDescription>
        </DialogHeader>
        <Field>
          <FieldLabel htmlFor="trial-file">Trials file</FieldLabel>
          <FieldDescription>One JSON object per line. Give each attempt a unique trial ID within its case. If a case uses an external check, include its verdict, ID and fingerprint on every attempt.</FieldDescription>
          {example && <div className="flex min-w-0 items-center justify-between gap-2 rounded-md bg-muted p-2">
            <code className="text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{example}</code>
            <CopyButton value={example} label="Copy trial template" size="icon-xs" />
          </div>}
          <Input id="trial-file" type="file" accept=".jsonl,.ndjson" disabled={act.going} onChange={e => { reset(); setFile(e.target.files?.[0] ?? null) }} />
        </Field>
        <Field orientation="horizontal">
          <FieldLabel htmlFor="trial-k">Attempts per case</FieldLabel>
          <Input className="w-20" id="trial-k" required type="number" min={2} max={20} step={1} value={k} disabled={act.going} onChange={e => { reset(); setK(e.target.value) }} />
        </Field>
        <label className="flex items-center gap-2 text-xm"><input type="checkbox" checked={checks} disabled={act.going} onChange={e => { reset(); setChecks(e.target.checked) }} />Require an external check for each trial</label>
        <ProblemNote problem={act.problem ?? suite.problem} />
        {result && <Results result={result} />}
        <DialogFooter>
          <Button type="button" variant="ghost" disabled={act.going} onClick={close}>Close</Button>
          <Button type="submit" disabled={!file || !suite.data || !!suite.problem} loading={act.going}>Evaluate trials</Button>
        </DialogFooter>
      </form>
    </DialogContent>
  </Dialog>
}
