import { useState } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Field, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ProblemNote } from "@/parts/state"

type Group = { title: string; cases: string[]; nextCheck: string; source?: string; target?: string; support?: number; controls?: number }
type Trial = { correct: number; lost: string[]; accepted: boolean; rule: { source: string; target: string; kind: string; term: string; support: number } }
type Score = { total: number; correct: number; fixed: string[]; regressed: string[]; failed: string[] }
type Report = { decision: "keep_baseline" | "blocked" | "validate" | "live_check"; before: number; development: Score; validation: Score | null; history: Trial[]; stop: string }
type Result = Report | { decision: "unsupported"; reason: string }

const decisions = {
  keep_baseline: "Keep the baseline",
  blocked: "Candidate blocked",
  validate: "Test on separate inputs",
  live_check: "Ready for a live check",
}

function save(result: Result) {
  const a = document.createElement("a")
  a.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }))
  a.download = "yoomi-improvement.json"
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 30000)
}

export function LabelImprovement({ project, initial, versions, close }: {
  project: string; initial: string; versions: string[]; close: () => void
}) {
  const [baseline, setBaseline] = useState(initial)
  const [validation, setValidation] = useState("")
  const [goal, setGoal] = useState("100")
  const [trials, setTrials] = useState("8")
  const [result, setResult] = useState<Result>()
  const act = useAction()
  const diagnosis = useCall<{ cases: number; groups: Group[]; stamp: string }>("agent_failure_analysis", { project, version: baseline })
  const data = diagnosis.data
  const failed = data?.groups.reduce((n, g) => n + g.cases.length, 0)
  const valid = Number.isInteger(+trials) && +trials >= 1 && +trials <= 32 && +goal > 0 && +goal <= 100
  const reset = () => { act.clear(); setResult(undefined) }
  return <Dialog open onOpenChange={open => { if (!open && !act.going) close() }}>
    <DialogContent className="sm:max-w-2xl" showCloseButton={!act.going}>
      <DialogHeader>
        <DialogTitle>Auto improve</DialogTitle>
        <DialogDescription>Test label corrections on saved answers. Experiments run locally and leave your agent unchanged. Use the Python runner to verify live responses and speed.</DialogDescription>
      </DialogHeader>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field><FieldLabel htmlFor="auto-source">Saved version</FieldLabel>
          <Select disabled={act.going} value={baseline} onValueChange={v => { reset(); setBaseline(v); setValidation("") }}>
            <SelectTrigger id="auto-source"><SelectValue /></SelectTrigger>
            <SelectContent>{versions.map(v => <SelectItem key={v} value={v}>{v}</SelectItem>)}</SelectContent>
          </Select>
        </Field>
        <Field><FieldLabel htmlFor="auto-validation">Independent version</FieldLabel>
          <Select disabled={act.going} value={validation ? "v" + validation : "none"} onValueChange={v => { reset(); setValidation(v === "none" ? "" : v.slice(1)) }}>
            <SelectTrigger id="auto-validation"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="none">Skip validation</SelectItem>
              {versions.filter(v => v !== baseline).map(v => <SelectItem key={v} value={"v" + v}>{v}</SelectItem>)}
            </SelectContent>
          </Select>
        </Field>
        <Field><FieldLabel htmlFor="auto-goal">Target accuracy (%)</FieldLabel><Input disabled={act.going} id="auto-goal" type="number" step="any" min="0" max="100" value={goal} onChange={e => { reset(); setGoal(e.target.value) }} /></Field>
        <Field><FieldLabel htmlFor="auto-trials">Trial budget (1–32)</FieldLabel><Input disabled={act.going} id="auto-trials" type="number" min="1" max="32" value={trials} onChange={e => { reset(); setTrials(e.target.value) }} /></Field>
      </div>
      <ProblemNote problem={diagnosis.problem ?? act.problem} />
      {data && <section className="grid gap-2 text-sm [overflow-wrap:anywhere]">
        <h3 className="font-medium">Failure analysis · {failed} of {data.cases} cases need attention</h3>
        <div className="max-h-44 overflow-y-auto divide-y divide-border">
          {data.groups.map((group, i) => <details key={i} className="py-2">
            <summary className="cursor-pointer">{group.source ? <><code>{group.source}</code> → <code>{group.target}</code></> : group.title} · {group.cases.length} affected</summary>
            <p className="mt-1 text-muted-foreground">{group.nextCheck}</p>
            {group.support !== undefined && <p>{group.support} passing examples for the expected label · {group.controls} controls for the original answer</p>}
            <p className="text-xs text-muted-foreground">{group.cases.join(", ")}</p>
          </details>)}
        </div>
      </section>}
      {result && (result.decision === "unsupported" ? <p role="status">{result.reason}</p> :
        <section role="status" className="grid gap-2 rounded-md border border-border p-3 text-sm [overflow-wrap:anywhere]">
          <h3 className="font-medium">{decisions[result.decision]}</h3>
          <p>Replay · {result.before} → {result.development.correct} of {result.development.total} correct · {result.history.length} trials</p>
          {result.validation && <p>Validation · {result.validation.correct} of {result.validation.total} correct · {result.validation.fixed.length} fixed · {result.validation.regressed.length} regressed</p>}
          {result.history.map(({ rule, accepted, correct, lost }, i) => <p key={i}>
            <strong>{accepted ? "Kept" : "Rejected"}</strong> · {rule.kind} “{rule.term}” · {rule.source} → {rule.target} · {correct} correct{lost.length > 0 && " · " + lost.length + " lost"}
          </p>)}
          <p className="text-xs text-muted-foreground">{result.stop === "goal" ? "Target reached on development cases." : result.stop === "budget" ? "Trial budget reached." : "No further supported changes."} The report contains case IDs, labels and input terms.</p>
        </section>)}
      <DialogFooter>
        {result && <Button variant="outline" onClick={() => save(result)}>Save report</Button>}
        <Button variant="outline" disabled={act.going} onClick={close}>Done</Button>
        <Button loading={act.going} disabled={!data || !valid} onClick={() => void act.run(async () => {
          setResult(undefined)
          setResult(await call<Result>("auto_improve_agent", { project, baseline, goal: +goal, trials: +trials, validation: validation || null, stamp: data?.stamp }))
        })}>Start improving</Button>
      </DialogFooter>
    </DialogContent>
  </Dialog>
}
