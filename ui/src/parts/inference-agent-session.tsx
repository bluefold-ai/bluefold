import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { ArrowRight, Bot, Crosshair, ScanLine } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Textarea } from "@/components/ui/textarea"
import { experimentGoal, investigationRequest, isTraining, readings, sources, suggestedGoal, type Finding, type Turn } from "@/lib/inference-agent"
import type { Evidence, Investigation } from "@/lib/inference-agent-evidence"
import type { Handoff as DraftActions } from "./inference-flow-agent"
import { Approval } from "./agent-approval"
import { AgentFields, profileName, useTaskAgent } from "./agent-switcher"
import { EditExperiment } from "./code-launch"
import { PlanWithTeam } from "./team-launch"
import { ProblemNote } from "./state"

type Props = {
  handoff?: DraftActions
  preparation: ReturnType<typeof useAction>
  data: Investigation; open: boolean; show: (open: boolean) => void; restart: () => void
  status: (label: string) => void; locate: (row: Evidence) => void; sourceId?: string
}
type Packet = { message: string; stamp: string }
type Request = ReturnType<typeof investigationRequest> & Packet
const fields = {
  hypothesis: "Working hypothesis",
  experiment: "One change to test", verification: "How to verify",
}

function scopeText(row: Evidence) {
  const m = row.metrics
  if (row.stage && "hasValidationLoss" in m) return [
    m.snapshotStep != null && "Step " + m.snapshotStep,
    m.remoteMirror && "Remote mirror", m.linkedTrial && "Linked trial",
    m.hasValidationLoss ? "Validation loss recorded" : "No validation loss",
    m.hasPracticeTotals ? "Practice scores available" : "No practice score",
    m.validationBehind && "Validation behind", m.nonFiniteMetric && "Non-finite reading",
    m.outOfMemory && "Out of memory", m.timeLimit && "Time limit reached",
  ].filter(Boolean).join(" · ")
  if ("pairedCases" in m) return [
    m.pairedCases + " of " + m.totalCases + " cases paired",
    m.baselineMatches != null && "Exact matches " + m.baselineMatches + " → " + m.candidateMatches,
    !m.comparable && !m.simulated && "Check comparability",
  ].filter(Boolean).join(" · ")
  return readings(row)
}

function measurementText(row: Evidence) {
  const m = row.metrics
  if (row.stage && typeof m.first === "number" && typeof m.last === "number" &&
    typeof m.firstStep === "number" && typeof m.lastStep === "number") {
    const format = (n: number) => n.toLocaleString("en-US", { maximumSignificantDigits: 5 })
    return [
      "Step " + m.firstStep + " · " + format(m.first) + " → Step " + m.lastStep + " · " + format(m.last),
      typeof m.best === "number" && m.bestStep != null && "Best " + format(m.best) + " at step " + m.bestStep,
    ].filter(Boolean).join(" · ")
  }
  return scopeText(row)
}

function Rows({ rows, cited, locate }: { rows: Evidence[]; cited?: number[]; locate?: Props["locate"] }) {
  return <ol className="grid min-w-0 grid-cols-1 text-xs leading-relaxed">
    {rows.map((row, i) => cited && !cited.includes(i + 1) ? null :
      <li key={i} className="flex items-start gap-2 border-b border-border/70 py-1.5">
        <span className="shrink-0 text-muted-foreground">#{i + 1}</span>
        <div className="min-w-0 flex-1">
          <strong className="font-medium">{row.label}</strong>
          <p className="text-muted-foreground tabular-nums">{locate ? measurementText(row) : readings(row)}</p>
          {typeof row.metrics.phaseSharePct === "number" && <div className="mt-1 h-1 overflow-hidden rounded-full bg-muted" aria-hidden>
            <div className="h-full rounded-full bg-action-ink" style={{ width: row.metrics.phaseSharePct + "%" }} />
          </div>}
        </div>
        {locate && (row.launch || row.node || row.token || row.stage) && <Button size="icon-xs" variant="ghost"
          aria-label={(cited ? "Locate row " : "Locate check row ") + (i + 1)}
          title={row.stage ? "Show training evidence" : "Show on the flow"} onClick={() => locate(row)}><Crosshair /></Button>}
      </li>)}
  </ol>
}

function Findings({ turn, locate, children }: { turn: Turn; locate?: Props["locate"]; children?: ReactNode }) {
  const { finding: result } = turn
  return <div className="grid min-w-0 grid-cols-1 gap-3">
    <div className="flex flex-wrap items-center gap-1.5 text-xs text-action-ink">
      <Bot className="size-4" />{turn.agent} · {turn.reviewed ? "Evidence review" : "Analysis"}
    </div>
    <p className="font-medium">{turn.question}</p>
    <div className={locate ? "grid grid-cols-1 items-start gap-5 lg:grid-cols-2" : "grid grid-cols-1 gap-3"}>
      <section className="grid min-w-0 grid-cols-1 gap-2">
        <h3 className="font-medium">What the measurements show</h3>
        <p className="whitespace-pre-line">{result.observation}</p>
        <Rows rows={turn.rows} cited={result.evidence} locate={locate} />
        {children}
      </section>
      <section className="grid min-w-0 grid-cols-1 gap-3 lg:pl-2">
        {(["hypothesis", "experiment", "verification"] as const).map(field => <div key={field}>
          <h3 className="mb-1 font-medium">{fields[field]}</h3>
          <p className="whitespace-pre-line text-muted-foreground">{result[field]}</p>
        </div>)}
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer text-action-ink focus-ring">Competing explanation and uncertainties</summary>
          <p className="mt-2 whitespace-pre-line">{result.alternative}</p>
          {!turn.check && <p className="mt-2 whitespace-pre-line">{result.reason}</p>}
        </details>
      </section>
    </div>
  </div>
}

function Handoff({ data, turn, sourceId, handoff }: Pick<Props, "data" | "sourceId" | "handoff"> & { turn: Turn }) {
  const { data: projects } = useCall<unknown[]>("projects")
  const goal = experimentGoal(data.source, turn)
  return <div className="grid gap-2 border-t pt-3">
    <div className="flex flex-wrap items-center gap-2">
      {handoff ? handoff(turn, goal) :
        <EditExperiment label="Draft code change" experiment={{ workspace: "inference", name: "Inference experiment", instruction: goal }} />}
      {!!projects?.length && <PlanWithTeam intent={{ area: isTraining(data.source) ? "training" : "inference", sourceId, goal }} />}
      <CopyButton size="icon-sm" label="Copy experiment brief" value={goal} />
    </div>
    <p className="text-xs text-muted-foreground">Opens an editable draft with cited measurements. No code has changed or jobs started.</p>
  </div>
}

export default function Session({ data, open, show, restart, status, locate, sourceId, handoff, preparation }: Props) {
  const training = isTraining(data.source)
  const [history, save] = useState<Turn[]>([])
  const [question, edit] = useState(() => suggestedGoal(data))
  const [request, setRequest] = useState<Request>()
  const [writing, compose] = useState(true)
  const task = useTaskAgent()
  const action = useAction()
  const last = history.at(-1)
  const scope = data.rows[0]
  const gate = data.rows.find(row => "passesPracticeGate" in row.metrics)
  const panel = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => { panel.current?.scrollTo(0, 0) }, [request, writing, last])
  function preview(review = false) {
    if (action.going || preparation.going) return
    const next = investigationRequest(data, review && last ? last.question : question, last)
    void action.run(async () => {
      const packet = await call<Packet>("flow_agent_preview", next.args)
      setRequest({ ...next, ...packet })
    })
  }
  function send() {
    if (!request || !task.active || action.going) return
    const agent = [task.title, profileName(task.selected), task.names.model, task.names.effort].filter(Boolean).join(" · ")
    status("Investigating…")
    void action.run(async () => {
      try {
        const finding = await task.ask<Finding>("review_flow", { ...request.args,
          stamp: request.stamp, preview: request.message, approved: true })
        // Only a known local check may be revealed. Further sharing needs a new preview.
        const check = request.checks.find(c => c.id === finding.check)
        save([...history, { agent, question: request.args.question, rows: request.rows,
          finding, check, reviewed: request.args.checked > 0 }])
        setRequest(undefined)
        compose(false)
        edit("")
        status("View investigation")
      } catch (error) {
        status("Resume investigation")
        throw error
      }
    })
  }
  const result = last && !writing && !request
  return <Dialog open={open} onOpenChange={show}>
    <DialogContent ref={panel} className={"grid-cols-1 gap-4 text-xm leading-relaxed [overflow-wrap:anywhere] sm:max-w-2xl" + (result ? " lg:max-w-5xl" : "")}>
      <DialogHeader>
        <DialogTitle>{training ? "Investigate post-training" : "Investigate inference"}</DialogTitle>
        <DialogDescription>{sources[data.source]} · {scope?.label || "No measurements"}</DialogDescription>
      </DialogHeader>
      {gate && <p className="border-l-2 border-chart-4 pl-3 text-xs">
        {gate.metrics.hasRegression ? "Some previously correct answers regressed. Keep the baseline while investigating."
          : gate.metrics.passesPracticeGate ? "This pair gained correct answers without regressions. Repeat with another seed to check stability."
            : "Keep the baseline until a complete comparison shows at least one fix and no regressions."}
      </p>}
      <ProblemNote problem={preparation.problem} />
      {history.length > (result ? 1 : 0) && <details className="min-w-0">
        <summary className="cursor-pointer text-xs text-action-ink focus-ring">Earlier analysis · {history.length - (result ? 1 : 0)}</summary>
        <div className="mt-2 grid max-h-72 gap-5 overflow-y-auto">
          {history.slice(0, result ? -1 : undefined).map((turn, i) => <Findings key={i} turn={turn} />)}
        </div>
      </details>}
      {request ? <>
        <p className="font-medium">{request.args.question}</p>
        {request.args.checked > 0 && <p className="text-xs">The first {request.args.checked} rows are new. Ask the same agent or switch to a second one to challenge {last?.agent}’s hypothesis.</p>}
        <div className="max-h-56 overflow-y-auto"><Rows rows={request.rows} /></div>
        {data.settings && <p className="text-xs text-muted-foreground">Editable settings · {readings({ label: "", metrics: data.settings })}. The agent can propose one change. Creating a draft needs your approval.</p>}
        <details className="text-xs"><summary className="cursor-pointer text-action-ink focus-ring">Exact message</summary>
          <pre className="mt-2 max-h-60 overflow-auto rounded-md bg-muted p-3 whitespace-pre-wrap [overflow-wrap:anywhere]">{request.message}</pre>
        </details>
        <AgentFields task={task} label="Investigation" disabled={action.going} />
        <Approval key={request.stamp} label="Investigation" selection={task} action="Ask agent"
          description={request.args.prior ? "Send this question, prior proposal and measurements to" : "Send this question and measurements to"}
          ready busy={action.going} send={send} back={() => { setRequest(undefined); action.clear() }} />
        {action.going && <p role="status" className="text-xs text-muted-foreground">{task.title} is analyzing the reviewed snapshot…</p>}
      </> : result ? <>
        <Findings turn={last} locate={locate}>
          {last.check && <section className="grid grid-cols-1 gap-2 border-y py-3" aria-label="Local check">
            <h3 className="flex items-center gap-2 font-medium"><ScanLine className="size-4 shrink-0 text-success" />Local check · {last.check.label}</h3>
            <p>{last.finding.reason}</p>
            <div className="max-h-44 overflow-y-auto"><Rows rows={last.check.rows} locate={locate} /></div>
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" variant="outline" loading={action.going} disabled={preparation.going} onClick={() => preview(true)}>Review with agent<ArrowRight /></Button>
              <span className="text-xs text-muted-foreground">New measurements stay local until you approve.</span>
            </div>
          </section>}
        </Findings>
        <Handoff data={data} turn={last} sourceId={sourceId} handoff={handoff} />
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="ghost" disabled={action.going} onClick={() => { compose(true); action.clear() }}>Ask a follow-up</Button>
          <Button size="sm" variant="ghost" loading={preparation.going} disabled={action.going} onClick={restart}>Investigate current selection</Button>
        </div>
      </> : <>
        {scope && <div className="border-l-2 border-action pl-3 text-xs text-muted-foreground">{scopeText(scope)}</div>}
        <div className="grid gap-1.5">
          <label htmlFor="flow-question" className="font-medium">{last ? "Follow-up on this evidence" : "What should improve?"}</label>
          <Textarea id="flow-question" aria-label="Investigation goal" value={question} maxLength={600}
            placeholder="Ask about a possible cause or a change to test" disabled={action.going} onChange={e => edit(e.target.value)} />
        </div>
        {last?.check ? <p className="text-xs text-muted-foreground">Review the new results and the previous proposal before sending your follow-up.</p> : !!data.checks.length && <div>
          <h3 className="font-medium">Your agent can choose a local check</h3>
          <ul className="mt-1 grid list-disc gap-0.5 pl-4 text-muted-foreground">
            {data.checks.map(check => <li key={check.id}>{check.label}</li>)}
          </ul>
        </div>}
        <p className="text-xs text-muted-foreground">{training
          ? "Review the snapshot before sending. It excludes raw logs, examples, model names, paths and final test results."
          : "Review the exact summary before sending. Raw traces, model names and project files stay local."} Type only what you want to share.</p>
        <div className="flex flex-wrap items-center justify-end gap-2">
          {last && <Button size="sm" variant="ghost" onClick={() => compose(false)} disabled={action.going}>Back to findings</Button>}
          {!last && <Button size="sm" variant="ghost" loading={preparation.going} onClick={restart} disabled={action.going}>Use current selection</Button>}
          <Button size="sm" loading={action.going} disabled={preparation.going || !question.trim() || !scope} onClick={() => preview()}>Review request<ArrowRight /></Button>
        </div>
      </>}
      <ProblemNote problem={action.problem} />
    </DialogContent>
  </Dialog>
}
