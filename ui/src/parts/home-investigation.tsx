import { useLayoutEffect, useState } from "react"
import { ChevronRight, History, SearchCheck } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Spinner } from "@/components/ui/spinner"
import { investigationRouting } from "@/lib/agent-routing"
import { count, moment, time } from "@/lib/words"
import { Approval } from "./agent-approval"
import { AgentSession, SessionHistory, recipientChanged, recipientName, statuses, type Session, type SessionPreview, type SessionSummary } from "./agent-session"
import { AgentFields, agentLabel, useTaskAgent } from "./agent-switcher"
import { Measurements, TrainingHighlights, sourceLink, type Source, type Evidence } from "./home-evidence"
import { ProblemNote } from "./state"

type Scope = { run: string; project?: string }
type Evaluation = {
  simulated: boolean; cases: number; passed: number; failed: number; unknown: number; calls: number; errors: number; affected: number
}
type SnapshotData = Evidence | Evaluation
type Preview = SessionPreview<SnapshotData>
type Investigation = Session & {
  simulated: boolean
  steps: { id: string; request: number; tool: string; purpose: string; summary: string; data: object }[]
  result: { verdict: "keep_baseline" | "consider_candidate" | "review" | "insufficient"; summary: string; evidence: string[]; nextStep?: string } | null
}
type Props = {
  source: Source | { source: "evaluation"; run: string; label: string }; project: string | null
  task: ReturnType<typeof useTaskAgent>; question: string; disabled: boolean
}

const verdicts = { review: "Training review", keep_baseline: "Keep the baseline", consider_candidate: "Consider the candidate", insufficient: "Insufficient evidence" }
const toolLabels: Record<string, string> = {
  quality: "Quality", performance: "Performance", ranking: "Ranking", training_signals: "Training signals",
  practice_scores: "Practice scores", case_outcomes: "Case outcomes", tool_reliability: "Tool reliability",
}

function DataDetails({ label, data }: { label: string; data: object }) {
  return <details className="min-w-0 text-xs text-muted-foreground">
    <summary className="flex w-fit cursor-pointer items-center gap-1 rounded-xs py-1 focus-ring [details[open]>&>svg]:rotate-90">
      <ChevronRight className="size-3.5" />{label}
    </summary>
    <pre className="mt-1 max-h-52 overflow-auto rounded-md bg-muted p-3 whitespace-pre-wrap">{JSON.stringify(data, null, 2)}</pre>
  </details>
}

function Snapshot({ snapshot, tools }: Pick<Preview, "snapshot" | "tools">) {
  return <div className="grid min-w-0 gap-1">
    {"calls" in snapshot ? <>
      <h3 className="font-medium">{snapshot.simulated ? "Simulated" : "Saved"} evaluation totals · {count(snapshot.cases, "case")}</h3>
      <p>{snapshot.passed} passed · {snapshot.failed} failed · {snapshot.unknown} unverified</p>
      <p>{count(snapshot.calls, "tool call")} · {count(snapshot.errors, "error")} · {count(snapshot.affected, "case")} affected</p>
      <p className="text-xs text-muted-foreground">Only aggregate counts are shared. Case names, prompts and answers stay out of the investigation.</p>
    </> : <>
      {"metrics" in snapshot ? <>
        <h3 className="font-medium">Training metrics</h3>
        <TrainingHighlights data={snapshot} />
      </> : <h3 className="font-medium">Benchmark metrics · {count(snapshot.cases, "case")} × {count(snapshot.repeats, "attempt")}</h3>}
      <Measurements data={snapshot} />
    </>}
    <DataDetails label="All shareable fields and available checks" data={{ metrics: snapshot, checks: tools }} />
  </div>
}

function Review({ scope, task, question, action, started, close }: Pick<Props, "task" | "question"> & {
  scope: Scope; action: ReturnType<typeof useAction>; started: (run: Investigation) => void; close: () => void
}) {
  const { active, selected } = task
  const args = { ...scope, question, agent: active?.agent, model: active?.model, effort: active?.effort, account: selected?.profile?.id }
  const preview = useCall<Preview>(active ? "preview_agent_run" : null, args)
  const packet = preview.data
  const training = scope.run.startsWith("training:")
  const evaluation = scope.run.startsWith("evaluation:")
  const data = evaluation ? "evaluation totals" : training ? "training metrics" : "benchmark metrics"
  const changed = packet && recipientChanged(packet.recipient, selected)
  return <>
    <div className="grid min-w-0 gap-1">
      <p dir="auto" className="max-h-28 overflow-auto text-sm leading-relaxed whitespace-pre-wrap">{question}</p>
      <AgentFields task={task} label="Investigation" disabled={action.going} />
    </div>
    {!packet && !preview.problem && (active || task.looking ? <Spinner /> : <p>Choose an agent to review what it can see.</p>)}
    {changed && <p role="alert">The recipient changed. Refresh the agent list and review this request again.</p>}
    {packet && !changed && <>
      <p className="font-medium">{recipientName(packet.recipient)}</p>
      <Snapshot {...packet} />
      <div className="grid gap-1.5 border-t pt-3">
        <h3 className="font-medium tabular-nums">Up to {packet.limits.requests} model requests · {packet.limits.tools} local checks · {time(packet.limits.seconds)}</h3>
        <p>The agent can check {new Intl.ListFormat("en").format(Object.keys(packet.tools).map(key => key.replaceAll("_", " ")))} once each and share the results in follow-up requests. Total cost is unknown.</p>
        <p className="text-xs text-muted-foreground">Read-only investigation. Chat history and attachments stay out of the investigation. No new {evaluation ? "evaluation" : training ? "training run" : "benchmark"} or project edits. The question and results are saved on this device.</p>
      </div>
    </>}
    <ProblemNote problem={preview.problem ?? action.problem}>
      <Button size="xs" variant="outline" onClick={() => { action.clear(); preview.reload() }}>Refresh preview</Button>
    </ProblemNote>
    {packet && !changed && <Approval key={packet.id} selection={task} label="Investigation" ready busy={action.going} back={close}
      description={"Send this question and " + data + " in multiple requests to"} action="Start investigation"
      send={() => action.run(async () => {
        const run = await call<Investigation>("start_agent_run", {
          ...args, ...investigationRouting(active?.routingTask, args.account), id: packet.id, stamp: packet.stamp, approved: true,
        })
        started(run)
      })} />}
  </>
}

function Progress({ run, evaluation }: { run: Investigation; evaluation: boolean }) {
  const { state, limits, requests, steps, result } = run
  const running = state === "running"
  const title = evaluation && result?.verdict === "review" ? "Evaluation review" : result ? verdicts[result.verdict] : statuses[state]
  const summary = result?.summary ?? run.reason
  return <>
    <div className="grid gap-1">
      <p dir="auto" className="max-h-28 overflow-auto text-sm whitespace-pre-wrap">{run.question}</p>
      {evaluation && run.simulated && <p className="text-xs font-medium">Simulated evaluation totals</p>}
      <p className="text-xs text-muted-foreground tabular-nums">
        {agentLabel(run.agent)}{run.model && " · " + run.model} · {moment(run.startedAt)} · {requests}/{limits.requests} model requests · {run.toolCalls}/{limits.tools} local checks
      </p>
    </div>
    <div role="status" className="grid gap-1">
      <h3 className="flex items-center gap-2 text-base font-semibold">
        {running && <Spinner />}{title}
      </h3>
      <p>{summary.startsWith(title + ". ") ? summary.slice(title.length + 2) : summary}</p>
      {result && <p className="text-xs text-muted-foreground">Verified by Yoomi against {result.evidence.join(", ")}</p>}
      {result?.nextStep && <p className="mt-1"><span className="font-medium">Suggested next step · Not run</span><br />{result.nextStep}</p>}
    </div>
    {run.corrections.map(item => <p key={item.request} className="text-xs text-warning">
      Request {item.request} · Yoomi rejected an earlier decision. {item.reason}
    </p>)}
    {steps.length > 0 && <ol aria-label="Investigation checks" className="grid min-w-0 divide-y border-y">
      {steps.map(step => <li key={step.id} className="grid min-w-0 gap-1 py-2.5">
        <h4 className="font-medium"><span className="text-muted-foreground">{step.id} · {toolLabels[step.tool] ?? step.tool} · Request {step.request} · </span><span>{step.purpose}</span></h4>
        <p>{step.summary}</p>
        <DataDetails label="View evidence" data={step.data} />
      </li>)}
    </ol>}
  </>
}

export function HomeInvestigation({ source, project, task, question, disabled }: Props) {
  const training = source.source === "training"
  const evaluation = source.source === "evaluation"
  const scope = { run: source.source === "inference" ? source.run : source.source + ":" + source.run, project: project ?? undefined }
  const hint = evaluation ? "Review case outcomes and tool errors using saved totals only." : training ?
    "Review the training signals and practice scores from this run." : "Check whether the candidate preserves correct answers and meets the benchmark goal."
  const topic = question || (training ? "What do the training signals and practice scores show?" : "Is the candidate worth using without losing correct answers?")
  const [view, show] = useState<"review" | "history" | { id: string; run?: Investigation }>()
  const start = useAction()
  // A hidden Home pane must never retain an approved preview.
  useLayoutEffect(() => () => show(undefined), [])
  const sessions = useCall<SessionSummary[]>("list_agent_sessions", scope,
    rows => (!view || view === "history") && rows?.some(row => row.state === "running") ? 1500 : undefined)
  const previous = sessions.data?.find(row => row.state === "running") ?? sessions.data?.[0]
  const running = previous?.state === "running"
  function close() {
    show(undefined)
    sessions.reload()
  }
  return <div className="flex flex-wrap items-center gap-2">
    <Button type="button" variant="outline" size="sm" disabled={disabled || start.going || running || Array.from(question).length > 1200}
      onClick={() => { start.clear(); show("review") }}><SearchCheck />Investigate</Button>
    {previous ? <Button type="button" variant="ghost" size="sm" disabled={disabled || start.going} onClick={() => show({ id: previous.id })}>
      {running ? <Spinner /> : <History />}{running ? "View investigation" : "Latest investigation"}
    </Button> : <span className="text-xs text-muted-foreground">{hint}</span>}
    {(sessions.data?.length ?? 0) > 1 && <Button type="button" variant="ghost" size="sm" disabled={disabled || start.going}
      onClick={() => { sessions.reload(); show("history") }}><History />Investigation history</Button>}
    <ProblemNote problem={sessions.problem}>
      <Button size="xs" variant="outline" onClick={sessions.reload}>Refresh history</Button>
    </ProblemNote>
    {!view && <ProblemNote problem={start.problem} />}
    <Dialog open={!!view} onOpenChange={open => { if (!open) close() }}>
      {view && <DialogContent className="grid-cols-1 gap-4 p-4 text-xm leading-5 [overflow-wrap:anywhere] sm:max-w-xl sm:p-6">
        <DialogHeader>
          <DialogTitle>{evaluation ? "Evaluation investigation" : training ? "Training investigation" : "Benchmark investigation"}</DialogTitle>
          <DialogDescription>
            {evaluation ? source.label : <>
              {source.run === "example" ? "Simulated" : "Saved"} · <a href={sourceLink(source)} className="text-action-ink underline-offset-4 hover:underline focus-ring">{source.label}</a>
            </>}
          </DialogDescription>
        </DialogHeader>
        {view === "history" ? <SessionHistory runs={sessions} open={id => show({ id })} /> : view === "review" ?
          <Review task={task} question={topic} scope={scope} close={close}
            action={start} started={run => { show(old => old === "review" ? { id: run.id, run } : old); sessions.reload() }} />
          : <AgentSession<Investigation, SnapshotData> args={{ ...scope, id: view.id }} initial={view.run} close={close} reload={sessions.reload}
              snapshot={Snapshot} deletePrompt="Delete this local question and all its checks?">
              {run => <Progress run={run} evaluation={evaluation} />}
            </AgentSession>}
      </DialogContent>}
    </Dialog>
  </div>
}

export function EvaluationInvestigation({ project, version, candidate }: { project: string; version: string; candidate: boolean }) {
  const task = useTaskAgent()
  const label = (candidate ? "Candidate" : "Baseline") + " · " + version
  return <section aria-label="Review saved evaluation" className="flex min-w-0 flex-wrap items-center gap-2 text-xs">
    <span className="font-medium [overflow-wrap:anywhere]">{label}</span>
    <HomeInvestigation project={project} task={task} source={{ source: "evaluation", run: version, label }}
      question="What do the recorded case outcomes and tool errors show?" disabled={false} />
  </section>
}
