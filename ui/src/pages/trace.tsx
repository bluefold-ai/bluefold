import { PlanWithTeam } from "@/parts/team-launch"
import { Reproduce } from "@/parts/reproduction"
import { ReportLink } from "@/parts/report-link"
import { ReadingMethod } from "@/parts/reading-source"
import { useEffect, useRef, useState } from "react"
import { ArrowLeft, ArrowRight, Bot, Check, CircleAlert, PencilLine, Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { LinkBaseline } from "@/parts/baseline-link"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import { EditPlan } from "@/parts/code-launch"
import { ChangePlan } from "@/parts/change-plan"
import { HarnessOptimization } from "@/parts/harness-patch"
import type { Comparison } from "@/parts/insights"
import { LocalChecks } from "@/parts/local-checks"
import { RefundDemo } from "@/parts/refund-demo"
import { ProblemNote } from "@/parts/state"
import { suiteGoalLabel } from "@/parts/suite-goal"
import { changeKinds, changeMetrics, elapsed, Overview, sourceName, StatusBadge, taskOutcome, tokens, type Finding, type Trace } from "@/parts/trace"
import { CheckOrigin } from "@/parts/verification-evidence"
import { AgentMap } from "@/parts/agent-map"
import { useNativeWindows } from "@/platform"
import { at, go, useRoute } from "@/route"

type Props = { project: string; trace: Trace; reload: () => void }
type Editor = Props & { close: () => void }

function Review({ project, trace, reload, close }: Editor) {
  const { data: preview, problem } = useCall<string>("trace_message", { project, id: trace.id })
  const task = useTaskAgent(trace.id)
  const { active: agent, ask } = task
  const action = useAction()
  return <>
    <DialogHeader>
      <DialogTitle>Ask an agent to investigate</DialogTitle>
      <DialogDescription>Review the message before sending. The agent can suggest a cause and cite steps. Your score stays unchanged.</DialogDescription>
    </DialogHeader>
    {preview && <pre className="max-h-52 overflow-auto rounded-lg bg-muted p-3 font-mono text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{preview}</pre>}
    <div className="grid gap-2 text-sm">
      <p className="text-xm text-muted-foreground">{agent ? (agent.local ? "Uses your local model." : "Your program or provider may send this message outside this computer and charge for usage.") : "No request is sent until you choose an agent and confirm."}</p>
      {trace.review && <p className="text-xm">A new review replaces the one on this trace.</p>}
    </div>
    <ProblemNote problem={problem ?? action.problem} />
    <DialogFooter className="flex-row flex-wrap items-center sm:justify-between">
      <AgentFields task={task} label="Review" disabled={action.going} />
      <div className="ml-auto flex flex-wrap items-center justify-end gap-2">
        <Button variant="outline" onClick={close} disabled={action.going}>Cancel</Button>
        <Button disabled={!agent || !preview || action.going} loading={action.going} onClick={() => void action.run(async () => {
          await ask("review_trace", { project, id: trace.id, revision: trace.revision, preview })
          reload(); close()
        })}>Send for review</Button>
      </div>
    </DialogFooter>
  </>
}

const destinations = { none: "Investigation only", regression: "Regression", train: "Training examples" }

function Label({ project, trace, reload, close, forRegression, forExperiment }: Editor & { forRegression?: boolean; forExperiment?: boolean }) {
  const [prompt, setPrompt] = useState(trace.prompt)
  const [expected, setExpected] = useState(trace.expected)
  const [actual, setActual] = useState(trace.actual)
  const [use, setUse] = useState<Trace["use"]>(forRegression ? "regression" : trace.use)
  const action = useAction()
  return <form className="grid gap-4" onSubmit={event => {
    event.preventDefault()
    void action.run(async () => {
      await call("label_trace", { project, id: trace.id, revision: trace.revision, prompt, expected, actual, use })
      reload(); close()
      if (forExperiment && use === "regression") go("cycle", "experiment", trace.id)
    })
  }}>
    <DialogHeader><DialogTitle>Label this task</DialogTitle>
      <DialogDescription>Enter only the text you want to keep in the project. The original log text is excluded. Missing answers stay unscored. {trace.answerOnly && "Changing the input or response clears reported measurements. Changing the input or either answer invalidates the external check."}</DialogDescription>
    </DialogHeader>
    <label className="grid gap-1.5 text-sm font-medium">Task input<Textarea maxLength={16000} required={use !== "none"} value={prompt} onChange={e => setPrompt(e.target.value)} /></label>
    <label className="grid gap-1.5 text-sm font-medium">Expected answer<Textarea maxLength={16000} required={use !== "none"} value={expected} onChange={e => setExpected(e.target.value)} /></label>
    <label className="grid gap-1.5 text-sm font-medium">Observed answer<Textarea maxLength={16000} value={actual} onChange={e => setActual(e.target.value)} /></label>
    <div className="grid gap-2 text-sm">
      <span className="font-medium">Save to</span>
      <Select value={use} onValueChange={v => setUse(v as Trace["use"])}>
        <SelectTrigger aria-label="Save to" className="w-full"><SelectValue /></SelectTrigger>
        <SelectContent>{Object.entries(destinations).map(([key, name]) => <SelectItem key={key} value={key}>{name}</SelectItem>)}</SelectContent>
      </Select>
      <p className="text-xm text-muted-foreground">{use === "regression" ? "Only compare the same task across versions. Keep these inputs out of training." : use === "train" ? "Confirm the expected answer is correct. SFT learns it directly. DPO also uses the observed answer as the rejected response." : "Score by exact match, ignoring surrounding whitespace."} {trace.review && "Saving labels clears the previous agent review."}</p>
    </div>
    <ProblemNote problem={action.problem} />
    <DialogFooter><Button variant="outline" type="button" onClick={close}>Cancel</Button><Button type="submit" loading={action.going} disabled={use !== "none" && (!prompt.trim() || !expected.trim())}>Save labels</Button></DialogFooter>
  </form>
}

function Findings({ trace, selected, jump }: { trace: Trace; selected?: Finding; jump: (index: number) => void }) {
  const review = trace.review
  return <div className="grid min-w-0 content-start gap-5 text-xm">
    <div className="grid min-w-0 gap-2.5">
      <h2 className="flex min-h-7 items-center gap-2 text-section font-semibold">{trace.findings.length ? <CircleAlert className="size-4 text-warning" /> : <Check className="size-4 text-muted-foreground" />}Local checks</h2>
      <LocalChecks trace={trace} selected={selected} jump={jump} />
    </div>
    {review && <div className="grid gap-2.5 border-t border-border pt-4 [overflow-wrap:anywhere]">
      <h3 className="flex items-center gap-2 text-sm font-medium"><Bot className="size-4" />Review · {review.agent}{review.model && " · " + review.model}</h3>
      {Object.entries({ Finding: review.finding, Hypothesis: review.hypothesis, "Next check": review.nextCheck }).map(([name, text]) => <div key={name}><div className="text-xs text-muted-foreground">{name}</div><span>{text}</span></div>)}
      <div className="flex flex-wrap gap-1.5">{review.evidence.map(i => <Button key={i} variant="secondary" size="xs" onClick={() => jump(i - 1)}>Step {i}</Button>)}</div>
    </div>}
  </div>
}

export function TracePage({ project, id, comparison, onChange, research }: { research: import("@/parts/assistance").ResearchAction; project: string; id: string; comparison?: Comparison; onChange: () => void }) {
  const windows = useNativeWindows()
  const { data: trace, problem, reload } = useCall<Trace>("trace", { project, id })
  const [dialog, setDialog] = useState<"label" | "agent" | "remove" | "plan" | "regression" | "link" | null>(null)
  const [, , intent, target, step] = useRoute()
  const code = intent === "finding" ? target : undefined
  const linked = trace?.findings.find(f => f.code === code)
  const requested = Number(intent === "harness" || intent === "step" ? target : step) - 1
  const fromDiagnosis = intent === "step" && trace && !trace.answerOnly && step === String(trace.revision)
    && Number.isInteger(requested) && requested >= 0 && requested < trace.events.length
  const matched = intent === "harness" ? trace?.harnessDiagnostics?.findings.filter(f => f.steps.includes(requested)) : null
  const evidence = fromDiagnosis || matched?.length || linked?.steps.includes(requested) ? requested : linked?.steps[0]
  useEffect(() => {
    if (!trace) return
    if (intent === "plan") setDialog(current => current ?? "plan")
    if (intent === "experiment" && !windows && trace.use === "none") setDialog(current => current ?? "regression")
    if (intent === "review" && !windows) setDialog(current => current ?? "agent")
  }, [trace?.id, intent, windows])
  const [focus, setFocus] = useState<{ index: number }>()
  const timeline = useRef<HTMLDivElement>(null)
  useEffect(() => {
    setFocus(evidence == null ? undefined : { index: evidence })
  }, [code, evidence])
  const action = useAction()
  if (!trace) return <div className="grid gap-4"><a className="text-sm underline" href={at("eval")}>Back to monitor</a><ProblemNote problem={problem} /></div>
  const close = () => {
    setDialog(null)
    action.clear()
    if (intent === "plan" || intent === "review" || intent === "experiment") location.replace(at("eval", id))
  }
  const selected = code ? linked : (fromDiagnosis && trace.findings.find(f => f.steps.includes(requested))) || trace.findings[0]
  const total = tokens(trace)
  const metric = code === "token_outlier" && total != null ? total.toLocaleString("en") + " tokens"
    : code === "duration_outlier" && trace.durationMs != null ? elapsed(trace.durationMs) : null
  const reference = comparison?.id === id && comparison.revision === trace.revision && comparison.code === code ? comparison : null
  const training = trace.changeKind === "finetune" || trace.changeKind === "data"
  const demo = trace.example && trace.name === "RF-018" && trace.version === "1.7" && trace.use === "regression" && !trace.changeKind
  const editor = { project, trace, reload: () => { reload(); onChange() }, close }
  return <div className="@container grid min-w-0 gap-4.5">
    <div className="flex min-w-0 flex-wrap items-center gap-1 border-b bg-background pb-2">
      <Button variant="ghost" size="sm" className="mr-auto" asChild><a href={at("eval")}><ArrowLeft />Back to monitor</a></Button>
      <Button variant="ghost" size="sm" onClick={() => document.getElementById("task-evidence")?.scrollIntoView({block: "start"})}>Jump to evidence</Button>
      {!trace.experimentStale && <PlanWithTeam intent={{ area: "agent", sourceId: "trace:" + trace.id,
        snapshot: { title: "Agent trace", readings: [
          { label: "Steps", value: String(trace.steps) },
          { label: "Tool errors", value: String(trace.toolErrors) },
          ...(total != null ? [{ label: "Tokens", value: total.toLocaleString("en-US") }] : []),
          ...(trace.durationMs != null ? [{ label: "Duration", value: elapsed(trace.durationMs) }] : []),
        ] },
        goal: (trace.toolErrors ? "Reproduce the tool errors without repeating external side effects. "
          : taskOutcome(trace) === "fail" ? "Reproduce the failing case and isolate the earliest incorrect step. "
          : "Turn the observed behavior into a repeatable check. ") +
          "Test one change against the same cases and protect previous passes." }} />}
      <Button variant="outline" size="sm" asChild><a href={at("cycle", "diagnose", trace.id)}>Diagnose case<ArrowRight /></a></Button>
    </div>
    <PageHeader title={trace.name} inlineDescription
      description={<span className="flex min-w-0 flex-wrap items-center gap-x-3.5 gap-y-1 [overflow-wrap:anywhere]">
        <span className="inline-flex items-center gap-2 text-xm">Task <StatusBadge value={taskOutcome(trace)} task /></span>
        <span>{sourceName[trace.source]} · {trace.version} · {new Date(trace.createdAt).toLocaleString("en-US")}{trace.example && " · Example"}</span>
      </span>}
      actions={<>
        {trace.use === "regression" && <Reproduce key={intent === "retest" ? trace.id + target : trace.id} project={project} trace={trace}
          savedTest={intent === "retest" ? target : undefined} initialPage={intent === "retest" ? "Run history" : undefined} />}
        {!windows && <Button variant="ghost" onClick={() => setDialog("agent")}><Bot />Agent review</Button>}
        {!trace.workflowId && <Button variant={trace.use === "none" ? "default" : "ghost"} onClick={() => setDialog("label")}><PencilLine />{trace.use === "none" ? "Label task" : "Edit labels"}</Button>}
        <Button variant="ghost" className="text-muted-foreground" aria-label="Delete trace" title="Delete trace" size="icon-sm" onClick={() => setDialog("remove")}><Trash2 /></Button>
      </>} />
    <ProblemNote problem={problem} />
    <div className="grid min-w-0 gap-2">
      {demo && <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-section font-medium">
        <span>{trace.actual === "settled" && trace.expected === "unknown"
          ? "The agent confirmed a refund without a receipt. Test a safer rule on all eight cases."
          : "Compare a new refund rule across eight sample cases."}</span>
        <RefundDemo project={project} trace={trace} />
      </div>}
      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2">
        <Overview trace={trace} highlight={code} />
        <CheckOrigin trace={trace} />
        {trace.verdict && <span className="text-xm">External check · {trace.verdict === "unknown" ? "unverified" : trace.verdict}</span>}
      </div>
    </div>
    {code && !linked && <p className="text-xm text-muted-foreground">
      {reference ? <><strong className="font-medium text-foreground">{reference.detail}</strong> {reference.nextCheck} Back to </> : metric ? <>Run total · <strong className="font-medium text-foreground">{metric}</strong>. Compare this run with the median for similar traces in </> : "This check no longer applies. Return to "}
      <a className="underline underline-offset-2 focus-ring" href={at("eval")}>Monitor</a>.
    </p>}
    <div className={trace.answerOnly ? "grid border-t border-border pt-4" : "grid items-start gap-6 border-t border-border pt-4 @min-[52rem]:grid-cols-[minmax(0,1fr)_13.75rem]"}>
      {!trace.answerOnly && <div ref={timeline} className="min-w-0"><AgentMap trace={trace} focus={focus} /></div>}
      <div className="grid min-w-0 content-start justify-items-start gap-2">
        {intent === "step" && <p className="text-xm">
          {!fromDiagnosis && "This step or case revision is no longer available. "}
          <a className="underline underline-offset-2 focus-ring" href={at("cycle", "diagnose", id)}>Back to diagnostics</a>
        </p>}
        {matched?.length ? <div className="grid gap-1.5 text-xm">
          {matched.map(item => <div key={item.code}>
            <h3 className="font-medium">{item.title}</h3>
            <p className="text-muted-foreground">{item.detail}</p>
          </div>)}
          <a className="w-fit underline underline-offset-2 focus-ring" href={at("cycle", "diagnose", id)}>Back to diagnostics</a>
        </div> : <Findings trace={trace} selected={selected} jump={index => {
          setFocus({ index })
          timeline.current?.scrollIntoView({ block: "nearest" })
        }} />}
        {taskOutcome(trace) === "fail" && <Button size="sm" variant="outline" onClick={() => research({
          back: at("eval", id), caseId: id, linkCase: true, keywords: "",
          question: trace.toolErrors ? "How can we recover from tool failures without losing successful tasks?" : "How can we fix this failure without regressing on previously passing cases?",
        })}>Research this failure</Button>}
        {!trace.changeKind && <Button variant={demo || trace.use === "none" ? "outline" : "default"} className={taskOutcome(trace) !== "fail" && (demo || trace.use === "none") ? "-ml-2.5" : undefined} size="sm" onClick={() => setDialog("plan")}>Plan a change</Button>}
        {!matched?.length && !!trace.harnessDiagnostics?.findings.length &&
          <Button variant="link" size="sm" className="text-action-ink no-underline hover:underline" asChild><a href={at("cycle", "diagnose", id)}>Harness diagnostics<ArrowRight /></a></Button>}
        {!windows && !trace.changeHarness && trace.use === "regression" && (!trace.changeKind || trace.changeKind === "prompt") &&
          <Button variant="link" size="sm" className="text-action-ink no-underline hover:underline" asChild><a href={at("cycle", "experiment", trace.id, selected?.code ?? "")}>Prompt experiment</a></Button>}
      </div>
    </div>
    {trace.notes.length > 0 && <ul className="text-xs text-muted-foreground [overflow-wrap:anywhere]">{trace.notes.map(n => <li key={n}>{n}</li>)}</ul>}
    {trace.changeKind && <section className="grid min-w-0 gap-2 border-t border-border pt-4">
      <SectionHeader title={`Planned change · ${changeKinds[trace.changeKind]}`} actions={<>
        <Button variant="ghost" size="sm" onClick={() => setDialog("plan")}>Edit change</Button>
        <EditPlan trace={trace} />
        {training && !windows && <Button asChild variant="outline" size="sm"><a href={at("new")}>Open Train<ArrowRight /></a></Button>}
        {trace.use === "regression" && <Button asChild size="sm"><a href={at("regression", "case-" + trace.id)}>Verify change<ArrowRight /></a></Button>}
        {trace.use === "none" && <Button variant="outline" size="sm" onClick={() => setDialog("regression")}>Label for regression</Button>}
      </>} />
      <p className="max-h-44 overflow-auto text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{trace.changeNote}</p>
      <p className="text-xm whitespace-pre-wrap [overflow-wrap:anywhere]"><span className="font-medium">{changeMetrics[trace.changeMetric ?? "correctness"]}</span>{trace.changeTarget && <> · <span>{trace.changeTarget}</span></>}</p>
      {trace.changeThreshold != null && <p className="text-xm">Suite goal · {suiteGoalLabel(trace.changeMetric ?? "correctness", trace.changeThreshold)}</p>}
      {trace.changeReportId && <ReportLink id={trace.changeReportId} />}
      {trace.changeReading && <ReadingMethod source={trace.changeReading} />}
      {trace.changePaper && <p className="text-xm text-muted-foreground [overflow-wrap:anywhere]">arXiv {trace.changePaper.id} · <span>{trace.changePaper.title}</span></p>}
      {trace.changeKind === "rl" && <p className="text-xm text-muted-foreground">Run reinforcement learning outside Yoomi and import the results.</p>}
      {training && windows && <p className="text-xm text-muted-foreground">Use WSL 2 for training.</p>}
      <p className="text-xm text-muted-foreground">{trace.use === "regression" ? "Apply the change in your agent, then compare the same case across versions."
        : trace.use === "train" ? "Keep training inputs out of regression. Verify your change on a separate case."
        : "Save the task input and expected answer to Regression to compare versions."}</p>
    </section>}
    <section id="task-evidence" className="grid gap-4 border-t border-border pt-5">
      <SectionHeader title="Task evidence" description={trace.verdict ? "The result includes the external check." : trace.expected ? "Exact match ignores outer whitespace." : undefined} actions={<>
        {!trace.example && !trace.answerOnly && !trace.workflowId && !trace.changeKind && !trace.review &&
          trace.source !== "bluefold" && trace.use !== "train" &&
          <Button variant="outline" size="sm" onClick={() => setDialog("link")}>Link to baseline</Button>}
        {trace.use === "none" ? <Badge variant="outline">Investigation only</Badge>
          : <Button asChild variant="outline" size="sm"><a href={at(trace.use === "train" ? "examples" : "regression")}>{destinations[trace.use]}<ArrowRight /></a></Button>}
      </>} />
      <dl className="grid gap-3 text-sm sm:grid-cols-2">
        {Object.entries({ "Task input": trace.prompt, "Expected answer": trace.expected, "Observed answer": trace.actual }).map(([key, value], i) =>
          <div key={key} className={i === 0 ? "sm:col-span-2" : ""}><dt className="text-xs text-muted-foreground">{key}</dt><dd className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere]">{value || "Not recorded"}</dd></div>)}
      </dl>
      {windows && <p className="text-xm text-muted-foreground">Use WSL 2 for agent review. Local checks work on Windows.</p>}
    </section>
    {dialog === "plan" && (trace.changeHarness
      ? <HarnessOptimization {...editor} finding={trace.changeHarness.finding} />
      : <ChangePlan {...editor} initialKind={intent === "plan" ? target : selected?.kind} />)}
    <Dialog open={!!dialog && dialog !== "plan"} onOpenChange={open => { if (!open) close() }}>
      <DialogContent>
        {dialog === "agent" && <Review {...editor} />}
        {dialog === "link" && <LinkBaseline {...editor} />}
        {(dialog === "label" || dialog === "regression") && <Label {...editor} forRegression={dialog === "regression"} forExperiment={intent === "experiment" && !windows} />}
        {dialog === "remove" && <>
          <DialogHeader><DialogTitle>Delete this trace?</DialogTitle><DialogDescription>Removes this trace, its plan, reviews, linked decisions, reproductions and experiments started from it. Other answer traces and exported files stay in place.{trace.experimentId && " Deleting this answer invalidates its paired comparison."}</DialogDescription></DialogHeader>
          <ProblemNote problem={action.problem} />
          <DialogFooter><Button variant="outline" onClick={close}>Cancel</Button><Button variant="destructive" loading={action.going} onClick={() => void action.run(async () => {
            await call("remove_trace", { project, id, revision: trace.revision }); onChange(); go("eval")
          })}>Delete</Button></DialogFooter>
        </>}
      </DialogContent>
    </Dialog>
  </div>
}
