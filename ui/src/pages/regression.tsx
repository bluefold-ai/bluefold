import { LabelImprovement } from "@/parts/label-improvement"
import { Reproduce } from "@/parts/reproduction"
import { useEffect, useRef, useState } from "react"
import { ArrowLeftRight, ArrowUpRight, Columns2, Play } from "lucide-react"
import { call, ended, Problem, type Run, type Task, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { cn } from "@/lib/utils"
import { count, shortModel } from "@/lib/words"
import { RepeatTrials } from "@/pages/repeat-trials"
import { noLimits, Scorecard, ScoringRules, type Limits, type Pair, type Report } from "@/parts/agent-scorecard"
import { CaseReview } from "@/parts/case-review"
import { DecisionReport } from "@/parts/decision-report"
import { EvaluationInvestigation } from "@/parts/home-investigation"
import { readAnswers } from "@/parts/eval-files"
import type { Iteration } from "@/parts/iteration"
import { IterationCheckpoint, IterationSaved } from "@/parts/iteration-checkpoint"
import { Panel, ProblemNote, TaskLine } from "@/parts/state"
import { EfficiencySummary, EvidenceSummary, SuiteSummary } from "@/parts/suite-result"
import { changeKinds, taskOutcome, type Trace, type TraceSummary } from "@/parts/trace"
import { ReadingMethod } from "@/parts/reading-source"
import { CheckGuide, ComparisonEvidence } from "@/parts/verification-evidence"
import { WorkflowStability } from "@/parts/workflow-stability"
import { useNativeWindows } from "@/platform"
import { at, useRoute } from "@/route"

type Suite = { stamp: string; inputs: { id: string; prompt: string }[] }
type Answer = { id: string; response: string; capped: boolean; inputTokens: number; tokens: number; ms: number }
type Score = { version: string; scored: number; missing: number }
type Props = { autoImprove?: boolean; changeId?: string; selectedRun?: string; project: string; runs: Run[]; traces: TraceSummary[]; reload: () => void }

const changes = { regressed: "Regressed", fixed: "Fixed", changed: "Case changed", missing: "Missing", unknown: "Unverified", same: "Unchanged" }
const order = Object.keys(changes) as Pair["change"][]
const outcomes = { pass: "Pass", fail: "Fail", unknown: "Unverified" }
const harnessFields = {
  afterSuccess: "Repeated after success", retries: "Retries", failedRetries: "Failed retries",
  peakInput: "Peak recorded input", childTokens: "Linked subagent tokens"
}

function HarnessComparison({ values }: { values: NonNullable<Pair["harnessComparison"]> }) {
  const changed = Object.values(values).some(([before, after]) => before !== after)
  return <section aria-label="Harness comparison" className="mt-1 text-xs text-muted-foreground">
    <details open={changed}>
      <summary className="w-fit cursor-pointer rounded-sm font-medium focus-ring hover:text-foreground">Recorded behavior{!changed && " · Unchanged"}</summary>
      <dl className="mt-1 grid w-fit grid-cols-[auto_1fr] gap-x-4 gap-y-1 tabular-nums">
        {(Object.keys(values) as (keyof typeof harnessFields)[]).map(key => <div key={key} className="contents">
          <dt>{harnessFields[key]}</dt>
          <dd className="text-foreground">{values[key]?.map(n => n.toLocaleString("en")).join(" → ")}</dd>
        </div>)}
      </dl>
      <p className="mt-1">Check the suite result before deciding.</p>
    </details>
  </section>
}

function ResultLink({ trace }: { trace: Pair["before"] }) {
  if (!trace) return <span className="text-muted-foreground">Missing</span>
  const result = trace.checked ?? taskOutcome(trace)
  return <div className="grid justify-items-start gap-0.5">
    <a href={at("eval", trace.id)} aria-label={`${trace.name} in ${trace.version}, ${outcomes[result]}`}
      className={cn("inline-flex items-center gap-1 rounded-sm underline-offset-4 focus-ring hover:underline",
        result === "fail" ? "text-destructive" : result === "unknown" ? "text-muted-foreground" : "")}>
      {outcomes[result]}<ArrowUpRight className="size-3.5" aria-hidden="true" />
    </a>
    {result === "pass" && trace.budget === "fail" && <span className="text-xs text-destructive">Over limit</span>}
    {result === "pass" && trace.budget === "unknown" && <span className="text-xs text-muted-foreground">Limit unknown</span>}
    {trace.checkMissing && <span className="text-xs text-warning">Check missing</span>}
    {trace.capped && <span className="text-xs text-destructive">Truncated</span>}
    {trace.verdict === "fail" && <span className="text-xs text-destructive">Check failed</span>}
  </div>
}

function Change({ change }: { change: Pair["change"] }) {
  return <span className={cn("text-xm text-muted-foreground", change === "regressed" && "text-destructive", change === "fixed" && "text-success")}>{changes[change]}</span>
}

function Verification({ project, source, report, baseline, restore, saved, pendingRules = false, refresh }: {
  project: string; source: TraceSummary; report?: Report; baseline: string; restore?: () => void
  saved: (entry: Iteration) => void; pendingRules?: boolean; refresh?: () => void
}) {
  const { data, problem } = useCall<Trace>("trace", { project, id: source.id })
  // Preserve the draft on a rule change, but require a new confirmation for the new report.
  const [note, setNote] = useState("")
  const windows = useNativeWindows()
  const pair = report?.rows.find(p => p.name === source.name)
  const reviewing = source.changeKind && data?.changeKind && !problem && baseline === source.version
  const trial = pair?.after
  const linked = trial?.trialSource === source.id && trial.trialRevision === source.revision &&
    !trial.trialEdited && !trial.experimentStale && trial.experimentArm !== "control"
  const result = (t: NonNullable<Pair["before"]>) => outcomes[t.checked ?? taskOutcome(t)]
  return <section aria-label="Verify change" className="grid min-w-0 gap-1.5 border-y border-border py-3 text-xm [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="min-w-0 text-sm font-medium">{source.name} · {source.changeKind ? changeKinds[source.changeKind] + " change" : "Case comparison"}</h2>
      <div className="flex flex-wrap items-center gap-3">
        <Button asChild variant="link" size="sm"><a href={at("eval", source.id)}>View original trace</a></Button>
        {data && data.use === "regression" && <Reproduce key={source.id} project={project} trace={data} preferred={trial?.id} />}
        {!windows && reviewing && <Button asChild variant="ghost" size="sm"><a href={at("cycle", "workflow", source.id)}>Run workflow</a></Button>}
        {!windows && source.changeKind === "prompt" && data && !data.changeHarness && <Button asChild variant="ghost" size="sm"><a href={at("cycle", "test", source.id)}>Test prompt</a></Button>}
      </div>
    </div>
    <ProblemNote problem={problem} />
    <div className="grid min-w-0 gap-3 py-1.5 lg:grid-cols-2 lg:gap-6">
      <div className="grid min-w-0 content-start gap-1.5">
        {data?.changeNote && <p className="max-h-32 overflow-auto whitespace-pre-wrap">{data.changeNote}</p>}
        {data?.changeTarget && <p className="text-xs whitespace-pre-wrap text-muted-foreground">Target · {data.changeTarget}</p>}
        {data?.changeReading && <ReadingMethod source={data.changeReading} />}
        {reviewing && trial && <div className="grid gap-1 text-xs text-muted-foreground">
          {linked ? <span>{trial.promptTrial ? "Prompt simulation" : trial.samplePolicy ? "Sample workflow" : "Workflow"} · Plan revision {source.revision}</span>
            : <strong className="font-medium text-foreground">Recorded comparison · Plan unverified</strong>}
          {linked && data?.changeHarness && trial.harnessApplied && <>
            <p>The workflow reported applying the approved patch. Check the outcomes before keeping it.</p>
            <p className="tabular-nums">This case · Tool calls {data.toolCalls} → {trial.toolCallsReported ? trial.toolCalls : "unknown"} · Errors {data.toolErrors} → {trial.toolErrorsReported ? trial.toolErrors : "unknown"}</p>
          </>}
        </div>}
        {restore && baseline !== source.version ? <div className="flex flex-wrap items-center gap-2 text-muted-foreground">
          This change was planned for {source.version}.
          <Button size="sm" variant="link" onClick={restore}>Restore baseline</Button>
        </div> : restore && !report ? null : !pair?.after ? <p className="text-muted-foreground">
          {pair ? "This candidate has no result for this case. Choose another candidate or score a new version."
            : "Score a new version to check this case against the baseline."}
        </p> : pair.before?.id === source.id && <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-muted-foreground" role="status">
          <span>{baseline} · {result(pair.before)}</span><span aria-hidden="true">→</span>
          <a className="rounded-sm underline underline-offset-2 focus-ring" href={at("eval", pair.after.id)}>{pair.after.version} · {result(pair.after)}</a>
          {pair.after.promptTrial && <span>{pair.after.trialEdited ? "Edited trial" : "Text-only trial"}</span>}
          {pair.before.example === pair.after.example && (reviewing && pair.change === "fixed"
            ? <span>{linked ? "Passed this attempt" : "Recorded improvement"}</span> : <Change change={pair.change} />)}
          {pair.change === "changed" && <span>Input, expected answer or sample origin differs. Excluded from scoring.</span>}
        </div>}
        {pair?.before?.id === source.id && <ComparisonEvidence pair={pair} expanded />}
        {reviewing && pair?.harnessComparison && <HarnessComparison values={pair.harnessComparison} />}
      </div>
      {reviewing && report && <div className="min-w-0 border-t border-border pt-3 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-6">
        <SuiteSummary result={report} regressions={report.rows.flatMap(row => row.change === "regressed" && row.after ? [row.after] : []).slice(0, 5)} />
      </div>}
    </div>
    {reviewing && report &&
      pair?.before?.id === source.id && pair.after && pair.change !== "changed" && pair.change !== "missing" && !pair.evidenceReason &&
      <IterationCheckpoint key={report.stamp} project={project} plan={data}
        note={note} setNote={setNote} pendingRules={pendingRules} refresh={refresh}
        before={pair.before} after={pair.after} report={report} saved={saved} />}
  </section>
}

function Comparison({ project, rows }: { project: string; rows: Pair[] }) {
  const [inspect, setInspect] = useState("")
  const [filter, setFilter] = useState("all")
  const [query, setQuery] = useState("")
  const [limit, setLimit] = useState(50)
  const total = (change: Pair["change"]) => rows.filter(p => p.change === change).length
  const gaps = rows.filter(p => p.evidenceReason).length
  const visible = rows.filter(p => (filter === "gaps" ? p.evidenceReason : filter === "all" || p.change === filter) &&
    p.name.toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => order.indexOf(a.change) - order.indexOf(b.change))

  return (
    <section className="grid min-w-0 gap-3">
      <SectionHeader title="Cases" actions={<>
        {visible.length > 0 && <Button variant="ghost" size="sm" onClick={() => setInspect(visible[0].name)}><Columns2 />Compare answers</Button>}
        <Input size="sm" type="search" aria-label="Find a case" placeholder="Find a case" className="w-40 max-w-full"
          suggestions={() => visible.map(r => r.name)} value={query} onChange={e => { setQuery(e.target.value); setLimit(50) }} />
        <Select value={filter} onValueChange={value => { setFilter(value); setLimit(50) }}>
          <SelectTrigger size="sm" aria-label="Filter changes"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All changes · {rows.length}</SelectItem>
            {!!gaps && <SelectItem value="gaps">Evidence gaps · {gaps}</SelectItem>}
            {order.map(change => <SelectItem value={change} key={change}>{changes[change]} · {total(change)}</SelectItem>)}
          </SelectContent>
        </Select>
      </>} />
      {!visible.length ? <p role="status" className="text-sm text-muted-foreground">No cases match these filters.</p> : <>
        <Table aria-label="Cases by version">
          <TableHeader><TableRow>
            <TableHead className="w-2/5 pl-0">Case</TableHead><TableHead>Baseline</TableHead><TableHead>Candidate</TableHead><TableHead className="pr-0 max-sm:hidden">Change</TableHead>
          </TableRow></TableHeader>
          <TableBody>
            {visible.slice(0, limit).map(p => <TableRow key={p.name}>
              <TableCell className="min-w-24 pl-0 whitespace-normal [overflow-wrap:anywhere]">
                <a className="rounded-sm font-medium underline-offset-4 focus-ring hover:underline" href={at("eval", (p.after ?? p.before)!.id)}>{p.name}</a>
                <Button size="icon-xs" variant="ghost" className="ml-1 text-muted-foreground" title="Compare answers"
                  aria-label={"Compare answers for " + p.name} onClick={() => setInspect(p.name)}><Columns2 /></Button>
                <span className="mt-1 block sm:hidden"><Change change={p.change} /></span>
                <ComparisonEvidence pair={p} />
              </TableCell>
              <TableCell><ResultLink trace={p.before} /></TableCell>
              <TableCell><ResultLink trace={p.after} /></TableCell>
              <TableCell className="pr-0 max-sm:hidden"><Change change={p.change} /></TableCell>
            </TableRow>)}
          </TableBody>
        </Table>
        {inspect && <CaseReview project={project} id={inspect} select={setInspect}
          items={visible.map(p => ({ ...p, id: p.name, status: changes[p.change] }))} />}
        {visible.length > limit && <Button variant="outline" className="w-fit" onClick={() => setLimit(n => n + 50)}>Show more cases</Button>}
      </>}
    </section>
  )
}

function NewVersion({ project, selectedRun, baseline, versions, runs, onClose, onScore }: {
  project: string; selectedRun?: string; baseline: string; versions: string[]; runs: Run[]; onClose: () => void; onScore: (score: Score) => void
}) {
  const windows = useNativeWindows()
  const available = runs.filter(r => r.state === "finished" && r.origin === "made here" && !r.computer).reverse()
  const [version, setVersion] = useState("")
  const initial = available.find(r => r.run === selectedRun)?.run
  const [mode, setMode] = useState(!windows && initial ? "local" : "file")
  const [base, setBase] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [run, setRun] = useState(initial ?? "")
  const [suite, setSuite] = useState<Suite | null>(null)
  const [task, setTask] = useState<Task | null>(null)
  const { run: load, problem: loadProblem } = useAction()
  const act = useAction()
  const duplicate = versions.includes(version.trim())
  const local = mode === "local"

  // Pin the inputs and their stamp together for the entire dialog, even if another window edits a case.
  useEffect(() => {
    void load(async () => setSuite(await call<Suite>("regression_suite", { project, version: baseline })))
  }, [load, project, baseline])

  async function ask(inputs: Suite["inputs"]) {
    const pending = await call<Task>("ask", { project, run, base, questions: inputs })
    setTask(pending)
    for (;;) {
      const state = await call<Task<{ answers: Answer[] }>>("task", { id: pending.id, wait: 2 })
      setTask(state)
      // The local model times generation only. Keep request latency unknown.
      if (state.state === "done") return state.result!.answers.map(({ id, response, capped, inputTokens, tokens, ms }) =>
        ({ id, response, capped, inputTokens, outputTokens: tokens, generationMs: ms }))
      if (ended(state.state)) throw new Problem(state.reason, state.code ?? "tool_failed", state.detail, state.link)
    }
  }

  const inputs = suite?.inputs.map(q => JSON.stringify(q)).join("\n") ?? ""
  const ready = suite && version.trim() && !duplicate && (local ? available.some(r => r.run === run) : !!file)
  return (
    <Dialog open onOpenChange={open => { if (!open && !act.going) onClose() }}>
      <DialogContent className="sm:max-w-2xl" showCloseButton={!act.going}>
        <DialogHeader>
          <DialogTitle>Score a new version</DialogTitle>
          <DialogDescription className="[overflow-wrap:anywhere]">
            Compare answers against {baseline} by exact match, ignoring outer whitespace. Yoomi saves responses as labels in this project. It does not upload raw logs or replay tool calls.
          </DialogDescription>
        </DialogHeader>
        <ProblemNote problem={loadProblem} />
        {!suite && !loadProblem && <p className="text-sm text-muted-foreground" role="status">Loading cases…</p>}
        {suite && <>
          <CodeBlock title={`${count(suite.inputs.length, "input")} · JSONL`} label="Inputs as JSONL" code={inputs} wrap className="[--code-height:9rem]" />
          <Button type="button" size="sm" variant="outline" className="justify-self-start" onClick={() => {
            const url = URL.createObjectURL(new Blob([inputs + "\n"], { type: "application/x-ndjson" }))
            const a = document.createElement("a")
            a.href = url
            a.download = "yoomi-inputs.jsonl"
            a.click()
            setTimeout(() => URL.revokeObjectURL(url), 30000)
          }}>Save inputs as JSONL</Button>
          <Field>
            <FieldLabel htmlFor="score-version">New version</FieldLabel>
            <Input id="score-version" value={version} maxLength={40} placeholder="Version or run name" disabled={act.going} aria-invalid={duplicate} onChange={e => setVersion(e.target.value)} />
            {duplicate && <FieldError>This version already has results. Choose a new name.</FieldError>}
          </Field>
          {!windows && <SegmentedControl aria-label="Answer source" value={mode} disabled={act.going} onValueChange={v => { setMode(v); act.clear(); setFile(null) }}>
            <SegmentedControlItem value="file">Import answers</SegmentedControlItem>
            <SegmentedControlItem value="local">Local run</SegmentedControlItem>
          </SegmentedControl>}
          {local ? <Field>
            <FieldLabel htmlFor="score-run">Trained model</FieldLabel>
            <Select value={run} onValueChange={setRun} disabled={act.going || !available.length}>
              <SelectTrigger id="score-run"><SelectValue placeholder={available.length ? "Choose a finished run" : "No finished local runs"} /></SelectTrigger>
              <SelectContent>{available.map(r => <SelectItem key={r.run} value={r.run}>{r.run} · {shortModel(r.model)}</SelectItem>)}</SelectContent>
            </Select>
            <SegmentedControl aria-label="Weights" value={base ? "base" : "trained"} onValueChange={v => setBase(v === "base")} disabled={act.going}>
              <SegmentedControlItem value="base">Base model</SegmentedControlItem>
              <SegmentedControlItem value="trained">After training</SegmentedControlItem>
            </SegmentedControl>
            <FieldDescription>Asking loads the selected model on this computer for up to five idle minutes. It answers the inputs directly, without the original agent or its tools.</FieldDescription>
          </Field> : <Field>
            <FieldLabel htmlFor="score-file">Answers file</FieldLabel>
            <FieldDescription>Run your agent on these inputs. Return one JSON object per case with the same ID. Missing cases stay out of both scores.</FieldDescription>
            <code className="text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{JSON.stringify({ id: suite.inputs[0].id, response: "..." })}</code>
            <details className="text-xm">
            <summary className="cursor-pointer text-muted-foreground">Optional measurements and checks</summary>
            <p className="mt-2">Use durationMs, inputTokens, outputTokens and costUsd for the entire request, including retries. Omit unavailable measurements.</p>
            <p className="mt-2">Set verdict to pass, fail or unknown from an independent test. Fail overrides an exact answer match. Unknown marks missing evidence. Include any checks used in the baseline. Mark a truncated response with capped set to true.</p>
            <CheckGuide />
          </details>
          <Input id="score-file" type="file" accept=".jsonl,.ndjson" disabled={act.going} onChange={e => { setFile(e.target.files?.[0] ?? null); act.clear() }} />
            {windows && <FieldDescription>To test a locally trained model, open Yoomi in WSL2.</FieldDescription>}
          </Field>}
        </>}
        {task && act.going && !ended(task.state) && <TaskLine task={task} onCancel={() => setTask(null)} />}
        <ProblemNote problem={act.problem} />
        <DialogFooter>
          <Button variant="outline" disabled={act.going} onClick={onClose}>Cancel</Button>
          <Button loading={act.going} disabled={!ready} onClick={() => void act.run(async () => {
            if (!ready || !suite) return
            setTask(null)
            const answers = local ? await ask(suite.inputs) : await readAnswers(file!)
            onScore(await call<Score>("score_traces", { project, baseline, version: version.trim(), stamp: suite.stamp, answers }))
          })}>{local ? "Ask and score" : "Score answers"}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

function Version({ label, version, versions, onChange }: { label: string; version: string; versions: string[]; onChange: (version: string) => void }) {
  return (
    <Field>
      <FieldLabel htmlFor={label}>{label}</FieldLabel>
      <Select value={version} onValueChange={onChange}>
        <SelectTrigger id={label}><SelectValue /></SelectTrigger>
        <SelectContent>{versions.map(v => <SelectItem key={v} value={v}>{v}</SelectItem>)}</SelectContent>
      </Select>
    </Field>
  )
}

export function RegressionPage({ project, autoImprove, changeId, selectedRun, runs, traces, reload }: Props) {
  const windows = useNativeWindows()
  const cases = traces.filter(t => t.use === "regression")
  const versions = [...new Set(cases.map(t => t.version))]
  const source = changeId ? cases.find(t => t.id === changeId) : undefined
  // A scored trial links to the requested version. Otherwise prefer a result for the same case.
  const requested = useRoute()[2]
  const alternatives = source ? cases.filter(t => t.name === source.name && t.version !== source.version && t.example === source.example) : []
  const matching = alternatives.find(t => t.version === requested) ??
    alternatives.find(t => t.trialSource === source?.id && t.trialRevision === source?.revision && !t.trialEdited && t.experimentArm !== "control") ??
    // A recorded version is a better comparison than a simulation for a different plan.
    alternatives.find(t => source?.changeKind && !t.trialSource && taskOutcome(t) !== "unknown") ??
    alternatives.find(t => t.experimentArm !== "control" && taskOutcome(t) !== "unknown") ?? alternatives[0]
  const [recorded, setRecorded] = useState<Iteration | null>(null)
  const [selection, setSelection] = useState<string[]>([])
  function saved(entry: Iteration) {
    // Closing a plan changes its revision. Keep the reviewed pair and history link visible.
    setSelection([entry.source.version, entry.candidate.version])
    setRecorded(entry)
    reload()
  }
  const [baseline, setBaseline] = useState("")
  const [score, setScore] = useState<Score | null>(null)
  const before = versions.includes(selection[0]) ? selection[0] : source?.version ?? versions[1] ?? versions[0]
  const after = versions.includes(selection[1]) && selection[1] !== before ? selection[1] :
    (before === source?.version ? matching?.version : undefined) ?? versions.find(v => v !== before)
  const [limits, setLimits] = useState<Limits>(noLimits)
  const [pendingRules, setPendingRules] = useState(false)
  const [improving, setImproving] = useState(!!autoImprove)
  const [repeating, setRepeating] = useState(false)
  const plan_id = source?.changeKind && before === source.version ? source.id : undefined
  const comparison = useCall<Report>(after ? "agent_scorecard" : null, { project, before, after, ...limits, plan_id })
  // An edit to an unselected attempt can change the goal and invalidate a decision.
  const selected = (t: TraceSummary) => t.version === before || t.version === after
  const workflows = new Set(cases.filter(selected).map(t => t.workflowId))
  const revision = cases.filter(t => selected(t) || t.workflowId && workflows.has(t.workflowId))
    .map(t => t.id + "-" + t.revision).join()
  const refresh = comparison.reload
  const last = useRef({ before, after, revision })
  useEffect(() => {
    // useCall already fetches on a version change. Recheck the same pair when a label changes.
    if (before === last.current.before && after === last.current.after && revision !== last.current.revision) refresh()
    last.current = { before, after, revision }
  }, [before, after, refresh, revision])

  function select(left: string, right: string) {
    setSelection([left, right])
    setScore(null)
  }

  return (
    <div className="grid w-full min-w-0 gap-5">
      <PageHeader title="Regression"
        actions={before && <>
          {after && comparison.data && !comparison.problem && <DecisionReport key={comparison.data.stamp} disabled={pendingRules}
            args={{ project, before, after, plan_id, stamp: comparison.data.stamp, ...limits }} />}
          <Button variant="outline" onClick={() => setImproving(true)}>Auto improve</Button>
          <Button variant="ghost" onClick={() => setRepeating(true)}>Check repeatability</Button>
          <Button variant={plan_id && after ? "outline" : "default"} onClick={() => setBaseline(before)}><Play aria-hidden="true" />Score a new version</Button>
        </>} />
      {before && !source && !changeId && <p className="text-xs text-muted-foreground">Comparing saved results. To review a specific plan, open it in <a className="underline focus-ring" href={at("cycle", "verify")}>Verify</a>.</p>}
      {changeId && !source && <p className="text-xm text-muted-foreground">This trace is no longer in the regression suite. Showing the current suite.</p>}
      {!before ? (
        <Panel title="Start with one labelled case" description="Open a trace, enter its input and expected answer, and save it for regression. You can then score another version on the same inputs.">
          <Button asChild><a href={at("baseline", "improve")}>Import agent results</a></Button>
          <Button variant="outline" asChild><a href={at("eval")}>Open monitor</a></Button>
        </Panel>
      ) : <>
        {cases.some(t => t.example && (t.version === before || t.version === after)) && <p className="text-xs text-muted-foreground">Includes simulated cases. Scores apply only to these cases.</p>}
        {score && <p role="status" className="text-sm [overflow-wrap:anywhere]">Saved {count(score.scored, "answer")} for {score.version}. {score.missing > 0 && `${count(score.missing, "case")} missing.`}</p>}
        {after ? <>
          <div className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-end gap-2 sm:gap-4">
            <Version label="Baseline" version={before} versions={versions} onChange={v => select(v, v === after ? before : after)} />
            <Button size="icon" variant="ghost" className="h-field" aria-label="Swap versions" onClick={() => select(after, before)}><ArrowLeftRight aria-hidden="true" /></Button>
            <Version label="Candidate" version={after} versions={versions} onChange={v => select(v === before ? after : before, v)} />
          </div>
          {!windows && <EvaluationInvestigation key={JSON.stringify([project, after])} project={project} version={after} candidate />}
          {cases.some(t => t.version === after && (t.workflowAttempts ?? 1) > 1) &&
            <WorkflowStability sample={cases.some(t => t.version === after && !!t.samplePolicy)} key={revision} project={project} version={after} select={v => select(before, v)} />}
          <ScoringRules limits={limits} onApply={setLimits} changed={pendingRules} setChanged={setPendingRules} />
          {recorded && recorded.source.id === source?.id && recorded.source.version === before && recorded.candidate.version === after ?
            <IterationSaved entry={recorded} /> :
            source && !comparison.problem && <Verification key={JSON.stringify([source.id, source.revision, before, after])}
              project={project} source={source} baseline={before} pendingRules={pendingRules} refresh={() => { reload(); refresh() }}
              report={comparison.data} saved={saved} restore={() => select(source.version, matching?.version ?? "")} />}
          <ProblemNote problem={comparison.problem} />
          {comparison.data && !comparison.problem ? <>
            {!plan_id && <div className="grid gap-2 text-xm text-muted-foreground">
              <EvidenceSummary evidence={comparison.data.evidence} saved={false} />
              <EfficiencySummary result={comparison.data} />
            </div>}
            <Scorecard report={comparison.data} limits={limits} />
            <Comparison project={project} key={JSON.stringify([before, after])} rows={comparison.data.rows} />
          </> : !comparison.problem && <p role="status" className="text-sm text-muted-foreground">Comparing cases…</p>}
        </> : <Panel title={<span className="[overflow-wrap:anywhere]">Baseline · {before}</span>} description="Score a new version or add a trace with the same case name, input and expected answer under another version.">
          {!windows && <EvaluationInvestigation key={JSON.stringify([project, before])} project={project} version={before} candidate={false} />}
          {source && <Verification key={source.revision} project={project} source={source} baseline={before} saved={saved} />}
          <ul className="divide-y divide-border">{cases.map(t => <li key={t.id} className="flex justify-between gap-4 py-3 text-sm"><span className="min-w-0 [overflow-wrap:anywhere]">{t.name}</span><ResultLink trace={t} /></li>)}</ul>
        </Panel>}
      </>}
      {improving && before && <LabelImprovement key={project} project={project} initial={before} versions={versions} close={() => setImproving(false)} />}
      {repeating && before && <RepeatTrials key={before} project={project} baseline={before} strict={limits.require_checks} close={() => setRepeating(false)} />}
      {baseline && <NewVersion selectedRun={selectedRun} project={project} baseline={baseline} versions={versions} runs={runs} onClose={() => setBaseline("")}
        onScore={result => { setBaseline(""); setSelection([baseline, result.version]); setScore(result); reload() }} />}
    </div>
  )
}
