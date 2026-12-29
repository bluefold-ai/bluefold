import { ProjectResearch } from "@/parts/project-research"
import { ReportLink } from "@/parts/report-link"
import { ReadingMethod } from "@/parts/reading-source"
import { ReadingOutcome } from "@/parts/reading-advisor"
import { lazy, Suspense, useState, type ReactNode } from "react"
import { ArrowRight, BookOpen, ChevronRight } from "lucide-react"
import { useCall, type Run } from "@/api"
import { CopyButton } from "@/components/ui/copy-button"
import { Button } from "@/components/ui/button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { count, shortModel } from "@/lib/words"
import { Assistant, PromptTrial, type ResearchAction } from "@/parts/assistance"
import { AutomaticDiagnosis } from "@/parts/automatic-diagnosis"
import { EditPlan } from "@/parts/code-launch"
import { CaseQueue } from "@/parts/case-review"
import { ChangePlan } from "@/parts/change-plan"
import { cycleLink, nextCase, primaryStages, stageFor } from "@/parts/cycle"
import { Efficiency, type EfficiencyReport } from "@/parts/efficiency"
import { HarnessDiagnostics } from "@/parts/harness-diagnostics"
import { PatchDetails } from "@/parts/harness-patch"
import { LocalChecks } from "@/parts/local-checks"
import { ProblemNote } from "@/parts/state"
import { suiteGoalLabel } from "@/parts/suite-goal"
import { changeKinds, changeMetrics, elapsed, StatusBadge, taskOutcome, type Trace, type TraceSummary } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at, go, useRoute } from "@/route"
import { Experiments, PromptExperiment } from "./prompt-experiment"
import { History, ModelHistory } from "./history"
import { RepeatTrials } from "./repeat-trials"

const Workflow = lazy(() => import("./workflow"))
const ExperimentResults = lazy(() => import("./experiment-results"))

const paths = [
  ["prompt", "Prompt", "Change one instruction or output constraint."],
  ["tools", "Tool selection", "Test a different tool, permission, or fallback."],
  ["context", "Context", "Check which evidence reaches the final answer."],
  ["memory", "Memory", "Test recall, expiry, or stale information."],
  ["workflow", "Workflow", "Change the order of steps, retries, or handoffs."],
  ["routing", "Model routing", "Escalate harder requests to a different model."],
  ["data", "Data", "Review labels and curate examples."],
  ["finetune", "Fine-tuning", "Use SFT or DPO on separate training examples."],
  ["rl", "Reinforcement learning", "Design a reward check and import an external run."],
] as const

function Link({ href, children, primary = false }: { href: string; children: ReactNode; primary?: boolean }) {
  return <Button variant={primary ? "default" : "outline"} size="sm" asChild><a href={href}>{children}{primary && <ArrowRight />}</a></Button>
}
function Actions({ children }: { children: ReactNode }) {
  return <div className="flex min-w-0 flex-wrap items-center gap-2">{children}</div>
}
function Stats({ items }: { items: [string, string | number, string?][] }) {
  return <dl className="grid grid-cols-2 gap-x-4 gap-y-3 border-y border-border py-3 sm:grid-cols-4">
    {items.map(([name, value, caption]) => <div key={name} className="min-w-0">
      <dt className="text-xs text-muted-foreground">{name}</dt>
      <dd className="text-lg font-medium tracking-tight tabular-nums [overflow-wrap:anywhere]">{value}</dd>
      {caption && <dd className="text-xs text-muted-foreground">{caption}</dd>}
    </div>)}
  </dl>
}
function Cases({ traces, next, sameVersion = false }: { traces: TraceSummary[]; next: string; sameVersion?: boolean }) {
  const [more, show] = useState(8)
  return <div className="grid min-w-0 divide-y divide-border">
    {traces.slice(0, more).map(t => <a key={t.id} href={next === "trace" ? at("eval", t.id) : cycleLink(next, t.id)}
      className="flex min-w-0 items-center gap-3 rounded-sm px-1 py-2.5 text-xm focus-ring hover:bg-muted">
      <span className="min-w-0 flex-1 truncate font-medium">{t.name}{!sameVersion && <span className="font-normal text-muted-foreground"> · {t.version}</span>}</span>
      <span className="hidden text-muted-foreground sm:block">{t.trialEdited ? "Edited trial" : t.promptTrial ? "Text-only trial" : t.changeKind ? changeKinds[t.changeKind] + " change" : t.answerOnly ? "Answer only" : t.toolErrors ? count(t.toolErrors, "tool error") : ""}</span>
      {(!sameVersion || t.durationMs != null) && <span className="w-16 text-right tabular-nums text-muted-foreground">{elapsed(t.durationMs)}</span>}
      {!sameVersion && <span className="w-20"><StatusBadge value={taskOutcome(t)} task /></span>}
      <ChevronRight aria-hidden="true" className="size-3.5 shrink-0 text-muted-foreground" />
    </a>)}
    {traces.length > more && <Button variant="ghost" onClick={() => show(more + 30)}>Show more</Button>}
  </div>
}

type DiagnosisGroup = { code: string; title: string; cases: { id: string; revision: number }[] }

function FailureGroups({ project, trace, failed }: { project: string; trace: TraceSummary; failed: TraceSummary[] }) {
  const { data, problem } = useCall<DiagnosisGroup[]>("diagnosis_groups", { project, version: trace.version, example: trace.example })
  const remaining = new Map(failed.map(t => [t.id, t]))
  const groups = (data ?? []).map(group => {
    const members: TraceSummary[] = []
    for (const { id, revision } of group.cases) {
      const row = remaining.get(id)
      if (row?.revision === revision) {
        members.push(row)
        remaining.delete(id)
      }
    }
    return { code: group.code, title: group.title, members }
  })
  if (remaining.size && (data || problem)) groups.push({
    code: "remaining", title: remaining.size === failed.length ? "Failed tasks" : "Other failures", members: [...remaining.values()]
  })
  return <>
    <ProblemNote problem={problem} />
    {!data && !problem && <p role="status" className="text-xm text-muted-foreground">Checking failed tasks…</p>}
    {groups.map(({ code, title, members }) => members.length > 0 && <section key={code} className="grid min-w-0 gap-1">
      <SectionHeader title={title} actions={<span className="text-xs text-muted-foreground">{members.length} of {count(failed.length, "failure")}</span>} />
      <Cases traces={members} next="diagnose" sameVersion />
    </section>)}
  </>
}

function Evaluate({ project, rows, trace }: { project: string; rows: TraceSummary[]; trace: TraceSummary }) {
  const [repeat, setRepeat] = useState(false)
  const passing = rows.filter(t => taskOutcome(t) === "pass")
  const failed = rows.filter(t => taskOutcome(t) === "fail")
  const pending = rows.filter(t => taskOutcome(t) === "unknown")
  const { data, problem } = useCall<EfficiencyReport>("agent_efficiency", { project, version: trace.version, example: trace.example })
  const stats = data?.metrics
  const measured = stats && (stats.elapsedCount || stats.costCount || stats.tokenCount)
  return <>
    {(trace.workflowAttempts ?? 1) > 1 && <p className="text-xm text-muted-foreground">
      Attempt {trace.workflowAttempt} of {trace.workflowAttempts}. Verify checks efficiency across all attempts.
    </p>}
    <ProblemNote problem={problem} />
    {stats && (measured ?
      <Stats items={[
        ["Tasks passed", stats.pass + " / " + data.cases, stats.fail + " failed · " + stats.unverified + " unverified"],
        ["Tokens per pass", stats.tokensPerPass?.toLocaleString("en", { maximumFractionDigits: 1 }) ?? "—", stats.tokenCount + " of " + data.cases + " reported"],
        ["Cost per pass", stats.costPerPass == null ? "—" : stats.costPerPass.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 6 }), stats.costCount + " of " + data.cases + " reported"],
        ["P95 duration", elapsed(stats.elapsedCount === data.cases ? stats.p95Ms : null), stats.elapsedCount + " of " + data.cases + " timed"]
      ]} />
    :
      <Stats items={[["Tasks passed", stats.pass + " / " + data.cases], ["Failed", stats.fail], ["Unverified", stats.unverified],
        ["External checks", stats.externalChecks + " / " + data.cases]]} />
    )}
    {failed.length > 0 && <FailureGroups project={project} trace={trace} failed={failed} />}
    {pending.length > 0 && <section><SectionHeader title="Unverified tasks" description="Check for missing labels, answers or external checks." />
      <Cases traces={pending} next="trace" sameVersion /></section>}
    {!failed.length && passing.length > 0 && <section><SectionHeader title="Passing tasks" />
      <Cases traces={passing} next="diagnose" sameVersion /></section>}
    {data && <Efficiency key={trace.version + trace.example} project={project} rows={rows} report={data} />}
    {stats && !measured && <p className="text-xs text-muted-foreground">No timing, cost or token data reported.</p>}
    <details className="border-t border-border pt-3 text-xm">
      <summary className="w-fit cursor-pointer rounded-sm text-muted-foreground focus-ring hover:text-foreground">Compare versions and check repeatability</summary>
      <p className="my-2 text-muted-foreground">Use repeated attempts on the same cases to check consistency.</p>
      <Actions>{rows.some(t => t.use === "regression") ? <Button size="sm" variant="outline" onClick={() => setRepeat(true)}>Check repeatability</Button>
        : <Link href={at("eval", trace.id)}>Label a reference case</Link>}
        <Link href={at("regression")}>Compare versions</Link><Link href={at("compare")}>Compare eval files</Link></Actions>
    </details>
    {repeat && <RepeatTrials project={project} baseline={trace.version} strict={false} close={() => setRepeat(false)} />}
  </>
}

type Contrast = { affected: number; control: { id: string; name: string; prompt: string } | null }

function CompareFailure({ project, trace }: { project: string; trace: Trace }) {
  const { data, problem } = useCall<Contrast | null>("case_contrast", { project, id: trace.id, revision: trace.revision })
  const [planning, plan] = useState(false)
  if (problem) return <ProblemNote problem={problem} />
  if (!data || (!data.control && data.affected < 2)) return null
  const control = data.control
  const target = "Fix " + trace.name + (control ? " and keep " + control.name + " passing" : "") + ". Rerun the full baseline with no regressions."
  return <div className="grid min-w-0 gap-3 [overflow-wrap:anywhere]">
    <SectionHeader className="[&_h3]:text-xm [&_h3]:font-medium" level={3} title={control ? "Same answer, different outcome" : "Repeated mismatch"} />
    <p>{count(data.affected, "mismatch", "mismatches")} in {trace.version}.
      {control && <> This answer was correct on <a className="underline underline-offset-2 focus-ring" href={at("eval", control.id)}>{control.name}</a>.</>}</p>
    {control && <>
      <dl className="grid min-w-0 gap-3 sm:grid-cols-2">
        {[[trace.name, "Failed", trace.prompt], [control.name, "Passed", control.prompt]].map(([name, state, prompt]) =>
          <div key={name}><dt className="mb-1 text-xs text-muted-foreground">{name} · {state}</dt>
            <dd className="max-h-32 overflow-auto whitespace-pre-wrap">{prompt}</dd></div>)}
      </dl>
    </>}
    {!trace.changeKind && <Button className="-ml-2.5 justify-self-start" variant="outline" size="sm" onClick={() => plan(true)}>Plan a targeted change</Button>}
    {planning && <ChangePlan project={project} trace={trace} close={() => plan(false)} reload={() => go("cycle", "improve", trace.id)}
      suggestion={{ kind: trace.toolErrors ? "tools" : "prompt", metric: "correctness", note: "", target }} />}
  </div>
}

function Diagnose({ project, trace, rows, research }: { project: string; trace: Trace; rows: TraceSummary[]; research: ResearchAction }) {
  const [assisted, toggle] = useState(false)
  const [expanded, expand] = useState(false)
  const windows = useNativeWindows()
  return <>
    <AutomaticDiagnosis key={trace.id + ":" + trace.revision} project={project} trace={trace} rows={rows} />
    <section className="grid min-w-0 gap-3 border-t border-border pt-4 text-xm">
      <SectionHeader title="Local checks" className="items-center" actions={<>
        {!trace.changeKind && trace.use === "regression" && taskOutcome(trace) === "fail" &&
          <ProjectResearch project={project} lane="agent" baseline={trace.id} />}
        {!!trace.findings.length && <Button variant="ghost" size="sm" aria-expanded={expanded} onClick={() => expand(!expanded)}>
          {expanded ? "Hide findings" : "Show " + count(trace.findings.length, "finding")}
        </Button>}
        <Button asChild variant="ghost" size="sm"><a href={at("eval", trace.id)}>Inspect evidence</a></Button>
        {!windows && !trace.answerOnly && <Button asChild variant="ghost" size="sm"><a href={at("eval", trace.id, "review")}>Preview agent review</a></Button>}
      </>} />
      {expanded && <LocalChecks trace={trace} />}
      {trace.use === "regression" && !!trace.actual && trace.actual !== trace.expected && !trace.capped &&
        <CompareFailure project={project} trace={trace} />}
      {trace.review && <p className="whitespace-pre-wrap [overflow-wrap:anywhere]"><strong>{trace.review.agent} · </strong>{trace.review.hypothesis} {trace.review.nextCheck}</p>}
    </section>
    <HarnessDiagnostics key={trace.id} project={project} trace={trace} />
    {!windows && rows.some(t => !t.answerOnly) && <div className="grid min-w-0 gap-4 border-t border-border pt-4">
      <SectionHeader title="Review multiple traces" className="items-center"
        actions={<Button variant="outline" size="sm" aria-expanded={assisted} onClick={() => toggle(!assisted)}>{assisted ? "Close analysis" : "Analyze traces"}</Button>} />
      {assisted && <Assistant project={project} traces={rows} focused={trace.id} research={research} initialVersion={rows.some(t => !t.answerOnly && t.version === trace.version) ? trace.version : ""} />}
    </div>}
  </>
}

function PlanSummary({ trace }: { trace: Trace }) {
  const windows = useNativeWindows()
  if (!trace.changeKind) return null
  return <section className="grid min-w-0 gap-3 border-y border-border py-4 text-xm [overflow-wrap:anywhere]">
    <SectionHeader title={changeKinds[trace.changeKind] + " change"} description={changeMetrics[trace.changeMetric ?? "correctness"]}
      actions={trace.changeNote && <CopyButton value={trace.changeNote} label="Copy proposed change" />} />
    <p className="whitespace-pre-wrap">{trace.changeNote}</p>
    {trace.changeHarness && <PatchDetails patch={trace.changeHarness.patch} />}
    {trace.changeTarget && <p className="text-muted-foreground">Target · {trace.changeTarget}</p>}
    {trace.changeThreshold != null && <p>Suite goal · {suiteGoalLabel(trace.changeMetric ?? "correctness", trace.changeThreshold)}</p>}
    {trace.changeReportId && <ReportLink id={trace.changeReportId} />}
    {trace.changeReading && <ReadingMethod source={trace.changeReading} />}
    {trace.changePaper && <p>arXiv {trace.changePaper.id} · {trace.changePaper.title}</p>}
    <Actions><Link href={at("eval", trace.id, "plan")}>Edit change</Link>
      <EditPlan trace={trace} />
      {trace.use === "regression" ? <>
        {trace.changeKind === "prompt" && !trace.changeHarness && !windows && <Link href={cycleLink("test", trace.id)}>Test prompt</Link>}
        {!windows && <Link primary={!!trace.changeHarness} href={cycleLink("workflow", trace.id)}>Run workflow</Link>}
        <Link primary={!trace.changeHarness || windows} href={at("regression", "case-" + trace.id)}>Verify change</Link>
      </> : <Link href={at("eval", trace.id)}>{trace.use === "train" ? "Review training label" : "Label for regression"}</Link>}
    </Actions>
  </section>
}

function CaseStage({ stage, project, trace, rows, research }: { stage: string; project: string; trace: Trace; rows: TraceSummary[]; research: ResearchAction }) {
  const windows = useNativeWindows()
  const pending = rows.filter(t => t.id !== trace.id && t.changeKind)
  if (stage === "test") return !windows && !trace.changeHarness && trace.changeKind === "prompt" && trace.use === "regression"
    ? <PromptTrial trace={trace} project={project} versions={rows.filter(t => t.use === "regression").map(t => t.version)} />
    : <p className="text-sm">This trial needs a prompt plan on a regression case. On Windows, open Bluefold in WSL 2.</p>
  if (stage === "diagnose") return <Diagnose trace={trace} project={project} rows={rows} research={research} />
  if (stage === "verify") return <>
    <PlanSummary trace={trace} />
    {trace.changeReading && trace.changeHarness?.patch.op === "limit_retries" &&
      <ReadingOutcome project={project} lane="agent" id={trace.id} />}
    {!trace.changeKind && <Actions><Link primary href={cycleLink("improve", trace.id)}>Plan a change</Link></Actions>}
    {pending.length > 0 && <section><SectionHeader title="Other planned changes" /><Cases traces={pending} next="verify" /></section>}
    <SectionHeader className="items-center" title="Check for regressions" actions={<>
      <Link href={at("regression")}>Compare versions</Link><Link href={at("compare")}>Compare eval files</Link>
      <Link href={cycleLink("repeat")}>Decision history</Link></>} />
  </>
  return <>
    <PlanSummary trace={trace} />
    {!windows && !trace.changeHarness && trace.use === "regression" && (!trace.changeKind || trace.changeKind === "prompt") &&
      <SectionHeader className="items-center" title="Compare two prompts"
        description="Test both instructions on the same cases."
        actions={<Link primary={!trace.changeKind} href={cycleLink("experiment", trace.id)}>Prompt experiment</Link>} />}
    {!windows && trace.use === "none" && (!trace.changeKind || trace.changeKind === "prompt") &&
      <SectionHeader className="items-center" title="Compare two prompts"
        description="Add a task input and expected answer to test two instructions on this case."
        actions={<Link href={at("eval", trace.id, "experiment")}>Label for experiment</Link>} />}
    <Experiments project={project} trace={trace} />
    {!trace.changeKind && <section className="grid min-w-0 gap-2">
      <SectionHeader title="What would you change?" />
      <ChangePaths trace={trace} training={false} />
      <details className="text-xm">
        <summary className="w-fit cursor-pointer rounded-sm py-1 text-muted-foreground focus-ring hover:text-foreground">Training data, fine-tuning and reinforcement learning</summary>
        <ChangePaths trace={trace} training />
      </details>
    </section>}
    {trace.changeHarness ? <p className="text-xs leading-5 text-muted-foreground">Run a compatible test workflow or copy the patch into your own test adapter and import the new results. Your live agent stays unchanged.</p>
      : trace.changeKind && ["finetune", "data", "rl", "model"].includes(trace.changeKind)
      ? <Actions><Link href={at("examples")}>Review training data</Link><Link href={at("runs")}>Model runs</Link>
        <Link href={at("watch")}>Watch a training log</Link></Actions>
      : trace.changeKind && <p className="text-xs leading-5 text-muted-foreground">Apply the change in your agent, then score the original inputs. Prompt trials test text responses only.</p>}
  </>
}

function ChangePaths({ trace, training }: { trace: Trace; training: boolean }) {
  return <ul className="divide-y divide-border">
    {paths.filter(([key]) => ["data", "finetune", "rl"].includes(key) === training).map(([key, label, description]) => <li key={key}>
      <a className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 rounded-sm px-1 py-2.5 text-xm focus-ring hover:bg-muted sm:grid-cols-[10rem_minmax(0,1fr)_auto]" href={at("eval", trace.id, "plan", key)}>
        <span className="font-medium">{label}</span><span className="col-start-1 text-muted-foreground sm:col-start-2">{description}</span>
        <ChevronRight aria-hidden="true" className="col-start-2 row-span-2 row-start-1 size-3.5 text-muted-foreground sm:col-start-3 sm:row-span-1" />
      </a></li>)}
  </ul>
}

function ModelStage({ stage, runs, run }: { stage: string; runs: Run[]; run?: Run }) {
  const windows = useNativeWindows()
  const titles: Record<string, string> = {
    observe: "Training activity", evaluate: "Held-out answers", diagnose: "Inspect the run",
    improve: "Choose a training approach", verify: "Compare on the same test set", repeat: "Next experiment",
  }
  const detail: Record<string, string> = {
    observe: "Open a run to inspect its progress or follow logs from a job started elsewhere.",
    evaluate: "Check answers and exact matches. Keep practice questions separate from the final test.",
    diagnose: "Review the loss curve and look for mistakes by case. Lower loss alone does not establish better answers.",
    improve: "Review data, run supervised fine-tuning or DPO, or ask your agent for a plan. Run reinforcement learning externally and import the results.",
    verify: "Compare base and trained answers on unchanged inputs. Test the full agent separately for tool use.",
    repeat: "Use what you learned to choose the next run. Keep held-out test cases out of training.",
  }
  return <>
    <SectionHeader title={titles[stage]} description={detail[stage]} />
    {run && <><Stats items={[["Training state", run.state], ["Method", run.method?.toUpperCase() ?? "—"],
      ["Practice loss", run.practiceLossAfter?.toPrecision(4) ?? "—"], ["Test matches", run.answers?.test?.matches != null ? run.answers.test.matches + " / " + run.answers.test.rows : "—"]]} />
      <p className="text-xm text-muted-foreground [overflow-wrap:anywhere]">{shortModel(run.model)} · {run.tool ?? run.origin}{run.reason ? " · " + run.reason : ""}</p></>}
    <Actions>
      {run && <Link href={at("runs", run.run)}>Inspect run</Link>}
      {stage === "observe" && <Link href={at("watch")}>Watch logs</Link>}
      {["evaluate", "diagnose", "verify"].includes(stage) && <Link href={at("compare")}>Compare eval files</Link>}
      {stage === "verify" && run && <Link href={at("regression", run.run)}>Score regression cases</Link>}
      {["improve", "repeat"].includes(stage) && <Link href={at("examples")}>Review corrections</Link>}
      {!windows && runs.length > 0 && ["improve", "repeat"].includes(stage) && <Link href={at("improve")}>Plan runs</Link>}
      <Link href={at("runs")}>{runs.length ? "All runs" : "Get started"}</Link>
      {runs.length > 0 && ["improve", "repeat"].includes(stage) && <Link primary href={at(windows ? "prepare" : "new")}>{windows ? "Prepare data" : "New run"}</Link>}
    </Actions>
    {stage === "repeat" && <ModelHistory runs={runs} />}
  </>
}

type Props = { project: string | null; runs: Run[]; stage: string; focus?: string; research: ResearchAction }
export function CyclePage({ project, runs, stage, focus, research }: Props) {
  const { data, problem } = useCall<TraceSummary[]>(project ? "traces" : null, { project, include_decisions: true })
  const rows = data ?? []
  const extra = useRoute()[3]
  const info = stageFor(stage)
  const model = stage !== "test" && !!focus?.startsWith("run:")
  const run = runs.find(r => r.run === focus?.slice(4)) ?? runs[0]
  const picked = rows.find(t => t.id === focus) ?? (!focus || focus === "agent" || model ? nextCase(rows) : undefined)
  const details = !!picked && !model && ["diagnose", "improve", "verify", "test", "experiment", "workflow"].includes(stage)
  const trace = useCall<Trace>(details ? "trace" : null, { project, id: picked?.id })
  const current = model ? "run:" + (run?.run ?? "") : picked?.id
  if (project && stage === "results" && focus && extra) return <Suspense fallback={<p role="status">Loading experiment results…</p>}>
    <ExperimentResults project={project} source={focus} id={extra} />
  </Suspense>
  if (project && (stage === "experiment" || stage === "workflow")) {
    if (problem || trace.problem) return <ProblemNote problem={problem ?? trace.problem} />
    if (data && !picked) return <p className="text-xm">Choose a saved regression case in Improve.</p>
    if (stage === "workflow") {
      const loading = <p role="status">Loading workflow…</p>
      return trace.data ? <Suspense fallback={loading}><Workflow project={project} trace={trace.data} /></Suspense> : loading
    }
    return trace.data ? <PromptExperiment project={project} trace={trace.data} rows={rows} finding={extra} />
      : <p role="status" className="text-xm">Loading experiment…</p>
  }
  const index = primaryStages.indexOf(info)
  const next = primaryStages[index + 1] ?? stageFor("repeat")
  const matching = picked ? rows.filter(t => t.version === picked.version && t.example === picked.example) : []
  const planned = rows.filter(t => t.changeKind)
  const isTest = stage === "test"
  const showPicker = !isTest && (model ? runs.length > 0 : !!picked && stage !== "repeat")
  const researchAction = () => research({
    back: cycleLink(stage, current), question: info.goal, keywords: info.topic, caseId: !model ? picked?.id : undefined,
  })
  return <div className="mx-auto grid min-w-0 max-w-workspace gap-5 pb-6">
    <PageHeader title={isTest ? "Test prompt" : info.title} actions={<>
      {!isTest && <SegmentedControl aria-label="Improvement subject" value={model ? "model" : "agent"} onValueChange={v => go("cycle", stage, v === "model" ? "run:" + (run?.run ?? "") : picked?.id ?? "agent")}>
        <SegmentedControlItem value="agent">Agent</SegmentedControlItem><SegmentedControlItem value="model">Model</SegmentedControlItem>
      </SegmentedControl>}
      <Button variant="ghost" size="sm" onClick={researchAction}><BookOpen />Research</Button>
    </>} />
    {showPicker && <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5 border-y bg-background py-2 lg:sticky lg:top-(--bar-height) lg:z-10">
      <span className="text-xm text-muted-foreground">{model ? "Training run" : "Working case"}</span>
      <Select value={current} onValueChange={id => go("cycle", stage, id)}>
        <SelectTrigger size="sm" className="max-w-full sm:max-w-[26rem]" aria-label={model ? "Training run" : "Working case"}><SelectValue /></SelectTrigger>
        <SelectContent>{model ? runs.map(r => <SelectItem key={r.run} value={"run:" + r.run}>{r.run} · {shortModel(r.model)}</SelectItem>)
          : rows.map(t => <SelectItem key={t.id} value={t.id}>{t.name} · {t.version}{t.changeKind ? " · Planned" : ""}</SelectItem>)}</SelectContent>
      </Select>
      {!model && picked && <><CaseQueue rows={rows} current={picked.id} stage={stage} /><StatusBadge task value={taskOutcome(picked)} />{picked.example && <span className="text-xs text-muted-foreground">Simulated</span>}
        {(stage === "evaluate" || stage === "diagnose") && <div className="sm:ml-auto">
          <Link primary={stage === "evaluate"} href={cycleLink(next.id, picked.id)}>{stage === "evaluate" ? "Diagnose selected case" : "Improve this case"}</Link>
        </div>}
      </>}
    </div>}
    <ProblemNote problem={problem ?? trace.problem} />
    {project && !data && !problem ? <p className="text-xm">Loading project…</p>
      : model ? <ModelStage runs={runs} run={run} stage={stage} />
      : !project || !rows.length ? <section className="grid gap-3 border-t border-border pt-5">
        <SectionHeader title="Start with your agent" description="Import answers to score them, or connect a session to inspect its steps." />
        <Actions><Link primary href={at("baseline")}>Import agent results</Link><Link href={at("connect")}>Connect an agent</Link><Link href={at("import")}>Import trace</Link></Actions>
        <Actions><Button asChild variant="link" size="sm"><a href={at("eval")}>Open monitor</a></Button>
          <Button asChild variant="link" size="sm"><a href={at("live")}>Follow a log</a></Button></Actions>
      </section> : stage === "repeat" ? <History project={project} research={research} traces={rows} decisionId={focus && !rows.some(t => t.id === focus) && focus !== "agent" ? focus : undefined} />
      : !picked ? <Actions><p className="text-sm">This case is no longer available.</p><Link href={cycleLink("observe")}>Choose a case</Link></Actions>
      : stage === "observe" ? <>
        <Stats items={[["Saved traces", rows.filter(t => !t.answerOnly).length], ["Tool errors", rows.reduce((n, t) => n + t.toolErrors, 0)],
          ["Planned changes", planned.length], ["Selected case cost", picked.costUsd == null ? "—" : "$" + picked.costUsd]]} />
        <Actions><Link href={at("import")}>Import trace</Link><Link href={at("live")}>Follow a log</Link><Link href={at("eval")}>Open monitor</Link><Link primary href={cycleLink("evaluate", picked.id)}>Evaluate {picked.version}</Link></Actions>
        <section><SectionHeader title="Recent cases" description="Open a row to inspect its steps, timing and task evidence." /><Cases traces={rows} next="trace" /></section>
      </> : stage === "evaluate" ? <Evaluate project={project} trace={picked} rows={matching} />
      : trace.data && <CaseStage project={project} trace={trace.data} rows={rows} stage={stage} research={research} />}
    {!isTest && (model || stage === "repeat" && !!rows.length) && <footer className="flex flex-wrap items-center justify-end gap-2 border-t border-border pt-3">
      <Button asChild size="sm" variant="ghost"><a href={cycleLink(next.id, stage === "repeat" && !model ? undefined : current)}>{stage === "repeat" ? "Evaluate again" : stage === "verify" ? "Decision history" : "Next · " + next.title}<ArrowRight /></a></Button>
    </footer>}
  </div>
}
