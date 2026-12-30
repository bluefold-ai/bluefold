import { usePreferences } from "@/parts/preferences"
import { useWorkspaceField } from "@/parts/workspace-memory"
import { useState, type ReactNode } from "react"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Assistant, type ResearchAction } from "@/parts/assistance"
import {
  Activity, ArrowRight, BookOpen, Bot, ChartNoAxesCombined, ChevronRight, CodeXml, Cpu, Database, FileChartColumn, FlaskConical,
  Gauge, Layers, ListChecks, Network, Plug, Radio, Route, Search, ShieldCheck, SlidersHorizontal, Timer, Upload, Workflow, type LucideIcon,
} from "lucide-react"
import { call, useAction, useCall, type Project, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import type { Workspace } from "@/parts/workspaces"
import { cn } from "@/lib/utils"
import { HomeChat } from "@/parts/home-chat"
import { TrainingRecipe } from "@/parts/training-recipe"
import { HomeRecent } from "@/parts/home-recent"
import { ago } from "@/lib/words"
import { cycleLink, nextCase } from "@/parts/cycle"
import { ProblemNote } from "@/parts/state"
import { changeKinds, StatusBadge, taskOutcome, type TraceSummary } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type AgentProps = {
  research: ResearchAction
  project: string | null
  onSample: (folder: string, id?: string) => void
}

const row = "-mx-2 flex min-h-10 min-w-0 items-center gap-3 rounded-md px-2 py-2 text-left text-xm focus-ring hover:bg-control-hover active:bg-control-pressed"

function Launch({ icon: Icon, page, title, detail, params = [], stacked }: {
  icon: LucideIcon; page: string; title: string; detail?: string; params?: string[]; stacked?: boolean
}) {
  return <a href={at(page, ...params)} aria-label={title} aria-description={detail} className={cn(row, stacked && "group")}>
    <Icon aria-hidden="true" className={detail ? "size-4 shrink-0 text-(--action) dark:text-(--ring)" : "size-4 shrink-0 text-muted-foreground"} />
    <span className={cn("min-w-0 flex-1", detail && "grid items-center gap-y-0.5", !stacked && detail && "@lg:grid-cols-[10.25rem_minmax(0,1fr)]")}>
      <span className={detail ? "font-medium" : undefined}>{title}</span>
      {detail && <span className="text-xs leading-4 text-muted-foreground">{detail}</span>}
    </span>
    {stacked && <ChevronRight aria-hidden="true" className="size-3.5 shrink-0 text-muted-foreground group-hover:text-foreground" />}
  </a>
}

function nextStep(traces: TraceSummary[]) {
  const plan = traces.find(t => t.changeKind && !t.reviewedWith)
  if (plan?.changeKind) {
    const ready = plan.use === "regression"
    return {
      href: ready ? at("regression", "case-" + plan.id) : at("eval", plan.id),
      title: "Planned change · " + changeKinds[plan.changeKind],
      detail: plan.name + " · " + plan.version,
      action: ready ? "Verify change" : "Review change"
    }
  }
  const current = nextCase(traces)
  if (current && taskOutcome(current) === "fail") return {
    href: cycleLink("diagnose", current.id), title: "Investigate a failed answer",
    detail: current.name + " · " + current.version, action: "Diagnose failure"
  }
  if (current && taskOutcome(current) === "unknown") return {
    href: at("eval", current.id), title: "Check an unverified task",
    detail: current.name + " · " + current.version, action: "Review evidence"
  }
  if (traces.some(t => t.use === "regression")) return {
    href: at("regression"), title: "Check for regressions", detail: "Compare answers on the same cases.", action: "Compare versions"
  }
  if (traces.some(t => t.use === "train")) return {
    href: at("examples"), title: "Review corrections", detail: "Choose examples for SFT or DPO.", action: "View examples"
  }
  if (traces.length) return {
    href: at("eval", traces[0].id), title: "Inspect the latest trace", detail: traces[0].name, action: "Open trace"
  }
}

function AgentActions({ research, project, onSample }: AgentProps) {
  const windows = useNativeWindows()
  const { prefs } = usePreferences()
  const [mode, setMode] = useState<string>(prefs.homeMode)
  const { data: traces, problem } = useCall<TraceSummary[]>(project ? "traces" : null, { project, include_decisions: true })
  const sample = useAction()
  const assisted = !windows && mode === "agent"
  const empty = !project || traces?.length === 0
  const showHistory = prefs.showRecent && !assisted && !empty
  const [filter, setFilter] = useWorkspaceField("home.taskFilter", "All")
  const [expanded, setExpanded] = useState(false)
  const history = showHistory ? traces ?? [] : []
  const queues = {
    All: history,
    Failed: history.filter(t => taskOutcome(t) === "fail"),
    Unverified: history.filter(t => taskOutcome(t) === "unknown"),
    Planned: history.filter(t => t.changeKind && !t.reviewedWith),
  }
  const matching = queues[filter as keyof typeof queues]
  const recent = matching.slice(0, expanded ? 20 : 5)
  const next = prefs.showRecent && nextStep(traces ?? [])
  const investigate = () => sample.run(async () => {
    const { folder } = await call<Project>("make_project", { name: "Refund example " + crypto.randomUUID().slice(0, 6) })
    await call("example_traces", { project: folder })
    const examples = await call<TraceSummary[]>("traces", { project: folder })
    onSample(folder, examples.find(t => t.name === "RF-018" && t.version === "1.7")?.id)
  })
  const compact = !!history.length || assisted
  return <section aria-label="Agent tools" className="grid min-w-0 grid-cols-1 gap-4">
    <header className="flex flex-wrap items-center justify-between gap-2 border-b pb-2">
      <h2 className="text-section font-semibold">Agent tools</h2>
      {!windows && <SegmentedControl aria-label="Work mode" value={mode} onValueChange={setMode}>
        <SegmentedControlItem value="manual">Manual</SegmentedControlItem>
        <SegmentedControlItem value="agent">Agent</SegmentedControlItem>
      </SegmentedControl>}
    </header>
    {assisted && <Assistant project={project} traces={traces ?? []} research={research} />}
    {next ? <section aria-label="Next step" className="flex min-w-0 flex-wrap items-center justify-between gap-3 rounded-lg border bg-muted/25 px-4 py-3">
      <div className="min-w-0 flex-1 basis-52">
        <h2 className="text-section font-semibold">{next.title}</h2>
        <p className="mt-1 text-xm break-words text-muted-foreground">{next.detail}</p>
      </div>
      <Button variant={assisted ? "outline" : "default"} asChild><a href={next.href}>{next.action}<ArrowRight aria-hidden="true" /></a></Button>
    </section> : empty && !problem && <section className="flex flex-wrap items-center justify-between gap-3">
      <div className="min-w-0 flex-1 basis-64">
        <h2 className="text-section font-semibold">Investigate a failed run</h2>
        <p className="mt-1 text-xm leading-5 text-pretty text-muted-foreground">Trace a failed refund, test a fix and check all eight cases offline.</p>
      </div>
      <Button variant={assisted ? "outline" : "default"} loading={sample.going} onClick={investigate}>Open sample project</Button>
    </section>}
    <ProblemNote problem={problem ?? sample.problem} />
    {!!history.length && <section aria-label="Recent activity" className="grid min-w-0 grid-cols-1">
      <div className="mb-1 flex flex-wrap items-center justify-between gap-2 border-b pb-2">
        <h2 className="text-xm font-medium">Recent activity</h2>
        <div className="flex flex-wrap gap-1" role="group" aria-label="Filter recent cases">
          {Object.entries(queues).map(([name, rows]) => <Button key={name} size="xs" variant="ghost"
            aria-pressed={filter === name} onClick={() => { setFilter(name); setExpanded(false) }}>
            {name}<span className="text-muted-foreground tabular-nums">{rows.length}</span>
          </Button>)}
        </div>
      </div>
      {!recent.length && <p role="status" className="py-3 text-xm text-muted-foreground">No {filter.toLowerCase()} cases in this project.</p>}
      {recent.map(t => <a key={t.id} href={at("eval", t.id)} className={row}>
        <ChartNoAxesCombined className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
        <span className="min-w-0 flex-1 truncate">{t.name}<span className="ml-1 text-muted-foreground">{t.version}</span></span>
        <span className="shrink-0 text-xs"><StatusBadge task value={taskOutcome(t)} /></span>
        <time className="w-20 shrink-0 text-right text-xs text-muted-foreground tabular-nums" dateTime={t.createdAt} title={new Date(t.createdAt).toLocaleString("en")}>{ago(t.createdAt)}</time>
      </a>)}
      {matching.length > 5 && <div className="mt-2 flex items-center justify-between gap-2">
        <Button size="xs" variant="ghost" onClick={() => setExpanded(!expanded)}>{expanded ? "Show fewer" : "Show more cases"}</Button>
        <Button asChild size="xs" variant="ghost"><a href={at("eval")}>View all cases<ArrowRight /></a></Button>
      </div>}
    </section>}
    <section className="border-t border-border pt-3" aria-label="Use your own data">
      {!compact && <h2 className="mb-2 text-xs font-medium text-muted-foreground">Use your own data</h2>}
      <div className={compact ? "flex flex-wrap gap-x-6 text-muted-foreground" : "grid grid-cols-1 @3xl:grid-cols-2 @3xl:gap-x-10"}>
        {!assisted && <Launch icon={ListChecks} page="baseline" title="Import agent results" detail={compact ? undefined : "Check answers in a JSONL file"} />}
        {!windows && <Launch icon={CodeXml} page="code" title="Edit code with an agent" detail={compact ? undefined : "Review edits before saving"} />}
        <Launch icon={Plug} page="connect" title="Connect an agent" detail={compact ? undefined : "Receive traces or find sessions"} />
        <Launch icon={Radio} page="live" title="Follow a live log" detail={compact ? undefined : "Watch steps and tool calls"} />
        <Launch icon={Upload} page="import" title="Import a trace" detail={compact ? undefined : "Inspect a saved runtime log"} />
      </div>
    </section>
  </section>
}

function Module({ title, icon: Icon, detail, children }: {
  title: string; icon: LucideIcon; detail: string; children: ReactNode
}) {
  return <section aria-label={title} className="flex min-w-0 flex-col items-start gap-2">
    <h2 className="flex items-center gap-2 text-page font-semibold tracking-tight">
      <Icon aria-hidden className="size-5 text-action-ink" />{title}
    </h2>
    <p className="flex-1 text-xm leading-5 text-pretty text-muted-foreground">{detail}</p>
    <div className="mt-0.5 flex flex-wrap items-center gap-2">{children}</div>
  </section>
}

const columns = "grid min-w-0 grid-cols-1 gap-y-5 @2xl:grid-cols-2 @2xl:gap-x-10"

function Modules({ project, workspace }: { project: string | null; workspace: Workspace }) {
  const windows = useNativeWindows()
  const target = at(windows ? "prepare" : project ? "new" : "runs")
  return <div className={columns}>
    <Module title="Post-training" icon={Layers} detail={windows
      ? "Prepare SFT or DPO data and inspect training logs."
      : "Fine-tune with LoRA and compare checkpoints on your own examples."}>
      <Button asChild><a href={target}>{windows ? "Prepare data" : project ? "New run" : "Set up training"}<ArrowRight /></a></Button>
      <TrainingRecipe />
    </Module>
    <Module title="Inference" icon={Gauge} detail={windows
      ? "Compare saved responses, latency and cost."
      : "Benchmark model servers and compare accuracy, latency and cost."}>
      <Button asChild><a href={at("inference")}>Open inference<ArrowRight /></a></Button>
      <Button size="sm" variant="outline" asChild><a href={at("baseline", "inference")}><Upload />Import results</a></Button>
    </Module>
    <Module title="Agent" icon={Bot} detail="Trace a failed task and check a fix against past cases.">
      <Button variant="secondary" asChild>{workspace === "agent"
        ? <a href={at("eval")}>Open monitor<ArrowRight /></a>
        : <a href={at("home", "agent")}>Open agent<ArrowRight /></a>}</Button>
      <Button size="sm" variant="outline" asChild><a href={at("regression")}><ListChecks />Check regressions</a></Button>
    </Module>
    <Module title="Research" icon={BookOpen} detail="Find papers and turn a method into a testable experiment.">
      <Button variant="secondary" asChild><a href={at("research")}>Open research<ArrowRight /></a></Button>
      <Button size="sm" variant="outline" asChild><a href={at("research", "deep")}><Search />Deep research</a></Button>
    </Module>
  </div>
}

function TrainingTools() {
  const windows = useNativeWindows()
  return <section className="min-w-0" aria-label="Training tools">
    <h3 className="mb-1 border-b pb-2 text-section font-semibold">Training tools</h3>
    <Launch stacked icon={Activity} page="watch" title="Analyze training" detail="Inspect a log and follow metrics by step" />
    <Launch stacked icon={Layers} page="watch" params={["inspect", "rollouts"]} title="Inspect rollouts" detail="Compare rewards and adjust their weights" />
    {!windows && <Launch stacked icon={Route} page="improve" title="Plan training runs" detail="Test changes within a trial budget" />}
    <Launch stacked icon={ListChecks} page="compare" title="Compare evaluations" detail="Check two results on the same tasks" />
    <Launch stacked icon={Database} page="examples" title="Use corrected answers" detail="Turn reviewed labels into training examples" />
  </section>
}

function InferenceTools() {
  const windows = useNativeWindows()
  return <section className="min-w-0" aria-label="Inference tools">
    <h3 className="mb-1 border-b pb-2 text-section font-semibold">Inference tools</h3>
    {!windows && <>
      <Launch stacked icon={Gauge} page="benchmark" title="New benchmark" detail="Compare two endpoints on the same requests" />
      <Launch stacked icon={SlidersHorizontal} page="benchmark" params={["optimize"]} title="Optimize inference" detail="Test concurrency against a latency target" />
    </>}
    <Launch stacked icon={Workflow} page="inference" params={["flow"]} title="Explore inference flow" detail="Follow a request through prefill and decode" />
    <Launch stacked icon={FileChartColumn} page="benchmark" params={["vllm"]} title="Analyze vLLM report" detail="Find slow requests in a saved benchmark" />
    <Launch stacked icon={ListChecks} page="compare" title="Compare eval files" detail="Check two results on the same tasks" />
  </section>
}

function ProfilingTools({ inference }: { inference: boolean }) {
  return <section className="min-w-0" aria-label="GPU profiling">
    <h3 className="mb-1 border-b pb-2 text-section font-semibold">GPU profiling</h3>
    <Launch stacked icon={Activity} page="inference" params={["live"]} title={inference ? "Open live monitor" : "Live monitor"} detail="Check server queues and GPU activity" />
    <Launch stacked icon={Cpu} page="tools" params={["nsight", "inference"]} title="CUDA kernel profile" detail="Open an Nsight capture or try a simulated kernel" />
    <Launch stacked icon={Timer} page="tools" params={["torch", "training"]} title="PyTorch Profiler" detail="Inspect CPU and GPU activity in a trace" />
    <Launch stacked icon={Network} page="tools" params={["nccl", "training"]} title="NCCL Tests" detail="Compare collective bandwidth by message size" />
    <Launch stacked icon={ShieldCheck} page="tools" params={["sanitizer", "training"]} title="Compute Sanitizer" detail="Review CUDA memory errors and data races" />
  </section>
}

function Examples({ children }: { children?: ReactNode }) {
  const link = "rounded-sm font-medium text-action-ink underline-offset-4 focus-ring hover:underline"
  return <section aria-label="Offline examples" className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-md bg-muted/55 px-3 py-2.5 text-xm">
    <h2 className="text-muted-foreground">Offline examples</h2>
    <a href={at("watch", "example", "sft")} className={link}>Explore an SFT example</a>
    <a href={at("benchmark", "example")} className={link}>Explore an inference example</a>
    {children && <div className="@2xl:ml-auto">{children}</div>}
  </section>
}

export function HomePage({ project, workspace, runs, research, visitedResearch, onSample }: AgentProps & {
  workspace: Workspace; runs?: Run[]; visitedResearch: boolean
}) {
  const windows = useNativeWindows()
  const { prefs } = usePreferences()
  const experiments = <a href={at("experiments")} className="inline-flex items-center gap-2 rounded-sm text-xm font-medium text-action-ink focus-ring hover:underline">
    <FlaskConical className="size-4" aria-hidden />View experiments
  </a>
  const recent = project && prefs.showRecent &&
    <HomeRecent project={project} workspace={workspace} runs={runs}>{experiments}</HomeRecent>
  return <div className="@container mx-auto grid w-full max-w-workspace grid-cols-1 gap-6">
    {windows ? <header className="grid gap-1">
      <h1 className="text-page font-semibold">Yoomi for Windows</h1>
      <p className="text-xm text-muted-foreground">For chat, training and live benchmarks, choose Yoomi → Restart with WSL 2.</p>
    </header> : <HomeChat workspace={workspace} project={project} runs={runs} research={research} visitedResearch={visitedResearch} />}
    <Modules project={project} workspace={workspace} />
    {workspace === "agent" ? <>
      <AgentActions research={research} project={project} onSample={onSample} />
      {recent || <div className="border-t pt-3">{experiments}</div>}
    </> : <>
      {recent || <Examples>{experiments}</Examples>}
      <section aria-label="Quick actions" className={columns}>
        <h2 className="sr-only">Quick actions</h2>
        {workspace === "inference" ? <InferenceTools /> : <TrainingTools />}
        <ProfilingTools inference={workspace === "inference"} />
      </section>
      {recent && <Examples />}
    </>}
  </div>
}
