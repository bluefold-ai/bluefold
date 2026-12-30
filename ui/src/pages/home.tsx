import { usePreferences } from "@/parts/preferences"
import { useWorkspaceField } from "@/parts/workspace-memory"
import { useState } from "react"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Assistant, type ResearchAction } from "@/parts/assistance"
import {
  Activity, ArrowRight, ChartNoAxesCombined, ChevronRight, CodeXml, Cpu, Database, FlaskConical,
  Gauge, Layers, ListChecks, Network, Plug, Radio, Route, ShieldCheck, Timer, Upload, type LucideIcon,
} from "lucide-react"
import { call, going, useAction, useCall, type Project, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { cn } from "@/lib/utils"
import { HomeChat } from "@/parts/home-chat"
import { TrainingRecipe } from "@/parts/training-recipe"
import { trainingStep } from "@/lib/training"
import { ago } from "@/lib/words"
import { cycleLink, nextCase } from "@/parts/cycle"
import { ProblemNote } from "@/parts/state"
import { changeKinds, StatusBadge, taskOutcome, type TraceSummary } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Props = {
  research: ResearchAction
  project: string | null
  onSample: (folder: string, id?: string) => void
}

const row = "-mx-2 flex min-h-10 min-w-0 items-center gap-3 rounded-md px-2 py-2 text-left text-xm focus-ring hover:bg-control-hover active:bg-control-pressed"

function Launch({ icon: Icon, page, title, detail, params = [], stacked }: {
  icon: LucideIcon; page: string; title: string; detail?: string; params?: string[]; stacked?: boolean
}) {
  return <a href={at(page, ...params)} className={cn(row, stacked && "group")}>
    <Icon aria-hidden="true" className={detail ? "size-4 shrink-0 text-(--action) dark:text-(--ring)" : "size-4 shrink-0 text-muted-foreground"} />
    <span className={cn("min-w-0 flex-1", detail && "grid items-center gap-y-0.5", !stacked && detail && "@lg:grid-cols-[10.25rem_minmax(0,1fr)] @3xl:grid-cols-[12rem_minmax(0,1fr)]")}>
      <span className={detail ? "font-medium" : undefined}>{title}</span>
      {detail && <span className="text-xs leading-4 text-muted-foreground">{detail}</span>}
    </span>
    {stacked && <ChevronRight aria-hidden="true" className="size-3.5 shrink-0 text-muted-foreground group-hover:text-foreground" />}
  </a>
}

const welcome = "min-h-[calc(100dvh-var(--bar-height)-5rem)] max-w-[36rem] content-center pb-[5vh]"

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

export function HomePage({ research, project, onSample }: Props) {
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
  return <div className={cn("@container mx-auto grid w-full grid-cols-1 gap-7", history.length ? "max-w-workspace" : welcome)}>
    <header className="flex flex-wrap items-center justify-between gap-3">
      <div className="min-w-0">
        <h1 className="text-page font-semibold tracking-tight">{windows ? "Yoomi for Windows" : "Yoomi"}</h1>
        {!project && <p className="mt-1 text-xm text-muted-foreground">Inspect agent traces and verify fixes on saved cases.</p>}
      </div>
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
        <Button asChild size="xs" variant="ghost"><a href={at("eval")}>Open monitor<ArrowRight /></a></Button>
      </div>}
    </section>}
    <section className="border-t border-border pt-5" aria-label="Use your own data">
      {!compact && <h2 className="mb-2 text-xs font-medium text-muted-foreground">Use your own data</h2>}
      <div className={compact ? "flex flex-wrap gap-x-6 text-muted-foreground" : "grid grid-cols-1"}>
        {!assisted && <Launch icon={ListChecks} page="baseline" title="Import agent results" detail={compact ? undefined : "Check a JSONL file against expected answers"} />}
        {!windows && <Launch icon={CodeXml} page="code" title="Edit code with an agent" detail={compact ? undefined : "Review proposed changes before saving them"} />}
        <Launch icon={Plug} page="connect" title="Connect an agent" detail={compact ? undefined : "Receive traces or inspect coding sessions"} />
        <Launch icon={Radio} page="live" title="Follow a live log" detail={compact ? undefined : "Watch steps and tool calls in real time"} />
        <Launch icon={Upload} page="import" title="Import a trace" detail={compact ? undefined : "Inspect a saved runtime log"} />
      </div>
    </section>
    {windows && <p className="text-xm text-muted-foreground">For training and agent reviews, choose Yoomi → Restart with WSL 2 in the desktop app.</p>}
  </div>
}

function RecentRuns({ runs }: { runs: Run[] }) {
  return <div className="min-w-0 border-b border-border">
    <Table aria-label="Recent runs" className="table-fixed [overflow-wrap:anywhere]">
      <TableHeader><TableRow>
        <TableHead className="h-8 w-[32%] px-0 whitespace-normal @xl:w-[24%]">Recent runs</TableHead>
        <TableHead className="hidden h-8 w-[21%] px-0 @xl:table-cell">Method</TableHead>
        <TableHead className="h-8 px-0 whitespace-normal">Activity</TableHead>
        <TableHead className="h-8 w-[30%] px-0 text-right whitespace-normal @xl:w-[23%]">Practice matches</TableHead>
      </TableRow></TableHeader>
      <TableBody>{runs.map(run => {
        const practice = run.answers?.practice
        const method = run.method?.toUpperCase() ?? "Imported log"
        return <TableRow key={run.run} className="relative">
          <TableCell className="pr-2 pl-0 whitespace-normal">
            <a href={at("runs", run.run)} className="rounded-sm font-medium focus-ring after:absolute after:inset-0">{run.run}</a>
            <span className="block text-xs text-muted-foreground @xl:hidden">{method}</span>
          </TableCell>
          <TableCell className="hidden pr-2 pl-0 whitespace-normal @xl:table-cell">{method}</TableCell>
          <TableCell className="pr-2 pl-0 whitespace-normal">
            <span className={cn("capitalize", run.state === "failed" && "text-destructive", run.state === "stalled" && "text-warning")}>{run.state}</span>
            <time className="block text-xs text-muted-foreground @xl:ml-2 @xl:inline" dateTime={run.createdAt} title={new Date(run.createdAt).toLocaleString("en")}><span className="sr-only">Created </span>{ago(run.createdAt)}</time>
          </TableCell>
          <TableCell className="px-0 text-right font-medium whitespace-normal tabular-nums">
            {practice?.matches != null ? practice.matches + " / " + practice.rows : <><span aria-hidden="true" className="font-normal text-muted-foreground">—</span><span className="sr-only">Not scored</span></>}
          </TableCell>
        </TableRow>
      })}</TableBody>
    </Table>
  </div>
}

export function TrainingHome({ project, runs }: { project: string | null; runs?: Run[] }) {
  const windows = useNativeWindows()
  const { prefs } = usePreferences()
  const [filter, setFilter] = useWorkspaceField("training.homeFilter", "Recent")
  const visible = prefs.showRecent ? [...(runs ?? [])].reverse() : []
  const running = visible.filter(r => going(r.state))
  const current = running[0] ?? visible[0]
  const action = current && trainingStep(current, visible, windows)
  const recent = (filter === "In progress" ? running : current ? [current, ...visible.filter(r => r !== current)] : []).slice(0, 5)
  const target = at(windows ? "prepare" : project ? "new" : "runs")
  const trainingActions = <div className="flex flex-wrap items-center gap-2">
    <Button variant={action ? "outline" : "default"} asChild><a href={target}>{windows ? "Prepare data" : project ? "New run" : "Set up training"}<ArrowRight /></a></Button>
    <TrainingRecipe />
  </div>
  return <div className={cn("@container mx-auto grid w-full max-w-[49rem] grid-cols-1 gap-6", current ? "max-w-workspace" : "min-h-[calc(100dvh-var(--bar-height)-4rem)] content-center")}>
    {!windows && <HomeChat project={project} runs={runs} />}
    {current ? <header className="flex flex-wrap items-center justify-between gap-2">
      <h1 className="text-page font-semibold tracking-tight">Post-training</h1>
      {trainingActions}
    </header> : <div className="grid min-w-0 grid-cols-1 gap-6 @2xl:grid-cols-2 @2xl:gap-12">
      <section aria-label="Post-training" className="flex min-w-0 flex-col items-start gap-3">
        <h1 className="flex items-center gap-2 text-page font-semibold tracking-tight"><Layers className="size-5 text-action-ink" aria-hidden />Post-training</h1>
        <p className="flex-1 text-xm text-pretty text-muted-foreground">{windows
          ? "Prepare SFT or DPO data and inspect training logs. To train, choose Yoomi → Restart with WSL 2."
          : "Fine-tune a model with LoRA, inspect training loss and compare answers across runs."}</p>
        {trainingActions}
      </section>
      <section aria-label="Inference" className="flex min-w-0 flex-col items-start gap-3">
        <h2 className="flex items-center gap-2 text-page font-semibold tracking-tight"><Gauge className="size-5 text-action-ink" aria-hidden />Inference</h2>
        <p className="flex-1 text-xm text-pretty text-muted-foreground">{windows
          ? "Compare saved responses, latency and cost. Use WSL 2 to benchmark a model server."
          : "Benchmark model servers and compare latency, throughput and cost on the same tasks."}</p>
        <div className="flex flex-wrap items-center gap-2">
          <Button asChild><a href={at("home", "inference")}>Open inference<ArrowRight /></a></Button>
          <Button size="sm" variant="outline" asChild><a href={at("baseline", "inference")}><Upload />Import results</a></Button>
        </div>
      </section>
    </div>}
    {current && action && <section className="grid min-w-0 grid-cols-1 gap-3">
      <SegmentedControl aria-label="Run activity" className="justify-self-start" value={filter} onValueChange={setFilter}>
        <SegmentedControlItem value="Recent">Recent</SegmentedControlItem>
        <SegmentedControlItem value="In progress">In progress · {running.length}</SegmentedControlItem>
      </SegmentedControl>
      {recent.length ? <RecentRuns runs={recent} /> : <p role="status" className="py-3 text-xm text-muted-foreground">No runs in progress.</p>}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xm text-muted-foreground">{action.detail}</p>
        <Button size="sm" asChild><a href={action.href}>{action.title}<ArrowRight /></a></Button>
      </div>
    </section>}
    {!current && <section className="grid gap-2 rounded-lg bg-muted/55 px-4 py-3 text-xm" aria-label="Offline examples">
      <p className="text-muted-foreground">Explore simulated runs offline. No GPU, model download or agent account needed.</p>
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <a href={at("watch", "example", "sft")} className="rounded-sm font-medium text-action-ink underline-offset-4 focus-ring hover:underline">Explore an SFT example</a>
        <a href={at("benchmark", "example")} className="rounded-sm font-medium text-action-ink underline-offset-4 focus-ring hover:underline">Explore an inference example</a>
      </div>
    </section>}
    <div className="grid min-w-0 grid-cols-1 gap-6 @2xl:grid-cols-2 @2xl:gap-12">
      <section className="min-w-0" aria-label="Training tools">
        <h2 className="mb-1 border-b pb-2 text-section font-semibold">Training tools</h2>
        <Launch stacked icon={Activity} page="watch" title="Analyze training" detail="Inspect a log and follow metrics by step" />
        <Launch stacked icon={Layers} page="watch" params={["inspect", "rollouts"]} title="Inspect rollouts" detail="Compare rewards and adjust their weights" />
        {!windows && <Launch stacked icon={Route} page="improve" title="Plan training runs" detail="Test changes within a trial budget" />}
        <Launch stacked icon={ListChecks} page="compare" title="Compare evaluations" detail="Check two results on the same tasks" />
        <Launch stacked icon={Database} page="examples" title="Use corrected answers" detail="Turn reviewed labels into training examples" />
      </section>
      <section className="min-w-0" aria-label="GPU profiling">
        <h2 className="mb-1 border-b pb-2 text-section font-semibold">GPU profiling</h2>
        <Launch stacked icon={Cpu} page="tools" params={["nsight", "inference"]} title="CUDA kernel profile" detail="Open an Nsight capture or try a simulated kernel" />
        <Launch stacked icon={Timer} page="tools" params={["torch", "training"]} title="PyTorch Profiler" detail="Inspect CPU and GPU activity in a trace" />
        <Launch stacked icon={Network} page="tools" params={["nccl", "training"]} title="NCCL Tests" detail="Compare collective bandwidth by message size" />
        <Launch stacked icon={ShieldCheck} page="tools" params={["sanitizer", "training"]} title="Compute Sanitizer" detail="Review CUDA memory errors and data races" />
        <Launch stacked icon={Activity} page="inference" params={["live"]} title="Live monitor" detail="Check server queues and GPU activity" />
      </section>
    </div>
    <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3 text-xm">
      <a href={at("experiments")} className="inline-flex items-center gap-2 rounded-sm py-1 font-medium text-action-ink focus-ring hover:underline"><FlaskConical className="size-4" aria-hidden />View experiments</a>
      {current && <a href={at("home", "inference")} className="inline-flex items-center gap-2 rounded-sm py-1 font-medium text-action-ink focus-ring hover:underline">Open inference<ArrowRight className="size-4" aria-hidden /></a>}
    </div>
  </div>
}
