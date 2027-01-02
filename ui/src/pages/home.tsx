import { usePreferences } from "@/parts/preferences"
import { useWorkspaceField } from "@/parts/workspace-memory"
import { useState } from "react"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Assistant, type ResearchAction } from "@/parts/assistance"
import {
  Activity, ArrowRight, BookOpen, Bot, ChartNoAxesCombined, ChevronDown, ChevronRight, CodeXml, Cpu, Database, FileChartColumn, Folder, FolderInput, FolderPlus, History,
  FlaskConical, Gauge, GitCompareArrows, Layers, ListChecks, Network, Plug, Radio, Route, Search, ShieldCheck, SlidersHorizontal, Target, Timer, Upload, Workflow, type LucideIcon,
} from "lucide-react"
import { call, useAction, useCall, type Project, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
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
import { at, go } from "@/route"

type AgentProps = {
  research: ResearchAction
  project: string | null
  onSample: (folder: string, id?: string) => void
}

const row = "-mx-2 flex min-h-10 min-w-0 items-center gap-3 rounded-md px-2 py-2 text-left text-xm focus-ring hover:bg-control-hover active:bg-control-pressed"

function Launch({ icon: Icon, page, title, detail, params = [], compact }: {
  icon: LucideIcon; page: string; title: string; detail?: string; params?: string[]; compact?: boolean
}) {
  return <a href={at(page, ...params)} aria-label={title} aria-description={detail} title={compact ? detail : undefined} className={cn(row, compact && "group min-h-9 py-1.5")}>
    <Icon aria-hidden="true" className="size-4 shrink-0 text-muted-foreground group-hover:text-action-ink" />
    <span className={cn("min-w-0 flex-1", !compact && detail && "grid items-center gap-y-0.5 @lg:grid-cols-[10.25rem_minmax(0,1fr)]")}>
      <span className={detail ? "font-medium" : undefined}>{title}</span>
      {!compact && detail && <span className="text-xs leading-4 text-muted-foreground">{detail}</span>}
    </span>
    {compact && <ChevronRight aria-hidden="true" className="size-3.5 shrink-0 text-muted-foreground group-hover:text-foreground pointer-fine:opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100" />}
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
    href: at("regression"), title: "Check for regressions", detail: "Compare answers on the same cases.", action: "Compare agent versions"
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
      <h3 className="text-section font-semibold">Agent tools</h3>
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
        <Launch icon={ShieldCheck} page="regression" title="Check regressions" detail={compact ? undefined : "Replay saved cases"} />
        <Launch icon={Upload} page="import" title="Import a trace" detail={compact ? undefined : "Inspect a saved runtime log"} />
      </div>
    </section>
  </section>
}

const modules = [
  { id: "training", title: "Post-training", icon: Layers },
  { id: "inference", title: "Inference", icon: Gauge },
  { id: "agent", title: "Agent", icon: Bot },
  { id: "research", title: "Research", icon: BookOpen },
] as const

const columns = "grid min-w-0 grid-cols-1 gap-y-5 @2xl:grid-cols-2 @2xl:gap-x-10"

function ProjectActions({ current, onNew }: { current?: Project; onNew: () => void }) {
  const item = "group flex min-w-0 items-center gap-3 rounded-lg border bg-card px-3.5 py-3 text-left focus-ring transition-colors hover:border-action-ink hover:bg-ghost-hover active:bg-ghost-pressed"
  return <div role="group" aria-label="Project actions" data-home-extras
    className={current ? "flex flex-wrap items-center gap-2" : "grid grid-cols-1 gap-2.5 @lg:grid-cols-2"}>
    {current ? <>
      <a href={at("overview")} className="flex min-w-0 flex-1 basis-32 items-center gap-2 rounded-sm text-xm font-medium focus-ring hover:text-action-ink" title={current.folder}>
        <Folder aria-hidden className="size-4 shrink-0 text-muted-foreground" />
        <span className="truncate">{current.name}</span>
      </a>
      <Button variant="secondary" asChild><a href={at("overview", "import")}><FolderInput />Import project</a></Button>
      <Button variant="secondary" onClick={onNew}><FolderPlus />New project</Button>
    </> : <>
      <a className={item} href={at("overview", "import")} aria-label="Import project" aria-description="Improve an existing project">
        <FolderInput aria-hidden className="size-5 shrink-0 text-action-ink" />
        <span className="grid gap-0.5">
          <span className="text-sm font-medium">Import project</span>
          <span className="text-xs text-muted-foreground">Improve an existing project</span>
        </span>
        <ChevronRight aria-hidden className="ml-auto size-4 shrink-0 text-muted-foreground group-hover:text-action-ink" />
      </a>
      <button type="button" className={item} onClick={onNew} aria-haspopup="dialog" aria-label="New project" aria-description="Start with an empty folder">
        <FolderPlus aria-hidden className="size-5 shrink-0 text-action-ink" />
        <span className="grid gap-0.5">
          <span className="text-sm font-medium">New project</span>
          <span className="text-xs text-muted-foreground">Start with an empty folder</span>
        </span>
        <ChevronRight aria-hidden className="ml-auto size-4 shrink-0 text-muted-foreground group-hover:text-action-ink" />
      </button>
    </>}
  </div>
}

function ExperimentActions({ project }: { project: string | null }) {
  return <div role="group" aria-label="Experiment actions" data-home-extras
    className="grid grid-cols-1 justify-center gap-2 [&>*]:min-h-9 [&>*]:px-2 @[22rem]:grid-cols-2 @xl:flex @xl:[&>*]:px-3.5">
    <Button asChild className="col-span-full"><a href={at("experiments", "goal")}><Target />Set a goal</a></Button>
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="secondary"><GitCompareArrows />Compare versions<ChevronDown className="size-3.5" /></Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="center">
        <DropdownMenuItem asChild>
          <a href={project ? at("regression") : at("baseline")}><Bot />{project ? "Compare agent results" : "Import agent results"}</a>
        </DropdownMenuItem>
        <DropdownMenuItem asChild>
          <a href={project ? at("inference") : at("baseline", "inference")}><Gauge />{project ? "Compare inference results" : "Import inference results"}</a>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
    <Button asChild variant="secondary"><a href={at("experiments")}><FlaskConical />Continue experiments</a></Button>
  </div>
}

function Modules({ workspace, panel }: { workspace: Workspace; panel?: string }) {
  return <div role="group" aria-label="Shortcuts" data-home-extras className="grid grid-cols-2 gap-x-2 gap-y-1 @xl:grid-cols-4">
    {modules.map(({ id, title, icon: Icon }) => {
      const active = id === "research" ? panel === "research" : workspace === id && panel === "shortcuts"
      const target = id === "research" ? workspace : id
      return <h2 key={id} className="min-w-0">
        <button type="button" aria-expanded={active} aria-controls={active ? "home-panel" : undefined}
          onClick={() => active ? go("home", workspace) : go("home", target, id === "research" ? "research" : "shortcuts")}
          className="group flex min-h-11 w-full items-center gap-1 rounded-lg px-1 py-2 text-xm font-medium focus-ring hover:bg-control-hover aria-expanded:bg-control-pressed @[22rem]:gap-2 @[22rem]:px-2 @xl:justify-center">
          <Icon aria-hidden className="size-4 shrink-0 text-muted-foreground group-hover:text-foreground group-aria-expanded:text-action-ink" />
          {title}
          <ChevronDown aria-hidden className="ml-auto size-3.5 shrink-0 text-muted-foreground group-aria-expanded:rotate-180 @xl:ml-0" />
        </button>
      </h2>
    })}
  </div>
}

function WorkActions({ project, workspace }: { project: string | null; workspace: Workspace }) {
  const windows = useNativeWindows()
  const training = workspace === "training"
  return <>
    <div className="flex flex-wrap items-center gap-2">
      {training ? <>
        <Button asChild><a href={at(windows ? "prepare" : project ? "new" : "runs")}>{windows ? "Prepare data" : project ? "New run" : "Set up training"}<ArrowRight /></a></Button>
        <TrainingRecipe />
      </> : <>
        <Button asChild><a href={at("inference")}>Open inference<ArrowRight /></a></Button>
        <Button size="sm" variant="outline" asChild><a href={at("baseline", "inference")}><Upload />Import results</a></Button>
      </>}
    </div>
    <section aria-label="Quick actions" className={columns}>
      {training ? <TrainingTools /> : <InferenceTools />}
      <ProfilingTools inference={!training} />
    </section>
    <section aria-label="Offline examples" className="flex flex-wrap gap-x-6 gap-y-2 text-xm text-action-ink">
      <a href={at("watch", "example", "sft")} className="rounded-sm focus-ring hover:underline">Explore an SFT example</a>
      <a href={at("benchmark", "example")} className="rounded-sm focus-ring hover:underline">Explore an inference example</a>
      <ViewExperiments />
    </section>
  </>
}

function TrainingTools() {
  const windows = useNativeWindows()
  return <section className="min-w-0" aria-label="Training tools">
    <h3 className="mb-1 border-b pb-2 text-section font-semibold">Training tools</h3>
    <Launch compact icon={Activity} page="watch" title="Analyze training" detail="Inspect a log and follow metrics by step" />
    <Launch compact icon={Layers} page="watch" params={["inspect", "rollouts"]} title="Inspect rollouts" detail="Compare rewards and adjust their weights" />
    {!windows && <Launch compact icon={Route} page="improve" title="Plan training runs" detail="Test changes within a trial budget" />}
    <Launch compact icon={ListChecks} page="compare" title="Compare evaluations" detail="Check two results on the same tasks" />
    <Launch compact icon={Database} page="examples" title="Use corrected answers" detail="Turn reviewed labels into training examples" />
  </section>
}

function InferenceTools() {
  const windows = useNativeWindows()
  return <section className="min-w-0" aria-label="Inference tools">
    <h3 className="mb-1 border-b pb-2 text-section font-semibold">Inference tools</h3>
    {!windows && <>
      <Launch compact icon={Gauge} page="benchmark" title="New benchmark" detail="Compare two endpoints on the same requests" />
      <Launch compact icon={SlidersHorizontal} page="benchmark" params={["optimize"]} title="Optimize inference" detail="Test concurrency against a latency target" />
    </>}
    <Launch compact icon={Workflow} page="inference" params={["flow"]} title="Explore inference flow" detail="Follow a request through prefill and decode" />
    <Launch compact icon={FileChartColumn} page="benchmark" params={["vllm"]} title="Analyze vLLM report" detail="Find slow requests in a saved benchmark" />
    <Launch compact icon={ListChecks} page="compare" title="Compare eval files" detail="Check two results on the same tasks" />
  </section>
}

function ProfilingTools({ inference }: { inference: boolean }) {
  return <section className="min-w-0" aria-label="GPU profiling">
    <h3 className="mb-1 border-b pb-2 text-section font-semibold">GPU profiling</h3>
    <Launch compact icon={Activity} page="inference" params={["live"]} title={inference ? "Open live monitor" : "Live monitor"} detail="Check server queues and GPU activity" />
    <Launch compact icon={Cpu} page="tools" params={["nsight", "inference"]} title="CUDA kernel profile" detail="Open an Nsight capture or try a simulated kernel" />
    <Launch compact icon={Timer} page="tools" params={["torch", "training"]} title="PyTorch Profiler" detail="Inspect CPU and GPU activity in a trace" />
    <Launch compact icon={Network} page="tools" params={["nccl", "training"]} title="NCCL Tests" detail="Compare collective bandwidth by message size" />
    <Launch compact icon={ShieldCheck} page="tools" params={["sanitizer", "training"]} title="Compute Sanitizer" detail="Review CUDA memory errors and data races" />
  </section>
}

function ViewExperiments() {
  return <a href={at("experiments")} className="rounded-sm text-xm text-action-ink focus-ring hover:underline @2xl:ml-auto">View experiments</a>
}

export function HomePage({ current, onNew, workspace, runs, research, visitedResearch, onSample, panel }: Omit<AgentProps, "project"> & {
  current?: Project; onNew: () => void
  workspace: Workspace; runs?: Run[]; visitedResearch: boolean; panel?: string
}) {
  const windows = useNativeWindows()
  const { prefs } = usePreferences()
  const project = current?.folder ?? null
  const recent = !!project && prefs.showRecent
  const historyOpen = recent && panel === "recent"
  const expanded = panel === "shortcuts" || panel === "research" || historyOpen
  return <div className={cn("@container mx-auto grid w-full max-w-workspace grid-cols-1 gap-5",
    "has-[[data-conversation]]:[&_[data-home-extras]]:hidden",
    !expanded && "pt-[clamp(0rem,calc(42dvh-16rem),22rem)] sm:pt-[clamp(0rem,calc(42dvh-12rem),22rem)] has-[[data-conversation]]:pt-0 [&:has([data-review]):not(:has([role=log]))]:pt-[clamp(0rem,calc(42dvh-12rem),20rem)]")}>
    <div className="mx-auto grid w-full max-w-[44rem] min-w-0 grid-cols-1 gap-3">
      {windows ? <header className="grid justify-items-center gap-2 text-center">
        <h1 className="text-2xl font-semibold">Yoomi for Windows</h1>
        <p className="text-xm text-muted-foreground">For chat, training and live benchmarks, choose Yoomi → Restart with WSL 2.</p>
      </header> : <HomeChat workspace={workspace} project={project} runs={runs} research={research}
        panel={panel} visitedResearch={visitedResearch} />}
      <ProjectActions current={current} onNew={onNew} />
      <ExperimentActions project={project} />
      <Modules workspace={workspace} panel={panel} />
      {recent && <button data-home-extras type="button" aria-expanded={historyOpen} aria-controls={historyOpen ? "home-panel" : undefined}
        className="inline-flex min-h-8 items-center gap-2 justify-self-center rounded-md px-2 text-xm text-muted-foreground focus-ring hover:text-foreground aria-expanded:text-action-ink"
        onClick={() => historyOpen ? go("home", workspace) : go("home", workspace, "recent")}>
        <History className="size-4" aria-hidden />Recent experiments
      </button>}
    </div>
    {expanded && <div data-home-extras id="home-panel" className={cn("mx-auto grid w-full min-w-0 grid-cols-1 gap-5 border-t pt-5",
      workspace !== "agent" && !historyOpen && "max-w-[44rem]")}>
      {historyOpen && project ? <HomeRecent project={project} workspace={workspace} runs={runs}>
        <ViewExperiments />
      </HomeRecent> : panel === "research" ? <section aria-label="Research tools" className="flex flex-wrap justify-center gap-3">
        <Button asChild><a href={at("research")}>Open research<ArrowRight /></a></Button>
        <Button variant="outline" asChild><a href={at("research", "deep")}><Search />Deep research</a></Button>
      </section> : workspace === "agent" ? <AgentActions research={research} project={project} onSample={onSample} />
        : <WorkActions workspace={workspace} project={project} />}
    </div>}
  </div>
}
