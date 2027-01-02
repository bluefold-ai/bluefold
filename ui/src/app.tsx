import { Activity as RetainedView, lazy, Suspense, useEffect, useState } from "react"
import { Check, MessageCircleQuestion, ChevronDown, ChevronRight, Gauge, Settings, FolderInput, FolderOpen, FolderPlus } from "lucide-react"
import { over, going, useAction, useCall, call, type Project, type Run, type Task, ended } from "@/api"
import { Popover } from "radix-ui"
import { Button } from "@/components/ui/button"
import { menuPanel } from "@/components/ui/menu-styles"
import { Spinner } from "@/components/ui/spinner"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { Sidebar, SidebarFooter, SidebarItem, SidebarProvider, SidebarTrigger, useSidebar } from "@/components/ui/sidebar"
import { toast, Toaster } from "@/components/ui/toast"
import { TooltipProvider } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"
import { reports } from "@/lib/tool-reports"
import { stageFor } from "@/parts/cycle"
import { WorkspaceMemory } from "@/parts/workspace-memory"
import { QuickOpen } from "@/parts/quick-open"
import { codeRoute, useWorkspace, workspaceId, WorkspaceNav, type Workspace } from "@/parts/workspaces"
import type { ResearchAction, ResearchLaunch } from "@/parts/assistance"
import { TeamLaunch, TeamMeasurement, type TeamIntent } from "@/parts/team-launch"
import { CodeLaunch, type CodeIntent } from "@/parts/code-launch"
import type { ProjectInspection } from "@/lib/project-overview"
import type { Handoff } from "@/pages/examples"
import { HomePage } from "@/pages/home"
import { ComparePage, CompareStart } from "@/pages/compare"
import { ComputersPage } from "@/pages/computers"
import { ModelsPage } from "@/pages/models"
import { RunsPage } from "@/pages/runs"
import { StartPage } from "@/pages/start"
import type { DatasetDraft } from "@/parts/training-setup"
import { WindowsStart } from "@/pages/windows"
import { NativeWindows, type Platform, useNativeWindows } from "@/platform"
import { AgentProvider } from "@/parts/agent-switcher"
import type { ExcerptInput } from "@/parts/excerpt"
import { OpenReadingSource } from "@/parts/reading-source"
import { amount, ProblemNote } from "@/parts/state"
import { usePreferences } from "@/parts/preferences"
import { UpdatePill, UpdateProvider } from "@/parts/updates"
import { SettingsDialog } from "@/parts/settings"
import { TaskCenter, type TaskFocus } from "@/parts/task-center"
import { NotificationCenter } from "@/parts/notification-center"
import { at, go, useRoute } from "@/route"

const ProjectOverviewPage = lazy(() => import("@/pages/project-overview"))
const ConnectPage = lazy(() => import("@/pages/connect").then(module => ({ default: module.ConnectPage })))
const WatchPage = lazy(() => import("@/pages/watch").then(module => ({ default: module.WatchPage })))
const CyclePage = lazy(() => import("@/pages/cycle").then(module => ({ default: module.CyclePage })))
const EvalPage = lazy(() => import("@/pages/eval").then(module => ({ default: module.EvalPage })))
const ExperimentsPage = lazy(() => import("@/pages/experiments"))
const VersionReviewPage = lazy(() => import("@/pages/version-review"))
const GoalExperimentPage = lazy(() => import("@/pages/goal-experiment"))
const TrainingComparisonPage = lazy(() => import("@/pages/training-comparison"))
const BenchmarkPage = lazy(() => import("@/pages/benchmark"))
const InferenceFlow = lazy(() => import("@/pages/inference-flow"))
const InferencePage = lazy(() => import("@/pages/inference"))
const ProjectQuestion = lazy(() => import("@/parts/ask-project").then(m => ({ default: m.ProjectQuestion })))
const TeamPage = lazy(() => import("@/pages/team"))
const CodePage = lazy(() => import("@/pages/code"))
const RunPage = lazy(() => import("@/pages/run"))
const NewRunPage = lazy(() => import("@/pages/new-run"))
const ImprovePage = lazy(() => import("@/pages/improve"))
const ResearchPage = lazy(() => import("@/pages/research"))
const AgentsPage = lazy(() => import("@/pages/agents"))
const ToolsPage = lazy(() => import("@/pages/tools"))

const desktop = navigator.userAgent.includes("BluefoldDesktop/")
const macWindow = desktop && navigator.userAgent.includes("Macintosh")

const Usage = lazy(() => import("@/parts/usage"))

function NavigationToggle({ workspace }: { workspace: Workspace }) {
  const { mobile, open, setOpen, collapsed, setCollapsed } = useSidebar()
  useEffect(() => {
    if (!desktop) return
    function navigate(target: string) {
      if (open && target === "sidebar") {
        setOpen(false)
        return true
      }
      if (document.querySelector('[role="dialog"], [role="menu"], [role="listbox"]')) return false
      if (target === "sidebar") {
        if (mobile) setOpen(true)
        else setCollapsed(!collapsed)
      } else if (target === "home") {
        go("home", workspace)
      } else if (["eval", "runs", "research"].includes(target)) {
        go(target)
      } else return false
      return true
    }
    function shortcut(event: KeyboardEvent) {
      if (event.defaultPrevented || event.repeat || event.shiftKey || event.altKey || !(macWindow ? event.metaKey : event.ctrlKey)) return
      const commands: Record<string, string> = { "\\": "sidebar", "1": "eval", "2": "runs", "3": "research", "4": "home" }
      if (navigate(commands[event.key])) event.preventDefault()
    }
    const command = (event: Event) => navigate((event as CustomEvent).detail)
    if (!navigator.userAgent.includes("BluefoldNativeMenu/")) window.addEventListener("keydown", shortcut)
    window.addEventListener("bluefold-navigation", command)
    return () => {
      window.removeEventListener("keydown", shortcut)
      window.removeEventListener("bluefold-navigation", command)
    }
  }, [mobile, open, setOpen, collapsed, setCollapsed, workspace])
  return <SidebarTrigger />
}

function ProjectDialog({ kind, onDone, next }: { kind: "new" | "open" | null; onDone: () => void; next: string[] }) {
  const windows = useNativeWindows()
  const [text, setText] = useState("")
  const { going, problem, run, clear } = useAction()
  useEffect(() => { setText(""); clear() }, [kind, clear])
  const fresh = kind === "new"
  return (
    <Dialog open={kind !== null} onOpenChange={open => { if (!open) onDone() }}>
      <DialogContent>
        <form className="grid gap-5" onSubmit={event => { event.preventDefault(); void run(async () => { await call(fresh ? "make_project" : "open_project", fresh ? { name: text } : { folder: text }); onDone(); go(...next) }) }}>
          <DialogHeader>
            <DialogTitle>{fresh ? "New project" : "Open a folder"}</DialogTitle>
            <DialogDescription>{fresh ? "Yoomi saves traces, labels and runs in a local project under your home folder." : "Choose an existing project or an empty folder."}</DialogDescription>
          </DialogHeader>
          <Field>
            <FieldLabel htmlFor="project">{fresh ? "Name" : "Folder"}</FieldLabel>
            <Input id="project" autoFocus autoComplete="off" spellCheck={false} value={text} onChange={e => setText(e.target.value)} placeholder={fresh ? "Support mail" : windows ? "C:\\Projects\\Support" : "~/work/support-mail"} />
            {!fresh && <FieldDescription>The full path, or one that starts with ~</FieldDescription>}
          </Field>
          <ProblemNote problem={problem} />
          <DialogFooter><Button type="button" variant="outline" onClick={onDone}>Cancel</Button><Button type="submit" loading={going} disabled={!text.trim()}>{fresh ? "Create" : "Open"}</Button></DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function ProjectMenu({ projects, onChange, onProject, next }: { projects: Project[]; onChange: () => void; onProject: (kind: "new" | "open") => void; next: string[] }) {
  const current = projects[0]
  const windows = useNativeWindows()
  const [ask, setAsk] = useState<string>()
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button type="button" title="Switch project" className="flex h-8 min-w-0 items-center gap-1 rounded-md px-1 sm:gap-1.5 sm:px-2 text-left text-sm font-medium focus-ring hover:bg-control-hover data-[state=open]:bg-control-hover">
            <span className="max-w-64 truncate" title={current?.name}>{current?.name ?? "Projects"}</span>
            <ChevronDown aria-hidden="true" className="size-3.5 shrink-0 text-muted-foreground" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-64">
          {projects.length > 0 && <DropdownMenuLabel>Projects</DropdownMenuLabel>}
          {projects.slice(0, 8).map(p => (
            <DropdownMenuItem key={p.folder} onSelect={() => { void call("open_project", { folder: p.folder }).then(() => { onChange(); go(...next) }) }}>
              <span className="min-w-0 flex-1 truncate" title={p.folder}>{p.name}</span>{p === current && <Check aria-label="Open now" className="ml-auto" />}
            </DropdownMenuItem>
          ))}
          {projects.length > 0 && <DropdownMenuSeparator />}
          {current && !windows && <DropdownMenuItem onSelect={() => setAsk(current.folder)}><MessageCircleQuestion/>Ask project</DropdownMenuItem>}
          <DropdownMenuItem onSelect={() => go("overview", "import")}><FolderInput />Import project</DropdownMenuItem>
          <DropdownMenuItem onSelect={() => onProject("new")}><FolderPlus aria-hidden="true" />New project</DropdownMenuItem>
          <DropdownMenuItem onSelect={() => onProject("open")}><FolderOpen aria-hidden="true" />Open a folder</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      {ask && ask === current?.folder && <Suspense><ProjectQuestion project={ask} dismiss={() => setAsk(undefined)}/></Suspense>}
    </>
  )
}

/** What the computer is busy with, always in the same corner. */
function Activity({ runs, tasks }: { runs: Run[]; tasks: Task[] }) {
  const training = runs.find(r => going(r.state))
  const task = tasks?.find(t => !ended(t.state) && t.kind !== "ask" && t.kind !== "count")
  if (!training && !task) return null
  const what = training ? `${training.state === "waiting" ? "Waiting" : "Training"} ${training.run}` : task!.reason
  const done = training ? training.step : task!.done, total = training ? training.totalSteps : task!.total
  const far = training ? training.step !== null && training.totalSteps ? `${training.step} of ${count(training.totalSteps, "step")}` : "Loading the model" : amount(task!)
  const inner = (
    <>
      <span className="flex min-w-0 items-baseline justify-between gap-2 text-xm font-medium"><span title={what} className="truncate">{what}</span></span>
      <Progress aria-label={what} value={done !== null && total ? done : undefined} max={total ?? undefined} />
      {far && <span className="truncate text-xs text-muted-foreground tabular-nums">{far}</span>}
    </>
  )
  const look = "grid min-w-0 grid-cols-1 gap-1.5 border-t border-border px-2 pt-3 group-data-collapsed/sidebar:hidden"
  return training ? <a href={at("runs", training.run)} className={look + " focus-ring hover:text-foreground"}>{inner}</a> : <div className={look}>{inner}</div>
}

function UsageButton({ project }: { project: string | null }) {
  return <Popover.Root>
    <Popover.Trigger asChild>
      <Button size="icon" variant="ghost" aria-label="Usage" title="Usage" className="size-8 text-muted-foreground hover:text-foreground pointer-coarse:size-11">
        <Gauge aria-hidden="true" className="size-4" />
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content aria-label="Usage" side="top" sideOffset={5} collisionPadding={8}
        className={cn(menuPanel, "max-h-[min(24rem,var(--radix-popover-content-available-height))] w-[19rem] max-w-[calc(100vw-1rem)] origin-(--radix-popover-content-transform-origin) overscroll-contain text-xm")}>
        <Suspense fallback={<Spinner className="m-2" />}><Usage key={project} project={project} /></Suspense>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

const evalPages = ["connect", "eval", "baseline", "live", "import", "regression", "examples"]
const pages: Record<string, string> = { home: "Home", overview: "Project overview", team: "Agent team", code: "Code", experiments: "Experiments", inference: "Inference", benchmark: "Inference benchmark", baseline: "Import agent results", connect: "Connect an agent", research: "Research", eval: "Monitor", live: "Live trace", import: "Import trace", regression: "Regression", examples: "Training examples", runs: "Runs", "training-compare": "Compare runs", "training-review": "Training review", prepare: "Prepare data", new: "New run", improve: "Plan runs", cycle: "Improvement", compare: "Compare", watch: "Watch", tools: "Tools", models: "Models", agents: "Agents", computers: "Computers" }

export function App() {
  const route = useRoute()
  const { prefs, update } = usePreferences()
  const collapsed = prefs.sidebarCollapsed
  const [settings, setSettings] = useState(false)
  const [startPage] = useState(prefs.startPage)
  const { data: platform, problem: platformProblem } = useCall<Platform>("platform")
  const windows = platform === "windows"
  const [dialog, setDialog] = useState<"new" | "open" | null>(null)
  const [researchIntent, setResearchIntent] = useState<{ project: string | null; intent: ResearchLaunch }>()
  const [passage, setPassage] = useState<{ project: string | null; excerpt: ExcerptInput }>()
  const [editors, setEditors] = useState<{ project: string | null; workspace: Workspace; intent: CodeIntent; session: number }[]>([])
  const [launch, setLaunch] = useState<{project: string | null; intent: TeamIntent; seq: number}>()
  const [visitedHome, setVisitedHome] = useState(false)
  const [measurement, setMeasurement] = useState<{ project: string | null; draft: TeamIntent }>()
  const [visitedTeam, setVisitedTeam] = useState(false)
  const [taskFocus, focusTask] = useState<TaskFocus>()
  const background = useCall<Task[]>(platform && !windows ? "tasks" : null, {}, 2000)
  const [visitedResearch, setVisitedResearch] = useState(false)
  const [handoff, setHandoff] = useState<Handoff | null>(null)
  const [dataset, setDataset] = useState<DatasetDraft>()
  const [firstRunProject, setFirstRunProject] = useState<string>()
  const [pending, setPending] = useState<{ folder: string; id?: string; from: string } | null>(null)
  const requested = route[0] === "usage" ? "home" : route[0] ?? startPage
  const page = windows && ![...evalPages, "cycle", "home", "overview", "experiments", "inference", "benchmark", "research", "runs", "watch", "compare", "training-compare", "training-review", "tools", "prepare"].includes(requested) ? "runs" : requested
  const detail = page === requested ? route[1] : undefined
  const workspace = useWorkspace(page, route)
  const homePanel = page === "home" && ["shortcuts", "research", "recent"].includes(route[2]) ? route[2] : undefined
  const nextPage = page === "cycle" ? "home" : evalPages.includes(page) ? "eval"
    : ["home", "overview", "team", "code", "research", "compare", "prepare", "new", "improve", "experiments", "inference", "benchmark", "training-compare", "training-review"].includes(page) ? page : "runs"
  const comparingFiles = page === "experiments" && detail === "versions"
  const goalExperiment = page === "experiments" && detail === "goal"
  const next = page === "home" ? ["home", workspace] : page === "code" ? codeRoute(workspace) : goalExperiment || comparingFiles || page === "benchmark" && detail === "optimize" ? [nextPage, detail] : [nextPage]
  const { data: projects, problem, reload } = useCall<Project[]>("projects")
  const project = projects?.[0]?.folder ?? null
  useEffect(() => {
    setMeasurement(current => {
      const visible = current?.draft.area === "inference" ? page === "inference" && detail === "live" : page === "watch"
      return visible && current?.project === project ? current : undefined
    })
  }, [project, page, detail])
  const [imported, setImported] = useState<string>()
  const [discovery, setDiscovery] = useState<{ project: string | null; visit: ProjectInspection }>()
  const visit = discovery?.project === project && discovery.visit.page === page ? discovery.visit : undefined
  useEffect(() => {
    if (page !== "overview") setImported(undefined)
    else if (imported && project === imported) {
      setImported(undefined)
      go("overview")
    }
  }, [imported, page, project])
  useEffect(() => {
    setDiscovery(previous => previous?.project === project && previous.visit.page === page &&
      (page === "inference" ? detail === "live" : !detail) ? previous : undefined)
  }, [project, page, detail])
  useEffect(() => { setLaunch(current => current?.project === project ? current : undefined) }, [project])
  // Keep each project's in-memory tasks and undo handles private to its own workspace.
  function editCode(intent: CodeIntent) {
    const target = intent.experiment?.workspace ?? "agent"
    setEditors(rows => {
      const previous = rows.find(row => row.project === project && row.workspace === target)
      return [...rows.filter(row => row !== previous),
        { project, workspace: target, intent, session: (previous?.session ?? 0) + 1 }]
    })
    go(...codeRoute(target))
  }
  useEffect(() => {
    if (page === "code" && projects) setEditors(rows => rows.some(row => row.project === project && row.workspace === workspace)
      ? rows : [...rows, { project, workspace, intent: {}, session: 0 }])
  }, [page, project, projects, workspace])
  const research: ResearchAction = intent => {
    setResearchIntent({ project, intent })
    go("research")
  }
  const cycleFocus = page === "cycle" ? detail === "repeat" ? undefined : route[2] : page === "eval" ? detail : page === "regression" && detail?.startsWith("case-") ? detail.slice(5) : page === "runs" && detail ? "run:" + detail : undefined
  const fromEval = detail === "eval" && handoff?.project === project ? handoff : undefined
  const fromFiles = page === "new" && !detail && dataset?.project === project ? dataset : undefined
  const { data: runs, reload: reloadRuns } = useCall<Run[]>(project ? "runs" : null, { project }, rows => rows?.some(r => !over(r.state) && r.state !== "ready") ? 1500 : 5000)

  useEffect(() => { if (page === "home") setVisitedHome(true) }, [page])
  useEffect(() => { if (page === "team") setVisitedTeam(true) }, [page])
  useEffect(() => { if (page === "research") setVisitedResearch(true) }, [page])
  useEffect(() => { if (!fromEval) setHandoff(null) }, [fromEval])
  // A split contains example text. Discard it when leaving the run or switching projects.
  useEffect(() => { if (page !== "new" || detail || project && !fromFiles) setDataset(undefined) }, [page, detail, project, fromFiles])
  // Keep the form mounted while we fetch the first (empty) run list for a project it created.
  useEffect(() => { if (runs) setFirstRunProject(undefined) }, [runs])
  useEffect(() => {
    if (!pending) return
    if (page !== pending.from) setPending(null)
    else if (project === pending.folder) {
      setPending(null)
      go("eval", ...(pending.id ? [pending.id] : []))
    }
  }, [pending, project, page])
  const openTraces = (folder: string, id?: string) => {
    setPending({ folder, id, from: page })
    reload()
  }
  const breadcrumb = page === "tools" ? reports.find(r => r.id === detail)?.title
    : page === "overview" ? detail === "import" ? "Import project" : undefined
    : comparingFiles ? route[2] ? "Saved comparison" : "Compare versions"
    : goalExperiment ? route[2] ? "Saved report" : "Goal-based experiment"
    : page === "code" ? { agent: undefined, training: "Post-training", inference: "Inference" }[workspace]
    : page === "home" || page === "experiments" || page === "baseline" || page === "training-review" || page === "benchmark" ? undefined : page === "inference" && detail ? (detail === "live" ? "Live monitor" : detail === "flow" ? "Inference flow" : "Saved comparison") : page === "cycle" ? (detail === "workflow" ? "Workflow verification" : detail === "test" ? "Test prompt" : detail === "experiment" ? "Prompt experiment" : detail === "results" ? "Experiment results" : stageFor(detail).title) : page === "regression" && detail?.startsWith("case-") ? "Verify change" : page === "eval" && detail ? "Trace" : fromEval ? "From Eval" : page === "improve" && detail === "from" ? route[2] : detail
  useEffect(() => { document.title = `${breadcrumb ?? pages[page] ?? "Yoomi"} · Yoomi` }, [page, route])
  useEffect(() => { window.scrollTo(0, 0) }, [page, route[1], route[2]])

  if (platformProblem || (problem && !projects)) return <main className="mx-auto grid min-h-dvh max-w-lg place-items-center p-6"><ProblemNote problem={platformProblem ?? problem} className="w-full" /></main>
  if (!projects || !platform) return null

  const shared = project ? { project, runs: runs ?? [] } : null

  return (
    <NativeWindows value={windows}>
      <WorkspaceMemory project={project}>
      <AgentProvider>
      <TeamMeasurement value={{ draft: measurement?.project === project ? measurement.draft : undefined, reload,
        measure: draft => {
          setMeasurement({ project, draft })
          if (draft.area === "training") go("watch")
          else go("inference", "live")
        } }}>
      <TeamLaunch value={intent => {
        focusTask(undefined)
        setLaunch(previous => ({ project, intent, seq: (previous?.seq ?? 0) + 1 }))
        go("team")
      }}>
      <CodeLaunch value={editCode}>
      <TooltipProvider><SidebarProvider collapsed={collapsed} onCollapsedChange={sidebarCollapsed => update({ sidebarCollapsed })}>
        <UpdateProvider training={!!runs?.some(run => going(run.state) && !run.computer && run.origin === "made here")}>
        <header className="workspace-bar sticky top-0 z-30 flex items-center pr-1 sm:gap-1 sm:pr-2.5" data-mac={macWindow || undefined} data-compact={collapsed || undefined}>
          <div className="sidebar-cap"><NavigationToggle workspace={workspace} /></div>
          <ProjectMenu projects={projects} onChange={reload} onProject={setDialog} next={next} />
          {(breadcrumb || page === "new") && <nav aria-label="Where you are" className="hidden min-w-0 items-center gap-1 text-xm text-muted-foreground sm:flex">
            <ChevronRight aria-hidden="true" className="size-3 shrink-0" />
            <a href={page === "code" ? at(...codeRoute(workspace)) : at(page === "new" ? "runs" : page)} className="min-w-0 truncate rounded-sm px-1 py-1.5 font-medium focus-ring hover:text-foreground">{pages[page === "new" ? "runs" : page]}</a>
            <ChevronRight aria-hidden="true" className="hidden size-3 shrink-0 sm:block" />
            <span aria-current="page" className="hidden truncate px-1 sm:block">{breadcrumb ?? "New run"}</span>
          </nav>}
          <div className="flex-1 sm:min-w-2" />
          <QuickOpen key={JSON.stringify(project)}
            context={{ project, workspace, runs: runs ?? [], subject: workspace === "training" ? cycleFocus ?? "run:" : cycleFocus }}
            entry={{ returnHref: homePanel ? at("home", workspace, homePanel) : undefined,
              href: page === "research" ? at(page) : page === "home" ? at(page, workspace) : route[0] === page ? at(...route) : at(page),
              title: page === "home" ? { agent: "Agent home", training: "Post-training home", inference: "Inference home" }[workspace] :
                goalExperiment && !route[2] ? "Set a goal" : page === "research" ? "Research" : [pages[page], breadcrumb].filter(Boolean).join(" · ") }} />
          {!windows && <TaskCenter projects={projects} tasks={background.data ?? []} runs={runs ?? []}
            unavailable={!!background.problem} refresh={background.reload} jump={target => {
              const open = () => { focusTask({ ...target }); go("team") }
              if (target.project === project) open()
              else void call("open_project", {folder: target.project}).then(() => { reload(); open() }).catch(() => {
                reload()
                toast.error("Could not open that project. Check its folder and try again.")
              })
            }}/>}
          <NotificationCenter />
          <UpdatePill toolbar />
        </header>
        <div className="workspace flex min-h-[calc(100dvh-var(--bar-height))]">
          <Sidebar label="Yoomi" className="sticky top-(--bar-height) h-[calc(100dvh-var(--bar-height))] w-(--sidebar-size) p-2 data-collapsed:w-[49px]">
            <WorkspaceNav workspace={workspace} page={page} detail={detail} focus={cycleFocus} runs={runs?.length ?? 0} />
            <SidebarFooter>
              {!windows && <Activity runs={runs ?? []} tasks={background.data ?? []} />}
              <UpdatePill />
              <ul className="flex items-center justify-between gap-0.5 border-t border-sidebar-border pt-1.5 group-data-collapsed/sidebar:flex-col">
                <SidebarItem id="settings-trigger" label="Settings" icon={<Settings aria-hidden="true" />} aria-haspopup="dialog"
                  aria-keyshortcuts={navigator.userAgent.includes("Macintosh") ? "Meta+," : "Control+,"}
                  className="gap-1.5 px-1.5 group-data-collapsed/sidebar:px-2" onClick={() => setSettings(true)} />
                <li><UsageButton project={project} /></li>
              </ul>
            </SidebarFooter>
          </Sidebar>
          <div className="workspace-pane min-w-0 flex-1 bg-background">
            {/* Only the visible workspace can request the full pane. */}
            <main className={cn("mx-auto w-full max-w-5xl px-4 py-5 sm:px-7", page !== "code" && page !== "team" && page !== "research" && "sm:pt-6.5", (page === "overview" || page === "experiments" || page === "inference" && detail === "flow") && "max-w-7xl", (page === "code" || page === "team") && "max-w-none p-0 sm:px-0", page === "research" && "has-data-[pane=full]:max-w-none has-data-[pane=full]:p-0")}>
              <OpenReadingSource.Provider value={page === "research" ? null : excerpt => {
                setPassage({ project, excerpt })
                go("research")
              }}>
              <Suspense fallback={<p role="status" className="text-xm text-muted-foreground">Loading…</p>}>
                {(visitedResearch || page === "research") && <RetainedView mode={page === "research" ? "visible" : "hidden"}>
                  <ResearchPage project={project} intent={researchIntent?.project === project ? researchIntent.intent : undefined}
                    passage={passage?.project === project ? passage.excerpt : undefined} consumed={() => setPassage(undefined)} />
                </RetainedView>}
                {editors.map(editor => <RetainedView key={JSON.stringify([editor.project, editor.workspace])}
                  mode={page === "code" && project === editor.project && workspace === editor.workspace ? "visible" : "hidden"}>
                  <CodePage {...editor} />
                </RetainedView>)}
                {(visitedTeam || page === "team") && <RetainedView mode={page === "team" ? "visible" : "hidden"}>
                  <TeamPage key={JSON.stringify([project, launch?.seq])} project={project} workspace={workspace}
                    focus={taskFocus?.project === project ? taskFocus : undefined} clearFocus={() => focusTask(undefined)}
                    intent={launch?.project === project ? launch.intent : undefined} />
                </RetainedView>}
                {(visitedHome || page === "home") && <RetainedView mode={page === "home" ? "visible" : "hidden"}>
                  <HomePage key={project} workspace={workspace} project={project} runs={runs}
                    research={research} visitedResearch={visitedResearch} panel={homePanel} onSample={openTraces} />
                </RetainedView>}
                {page === "research" || page === "code" || page === "team" || page === "home" ? null
                  : page === "overview" ? <ProjectOverviewPage key={JSON.stringify([project, detail])} project={project} importing={detail === "import"}
                    onImported={folder => { setImported(folder); reload() }} onInspect={value => {
                      setDiscovery({ project, visit: value })
                      if (value.page === "inference") go("inference", "live")
                      else go(value.page)
                    }} />
                  : page === "cycle" ? <CyclePage key={JSON.stringify([project, detail, route[2], route[3]])} stage={detail === "workflow" || detail === "test" || detail === "experiment" || detail === "results" ? detail : stageFor(detail).id} focus={route[2]} project={project} runs={runs ?? []} research={research} />
                  : comparingFiles ? <VersionReviewPage key={JSON.stringify([project, route[2]])} project={project} reviewId={route[2]} />
                  : goalExperiment ? <GoalExperimentPage key={JSON.stringify([project, route[2]])} project={project} reportId={route[2]} />
                  : page === "experiments" ? <ExperimentsPage key={project} project={project} scope={workspaceId(detail) ?? "all"} focus={route[2]} />
                  : page === "training-compare" || page === "training-review" ? <TrainingComparisonPage key={JSON.stringify([project, page, detail, route[2]])} project={project} runs={runs ?? []} candidate={page === "training-compare" ? detail : undefined} baseline={route[2]} reviewId={page === "training-review" ? detail : undefined} />
                  : page === "benchmark" ? <BenchmarkPage key={JSON.stringify([project, detail, route[2]])} project={project}
                    optimize={detail === "optimize"} id={detail === "copy" || detail === "optimize" ? undefined : detail} copyId={detail === "copy" ? route[2] : undefined} onProject={setDialog} />
                  : page === "inference" && detail === "flow" ? <InferenceFlow key={JSON.stringify([project, route[2]])} project={project} source={route[2]} />
                  : page === "inference" ? <InferencePage key={detail === "live" ? "live" : JSON.stringify([project, detail])} project={project} id={detail} initialService={visit?.page === "inference" ? visit.service : undefined} />
                  : page === "connect" ? <ConnectPage key={visit?.page === "connect" ? "import" : "default"} initialSource={visit?.page === "connect" ? visit.path : undefined} project={projects[0]} onSaved={openTraces} onCreated={reload} />
                  : evalPages.includes(page) ? <EvalPage research={research} key={project} project={project} page={page} detail={detail} runs={runs ?? []} refresh={reload} handoff={data => { setHandoff(data); go(windows ? "prepare" : "new", "eval") }} />
                  : page === "tools" ? <ToolsPage detail={detail} workspace={workspace} project={project} />
                  : page === "models" ? <ModelsPage />
                  : page === "agents" ? <AgentsPage />
                  : page === "computers" ? <ComputersPage />
                  : page === "watch" ? <WatchPage project={project} path={detail ?? (visit?.page === "watch" ? visit.path : undefined)} rollouts={detail === "inspect" && route[2] === "rollouts"} example={detail === "example" && route[2] === "sft"} />
                  : (page === "new" || windows && page === "prepare") && shared ? <NewRunPage key={project + (fromEval?.name ?? "")} {...shared} fromEval={fromEval} fromFiles={fromFiles} onChange={reloadRuns} />
                  : page === "compare" ? shared ? <ComparePage key={project} project={shared.project} training={workspace === "training" && runs?.some(r => r.state === "finished" && r.origin === "made here")} /> : <CompareStart onProject={setDialog} />
                  : page === "improve" ? <ImprovePage key={project} project={project} runs={runs ?? []} open={detail === "from" ? undefined : detail} from={detail === "from" ? route[2] : undefined} onChange={reloadRuns} />
                  : !shared || page === "runs" && !detail && (runs?.length === 0 || project === firstRunProject && !runs) ? windows
                    ? <WindowsStart ready={!!shared} page={page} onProject={setDialog} />
                    : <StartPage project={project} onChange={reloadRuns}
                      onCreated={folder => { setFirstRunProject(folder); go("runs"); reload() }}
                      onFiles={draft => { setDataset(draft); go("new") }} />
                  : !runs ? null
                  : detail ? <RunPage key={project + detail} {...shared} name={detail} onChange={reloadRuns} />
                  : <RunsPage {...shared} />}
              </Suspense>
              </OpenReadingSource.Provider>
            </main>
          </div>
        </div>
        <SettingsDialog open={settings} setOpen={setSettings} />
        <Toaster />
        <ProjectDialog kind={dialog} next={next} onDone={() => { setDialog(null); reload() }} />
        </UpdateProvider>
      </SidebarProvider></TooltipProvider>
      </CodeLaunch>
      </TeamLaunch>
      </TeamMeasurement>
      </AgentProvider>
      </WorkspaceMemory>
    </NativeWindows>
  )
}
