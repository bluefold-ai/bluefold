import { useEffect, useState, type ReactNode } from "react"
import {
  Activity, BookOpen, Bot, ChartNoAxesCombined, ChevronsUpDown, ClipboardCheck, CodeXml, Database, FileText,
  FlaskConical, FolderTree, Gauge, GitCompareArrows, Workflow, HardDrive, House, Layers, Package, Radio, Route, Rows3, Server, Upload, UsersRound,
} from "lucide-react"
import { DropdownMenu, DropdownMenuContent, DropdownMenuLabel, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { SidebarGroup, SidebarItem, SidebarNav, useSidebar } from "@/components/ui/sidebar"
import { cycleLink, primaryStages, stageFor, supportingStages } from "@/parts/cycle"
import { usePreferences, type Preferences } from "@/parts/preferences"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

export type Workspace = Preferences["workspace"]
export const codeRoute = (workspace: Workspace) => workspace === "agent" ? ["code"] : ["code", workspace]
const workspaces = {
  training: { title: "Post-training", icon: Layers, description: "Fine-tune models and inspect training logs" },
  inference: { title: "Inference", icon: Gauge, description: "Benchmark servers and profile GPUs" },
  agent: { title: "Agent", icon: Bot, description: "Diagnose agent failures and verify fixes" },
}

export const workspaceId = (value?: string) => value && Object.hasOwn(workspaces, value) ? value as Workspace : undefined

// Direct links still work from any workspace. Shared pages such as Research keep
// the previous context. Only an explicit switch changes the launch preference.
export function useWorkspace(page: string, route: string[]) {
  const { prefs } = usePreferences()
  const [last, setLast] = useState(prefs.workspace)
  let current = last
  if (page === "home") current = workspaceId(route[1]) ?? prefs.workspace
  else if (page === "inference" || page === "benchmark") current = "inference"
  else if (["runs", "examples", "new", "watch", "improve", "prepare", "training-compare", "training-review"].includes(page)) current = "training"
  else if (page === "cycle") current = route[2]?.startsWith("run:") ? "training" : "agent"
  else if (page === "tools") current = workspaceId(route[2]) ?? last
  else if (page === "code") current = workspaceId(route[1]) ?? "agent"
  else if (["connect", "eval", "live", "import", "regression"].includes(page)) current = "agent"
  else if (page === "baseline") current = route[1] === "inference" ? "inference" : "agent"
  useEffect(() => { setLast(current) }, [current])
  return current
}

function Switcher({ workspace }: { workspace: Workspace }) {
  const { update } = usePreferences()
  const { setOpen } = useSidebar()
  const { icon: Icon, title } = workspaces[workspace]
  return <DropdownMenu>
    <DropdownMenuTrigger asChild>
      <button type="button" aria-label="Switch workspace" title={title + " workspace"}
        className="mb-1 flex h-8 shrink-0 items-center gap-2 rounded-md px-2 text-left text-xm font-semibold focus-ring hover:bg-sidebar-accent data-[state=open]:bg-sidebar-accent">
        <Icon className="size-4 shrink-0" />
        <span className="min-w-0 flex-1 truncate group-data-collapsed/sidebar:hidden">{title}</span>
        <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground group-data-collapsed/sidebar:hidden" />
      </button>
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" className="w-72 max-w-[calc(100vw-2rem)]">
      <DropdownMenuLabel>Workspace</DropdownMenuLabel>
      <DropdownMenuRadioGroup value={workspace} onValueChange={value => {
        const next = workspaceId(value)
        if (!next) return
        update({ workspace: next })
        setOpen(false)
        go("home", next)
      }}>
        {Object.entries(workspaces).map(([value, { icon: Symbol, title, description }]) =>
          <DropdownMenuRadioItem key={value} value={value} aria-label={title} className="h-auto min-h-12 gap-2 py-2">
            <Symbol className="size-4 text-muted-foreground" />
            <span className="grid gap-0.5"><span className="font-medium">{title}</span><span className="text-xs text-muted-foreground">{description}</span></span>
          </DropdownMenuRadioItem>)}
      </DropdownMenuRadioGroup>
    </DropdownMenuContent>
  </DropdownMenu>
}

type Props = { workspace: Workspace; page: string; detail?: string; focus?: string; runs: number }

export function WorkspaceNav({ workspace, page, detail, focus, runs }: Props) {
  const windows = useNativeWindows()
  const training = workspace === "training"
  const stage = page === "cycle" ? stageFor(detail).id : undefined
  const subject = training ? (focus?.startsWith("run:") ? focus : "run:") : focus
  const item = (id: string, label: string, icon: ReactNode, badge?: number) => <SidebarItem label={label} icon={icon} href={at(id)}
    active={page === id || id === "runs" && ["new", "training-compare", "training-review"].includes(page) || id === "eval" && ["connect", "import", "baseline"].includes(page)}
    badge={badge || undefined} />
  return <SidebarNav aria-label="Workspace" className="-mx-2 gap-1 px-2 pt-0">
    <Switcher workspace={workspace} />
    <SidebarGroup>
      <SidebarItem label="Home" href={at("home", workspace)} active={page === "home" || page === "inference" && detail !== "live" && detail !== "flow"} icon={<House />} />
      {item("overview", "Project overview", <FolderTree />)}
      {item("experiments", "Experiments", <FlaskConical />)}
      {workspace === "agent" && item("eval", "Monitor", <ChartNoAxesCombined />)}
    </SidebarGroup>
    {training && <SidebarGroup label="Train">
      {item("runs", "Runs", <Rows3 />, runs)}
      {windows ? item("prepare", "Prepare data", <FileText />) : item("improve", "Plan runs", <Route />)}
      {item("examples", "Training examples", <Database />)}
      {item("watch", "Watch", <Activity />)}
      {item("compare", "Compare", <GitCompareArrows />)}
    </SidebarGroup>}
    {workspace !== "inference" && <SidebarGroup label="Improvement" secondary={training} key={workspace}>
      {primaryStages.map(({ id, title, icon: Icon }) =>
        <SidebarItem key={id} label={title} icon={<Icon />} href={cycleLink(id, subject)} active={stage === id} />)}
    </SidebarGroup>}
    {workspace === "agent" && <SidebarGroup label="Evidence" secondary>
      {supportingStages.map(({ id, title, icon: Icon }) =>
        <SidebarItem key={id} label={title} icon={<Icon />} href={cycleLink(id, id === "repeat" ? undefined : subject)} active={stage === id} />)}
      {item("live", "Live trace", <Radio />)}
      {item("regression", "Regression", <ClipboardCheck />)}
      {item("compare", "Compare", <GitCompareArrows />)}
    </SidebarGroup>}
    {workspace === "inference" && <SidebarGroup label="Inference">
      <SidebarItem label="Inference flow" href={at("inference", "flow")} icon={<Workflow />} active={page === "inference" && detail === "flow"} />
      <SidebarItem label="Live monitor" href={at("inference", "live")} icon={<Activity />} active={page === "inference" && detail === "live"} />
      {!windows && item("benchmark", "Benchmark", <Gauge />)}
      <SidebarItem label="Import results" href={at("baseline", "inference")} icon={<Upload />} active={page === "baseline"} />
      {item("compare", "Compare files", <GitCompareArrows />)}
      {!windows && item("agents", "Model servers", <Server />)}
    </SidebarGroup>}
    <SidebarGroup className="mt-1 border-t border-sidebar-border pt-2">
      {item("research", "Research", <BookOpen />)}
      {!windows && <SidebarItem label="Code" icon={<CodeXml />} href={at(...codeRoute(workspace))} active={page === "code"} />}
      {!windows && item("team", "Agent team", <UsersRound />)}
    </SidebarGroup>
    <SidebarGroup label="Resources" secondary>
      {item("tools", "Tools", <Package />)}
      {!windows && item("models", "Models", <HardDrive />)}
      {!windows && workspace !== "inference" && item("agents", "Agents", <Bot />)}
      {!windows && item("computers", "Computers", <Server />)}
    </SidebarGroup>
  </SidebarNav>
}
