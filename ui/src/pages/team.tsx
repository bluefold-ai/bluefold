import { Activity, useEffect, useState, type ReactNode } from "react"
import { ListTree, BookOpen, FlaskConical, FileCode2, GitCompareArrows, History, ListChecks, MessageSquare, Plus, TerminalSquare, Trash2, Users } from "lucide-react"
import { call, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { DropdownMenu, DropdownMenuContent, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import type { Area, SourceMatch, Team, TeamSummary } from "@/lib/team"
import { teammateName } from "@/lib/team-roster"
import { cn } from "@/lib/utils"
import { TeamManager } from "@/parts/team-manager"
import { TeamSwitcher } from "@/parts/team-switcher"
import { ProblemNote } from "@/parts/state"
import { areas, provider, Review } from "@/parts/team-common"
import { Conversation } from "@/parts/team-conversation"
import type { TaskFocus } from "@/parts/task-center"
import type { TeamIntent } from "@/parts/team-launch"
import { TeamTimeline } from "@/parts/team-timeline"
import { TeamLab } from "@/parts/team-lab"
import { Briefing } from "@/parts/team-evidence"
import { MemoryLibrary, TeamMemory } from "@/parts/team-memory"
import { NewTeam } from "@/parts/team-plan"
import { RolePreparation } from "@/parts/team-expertise"
import { Changes, Files, Terminal } from "@/parts/team-workspace"
import { useNativeWindows } from "@/platform"

const panes = { Conversation: MessageSquare, Timeline: ListTree, Files: FileCode2, Changes: GitCompareArrows, Terminal: TerminalSquare, Optimize: FlaskConical, Memory: BookOpen }
type Pane = keyof typeof panes

function revealApproval() {
  requestAnimationFrame(() => {
    const action = Array.from(document.querySelectorAll<HTMLElement>("[data-command-actions]")).find(el => el.offsetWidth)
    action?.scrollIntoView({block: "center"})
  })
}

function GoalMenu({ teams, selected, select }: { teams: TeamSummary[]; selected?: string; select: (id: string) => void }) {
  const active = teams.filter(t => t.id !== selected && t.active).length
  return <>
    {teams.length > 0 && <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="sm" aria-label="Saved goals" title="Saved goals"><History />
          <span className="@max-lg:hidden">History</span>
          {active > 0 && <span className="text-xs text-action-ink">{active} active</span>}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-96 max-w-[90vw]">
        <DropdownMenuRadioGroup value={selected} onValueChange={select}>
          {teams.map(team => <DropdownMenuRadioItem key={team.id} value={team.id} className="h-auto">
            <div className="min-w-0">
              <p className="truncate">{team.goal}</p>
              <p className="truncate text-xs text-muted-foreground">{areas[team.area]} · {team.summary}</p>
            </div>
          </DropdownMenuRadioItem>)}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>}
    {selected && <Button variant="outline" size="sm" onClick={() => select("")}><Plus />New goal</Button>}
  </>
}

type Focus = { embedded?: boolean; focus?: TaskFocus; clearFocus: () => void }

function Board({ project, id, close, changed, menu, focus, clearFocus }: Focus & {
  project: string; id: string; close: () => void; changed: () => void; menu: ReactNode
}) {
  const { data: team, problem, reload } = useCall<Team>("team_status", { project, id }, t => t?.active ? 600 : !t ? 4000 : t.workers.some(w => w.queue.length) ? 2500 : undefined)
  const [selected, setSelected] = useState("")
  const [view, setView] = useState<Pane>("Conversation")
  const [fileRequest, requestFile] = useState<{ worker: string; path: string; match?: SourceMatch }>()
  const [archive, setArchive] = useState(false)
  const [details, setDetails] = useState(false)
  useEffect(() => { if (team) changed() }, [team?.active, changed])
  useEffect(() => {
    if (!focus || focus.id !== id || !team) return
    setSelected(focus.worker)
    setView(focus.pane)
    reload()
    clearFocus()
    if (focus.pane === "Conversation") revealApproval()
  }, [team, id, focus, reload, clearFocus])
  if (!team) return problem ? <>
    <div className="flex justify-end gap-2 p-2">{menu}</div>
    <ProblemNote problem={problem}><Button variant="link" onClick={reload}>Retry</Button></ProblemNote>
  </>
    : <p role="status" className="p-6 text-muted-foreground">Opening team…</p>
  const managing = !!team.manager && (!selected || selected === "manager")
  const worker = team.workers.find(w => w.id === selected) ?? team.workers[0]
  return <div className="@container flex min-h-0 min-w-0 flex-1 flex-col">
    <header className="flex items-center gap-2 border-b px-4 py-2">
      <div className="mr-auto min-w-0">
        <h1 className="truncate text-sm font-medium" title={team.goal}>{team.goal}</h1>
        <p className="truncate text-xs text-muted-foreground">{areas[team.area]} · {team.summary}</p>
      </div>
      <Button variant="ghost" size="sm" onClick={() => setDetails(true)}><ListChecks />Plan</Button>
      {menu}
      <Button variant="ghost" size="icon-sm" disabled={!!problem || team.active > 0} aria-label="Delete team" title={team.active ? "Stop all tasks first" : "Delete team"}
        onClick={() => setArchive(true)}><Trash2 /></Button>
    </header>
    {problem && <div role="status" className="flex items-center justify-between gap-2 border-b bg-muted px-4 py-1.5 text-xs">
      <span>Reconnecting to Yoomi. Showing the last update. You can keep typing.</span>
      <Button variant="outline" size="xs" onClick={reload}>Retry now</Button>
    </div>}
    <div className="flex shrink-0">
      {team.manager && <div className="flex items-stretch border-b pl-3">
        <button type="button" aria-pressed={managing} onClick={() => setSelected("manager")}
          className="flex h-10 items-center gap-1.5 border-b-2 border-transparent px-1 pt-0.5 text-muted-foreground focus-ring-inset hover:text-foreground aria-pressed:border-action aria-pressed:font-medium aria-pressed:text-foreground">
          <Users className="size-4"/>Manager
        </button>
      </div>}
      <div className="@container min-w-0 flex-1">
        <TeamSwitcher workers={team.workers} selected={worker} managerSelected={managing} choose={(next, approval) => {
          setSelected(next.id)
          if (managing || approval || next.state === "failed") setView("Conversation")
          if (approval) revealApproval()
        }}/>
      </div>
    </div>
    {team.manager && <Activity mode={managing ? "visible" : "hidden"}>
      <TeamManager project={project} team={team} manager={team.manager} refresh={reload} disconnected={!!problem}
        open={(next, pane) => {
          setSelected(next.id)
          setView(pane)
          if (pane === "Conversation") revealApproval()
        }}/>
    </Activity>}
    {!managing && <div className="flex shrink-0 gap-1 overflow-auto border-b px-3 py-1.5">
      {(Object.keys(panes) as Pane[]).map(pane => {
        const Icon = panes[pane]
        return <Button key={pane} size="sm" variant="ghost" aria-label={pane} aria-pressed={view === pane}
          title={pane} onClick={() => setView(pane === view ? "Conversation" : pane)}>
          <Icon />{pane}
          {pane === "Changes" && worker.changed.length > 0 && <span className="text-xs text-muted-foreground">{worker.changed.length}</span>}
          {pane === (worker.terminal?.loop ? "Optimize" : "Terminal") && worker.terminal?.running && <span className="size-1.5 rounded-full bg-action motion-safe:animate-pulse" />}
        </Button>
      })}
    </div>}
    {team.workers.map(w => {
      const task = { project, team, worker: w, refresh: reload }
      return <Activity key={w.id} mode={!managing && w.id === worker.id ? "visible" : "hidden"}>
        <div className="flex min-h-0 min-w-0 flex-1">
          <div className={cn("mx-auto flex min-w-0 flex-1 flex-col", view === "Conversation" ? "max-w-3xl" : "hidden @3xl:flex")}>
            {w.deferred ? <div className="p-6">
              <h2 className="font-medium">{w.reason}</h2>
              <p className="mt-1 text-muted-foreground">{w.instruction}</p>
            </div> : <Conversation {...task} disconnected={!!problem} changes={() => setView("Changes")} verify={view === "Changes" ? undefined : () => setView("Terminal")}
              openFile={(path, match) => { requestFile({ worker: w.id, path, match }); setView("Files") }}/>}
          </div>
          <aside inert={!!problem} aria-label="Worktree" className={cn("flex min-w-0 flex-1 flex-col border-l bg-muted/20", view === "Conversation" && "hidden")}>
            {view === "Timeline" && <TeamTimeline worker={w} offline={!!problem} jump={id => {
              setView("Conversation")
              requestAnimationFrame(() => {
                const node = document.querySelector<HTMLElement>('[data-tool="' + CSS.escape(id) + '"]')
                if (!node) return
                node.querySelector<HTMLButtonElement>('button[aria-expanded="false"]')?.click()
                node.scrollIntoView({block:"center"})
                node.querySelector<HTMLButtonElement>("button:enabled")?.focus({preventScroll:true})
              })
            }} openFile={path => { requestFile({worker: w.id, path}); setView("Files") }}/>}
            <Activity mode={view === "Files" ? "visible" : "hidden"}><Files {...task} request={fileRequest?.worker === w.id ? fileRequest : undefined} /></Activity>
            <Activity mode={view === "Changes" ? "visible" : "hidden"}><Changes {...task} /></Activity>
            <Activity mode={view === "Terminal" ? "visible" : "hidden"}><Terminal {...task} /></Activity>
            <Activity mode={view === "Optimize" ? "visible" : "hidden"}><TeamLab {...task} /></Activity>
            <Activity mode={view === "Memory" ? "visible" : "hidden"}><TeamMemory {...task} /></Activity>
          </aside>
        </div>
      </Activity>
    })}
    {details && <Dialog open onOpenChange={setDetails}>
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{areas[team.area]} plan</DialogTitle>
          <DialogDescription className="whitespace-pre-wrap [overflow-wrap:anywhere]">{team.goal}</DialogDescription>
        </DialogHeader>
        <div className="grid min-w-0 gap-3 text-xm [overflow-wrap:anywhere]">
          <p className="text-xs text-muted-foreground">{team.root} · {team.branch || "Detached"} · {team.head.slice(0, 8)}</p>
          {team.manager?.requestLimit && <p className="text-xs text-muted-foreground">
            Up to {team.manager.requestLimit} work requests per round{team.manager.blind && " · Blind review"}{team.manager.repair && " · One repair pass"}
          </p>}
          {team.expertise && <RolePreparation expertise={team.expertise} workers={team.workers} />}
          {team.workers.map((w, index) => <div className="border-t pt-2" key={w.id}>
            <h3 className="font-medium">{teammateName(team.workers, w)}{team.manager?.reviewers.includes(index) && " · Review stage"} · {provider[w.agent]} · {w.accountName}{w.tools && " · Tools on"}</h3>
            {!!team.manager?.dependencies?.[index]?.length && <p className="mt-1 text-xs text-muted-foreground">
              Reviews {team.manager.dependencies[index].map(i => teammateName(team.workers, team.workers[i])).join(", ")}
            </p>}
            <p className="mt-1 whitespace-pre-wrap">{w.instruction}</p>
          </div>)}
          <Briefing items={team.briefing} />
          {team.files.length > 0 && <div>
            <h3 className="font-medium">Shared files</h3>
            {team.files.map(name => <code className="block text-xs" key={name}>{name}</code>)}
          </div>}
          <div><h3 className="font-medium">How to verify</h3>
            <ul className="mt-1 list-disc space-y-1 pl-4">{team.checks.map(check => <li key={check}>{check}</li>)}</ul>
          </div>
        </div>
      </DialogContent>
    </Dialog>}
    {archive && <Review title="Delete this team?" description="This permanently deletes the local conversations and worktrees, including any unapplied files. Applied changes and project memory remain. You lose the undo action."
      confirm="Delete team" danger cancel={() => setArchive(false)}
      submit={async () => {
        await call("archive_team", { project, id, approved: true })
        close()
      }}>
      <p>{team.goal}</p>
    </Review>}
  </div>
}

function Sessions({ project, workspace, intent, focus, clearFocus, embedded }: Focus & { project: string; workspace: Area; intent?: TeamIntent }) {
  const list = useCall<TeamSummary[]>("team_list", { project }, teams => !teams || teams.some(t => t.active) ? 3000 : undefined)
  const [selected, setSelected] = useState<string | undefined>(focus?.id ?? (intent ? "" : undefined))
  useEffect(() => { if (focus) setSelected(focus.id) }, [focus])
  const [draft, setDraft] = useState(intent)
  const [library, setLibrary] = useState(false)
  function select(id: string) {
    setDraft(undefined)
    setSelected(id)
  }
  const teams = list.data ?? []
  // Select once. Sorting by recent activity must never jump between conversations.
  useEffect(() => {
    if (!list.data || selected !== undefined) return
    let recent: string[] = []
    try { recent = JSON.parse(localStorage.getItem("bluefold-teams") ?? "[]") } catch { /* Private window. */ }
    const last = Array.isArray(recent) && recent.find(id => list.data?.some(t => t.id === id))
    setSelected(last || list.data[0]?.id || "")
  }, [list.data, selected])
  useEffect(() => {
    if (!selected) return
    // Save only opaque IDs, never project paths, goal text or chat history.
    try {
      const recent: string[] = JSON.parse(localStorage.getItem("bluefold-teams") ?? "[]")
      localStorage.setItem("bluefold-teams", JSON.stringify([selected, ...recent.filter(id => id !== selected)].slice(0, 50)))
    } catch { /* Recent activity is the fallback. */ }
  }, [selected])
  const linked = useCall<{ source: { kind: string; path: string } } | null>(
    selected === "" && draft?.root === undefined && (!teams.length || !!draft) ? "project_overview" : null, { project })
  const initial = draft?.root ?? (linked.data?.source.kind === "local" ? linked.data.source.path : teams[0]?.root ?? "")
  const menu = <GoalMenu teams={teams} selected={selected} select={select} />
  return <div className={cn("flex min-w-0 flex-col text-xm",embedded ? "h-full" : "h-[calc(100dvh-var(--bar-height))]")}>
    {!selected && <div className="@container flex items-center gap-3 border-b px-4 py-2">
      <span className="mr-auto inline-flex items-center gap-2 font-medium"><Users className="size-4" />Agent team</span>
      <Button variant="ghost" size="sm" onClick={() => setLibrary(true)}><BookOpen />Memory</Button>
      {menu}
    </div>}
    {library && <Dialog open onOpenChange={setLibrary}><DialogContent className="flex max-h-[85dvh] flex-col sm:max-w-2xl">
      <DialogHeader><DialogTitle>Saved lessons</DialogTitle><DialogDescription>Check earlier results before planning your next goal.</DialogDescription></DialogHeader>
      <MemoryLibrary project={project} area={draft?.area ?? workspace} />
    </DialogContent></Dialog>}
    {!selected && <ProblemNote problem={list.problem}><Button variant="link" onClick={list.reload}>Retry</Button></ProblemNote>}
    {selected ? <Board project={project} focus={focus} clearFocus={clearFocus} id={selected} key={selected} menu={menu} changed={list.reload} close={() => { select(""); list.reload() }} />
      : selected !== undefined && list.data && (draft?.root !== undefined || (!draft && teams.length) || linked.data !== undefined || linked.problem) ? <NewTeam project={project} initial={initial} initialArea={draft?.area ?? workspace} intent={draft}
        onStart={team => { select(team.id); list.reload() }} />
        : !list.problem && <p role="status" className="p-6 text-muted-foreground">Loading goals…</p>}
  </div>
}

export default function TeamPage({ project, workspace = "agent", intent, ...navigation }: Focus & { project: string | null; workspace?: Area; intent?: TeamIntent }) {
  const windows = useNativeWindows()
  if (!project || windows) return <div className="mx-auto max-w-xl px-6 pt-[20vh]">
    <h1 className="text-lg font-semibold">Team</h1>
    <p className="mt-2 text-sm text-muted-foreground">{windows ? "Restart Yoomi with WSL to run project agents."
      : "Choose or create a project in the title bar to start a team."}</p>
  </div>
  return <Sessions {...navigation} key={project} project={project} workspace={workspace} intent={intent} />
}
