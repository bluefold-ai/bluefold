import { useState } from "react"
import { ArrowLeft, Check, Folder, FolderSearch, LockKeyhole, RefreshCw } from "lucide-react"
import { call, useAction, useCall, type Project } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { PageHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"
import { BaselineFields, useBaseline } from "@/parts/baseline-link"
import { ProblemNote } from "@/parts/state"
import { Overview, sourceName, type Snapshot } from "@/parts/trace"
import { AgentMap } from "@/parts/agent-map"
import { AgentConnection } from "@/parts/agent-connection"
import { at, go } from "@/route"

type Provider = "codex" | "claude"
type Session = { id: string; group: string; project: string; modified: string; size: number; traceId: string | null }
type Discovery = { sessions: Session[]; skipped: number; truncated: boolean }
type Saved = { project: string; ids: string[]; added: number }
type Props = { project?: Project; onSaved: (folder: string, id?: string) => void }

const dates = new Intl.DateTimeFormat("en", { dateStyle: "medium", timeStyle: "short" })
const bytes = (n: number) => n < 1048576 ? Math.max(1, Math.round(n / 1024)) + " KiB" : (n / 1048576).toFixed(1) + " MiB"
const alias = (provider: Provider, row: Session) => sourceName[provider] + " · " + row.id.slice(0, 8)

function Preview({ provider, row, selected, onSelect, close }: {
  provider: Provider; row: Session; selected: boolean; onSelect?: () => void; close: () => void
}) {
  const { data, problem } = useCall<Snapshot>("preview_session", { provider, session: row.id })
  return <Dialog open onOpenChange={open => { if (!open) close() }}>
    <DialogContent className="gap-4 p-4 sm:max-w-2xl sm:p-5">
      <DialogHeader>
        <DialogTitle>Session preview</DialogTitle>
        <DialogDescription>{alias(provider, row)} · {dates.format(new Date(row.modified))}</DialogDescription>
      </DialogHeader>
      <ProblemNote problem={problem} />
      {data ? <>
        <Overview trace={data} />
        <AgentMap trace={data} />
        {data.notes.map((note, i) => <p className="text-xs text-muted-foreground" key={i}>{note}</p>)}
      </> : !problem && <p role="status" className="text-xm text-muted-foreground">Reading session…</p>}
      <DialogFooter className="items-center">
        <span className="mr-auto text-xs text-muted-foreground">{!selected && !onSelect ? "Up to 12 sessions per import." : "Task correctness needs a label."}</span>
        <Button variant="outline" onClick={close}>Done</Button>
        {data && onSelect && <Button onClick={() => { onSelect(); close() }}>{selected ? "Deselect session" : "Select session"}</Button>}
      </DialogFooter>
    </DialogContent>
  </Dialog>
}

function groupSessions(sessions: Session[]) {
  const groups = new Map<string, Session[]>()
  for (const row of sessions) {
    const group = groups.get(row.group)
    if (group) group.push(row)
    else groups.set(row.group, [row])
  }
  const rows = [...groups.values()]
  return rows.map(items => {
    const { project, group } = items[0]
    const repeated = rows.some(([r]) => r.group !== group && r.project === project)
    return { key: group, label: repeated ? project + " · " + group.slice(0, 5) : project, items }
  })
}

function Sessions({ project, provider, data, onSaved, action }: Props & {
  provider: Provider; data: Discovery; action: ReturnType<typeof useAction>
}) {
  const groups = groupSessions(data.sessions)
  const [group, setGroup] = useState(groups[0].key)
  const [search, setSearch] = useState("")
  const matches = groups.filter(g => g.label.toLowerCase().includes(search.trim().toLowerCase()))
  const [preview, setPreview] = useState<Session>()
  const [selection, setSelection] = useState<string[]>([])
  const [version, setVersion] = useState("Local")
  const [name, setName] = useState("")
  const [destination, setDestination] = useState(project ? "current" : "new")
  const [newProject, setNewProject] = useState(() => sourceName[provider] + " " + crypto.randomUUID().slice(0, 6))
  const current = groups.find(g => g.key === group)!
  const selected = current.items.filter(item => selection.includes(item.id))
  const total = selected.reduce((n, item) => n + item.size, 0)
  const saving = action.going
  const fresh = destination === "new"
  const link = useBaseline(!fresh && selected.length === 1 ? project?.folder : undefined, version)
  function choose(ids: string[]) {
    setSelection(ids)
    setName("")
    link.select("")
    action.clear()
  }
  function toggle(id: string) {
    choose(selection.includes(id) ? selection.filter(key => key !== id) : [...selection, id])
  }
  function selectProject(key: string) {
    if (key === group) return
    setGroup(key)
    setPreview(undefined)
    choose([])
  }
  const recent = current.items.filter(r => fresh || !r.traceId).slice(0, 12)
  const save = () => action.run(async () => {
    if (link.id && !link.payload) return
    const saved = await call<Saved>("import_sessions", {
      provider, sessions: selected.map(item => item.id),
      ...(fresh ? { new_project: newProject.trim() } : { project: project?.folder }),
      ...(link.payload ?? { version, name: selected.length === 1 && name.trim() ? name.trim() : undefined })
    })
    toast.success(saved.added ? "Imported " + count(saved.added, "session") : "Already in this project")
    if (link.payload) go("regression", "case-" + link.id, link.payload.version)
    else onSaved(saved.project, saved.ids.length === 1 ? saved.ids[0] : undefined)
  })
  return <>
    <div className="grid min-w-0 gap-4 border-y border-border py-4 @2xl:grid-cols-[minmax(0,1fr)_minmax(0,2.6fr)]">
      <section className="grid min-w-0 content-start gap-2 @2xl:border-r @2xl:border-border @2xl:pr-4">
        <h2 className="text-xs font-medium text-muted-foreground">Source projects · {groups.length}</h2>
        {groups.length > 1 && <Input type="search" size="sm" aria-label="Search source projects" placeholder="Find a project"
          suggestions={() => matches.map(g => g.label)} disabled={saving} value={search} onChange={e => setSearch(e.target.value)} />}
        <div className="grid max-h-32 min-w-0 gap-0.5 overflow-auto @2xl:max-h-64">
          {!matches.length && <p className="text-xs text-muted-foreground">No matching projects</p>}
          {matches.map(g => <button key={g.key} type="button" onClick={() => selectProject(g.key)} aria-pressed={group === g.key}
            disabled={saving} title={g.label} className={cn("flex min-w-0 items-center gap-2 rounded-md px-2 py-1.5 text-left text-xm focus-ring hover:bg-control-hover", group === g.key && "bg-control-pressed font-medium")}>
            <Folder aria-hidden className="size-3.5 shrink-0 text-muted-foreground" />
            <span className="min-w-0 flex-1 truncate">{g.label}</span>
            <span className="text-xs text-muted-foreground tabular-nums">{g.items.length}</span>
          </button>)}
        </div>
      </section>
      <section className="grid min-w-0 content-start gap-1">
        <div className="flex flex-wrap items-center justify-between gap-1 text-xs text-muted-foreground">
          <h2 className="min-w-0 truncate font-medium" title={current.label}>{current.label} · Last modified</h2>
          <button className="rounded px-1 py-0.5 focus-ring hover:text-foreground disabled:invisible" disabled={saving || !recent.length}
            onClick={() => choose(selection.length ? [] : recent.map(r => r.id))}>
            {selection.length ? "Clear selection" : "Select recent"}
          </button>
        </div>
        <div key={group} className="max-h-64 min-w-0 divide-y divide-border overflow-auto">
          {current.items.map(row => {
            const saved = !fresh && row.traceId
            const active = preview?.id === row.id
            const chosen = selection.includes(row.id)
            return <div key={row.id} className={cn("flex min-w-0 flex-wrap items-center justify-between gap-1 px-1 py-1.5", active && "bg-muted")}>
              <label className="flex min-w-0 flex-1 items-center gap-2.5 text-xm">
                {saved ? <Check aria-label="Imported" className="size-3.5 shrink-0 text-muted-foreground" /> :
                  <input type="checkbox" className="size-3.5 shrink-0 accent-foreground focus-ring"
                    disabled={saving || !chosen && selection.length >= 12} checked={chosen}
                    onChange={() => toggle(row.id)} />}
                <span className="min-w-0">
                  <time dateTime={row.modified} className="block tabular-nums">{dates.format(new Date(row.modified))}</time>
                  <span className="text-xs text-muted-foreground">{row.id.slice(0, 8)} · {bytes(row.size)}</span>
                </span>
              </label>
              {saved ? <Button variant="ghost" size="sm" asChild><a href={at("eval", saved)}>View trace</a></Button> :
                <Button variant="ghost" size="sm" aria-haspopup="dialog" disabled={saving}
                  onClick={() => setPreview(row)}>Preview</Button>}
            </div>
          })}
        </div>
      </section>
    </div>
    <form className="grid min-w-0 gap-3" onSubmit={event => { event.preventDefault(); if (!saving) void save() }}>
      {!fresh && selected.length === 1 && <BaselineFields link={link} disabled={saving} />}
      <div className="flex min-w-0 flex-wrap items-end gap-3 text-xm">
        {project && <div className="grid min-w-0 flex-1 basis-40 gap-1.5">
          <span>Import into</span>
          <Select value={destination} disabled={saving} onValueChange={value => { setDestination(value); choose([]); setPreview(undefined) }}>
            <SelectTrigger aria-label="Import into" className="w-full min-w-0"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="current">{project.name}</SelectItem>
              <SelectItem value="new">New project…</SelectItem>
            </SelectContent>
          </Select>
        </div>}
        {fresh && <label className="grid min-w-0 flex-1 basis-40 gap-1.5">New project name
          <Input required disabled={saving} maxLength={61} value={newProject} onChange={e => setNewProject(e.target.value)} /></label>}
        {selected.length === 1 && !link.id && <label className="grid min-w-0 flex-1 basis-40 gap-1.5">Case name
          <Input disabled={saving} maxLength={80} placeholder={alias(provider, selected[0])} value={name} onChange={e => setName(e.target.value)} /></label>}
        <label className="grid min-w-0 basis-28 gap-1.5">{link.id ? "Candidate version" : "Version"}
          <Input required maxLength={40} disabled={saving} value={version} onChange={e => setVersion(e.target.value)} /></label>
        <Button type="submit" className="h-field" loading={saving}
          disabled={!selected.length || !version.trim() || fresh && !newProject.trim() || total > 64 * 1024 ** 2 || !!link.id && !link.payload}>
          {link.id ? "Import and compare" : selected.length ? "Import " + count(selected.length, "session") : "Import sessions"}
        </Button>
      </div>
      <p aria-live="polite" className={cn("text-xs leading-5 text-muted-foreground", total > 64 * 1024 ** 2 && "text-destructive")}>
        {selected.length ? bytes(total) + " selected. " : ""}Choose up to 12 sessions from one project, 64 MiB total. Updated sessions may include previously imported steps.
        {selected.length > 1 && " To compare a run, open it after import and choose Link to baseline."}
      </p>
    </form>
    {preview && <Preview key={preview.id} provider={provider} row={preview} selected={selection.includes(preview.id)}
      onSelect={selection.length < 12 || selection.includes(preview.id) ? () => toggle(preview.id) : undefined}
      close={() => setPreview(undefined)} />}
  </>
}

export function ConnectPage(props: Props & { onCreated: () => void; initialSource?: string }) {
  const [provider, setProvider] = useState<Provider>("codex")
  const [data, setData] = useState<Discovery>()
  const action = useAction()
  const find = () => action.run(async () => {
    setData(undefined)
    setData(await call<Discovery>("discover_sessions", { provider, project: props.project?.folder }))
  })
  return <div className="@container mx-auto grid w-full max-w-workspace min-w-0 gap-4">
    <PageHeader title="Connect an agent" description="Test and improve a Python function, trace a local app or inspect an existing session." actions={
      <Button size="sm" variant="ghost" asChild><a href={at("eval")}><ArrowLeft />Monitor</a></Button>} />
    <nav aria-label="Connection methods" className="flex min-w-0 flex-wrap gap-1">
      <Button variant="outline" size="sm" onClick={() => document.getElementById("code-sessions")?.scrollIntoView({block:"start"})}>Browse coding sessions</Button>
      <Button variant="ghost" size="sm" asChild><a href={at("import")}>Import trace</a></Button>
      <Button variant="ghost" size="sm" asChild><a href={at("live")}>Follow a log</a></Button>
    </nav>
    <AgentConnection {...props} />
    <h2 id="code-sessions" className="border-t border-border pt-4 text-sm font-medium">Coding sessions</h2>
    <div className="flex flex-wrap items-center justify-between gap-3">
      <SegmentedControl aria-label="Session source" value={provider} disabled={action.going} onValueChange={v => {
        setProvider(v as Provider); setData(undefined); action.clear()
      }}>
        <SegmentedControlItem value="codex">Codex</SegmentedControlItem>
        <SegmentedControlItem value="claude">Claude Code</SegmentedControlItem>
      </SegmentedControl>
      <Button loading={action.going && !data} disabled={action.going} variant={data ? "outline" : "default"} onClick={() => void find()}>
        {data ? <><RefreshCw />Refresh</> : <><FolderSearch />Find sessions</>}
      </Button>
    </div>
    <div className="flex items-start gap-2 text-xm leading-5 text-muted-foreground">
      <LockKeyhole aria-hidden className="mt-0.5 size-3.5 shrink-0" />
      <p>Yoomi imports steps, timing, status, token counts and links between calls. It excludes messages, commands, arguments and paths. Nothing is sent to an assistant.</p>
    </div>
    {data && <p role="status" className="text-xs text-muted-foreground">
      {data.sessions.length ? count(data.sessions.length, "session") + " found." : "No sessions found."}
      {data.truncated && " Showing a limited set of recent sessions."}
      {data.skipped > 0 && " Skipped " + count(data.skipped, "unreadable or unsupported entry", "unreadable or unsupported entries") + "."}
    </p>}
    {data?.sessions.length ? <Sessions key={props.project?.folder} {...props} data={data} provider={provider} action={action} /> :
      <div className="grid gap-1.5 border-y border-border py-4 text-xm text-muted-foreground">
        <h2 className="font-medium text-foreground">{data ? "Check your session history" : "Where Yoomi looks"}</h2>
        <p className="leading-5">{provider === "codex" ? "Codex rollouts in ~/.codex/sessions or CODEX_HOME/sessions." : "Claude Code sessions in ~/.claude/projects or CLAUDE_CONFIG_DIR/projects."}</p>
        <p>{data ? "Check that the agent saved a session under this user account, then refresh." : "Choose Find sessions to group up to 100 recent sessions by project."}</p>
      </div>}
    <ProblemNote problem={action.problem} />
  </div>
}
