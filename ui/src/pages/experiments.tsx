import { experimentIntent, PlanWithTeam } from "@/parts/team-launch"
import { ReadingReuse } from "@/parts/reading-reuse"
import { ProjectResearch } from "@/parts/project-research"
import { useEffect, useRef, useState } from "react"
import { Archive, ArchiveRestore, ArrowUpRight, ChevronDown, ChevronUp, X, ChevronRight, FlaskConical, Gauge, GitCompareArrows, Layers, Pin, PinOff, Plus, RefreshCw, Search, Target, Upload } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { PageHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { useMediaQuery } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { ago, count } from "@/lib/words"
import { ProblemNote } from "@/parts/state"
import { changeMetrics } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

const scopes = { all: "All", training: "Post-training", inference: "Inference", agent: "Agent" }
const kinds = {
  goal: "Goal-based experiment", version_review: "Regression check",
  plan: "Change plan", prompt: "Prompt experiment", trial: "Prompt trial", workflow: "Workflow", retest: "Retest",
  decision: "Decision", run: "Training run", training_review: "Training review", comparison: "Inference comparison", benchmark: "Inference benchmark", optimization: "Inference optimization"
}
const statuses = {
  planned: "Planned", running: "Running", review: "Ready for review", decided: "Decided", attention: "Needs attention", stale: "Out of date"
}
type Scope = keyof typeof scopes
type Action = "pin" | "unpin" | "archive" | "restore"
type Experiment = {
  id: string; workspace: Exclude<Scope, "all">; kind: keyof typeof kinds; status: keyof typeof statuses
  title: string; subtitle: string; detail: string; metric?: string; updatedAt: string
  pinned: boolean; archived: boolean; stamp: string
  ref: {
    reportId?: string; traceId?: string; candidateId?: string; experimentId?: string; version?: string
    reproductionId?: string; decisionId?: string; run?: string; comparisonId?: string; benchmarkId?: string; reviewId?: string
  }
}

function NewExperiment({ project }: { project: string | null }) {
  const windows = useNativeWindows()
  return <DropdownMenu>
    <DropdownMenuTrigger asChild><Button aria-label="New experiment">
      <Plus /><span>New<span className="hidden @md:inline"> experiment</span></span>
    </Button></DropdownMenuTrigger>
    <DropdownMenuContent align="end">
      <DropdownMenuItem asChild><a href={at("experiments", "versions")}><GitCompareArrows />Compare two files</a></DropdownMenuItem>
      <DropdownMenuItem asChild><a href={at("experiments", "goal")}><Target />Goal-based experiment</a></DropdownMenuItem>
      <DropdownMenuItem asChild><a href={project ? at(windows ? "prepare" : "new") : at("home", "training")}>
        <Layers />{windows ? "Prepare training data" : "New training run"}
      </a></DropdownMenuItem>
      {!windows && <DropdownMenuItem asChild><a href={at("benchmark")}><Gauge />New benchmark</a></DropdownMenuItem>}
      <DropdownMenuItem asChild><a href={at("inference")}><Gauge />Compare inference</a></DropdownMenuItem>
      <DropdownMenuItem asChild><a href={at("cycle", "improve")}><FlaskConical />Plan an agent change</a></DropdownMenuItem>
      <DropdownMenuItem asChild><a href={at("baseline")}><Upload />Import agent results</a></DropdownMenuItem>
    </DropdownMenuContent>
  </DropdownMenu>
}

function destinations({ kind, ref, status }: Experiment): [string, string][] {
  const { traceId, candidateId, version } = ref
  if (kind === "version_review" && ref.reportId) return [["Open report", at("experiments", "versions", ref.reportId)]]
  if (kind === "goal" && ref.reportId) return [["Open report", at("experiments", "goal", ref.reportId)]]
  if (kind === "training_review" && ref.reviewId) return [["View review", at("training-review", ref.reviewId)]]
  if (kind === "run" && ref.run) return [["Open run", at("runs", ref.run)]]
  if (kind === "optimization" && ref.benchmarkId) return [["View optimization", at("benchmark", ref.benchmarkId)]]
  if (kind === "benchmark" && ref.benchmarkId) return [["View benchmark", at("benchmark", ref.benchmarkId)]]
  if (kind === "comparison" && ref.comparisonId) return [["View comparison", at("inference", ref.comparisonId)]]
  if (kind === "decision" && ref.decisionId) return [["View decision", at("cycle", "repeat", ref.decisionId)]]
  if (kind === "retest" && traceId && ref.reproductionId) return [["View retest", at("eval", traceId, "retest", ref.reproductionId)]]
  if (kind === "prompt" && traceId && ref.experimentId) return [["View results", at("cycle", "results", traceId, ref.experimentId)]]
  if (kind === "plan" && traceId) return [["Open plan", at("cycle", "improve", traceId)], ["Inspect case", at("eval", traceId)]]
  const links: [string, string][] = []
  if ((kind === "trial" || kind === "workflow") && status !== "stale" && traceId && version && candidateId) {
    links.push(["Review comparison", at("regression", "case-" + traceId, version)])
  }
  if (candidateId) links.push(["Inspect result", at("eval", candidateId)])
  else if (traceId) links.push(["Inspect case", at("eval", traceId)])
  return links
}

function Details({ row, busy, organize }: { row: Experiment; busy: boolean; organize: (action: Action) => void }) {
  const metric = row.metric && (Object.hasOwn(changeMetrics, row.metric) ? changeMetrics[row.metric as keyof typeof changeMetrics] : row.metric)
  return <section aria-label="Experiment details" className="grid min-w-0 gap-3 p-3 text-xm leading-5 [overflow-wrap:anywhere]">
    <p>{row.detail}</p>
    <p className="text-xs text-muted-foreground">
      {scopes[row.workspace]}{metric && " · " + metric}
      {Number.isFinite(Date.parse(row.updatedAt)) && " · " + new Date(row.updatedAt).toLocaleString("en")}
    </p>
    <div className="mt-1 flex flex-wrap items-center gap-2">
      {destinations(row).map(([text, href], i) => <Button key={href} size="sm" variant="ghost" className={i ? undefined : "-ml-2.5 text-action-ink"} asChild>
        <a href={href}>{text}{!i && <ArrowUpRight />}</a>
      </Button>)}
      {!row.archived && row.kind !== "goal" && row.kind !== "version_review" && (["review", "decided", "attention"].includes(row.status) || row.status === "planned" && row.kind === "plan") &&
        <PlanWithTeam intent={experimentIntent(row.workspace, row.id, kinds[row.kind].toLowerCase(), row.status === "attention")} />}
      <div className="flex flex-wrap gap-1 @md:ml-auto [&>button]:text-muted-foreground">
        {!row.archived && <Button size="sm" variant="ghost" disabled={busy} onClick={() => organize(row.pinned ? "unpin" : "pin")}>
          {row.pinned ? <><PinOff />Unpin</> : <><Pin />Pin</>}
        </Button>}
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => organize(row.archived ? "restore" : "archive")}
          title={row.archived ? "Return to active experiments" : "Hide from active experiments and keep all original records"}>
          {row.archived ? <><ArchiveRestore />Restore</> : <><Archive />Archive</>}
        </Button>
      </div>
    </div>
  </section>
}

type Props = { project: string | null; scope: Scope; focus?: string }
const pageSize = 50

export default function ExperimentsPage({ project, scope, focus }: Props) {
  const { data, problem, reload } = useCall<Experiment[]>(project ? "project_experiments" : null, { project },
    rows => rows?.some(t => t.status === "running") ? 5000 : undefined)
  const [search, setSearch] = useState("")
  const [status, setStatus] = useState("all")
  const [archive, setArchive] = useState(false)
  const [pinned, setPinned] = useState(false)
  const wide = useMediaQuery("(min-width: 68rem)")
  const [limit, setLimit] = useState(pageSize)
  const action = useAction()
  const current = useRef<HTMLLIElement>(null)
  const scoped = (data ?? []).filter(t => scope === "all" || t.workspace === scope)
  const selected = scoped.find(t => t.id === focus)
  const archived = selected?.archived ?? archive
  const query = search.trim().toLowerCase()
  const available = scoped.filter(t => t.archived === archived)
  const onlyPinned = !archived && pinned
  const fields = (t: Experiment) => [t.title, t.subtitle, t.detail, t.metric, scopes[t.workspace], kinds[t.kind], statuses[t.status]]
  const filtered = available.filter(t => (!onlyPinned || t.pinned) && (status === "all" || t.status === status)
    && (!query || fields(t).join(" ").toLowerCase().includes(query)))
  const showFilters = project && data && (!!available.length || !!query || status !== "all")
  // Respect a direct link or a running record that changed status while open.
  const outsideFilter = selected && !filtered.includes(selected)
  const visible = filtered.slice(0, limit)
  if (selected && !visible.includes(selected)) visible.unshift(selected)

  useEffect(() => {
    if (!selected) return
    setArchive(selected.archived)
    const frame = requestAnimationFrame(() => current.current?.scrollIntoView({ block: "nearest" }))
    return () => cancelAnimationFrame(frame)
  }, [selected?.id, selected?.archived, selected?.pinned])

  function filter() {
    if (focus) go("experiments", scope)
    setLimit(pageSize)
    action.clear()
  }
  function reset() {
    setSearch("")
    setPinned(false)
    setStatus("all")
    filter()
  }
  function organize(item: Experiment, change: Action) {
    void action.run(async () => {
      await call("organize_experiment", { project, id: item.id, stamp: item.stamp, action: change })
      if ((change === "archive" || change === "restore") && location.hash === at("experiments", scope, item.id)) go("experiments", scope)
      reload()
    })
  }

  const index = selected ? visible.indexOf(selected) : -1
  function move(next: number) {
    if (visible[next]) go("experiments", scope, visible[next].id)
  }
  const inspector = selected && <div className={cn("min-w-0 rounded-lg border bg-muted/15", wide && "sticky top-[calc(var(--bar-height)+1rem)] max-h-[calc(100dvh-var(--bar-height)-2rem)] overflow-y-auto")}>
    <div className="flex min-w-0 items-center gap-1 border-b px-2 py-1.5">
      <span className="mr-auto px-1 text-xs text-muted-foreground tabular-nums">{index + 1} / {visible.length}</span>
      <Button size="icon-sm" variant="ghost" aria-label="Previous experiment" title="Previous experiment" disabled={index <= 0} onClick={() => move(index - 1)}><ChevronUp /></Button>
      <Button size="icon-sm" variant="ghost" aria-label="Next experiment" title="Next experiment" disabled={index >= visible.length - 1} onClick={() => move(index + 1)}><ChevronDown /></Button>
      <Button size="icon-sm" variant="ghost" aria-label="Close experiment" title="Close experiment" onClick={() => go("experiments", scope)}><X /></Button>
    </div>
    {wide && <div className="space-y-1 px-3 pt-3">
      <h2 className="text-sm font-semibold [overflow-wrap:anywhere]">{selected.title}</h2>
      <p className="text-xs text-muted-foreground [overflow-wrap:anywhere]">{selected.subtitle}</p>
    </div>}
    <Details row={selected} busy={action.going} organize={a => organize(selected, a)} />
  </div>
  return <div className="@container mx-auto grid min-w-0 w-full max-w-6xl grid-cols-1 gap-4 text-xm">
    <PageHeader className="items-center [&>div:first-child]:basis-32" title="Experiments" actions={<>
      {showFilters && <span role="status" className="mr-1 text-xs text-muted-foreground tabular-nums">{count(filtered.length, "experiment")}</span>}
      {project && <Button size="icon-sm" variant="ghost" title="Refresh experiments" aria-label="Refresh experiments" onClick={() => { action.clear(); reload() }}><RefreshCw /></Button>}
      <ProjectResearch project={project} />
      <ReadingReuse project={project} />
      <NewExperiment project={project} />
    </>} />
    <div className="filter-bar flex min-w-0 flex-wrap items-center gap-3">
      <nav aria-label="Experiment workspace" className="mr-auto flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1 @md:gap-x-5">
        {Object.entries(scopes).map(([id, label]) => <a key={id} href={at("experiments", id)} aria-current={scope === id ? "page" : undefined}
          className={cn("border-b-2 pt-1 pb-0.5 focus-ring hover:text-foreground", scope === id ? "border-current font-medium text-action-ink" : "border-transparent text-muted-foreground")}>{label}</a>)}
      </nav>
      <div className={cn("flex min-w-0 flex-wrap items-center gap-2", showFilters && "basis-full @3xl:basis-auto")}>
        {showFilters && <>
          <div className="relative min-w-0 flex-1 basis-26 @3xl:w-36 @3xl:flex-none @4xl:w-46">
            <Search aria-hidden="true" className="pointer-events-none absolute z-10 left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input size="sm" type="search" value={search} onKeyDown={e => { if (e.key === "Enter" && !e.nativeEvent.isComposing) move(0) }} className="pl-8 text-xm md:text-xm" aria-label="Search experiments" placeholder="Search"
              suggestions={() => filtered.flatMap(fields)} onChange={e => { setSearch(e.target.value); filter() }} />
          </div>
          <Select value={status} onValueChange={v => { setStatus(v); filter() }}>
            <SelectTrigger size="sm" aria-label="Experiment status" className="max-w-full text-xm font-normal"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All statuses</SelectItem>
              {Object.entries(statuses).map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
            </SelectContent>
          </Select>
          {!archived && <Button size="sm" variant="ghost" aria-pressed={pinned} onClick={() => { setPinned(!pinned); filter() }}><Pin />Pinned · {available.filter(t => t.pinned).length}</Button>}
        </>}
        <SegmentedControl aria-label="Experiment view" value={archived ? "archived" : "active"} onValueChange={v => { setArchive(v === "archived"); filter() }}>
          <SegmentedControlItem value="active">Active</SegmentedControlItem>
          <SegmentedControlItem value="archived">Archived</SegmentedControlItem>
        </SegmentedControl>
      </div>
    </div>
    <ProblemNote problem={problem ?? action.problem}><Button size="sm" variant="outline" onClick={() => { action.clear(); reload() }}>Reload experiments</Button></ProblemNote>
    {!project ? <section className="grid justify-items-start gap-2 py-3">
      <h2 className="font-medium">Open a project to see its experiments</h2>
      <p className="text-muted-foreground">Choose a project in the title bar or import results to get started.</p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" asChild><a href={at("experiments", "goal")}><Target />Try a goal-based experiment</a></Button>
        {(scope === "all" || scope === "training") && <Button size="sm" variant="outline" asChild><a href={at("home", "training")}>Open post-training</a></Button>}
        {(scope === "all" || scope === "inference") && <Button size="sm" variant="outline" asChild><a href={at("baseline", "inference")}>Import inference results</a></Button>}
        {(scope === "all" || scope === "agent") && <Button size="sm" variant="outline" asChild><a href={at("baseline")}>Import agent results</a></Button>}
      </div>
    </section> : !data && !problem ? <p role="status" className="text-muted-foreground">Loading experiments…</p> : data && <>
      {focus && !selected && <p role="status" className="text-muted-foreground">This experiment is no longer available in this view.</p>}
      {outsideFilter && <p className="text-xs text-muted-foreground">The selected experiment is outside the current filters.{" "}
        <Button variant="link" size="xs" onClick={reset}>Clear filters</Button>
      </p>}
      {!visible.length ? <section className="grid justify-items-start gap-2 py-3">
        {query || status !== "all" || onlyPinned ? <>
          <h2 className="font-medium">No matching experiments</h2>
          <Button variant="outline" size="sm" onClick={reset}>Clear filters</Button>
        </> : archived ? <>
          <h2 className="font-medium">No archived experiments</h2>
          <p className="text-muted-foreground">Archiving keeps the original runs, evidence and decisions in this project.</p>
        </> : <>
          <h2 className="font-medium">No active experiments</h2>
          <p className="text-muted-foreground">{scoped.length ? "Check Archived to restore a previous experiment." :
            "Training runs, reviews, benchmarks, saved comparisons, agent plans and prompt tests appear here automatically."}</p>
        </>}
      </section> : <div className={cn("grid min-w-0 grid-cols-1 items-start gap-4", wide && inspector && "grid-cols-[minmax(0,1fr)_minmax(18rem,35%)]")}>
        <ul aria-label="Project experiments" className="@container min-w-0 divide-y divide-border border-y border-border">
        {visible.map(row => {
          const open = row === selected
          return <li key={row.id} ref={open ? current : null} className={cn("min-w-0 scroll-mt-14", open && "bg-gray-alpha-50")}>
            <a href={open ? at("experiments", scope) : at("experiments", scope, row.id)} aria-expanded={open}
              onKeyDown={e => {
                if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return
                e.preventDefault()
                const next = e.key === "ArrowDown" ? e.currentTarget.parentElement?.nextElementSibling : e.currentTarget.parentElement?.previousElementSibling
                next?.querySelector("a")?.focus()
              }}
              className="flex min-w-0 items-center gap-2 rounded-sm px-2 py-2.5 focus-ring hover:bg-control-hover aria-expanded:bg-(--selection-tint) @md:gap-3.5">
              <ChevronRight aria-hidden="true" className={cn("size-3.5 shrink-0 text-muted-foreground", open && "rotate-90")} />
              <span className="grid min-w-0 flex-1 grid-cols-1 gap-0.5">
                <span className="flex min-w-0 items-center gap-1.5">
                  {row.pinned && <Pin aria-label="Pinned" className="size-3.5 shrink-0 text-muted-foreground" />}
                  <span className={cn("min-w-0 font-medium", open ? "[overflow-wrap:anywhere]" : "truncate")} title={row.title}>{row.title}</span>
                </span>
                <span className={cn("text-xs text-muted-foreground", open ? "[overflow-wrap:anywhere]" : "truncate")}>
                  <span className="@2xl:hidden">{kinds[row.kind]} · </span>{row.subtitle}
                </span>
              </span>
              <span className="hidden w-32 text-xs text-muted-foreground @2xl:block">{kinds[row.kind]}</span>
              <span className={cn("max-w-[35%] text-xs text-muted-foreground @md:w-28", (row.status === "stale" || row.status === "attention") && "text-warning",
                row.status === "running" && "text-foreground")}>{statuses[row.status]}</span>
              <time dateTime={row.updatedAt} className="hidden w-24 text-right text-xs text-muted-foreground tabular-nums @xl:block">
                {Number.isFinite(Date.parse(row.updatedAt)) && ago(row.updatedAt)}
              </time>
            </a>
            {open && !wide && inspector}
          </li>
        })}
        </ul>
        {wide && inspector}
      </div>}
      {filtered.length > limit && <Button variant="ghost" className="justify-self-center" onClick={() => setLimit(limit + pageSize)}>Show more experiments</Button>}
    </>}
  </div>
}
