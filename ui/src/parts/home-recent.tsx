import { useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { ArrowRight, Bot, ChevronRight, Gauge, Layers } from "lucide-react"
import { going, useCall, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { trainingStep } from "@/lib/training"
import { cn } from "@/lib/utils"
import { ago } from "@/lib/words"
import { useWorkspaceField } from "@/parts/workspace-memory"
import type { Workspace } from "@/parts/workspaces"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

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

function RunActivity({ runs }: { runs: Run[] }) {
  const windows = useNativeWindows()
  const [filter, setFilter] = useWorkspaceField("training.homeFilter", "Recent")
  const running = runs.filter(r => going(r.state))
  const current = running[0] ?? runs[0]
  const action = trainingStep(current, runs, windows)
  const recent = (filter === "In progress" ? running : [current, ...runs.filter(r => r !== current)]).slice(0, 5)
  return <div className="grid min-w-0 grid-cols-1 gap-3">
    <SegmentedControl aria-label="Run activity" value={filter} onValueChange={setFilter}>
      <SegmentedControlItem value="Recent">Recent</SegmentedControlItem>
      <SegmentedControlItem value="In progress">In progress · {running.length}</SegmentedControlItem>
    </SegmentedControl>
    {recent.length ? <RecentRuns runs={recent} /> : <p role="status" className="py-3 text-xm text-muted-foreground">No runs in progress.</p>}
    {!!recent.length && <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="text-xm text-muted-foreground">{action.detail}</p>
      <Button size="sm" asChild><a href={action.href}>{action.title}<ArrowRight /></a></Button>
    </div>}
  </div>
}

const icons = { agent: Bot, inference: Gauge, training: Layers }
const names = { agent: "Agent", inference: "Inference", training: "Post-training" }
type Experiment = {
  id: string; title: string; subtitle: string; updatedAt: string; workspace: Workspace
  kind: string; archived: boolean; ref: { run?: string }
}

export function HomeRecent({ project, runs = [], workspace, children }: {
  project: string; runs?: Run[]; workspace: Workspace; children: ReactNode
}) {
  const section = useRef<HTMLElement>(null)
  const [visible, setVisible] = useState(false)
  // Read the local index when the section comes into view or we need the archive flags for live runs.
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        setVisible(true)
        observer.disconnect()
      }
    })
    observer.observe(section.current!)
    return () => observer.disconnect()
  }, [])
  const showRuns = workspace === "training" && runs.length > 0
  const { data, problem, reload } = useCall<Experiment[]>(visible || showRuns ? "project_experiments" : null, { project })
  // The index puts pins first. Home uses recency and shows training runs with their live metrics separately.
  const entries = useMemo(() => (data ?? []).filter(e => !e.archived && (!showRuns || e.kind !== "run"))
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)).slice(0, 3), [data, showRuns])
  const archived = useMemo(() => new Set(data?.filter(e => e.archived && e.kind === "run").map(e => e.ref.run)), [data])
  const active = showRuns && (data || problem) ? runs.filter(r => !archived.has(r.run)).reverse() : []

  return <section ref={section} aria-label="Recent experiments" className="grid min-w-0 grid-cols-1 gap-3">
    <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-2">
      <h2 className="text-section font-semibold">Recent experiments</h2>
      {children}
    </div>
    {problem && <p role="status" className="text-xm text-muted-foreground">Couldn’t load experiments. <Button variant="link" size="xs" onClick={reload}>Try again</Button></p>}
    {(visible || showRuns) && !problem && !data && <p role="status" className="text-xm text-muted-foreground">Loading experiments…</p>}
    {data && !active.length && !entries.length && <p className="text-xm text-muted-foreground">No active experiments in this project.</p>}
    {!!entries.length && <ul className="min-w-0 divide-y">
      {entries.map(item => {
        const Icon = icons[item.workspace]
        return <li key={item.id}>
          <a href={at("experiments", "all", item.id)} className="-mx-2 flex min-w-0 items-center gap-3 rounded-md px-2 py-2 text-xm focus-ring hover:bg-control-hover">
            <Icon aria-hidden className="size-4 shrink-0 text-muted-foreground" />
            <span className="grid min-w-0 flex-1 grid-cols-1 gap-0.5">
              <span className="truncate font-medium" title={item.title}>{item.title}</span>
              <span className="truncate text-xs text-muted-foreground">{names[item.workspace]} · {item.subtitle}</span>
            </span>
            <time className="shrink-0 text-xs text-muted-foreground tabular-nums" dateTime={item.updatedAt} title={new Date(item.updatedAt).toLocaleString("en")}>{ago(item.updatedAt)}</time>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
          </a>
        </li>
      })}
    </ul>}
    {!!active.length && <RunActivity runs={active} />}
  </section>
}
