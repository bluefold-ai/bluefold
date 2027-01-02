import { useEffect, useRef, useState } from "react"
import { ChevronRight, CircleAlert, Clock3, ListTodo, RefreshCw } from "lucide-react"
import { Popover } from "radix-ui"
import { ended, going, useCall, type Project, type Run, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { menuPanel } from "@/components/ui/menu-styles"
import { toast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import { ago } from "@/lib/words"
import { at } from "@/route"
import { usePreferences } from "./preferences"
import { amount } from "./state"
import { elapsed } from "@/lib/team-activity"
import { ProjectRunDialog } from "./project-run"
import { useClock } from "./team-activity"
import { ToolbarStatus } from "./toolbar-status"

export type TaskFocus = {
  project: string; id: string; worker: string; pane: "Conversation" | "Optimize" | "Terminal"
}
type Member = TaskFocus & {
  role: string; area: string; phase: string; approval: string | null; expiresAtMs: number | null
}
type Props = {
  projects: Project[]; tasks: Task[]; runs: Run[]
  jump: (r: TaskFocus) => void; refresh: () => void; unavailable: boolean
}
const links: Record<string, string> = { benchmark: "benchmark", install: "tools", download: "models", reading_retry: "research",
  improvement: "improve", workflow: "cycle", reproduction: "eval", begin: "runs", merge: "runs" }
const row = "flex w-full min-w-0 items-center gap-2 rounded-md px-2 py-2 text-left focus-ring enabled:hover:bg-ghost-hover"
const title = "px-2 pt-3 pb-1 text-xs font-medium text-muted-foreground"

export function TaskCenter({ projects, tasks, runs, jump, refresh, unavailable }: Props) {
  const [open, show] = useState(false)
  const [run, setRun] = useState<string>()
  const { prefs } = usePreferences()
  const notified = useRef(new Set<string>())
  const project = projects[0]?.folder
  const active = tasks.filter(t => !ended(t.state))
  const recent = tasks.filter(t => ended(t.state) && t.kind !== "count" && t.kind !== "ask").slice(0, 6)
  const visible = [...active, ...recent]
  const ids = [...new Set(visible.flatMap(t => t.kind === "team" && typeof t.about.team === "string" ? [t.about.team] : []))].slice(0,128)
  const {data, problem, reload} = useCall<Member[]>(project && ids.length ? "team_activity" : null, { project, ids },
    active.some(t => t.kind === "team") ? 1500 : undefined)
  const rows = data ?? []
  const approvals = rows.filter(r => r.approval)
  const training = runs.filter(r => going(r.state))
  const count = active.length + training.length
  const now = useClock(open && approvals.length > 0)
  useEffect(() => {
    if (!data) return
    const pending = new Set(data.flatMap(m => m.approval ? [m.approval] : []))
    // The conversation already shows the decision. Notify only for background work.
    const visible = new Set(Array.from(document.querySelectorAll<HTMLElement>("[data-command-actions]"))
      .filter(node => node.getClientRects().length).map(node => node.dataset.commandActions))
    const fresh = [...pending].filter(id => !notified.current.has(id) && !visible.has(id))
    notified.current = pending
    if (open || ![...pending].some(id => !visible.has(id))) toast.dismiss("team-command")
    if (!open && fresh.length && prefs.taskNotifications && prefs.notificationBanners) {
      toast.warning(fresh.length === 1 ? "A command needs approval" : fresh.length + " commands need approval", {
        id: "team-command",
        description: "Review the command in Agent team.",
        action: { label: "Open tasks", onClick: () => show(true) },
      })
    }
  }, [data, open, prefs.taskNotifications, prefs.notificationBanners])
  function taskRow(t: Task) {
    const target = rows.find(r => r.id === t.about.team && r.worker === t.about.worker)
    const review = target?.approval && !ended(t.state)
    const projectName = projects.find(p => p.folder === target?.project)?.name
    const command = review && target?.expiresAtMs && Math.max(0, Math.ceil((target.expiresAtMs - now) / 1000))
    const status = ended(t.state) ? t.state : target?.phase ?? (t.kind === "team" ? "Working" : t.reason)
    const progress = !review && !ended(t.state) ? amount(t) : null
    const body = <>
      {review ? <CircleAlert className="size-4 shrink-0 text-warning"/> :
        <span className={cn("mx-1 size-1.5 shrink-0 rounded-full bg-muted-foreground", !ended(t.state) && "bg-action",
          t.state === "failed" && "bg-destructive")}/>}
      <span className="grid min-w-0 flex-1">
        <span className="flex items-baseline justify-between gap-2">
          <span className="truncate font-medium first-letter:uppercase">{target ? [target.role, projectName].filter(Boolean).join(" · ") : t.kind.replaceAll("_"," ")}</span>
          {t.startedAt && <span className="shrink-0 text-xs text-muted-foreground">{ago(t.startedAt)}</span>}
        </span>
        <span className={cn("flex gap-1 text-xs text-muted-foreground", review && "text-warning")}>
          <span className="truncate first-letter:uppercase" title={status}>{status}</span>
          {typeof command === "number" && <span className="shrink-0">· {command ? elapsed(command) + " left" : "Checking expiry"}</span>}
          {progress && <span className="max-w-full truncate tabular-nums shrink-0" title={progress}>· {progress}</span>}
        </span>
      </span>
      {(target || links[t.kind] || t.kind === "project_run") && <ChevronRight className="size-3.5 shrink-0"/>}
    </>
    if (t.kind === "project_run") return <button type="button" className={row} key={t.id}
      onClick={() => { show(false); setRun(t.id) }}>{body}</button>
    return target ? <button type="button" className={row} key={t.id} onClick={() => { show(false); jump(target) }}>{body}</button>
      : links[t.kind] ? <a href={at(links[t.kind])} key={t.id} className={row} onClick={() => show(false)}>{body}</a>
        : <div key={t.id} className={row}>{body}</div>
  }
  const needsReview = (t: Task) => approvals.some(r => r.id === t.about.team && r.worker === t.about.worker)
  const waiting = active.filter(needsReview)
  const running = active.filter(t => !needsReview(t))
  const summary = waiting.length ? waiting.length + " awaiting approval" : count ? count + " active" : ""
  return <>
  {run && <ProjectRunDialog id={run} close={() => { setRun(undefined); refresh() }}/>}
  <Popover.Root open={open} onOpenChange={show}>
    <ToolbarStatus icon={ListTodo} label="Task center" count={waiting.length || count} warning={waiting.length > 0}
      description={summary || undefined} />
    <Popover.Portal>
      <Popover.Content align="end" sideOffset={6} collisionPadding={8} aria-label="Background tasks"
        className={cn(menuPanel, "z-50 max-h-[min(32rem,var(--radix-popover-content-available-height))] w-96 max-w-[calc(100vw-1rem)] overflow-auto p-2 text-xm")}>
        <div className="flex items-center justify-between border-b px-2 pb-2">
          <strong className="font-medium">Task center · {count} active</strong>
          <Button size="icon-xs" aria-label="Refresh task center" variant="ghost" onClick={() => {refresh(); reload()}}><RefreshCw/></Button>
        </div>
        {(problem || unavailable) && <p role="status" className="p-2 text-xs text-warning">Some status updates are unavailable. Refresh to retry.</p>}
        {waiting.length > 0 && <div><h3 className={cn(title,"text-warning")}>Needs your approval</h3>{waiting.map(taskRow)}</div>}
        {(running.length > 0 || training.length > 0) && <h3 className={title}>In progress</h3>}
        {training.map(r => {
          const steps = amount({ done: r.step, total: r.totalSteps, unit: "steps" }) ?? (r.step != null ? "Step " + r.step : null)
          return <a className={row} key={r.run} href={at("runs", r.run)} onClick={() => show(false)}>
            <Clock3 className="size-4 shrink-0" />
            <span className="grid min-w-0 flex-1">
              <span className="truncate font-medium" title={r.run}>{r.run}</span>
              <span className="text-xs text-muted-foreground tabular-nums first-letter:uppercase">
                {r.state === "running" ? "Training" : r.state}{steps && " · " + steps}
              </span>
            </span>
            <ChevronRight className="size-3.5 shrink-0" />
          </a>
        })}
        {running.map(taskRow)}
        {!count && !unavailable && <p className="px-2 py-4 text-muted-foreground">No active tasks.</p>}
        {recent.length > 0 && <><h3 className={title}>Recent</h3>{recent.map(taskRow)}</>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
  </>
}
