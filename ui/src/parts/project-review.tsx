import { useEffect, useState, useSyncExternalStore } from "react"
import { Bot, Check, Circle, LoaderCircle } from "lucide-react"
import { Problem, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { SectionHeader } from "@/components/ui/page-header"
import type { ProjectNode, ProjectOverview } from "@/lib/project-overview"
import { advance, clock, named, quiet, sections, steps, type Answer, type Running } from "@/lib/project-review"
import { cn } from "@/lib/utils"
import { count, moment } from "@/lib/words"
import { Approval } from "@/parts/agent-approval"
import { useAgentChoice } from "@/parts/agent-switcher"
import { StopResponse } from "@/parts/home-progress"
import { HomeReplyText } from "@/parts/home-reply-text"
import { ProblemNote } from "@/parts/state"
import { PlanWithTeam } from "@/parts/team-launch"

// File numbers belong to the scan that was sent, so each review keeps its own report after a rescan.
type Done = { answer: Answer; by: string; report: ProjectOverview }
type Entry = { running?: Running; asked?: ProjectOverview; done?: Done; problem?: Problem; stopped?: boolean }

// A review can take longer than somebody stays on this page. It lives in the open window and is never written to disk.
const entries = new Map<string, Entry>()
const listeners = new Set<() => void>()
const none: Entry = {}
function update(key: string, change: (entry: Entry) => Entry) {
  entries.set(key, change(entries.get(key) ?? none))
  listeners.forEach(tell => tell())
}
function subscribe(tell: () => void) {
  listeners.add(tell)
  return () => { listeners.delete(tell) }
}

const icons = { done: Check, active: LoaderCircle, next: Circle }

/** What one scan covered, for the page header and the first step. */
export const coverage = (report: ProjectOverview) =>
  [count(report.scanned, "file") + " inspected", ...report.languages, ...report.stack ?? []]

function shared({ source, modules, scanned, stack }: ProjectOverview, component?: ProjectNode) {
  if (source.kind === "service") return "One service sample"
  const imports = modules?.reduce((n, m) => n + m.references.length, 0) ?? 0
  return [component && component.id !== "source" && component.label, count(scanned, "file"), count(imports, "import") + " between them", ...stack ?? []].filter(Boolean).join(" · ")
}

function Progress({ run, report, component, stop }: { run: Running; report: ProjectOverview; component?: ProjectNode; stop: () => void }) {
  const [now, tick] = useState(Date.now)
  useEffect(() => {
    const timer = setInterval(() => tick(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  const silent = quiet(run, now)
  const shown = steps(run, Math.max(now, run.heard))
  shown[0].note = shared(report, component)
  const current = shown.find(s => s.state === "active")
  return <div className="grid min-w-0 gap-3">
    <p role="status" className="sr-only">{run.stopping ? "Stopping" : current?.title}</p>
    <ol aria-label="Review progress" className="ml-2 min-w-0">
      {shown.map((step, i) => {
        const Icon = icons[step.state]
        const active = step.state === "active"
        return <li key={step.key} data-state={step.state} className="relative pb-3.5 pl-5 last:pb-0">
          {i < shown.length - 1 && <span aria-hidden className="absolute top-5 bottom-0 -left-px border-l" />}
          <Icon aria-hidden className={cn("absolute top-0.5 -left-2 size-4", active ? "text-action-ink motion-safe:animate-spin" : "text-muted-foreground")} />
          <div className="flex min-w-0 items-baseline justify-between gap-3">
            <span className={cn("min-w-0", active && "font-medium", step.state === "next" && "text-muted-foreground")}>{step.title}</span>
            {step.seconds != null && <span className="shrink-0 text-xs text-muted-foreground tabular-nums">{clock(step.seconds)}</span>}
          </div>
          {step.note && <p className="text-muted-foreground tabular-nums">{step.note}</p>}
          {step.text && <div dir="auto" aria-busy={active || undefined} data-streaming={active || undefined} className="mt-1 max-w-[78ch]">
            <HomeReplyText text={named(step.text, report.modules)} streaming /></div>}
        </li>
      })}
    </ol>
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t pt-3">
      <p className="min-w-0 flex-1 basis-60 text-muted-foreground">{run.stopping ? "Stopping…"
        : silent != null ? `No update for ${clock(silent)}. The agent may still be working. You can keep waiting or stop.`
        : "You can leave this page. The review stays here until you close Yoomi."}</p>
      <StopResponse id={run.id} stopping={run.stopping} stopped={stop} />
    </div>
  </div>
}

function Result({ done: { answer, by, report }, current }: { done: Done; current: string }) {
  const { modules, source, scannedAt } = report
  return <div className="grid min-w-0 gap-4 [overflow-wrap:anywhere]">
    {sections.map(({ key, title }) => <div key={key}>
      <h3 className="font-medium">{title}</h3>
      <div dir="auto" className="mt-1 max-w-[78ch]"><HomeReplyText text={named(answer[key], modules)} /></div>
    </div>)}
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      {source.kind === "local" && <PlanWithTeam intent={{ root: source.path, area: report.areas[0] ?? "agent",
        goal: named(answer.experiment + "\n\nVerify the result\n" + answer.verification, modules, true) }} />}
      <span className="text-xs text-muted-foreground tabular-nums">{by}{scannedAt !== current && " · Scan of " + moment(scannedAt)}</span>
    </div>
  </div>
}

/** One approved summary, the work on it as it happens, and what came out. */
export function AgentReview({ report, component }: { report: ProjectOverview; component?: ProjectNode }) {
  const { project, source, modules } = report
  const key = [project, component?.id].join("\n")
  const { running, asked, done, problem, stopped } = useSyncExternalStore(subscribe, () => entries.get(key) ?? none)
  const [open, show] = useState(false)
  const reviewing = !running && (open || !!component && !done)
  const preview = useCall<{ stamp: string; message: string }>(reviewing ? "project_review_preview" : null, { project, component: component?.id })
  const { ask } = useAgentChoice()

  async function send(agent: Parameters<Parameters<typeof Approval>[0]["send"]>[0], name: string) {
    if (!preview.data || entries.get(key)?.running) return
    const { stamp, message } = preview.data
    const id = crypto.randomUUID(), since = Date.now()
    const mine = (change: (run: Running) => Running) => update(key, entry =>
      entry.running?.id === id ? { ...entry, running: change(entry.running) } : entry)
    update(key, entry => ({ done: entry.done, asked: report, running: { id, agent: name, since, heard: since, text: {} } }))
    show(false)
    try {
      const value = await ask<Answer>("review_project", { project, stamp, preview: message, approved: true, component: component?.id, request_id: id },
        agent, frame => mine(run => run.stopping ? run : advance(run, frame, Date.now())))
      update(key, () => ({ done: { answer: value, report, by: name + " · " + clock(Math.round((Date.now() - since) / 1000)) } }))
    } catch (error) {
      const failure = error instanceof Problem ? error : new Problem(String(error), "tool_failed", null, null)
      update(key, entry => ({ done: entry.done, ...(failure.code === "cancelled" ? { stopped: true } : { problem: failure }) }))
      show(true)
    }
  }

  return <section aria-label={component ? undefined : "Agent review"} className={component ? "grid min-w-0 gap-3" : "grid min-w-0 gap-3 border-t pt-5"}>
    {!component && <SectionHeader title="Agent review" description="Your agent reads a summary of the scan, names what to look at first and suggests one experiment with a way to verify it."
      actions={!open && !running && <Button variant="secondary" size="sm" onClick={() => show(true)}><Bot />{done ? "Review again" : "Review summary"}</Button>} />}
    {running && <Progress run={running} report={asked ?? report} component={component} stop={() => update(key, entry => entry.running ? { ...entry, running: { ...entry.running, stopping: true } } : entry)} />}
    {stopped && !running && <p role="status" className="text-muted-foreground">Review stopped. Your provider may still charge for the work so far.</p>}
    {reviewing && <>
      <p className="text-muted-foreground">Only the text below goes to your agent. Numbers replace file names, and Yoomi puts the names back in the answer on this device.</p>
      {source.kind !== "service" && modules && !report.stack && <p className="text-muted-foreground">Rescan first to add frameworks, file lengths and the entry point to this summary.</p>}
      {preview.data && <pre className="max-h-56 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{preview.data.message}</pre>}
      <Approval label="Project review" action="Ask for an experiment" description="Send this summary to"
        ready={!!preview.data} busy={false} send={(agent, name) => void send(agent, name)} />
      <ProblemNote problem={preview.problem} />
    </>}
    {!running && <ProblemNote problem={problem ?? null} />}
    {reviewing && !component && <Button className="justify-self-start" variant="ghost" size="sm"
      onClick={() => { show(false); update(key, entry => ({ done: entry.done })) }}>Cancel</Button>}
    {done && !running && <Result done={done} current={report.scannedAt} />}
    {component && done && !reviewing && !running && <Button className="justify-self-start" variant="secondary" size="sm" onClick={() => show(true)}><Bot />Review again</Button>}
  </section>
}
