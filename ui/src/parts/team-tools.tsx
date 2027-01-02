import { useLayoutEffect, useRef, useState } from "react"
import { Check, ChevronDown, ChevronRight, CircleAlert, Clock3, FileText, FolderSearch, Network, CodeXml, GitCompareArrows, LoaderCircle, Search, SquareTerminal } from "lucide-react"
import { call, useCall, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import type { OpenTeamFile, TeamDiff, ToolEvent } from "@/lib/team"
import { elapsed, secondsSince } from "@/lib/team-activity"
import { cn } from "@/lib/utils"
import { ProblemNote } from "./state"
import { PairEvidence } from "./team-verification"
import { useClock } from "./team-activity"
import { type TaskProps } from "./team-common"

const tools = {
  list_files: { label: "Browse files", icon: FolderSearch },
  find_symbol: { label: "Find symbol", icon: CodeXml },
  dependencies: { label: "Trace imports", icon: Network },
  search: { label: "Search", icon: Search },
  read_file: { label: "Read file", icon: FileText },
  run_command: { label: "Run command", icon: SquareTerminal },
  compare_versions: { label: "Compare versions", icon: GitCompareArrows },
}

function seconds(value: number) {
  return value < .01 ? "<0.01s" : value.toFixed(2) + "s"
}

export function ToolOutput({ text, live, truncated }: { text: string; live: boolean; truncated?: boolean }) {
  const output = useRef<HTMLPreElement>(null)
  const follow = useRef(true)
  useLayoutEffect(() => {
    const node = output.current
    if (node && live && follow.current) node.scrollTop = node.scrollHeight
  }, [text, live])
  return <div className="min-w-0 rounded-md bg-muted/60">
    <div className="flex items-center gap-1.5 px-2 py-1 text-xs text-muted-foreground">
      <span className="mr-auto">{live ? "Live output" : "Output"} · Local only{truncated && " · Showing tail"}</span>
      {!!text && <CopyButton label="Copy tool output" value={text} size="icon-xs"/>}
    </div>
    <pre ref={output} tabIndex={0} aria-label="Tool output" aria-live="off" dir="ltr"
      className="max-h-44 overflow-auto px-2 pb-2 text-xs leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]"
      onScroll={e => {
        const node = e.currentTarget
        follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 24
      }}>{text || (live ? "Waiting for output…" : "No output")}</pre>
  </div>
}

type EntryProps = { tool: ToolEvent; task: TaskProps; disconnected: boolean }

function Approval({ tool, task, disconnected }: EntryProps) {
  const { project, team, worker, refresh } = task
  const action = useAction()
  const compare = tool.name === "compare_versions"
  const params = { project, id: team.id, worker: worker.id }
  const now = useClock(!disconnected)
  const remaining = Math.max(0, Math.ceil(((tool.expiresAtMs ?? 0) - now) / 1000))
  const locked = disconnected || !remaining || worker.state !== "running"

  const { data: patch, problem, reload } = useCall<TeamDiff>(locked ? null : "team_diff", params)
  const stale = !!patch && patch.stamp !== tool.diffStamp
  const blocked = locked || !patch || stale || action.going
  function decide(choice: "approve_tool" | "allow_task_check" | "decline_tool") {
    void action.run(async () => {
      try {
        await call("team_control", { ...params, action: choice, approved: choice !== "decline_tool", stamp: tool.stamp })
      } finally {
        refresh()
      }
    })
  }
  return <div className="grid min-w-0 grid-cols-1 gap-2">
    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-muted-foreground">
      <span className="min-w-0 max-w-full truncate" title={team.root}>{team.root.split("/").pop()} · {team.head.slice(0, 8)}</span>
      {patch?.diff && !stale && <details className="min-w-0 max-w-full">
        <summary className="cursor-pointer focus-ring">Review patch · {patch.files.length} {patch.files.length === 1 ? "file" : "files"}</summary>
        <pre tabIndex={0} className="mt-2 max-h-52 overflow-auto rounded-md bg-muted p-3 text-xs">{patch.diff}</pre>
      </details>}
    </div>
    <p>{compare ? "Checks both versions." : "Temporary checkout."} File and network access. Output stays local.</p>
    {stale && <p role="alert">The patch changed. Decline this request and check the files.</p>}
    <ProblemNote problem={problem ?? action.problem}/>
    <div data-command-actions={tool.id} className="flex min-w-0 flex-wrap items-center justify-end gap-x-1 gap-y-1.5 sm:gap-2">
      <span aria-live="off" className="mr-auto text-muted-foreground tabular-nums max-sm:basis-full">
        {disconnected ? "Reconnecting…" : remaining ? elapsed(remaining) + " left" : "Approval expired"}
      </span>
      {problem && <Button size="sm" variant="outline" onClick={reload}>Retry</Button>}
      <Button size="sm" variant="ghost" disabled={locked || action.going} onClick={() => decide("decline_tool")}>Decline</Button>
      <Button size="sm" variant="outline" disabled={blocked} onClick={() => decide("allow_task_check")}
        title="Repeat this exact command on the same patch for this worker. Reset in task details.">Allow for task</Button>
      <Button size="sm" disabled={blocked} onClick={() => decide("approve_tool")}>{compare ? "Run both once" : "Run once"}</Button>
    </div>
  </div>
}

function status(tool: ToolEvent, now: number, disconnected: boolean) {
  if (tool.endedAt) return tool.result
  if (disconnected) return "Last known state"
  if (tool.state === "pending") return "Needs approval"
  if (tool.state === "declined") return "Declined"
  if (tool.state === "approved" || !tool.stage) return "Preparing checkout"
  const duration = secondsSince(tool.startedAt, now)
  return (tool.name === "compare_versions" ? "Checking " + tool.stage : "Running") + (duration == null ? "" : " · " + elapsed(duration))
}

export function ToolCall({ tool, task, disconnected, openFile }: EntryProps & { openFile: OpenTeamFile }) {
  const { label, icon: Icon } = tools[tool.name]
  const [expanded, toggle] = useState<boolean>()
  const pending = tool.state === "pending"
  const active = !tool.endedAt
  const now = useClock(active && !disconnected)
  const command = tool.name === "run_command" || tool.name === "compare_versions"
  const failed = tool.state === "failed" || tool.evidence?.verdict === "regression"
  const stale = command && !!tool.startedAt && !!tool.endedAt && tool.diffStamp !== task.worker.patchStamp
  const uncertain = tool.evidence?.verdict === "inconclusive"
  const duration = tool.endedAt && secondsSince(tool.at, tool.endedAt)
  const open = pending || (expanded ?? (active || (failed && !command)))
  const Chevron = open ? ChevronDown : ChevronRight
  const State = pending ? Clock3 : active ? LoaderCircle : tool.state === "done" && !failed && !stale && !uncertain ? Check : CircleAlert
  const run = tool.runs?.candidate
  const base = tool.runs?.baseline
  return <section data-tool={tool.id} aria-label={label + " tool"} className={cn("min-w-0 text-xs", pending && "rounded-lg border border-warning/40 p-3")}>
    <button type="button" aria-expanded={open} aria-label={label + " details"} disabled={pending}
      className="flex w-full flex-wrap items-center gap-x-2 gap-y-1 rounded-sm py-1 text-left focus-ring enabled:hover:text-action-ink"
      onClick={() => toggle(!open)}>
      {!pending && <Chevron className="size-3.5 shrink-0 text-muted-foreground"/>}
      <Icon className="size-4 shrink-0 text-muted-foreground"/>
      <span className="shrink-0 font-medium">{label}</span>
      {(!command || !open) && <code className="min-w-16 flex-1 truncate text-muted-foreground" title={tool.argument}>{tool.argument}</code>}
      <span className={cn("ml-auto flex min-w-0 items-center gap-1.5 text-muted-foreground tabular-nums",
        failed && "text-destructive", pending && "text-warning", active && !pending && "text-action-ink")} title={new Date(tool.at).toLocaleString("en-US")}>
        <State className={cn("size-3.5 shrink-0", active && !pending && !disconnected && "motion-safe:animate-spin",
          tool.state === "done" && !failed && !stale && !uncertain && "text-success")}/>
        {status(tool, now, disconnected)}{run && !base && " · " + seconds(run.seconds)}
        {!command && typeof duration === "number" && (duration ? " · " + elapsed(duration) : " · <1s")}
      </span>
    </button>
    {stale && <p className="mt-1 ml-6 text-warning">Earlier version · This check does not cover the current patch.</p>}
    {!open && !command && tool.text && <p className="mt-0.5 ml-6 truncate text-muted-foreground" title={tool.text}>{tool.text}</p>}
    {tool.evidence && !open && !stale && tool.evidence.verdict !== "matched" &&
      <p className="ml-6 text-warning">{tool.evidence.verdict === "regression" ? "Regression detected" : "Inconclusive check"}</p>}
    {open && <div className={cn("mt-1.5 grid min-w-0 grid-cols-1 gap-2", !pending && "ml-2 border-l pl-4")}>
      {command && tool.text.length > 180 ? <details>
        <summary className="cursor-pointer text-muted-foreground focus-ring">Agent explanation</summary>
        <p className="max-h-32 overflow-auto whitespace-pre-wrap">{tool.text}</p>
      </details> : <p className="max-h-32 overflow-auto leading-relaxed whitespace-pre-wrap text-muted-foreground">{tool.text}</p>}
      {tool.name === "read_file" && <button type="button" className="w-fit max-w-full text-left font-mono text-action-ink focus-ring hover:underline"
        disabled={disconnected} onClick={() => openFile(tool.argument)}>Open {tool.argument}</button>}
      {!!tool.hits?.length && <ul className="grid gap-1 font-mono">
        {tool.hits.map(({ path, line, snippet }) => <li key={path + ":" + line}>
          <button type="button" className="rounded-sm text-left text-action-ink focus-ring hover:underline"
            disabled={disconnected} onClick={() => openFile(path, { line, snippet, query: tool.argument })}>{path}:{line}</button>
          <code className="ml-2 whitespace-pre-wrap">{snippet}</code>
        </li>)}
      </ul>}
      {!!tool.links?.length && <ul className="grid gap-1">
        {tool.links.map((link,i) => <li key={i}>
          <button type="button" disabled={disconnected} className="rounded-sm text-left focus-ring hover:underline"
            onClick={() => openFile(link.path, link.line ? {line: link.line, snippet: link.relation, query: link.relation} : undefined)}>
            {link.relation} · <code className="text-action-ink">{link.path}{link.line && ":" + link.line}</code>
          </button>
        </li>)}
      </ul>}
      {command && <pre dir="ltr" tabIndex={0} className="overflow-auto rounded-md bg-muted/60 px-2 py-1.5 leading-relaxed whitespace-break-spaces">{tool.argument}</pre>}
      {pending && <Approval tool={tool} task={task} disconnected={disconnected}/>}
      {base && run && <div className="flex flex-wrap gap-x-4 gap-y-1 tabular-nums">
        <span>Baseline · Exit {base.code} · {seconds(base.seconds)}</span>
        <span>Candidate · Exit {run.code} · {seconds(run.seconds)}</span>
      </div>}
      {tool.evidence && <PairEvidence pair={tool.evidence}/>}
      {tool.startedAt && <p className="text-muted-foreground">Base {task.team.head.slice(0,8)} · Patch {tool.diffStamp?.slice(0,8)}</p>}
      {tool.output != null && <ToolOutput text={tool.output} live={active && !disconnected} truncated={tool.truncated}/>}
      {tool.pruned && <p className="text-muted-foreground">Only recent tool results keep their previews.</p>}
      {command && tool.endedAt && <p className="text-muted-foreground">
        {tool.startedAt ? tool.reused ? "Allowed by task" : tool.remembered ? "Allowed for task" : "Approved" : tool.state === "declined" ? "Declined" : "Requested"} · {new Date(tool.decidedAt ?? tool.at).toLocaleTimeString("en-US")}
        {" · "}Ended {new Date(tool.endedAt).toLocaleTimeString("en-US")}
      </p>}
    </div>}
  </section>
}
