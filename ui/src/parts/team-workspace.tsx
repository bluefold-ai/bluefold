import { useEffect, useRef, useState } from "react"
import { ArrowRight, Check, FolderGit2, Play, RefreshCw, RotateCcw, Square } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import type { SourceMatch, TeamDiff } from "@/lib/team"
import { cn } from "@/lib/utils"
import { CheckSummary, TeamCheck } from "@/parts/goal-check"
import { ProblemNote } from "@/parts/state"
import { matches, Review, type TaskProps, working } from "@/parts/team-common"

function args({ project, team, worker }: TaskProps) {
  return { project, id: team.id, worker: worker.id }
}

type FileData = { text: string; stamp: string }

export function Files(props: TaskProps & { request?: { path: string; match?: SourceMatch } }) {
  const { team, worker, refresh } = props
  const [query, setQuery] = useState("")
  const [path, setPath] = useState(team.files[0] ?? "")
  const [draft, setDraft] = useState<FileData>()
  const list = useCall<string[]>("team_files", args(props))
  const file = useCall<FileData>(path ? "team_file" : null, { ...args(props), path })
  const action = useAction()
  const reference = team.context?.includes(path)
  const locked = reference || working(worker) || !!worker.terminal?.running || worker.applied
  const stale = draft && draft.stamp !== file.data?.stamp
  const { reload: readFile } = file
  const { reload: readList } = list
  const revision = worker.events.length
  useEffect(() => {
    if (!locked || worker.applied) { readFile(); readList() }
  }, [revision, locked, worker.applied, readFile, readList])
  const opened = useRef<typeof props.request>(undefined)
  const editor = useRef<HTMLTextAreaElement>(null)
  const locate = useRef<{ match: SourceMatch; previous?: FileData } | undefined>(undefined)
  const [location, setLocation] = useState("")
  const requested = props.request
  useEffect(() => {
    if (!requested || requested === opened.current || draft) return
    opened.current = requested
    locate.current = requested.match && { match: requested.match, previous: file.data }
    setLocation("")
    setQuery("")
    action.clear()
    if (path === requested.path) readFile()
    else setPath(requested.path)
  }, [requested, draft, path, readFile, file.data, action.clear])
  useEffect(() => {
    const target = locate.current
    const node = editor.current
    if (!target || !node || requested?.path !== path || draft || !file.data || target.previous === file.data) return
    locate.current = undefined
    const { line, query, snippet } = target.match
    // Textareas normalize CRLF. Locate only a match still present on the original line.
    const lines = node.value.split("\n")
    const text = lines[line - 1]
    if (!text?.includes(snippet) || !text.includes(query)) {
      setLocation("The match changed. Showing the current file.")
      return
    }
    const start = lines.slice(0, line - 1).reduce((n, value) => n + value.length + 1, 0) + text.indexOf(query)
    node.focus({ preventScroll: true })
    node.setSelectionRange(start, start + query.length)
    node.scrollTop = (line - 1) * parseFloat(getComputedStyle(node).lineHeight) - node.clientHeight / 2
    setLocation("Line " + line)
  }, [file.data, requested, draft, path])
  const files = list.data ?? []
  const filtered = files.filter(name => matches(name, query))
  const shared = team.files.includes(path)
  const reload = () => { file.reload(); list.reload() }
  const save = () => {
    if (!draft || stale || action.going || locked) return
    void action.run(async () => {
      await call("save_team_file", { ...args(props), path, ...draft, approved: true })
      setDraft(undefined)
      reload()
      refresh()
    })
  }
  return <div className="flex min-h-0 flex-1 flex-col gap-2 p-3">
    <div className="flex items-center gap-1">
      <Input size="sm" aria-label="Find a worktree file" placeholder="Find a worktree file" value={query} suggestions={files}
        disabled={!!draft} onChange={e => setQuery(e.target.value)} />
      <Button variant="ghost" size="icon-sm" aria-label="Refresh files" onClick={reload}><RefreshCw /></Button>
    </div>
    {requested && requested !== opened.current && draft && requested.path !== path &&
      <p role="status" className="text-xs text-warning">Save or discard your edits to open {requested.path}.</p>}
    <ProblemNote problem={list.problem || file.problem || action.problem} className="max-h-32 overflow-auto" />
    <div className="max-h-[19dvh] shrink-0 overflow-auto">
      {filtered.map(name => <button key={name} disabled={!!draft && path !== name} aria-pressed={path === name}
        className="flex w-full items-center gap-2 rounded-md px-2 py-1 text-left font-mono text-xs focus-ring-inset hover:bg-ghost-hover aria-pressed:bg-selection aria-pressed:text-selection-foreground disabled:opacity-50"
        onClick={() => { action.clear(); locate.current = undefined; setLocation(""); setPath(name) }}>
        <span className="truncate" title={name}>{name}</span>
        {worker.changed.includes(name) && <span className="ml-auto text-warning">M</span>}
      </button>)}
      {list.data && !filtered.length && <p className="text-muted-foreground">No matching files</p>}
    </div>
    {path && file.data && <>
      <div className="flex items-center gap-1 border-t pt-2">
        <code title={path} className="mr-auto truncate text-xs">{path}</code>
        {draft && <Button variant="ghost" size="xs" disabled={action.going} onClick={() => { setDraft(undefined); action.clear(); file.reload() }}>Discard edits</Button>}
        <Button variant="outline" size="sm" disabled={!draft || !!stale || locked} loading={action.going} onClick={save}>Save file</Button>
      </div>
      <Textarea ref={editor} aria-label="File contents" className="min-h-20 flex-1 resize-none font-mono leading-5 [field-sizing:fixed] md:text-xs"
        readOnly={locked || action.going || !!stale} wrap="off" spellCheck={false} autoCapitalize="off" autoCorrect="off"
        value={draft?.text ?? file.data.text} onChange={e => {
          const text = e.target.value
          setLocation("")
          setDraft(text === file.data!.text ? undefined : { stamp: file.data!.stamp, text })
        }}
        onKeyDown={e => {
          if (e.key.toLowerCase() === "s" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); save() }
        }} />
      <p className={cn("text-xs text-muted-foreground", stale && "text-warning")}>
        {location && <span>{location} · </span>}
        {stale ? "File changed. Copy your edits before discarding them to reload."
          : reference ? "Read-only reference from commit " + team.head.slice(0, 8) + "."
          : locked ? "Read only while the task is active or applied."
            : draft ? "Unsaved edits. Save to this worktree before leaving the team."
              : shared ? "Shared file. Review its contents before the next request." : "Only saved to this worktree."}
      </p>
    </>}
  </div>
}

function UnifiedDiff({ diff }: { diff: string }) {
  return <pre tabIndex={0} className="min-h-16 flex-1 overflow-auto p-2 font-mono text-xs leading-5">
    {diff.split("\n").map((line, index) => <span key={index} className={cn("block w-max min-w-full px-1",
      /^(\+\+\+ |--- )/.test(line) ? "bg-muted font-semibold" : line.startsWith("+") ? "bg-success/10 text-success"
        : line.startsWith("-") ? "bg-destructive/10 text-destructive" : line.startsWith("@@") && "text-action-ink")}>{line || " "}</span>)}
  </pre>
}

export function Changes(props: TaskProps) {
  const { team, worker, refresh } = props
  const [review, setReview] = useState<{ diff: TeamDiff; undo: boolean }>()
  const { data, problem, reload } = useCall<TeamDiff>("team_diff", args(props))
  const busy = working(worker) || worker.terminal?.running
  const latest = worker.comparisons?.[0]
  const regression = latest?.stamp === data?.stamp && latest?.evidence?.verdict === "regression"
  useEffect(() => { if (!busy) reload() }, [busy, reload])
  return <div className="flex min-h-0 flex-1 flex-col">
    <div className="flex items-center gap-2 border-b px-3 py-2">
      <span className="mr-auto truncate text-xs text-muted-foreground">{team.head.slice(0, 8)} · {worker.applied ? "Applied" : "Worktree"}</span>
      <Button variant="ghost" size="icon-sm" aria-label="Refresh changes" onClick={reload}><RefreshCw /></Button>
      {data && data.files.length > 0 && <Button size="sm" variant={regression && !worker.applied ? "outline" : "default"} disabled={busy} onClick={() => setReview({ diff: data, undo: worker.applied })}>
        {worker.applied ? <><RotateCcw />Undo changes</> : <>Apply changes<ArrowRight /></>}
      </Button>}
    </div>
    <ProblemNote problem={problem} />
    {!!data?.files.length && <CheckSummary worker={worker} stamp={data.stamp} />}
    {data && (data.diff ? <UnifiedDiff diff={data.diff} /> :
      <p className="p-5 text-muted-foreground">{busy ? "Changes will appear when the task finishes." : "No changes in this worktree."}</p>)}
    {review && <Review title={review.undo ? "Undo changes in the project?" : "Apply changes to the project?"}
      description={review.undo ? "Revert this patch in the source folder. The worktree will keep its changes."
        : "Write the reviewed changes to the source folder. Nothing will be committed."}
      danger={!review.undo && regression}
      consent={!review.undo && regression ? "I reviewed the regression and still want to apply this patch." : undefined}
      cancel={() => setReview(undefined)} confirm={review.undo ? "Confirm undo" : "Confirm apply"}
      submit={async () => {
        await call("team_patch", { ...args(props), action: review.undo ? "undo" : "apply", stamp: review.diff.stamp, approved: true })
        setReview(undefined)
        reload()
        refresh()
      }}>
      <code className="break-all">{team.root}</code>
      {!review.undo && <CheckSummary worker={worker} stamp={review.diff.stamp} />}
      <div className="flex max-h-[50dvh] min-w-0 overflow-auto rounded-lg border"><UnifiedDiff diff={review.diff.diff} /></div>
    </Review>}
  </div>
}

export function Terminal(props: TaskProps) {
  const { worker, refresh } = props
  const [command, setCommand] = useState("")
  const [review, setReview] = useState(false)
  const action = useAction()
  const terminal = worker.terminal
  const locked = working(worker) || worker.applied || terminal?.running
  const output = useRef<HTMLPreElement>(null)
  useEffect(() => {
    const node = output.current
    if (node) node.scrollTop = node.scrollHeight
  }, [terminal?.output])
  return <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
    <div className="flex items-center gap-2 text-muted-foreground">
      <FolderGit2 className="size-4 shrink-0" />
      <code className="truncate text-xs" title={worker.tree}>{worker.tree}</code>
      <CopyButton label="Copy worktree path" value={worker.tree} />
    </div>
    {terminal && <div className="flex items-center gap-2">
      {terminal.running ? <><span className="mr-auto">Running…</span>
        <Button variant="ghost" size="sm" loading={action.going} onClick={() => void action.run(async () => {
          await call("team_control", { ...args(props), action: "stop_terminal" })
          refresh()
        })}><Square />Stop command</Button></> :
        <span className={cn("mr-auto inline-flex items-center gap-1", terminal.code === 0 ? "text-success" : "text-warning")}>
          {terminal.code === 0 && <Check className="size-4" />}{terminal.code === null ? "Stopped" : "Exit " + terminal.code}
        </span>}
      <CopyButton label="Copy terminal output" value={terminal.output} />
    </div>}
    <pre ref={output} tabIndex={0} aria-label="Terminal output" className="min-h-28 flex-1 overflow-auto rounded-lg bg-muted/50 p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">
      {terminal ? "$ " + terminal.command + "\n" + terminal.output : "Run checks in this worktree."}
    </pre>
    <ProblemNote problem={action.problem} />
    <form className="flex items-center gap-2" onSubmit={e => {
      e.preventDefault()
      if (command.trim() && !locked) setReview(true)
    }}>
      <Input maxLength={2000} aria-label="Command" className="min-w-0 font-mono md:text-xm" value={command} onChange={e => setCommand(e.target.value)}
        spellCheck={false} autoComplete="off" placeholder="Enter a shell command" />
      <Button type="submit" disabled={locked || !command.trim()}><Play />Run</Button>
    </form>
    <p className="text-xs text-muted-foreground">{locked && !terminal?.running ? "Commands are disabled while the task is active or applied." :
      "Local shell · Non-interactive · 3 min limit. Yoomi keeps output locally and excludes it from agent requests."}</p>
    <div className="min-w-0 shrink-0"><TeamCheck {...props} /></div>
    {review && <Review title="Run a local command?" confirm="Run command" cancel={() => setReview(false)}
      description="This shell is unsandboxed. It runs with your permissions and can change files outside this worktree. Yoomi keeps output locally and excludes it from agent requests."
      submit={async () => {
        await call("team_terminal", { ...args(props), command, approved: true })
        setReview(false)
        setCommand("")
        refresh()
      }}>
      <code className="break-all">{worker.tree}</code>
      <pre className="rounded-lg bg-muted p-3 whitespace-pre-wrap">{command}</pre>
    </Review>}
  </div>
}
