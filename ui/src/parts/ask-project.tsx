import { useEffect, useRef, useState } from "react"
import { BookOpen, FileCode2, LockKeyhole, MessageCircleQuestion, Search } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import type { SourceRow, WorkerSpec } from "@/lib/team"
import { cn } from "@/lib/utils"
import { provider, selectStyle } from "./team-common"
import { HomeReplyText } from "./home-reply-text"
import { ProblemNote } from "./state"
import { useClock } from "./team-activity"
import { elapsed } from "@/lib/team-activity"

type Ref = { path: string; line: number }
type Preview = { root: string; question: string; evidence: SourceRow[]; sources: Record<string, string>; stamp: string
  files: string[]; account: string; partial: boolean }
type Answer = { answer: string; references: Ref[] }
type Props = { project: string; root: string; dismiss?: () => void; initial?: string; compact?: boolean; agent?: WorkerSpec["agent"] }

function Code({ source, at }: { source: string; at: Ref }) {
  const focused = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    const node = focused.current
    if (node && node.parentElement) node.parentElement.scrollTop = node.offsetTop - node.parentElement.clientHeight / 3
  }, [at, source])
  const lines = source.split(/\r\n?|\n/)
  return <section aria-label="Source snapshot" className="grid min-w-0 content-start gap-2 text-xs">
    <p className="flex min-w-0 items-center gap-1.5">
      <FileCode2 className="size-4 shrink-0"/><code className="truncate">{at.path}:{at.line}</code>
      <span className="ml-auto shrink-0 text-muted-foreground">Read only</span>
    </p>
    <pre tabIndex={0} className="relative max-h-72 min-h-24 overflow-auto rounded-lg border bg-muted/40 py-2 font-mono leading-5">
      {lines.map((text, i) => <span key={i} ref={i + 1 === at.line ? focused : null} className={cn("block w-max min-w-full border-l-2 pr-3",
        i + 1 === at.line ? "border-action bg-selection text-selection-foreground" : "border-transparent")}>
        <span className="mr-4 inline-block w-10 select-none text-right opacity-65">{i + 1}</span>{text}</span>)}
    </pre>
  </section>
}

function LocalEvidence({ preview, pick, active }: { preview: Preview; pick: (r: Ref) => void; active: Ref }) {
  const intro = Object.entries(preview.sources).find(([key]) => /^readme\.md$/i.test(key))?.[1]
    .split(/\r?\n/).find(line => /^[\p{L}\d]/u.test(line.trim()))?.slice(0, 250)
  return <div className="grid min-w-0 content-start gap-1 text-xs">
    {intro && <p className="mb-2 leading-5"><span className="font-medium">README · </span>{intro}</p>}
    {preview.evidence.map((r, i) => <div className="grid min-w-0 gap-0.5" key={r.path}>
      <button type="button" onClick={() => pick(r)} aria-pressed={active.path === r.path}
        className="flex min-w-0 items-center gap-2 rounded-md p-1.5 text-left hover:bg-ghost-hover focus-ring aria-pressed:bg-selection aria-pressed:text-selection-foreground">
        <span className="tabular-nums">{i+1}</span>
        <span className="min-w-0 truncate font-mono">{r.path}</span>
        {r.entry && <span className="ml-auto shrink-0">Entry point</span>}
      </button>
      <div className="ml-6 flex flex-wrap items-center gap-x-2 text-muted-foreground">
        {r.dependencies.map(p => <button key={p} type="button" className="max-w-full truncate text-action-ink focus-ring hover:underline"
          onClick={() => pick({ path: p, line: 1 })}>→ {p}</button>)}
        {[...r.symbols, ...r.calls].slice(0, 6).map((s, n) =>
          <button key={n} type="button" className="max-w-full truncate py-0.5 focus-ring hover:underline"
            onClick={() => pick({path: r.path, line: s.line})}>{s.name} · L{s.line}</button>)}
      </div>
    </div>)}
  </div>
}

export function ProjectQuestion({ project, dismiss }: { project: string; dismiss: () => void }) {
  const linked = useCall<{ source: { kind: string; path: string } } | null>("project_overview", { project })
  if (linked.data === undefined && !linked.problem) return null
  return <AskProject project={project} dismiss={dismiss} root={linked.data?.source.kind === "local" ? linked.data.source.path : ""}/>
}

export function AskProject({ project, root: linked, initial, compact, agent: preferred, dismiss }: Props) {
  const [open, show] = useState(!!dismiss)
  const [path, setPath] = useState(linked)
  const root = dismiss ? path : linked
  const [question, ask] = useState(dismiss ? "What does this project do?" : "")
  const lastDraft = useRef<string>(undefined)
  const [agent, choose] = useState<WorkerSpec["agent"]>(preferred ?? "codex")
  const [preview, setPreview] = useState<Preview>()
  const [selected, select] = useState<string[]>([])
  const [filter, search] = useState("")
  const [answer, setAnswer] = useState<Answer>()
  const [focus, pick] = useState<Ref>()
  const [sent, mark] = useState<number>()
  const action = useAction()
  const now = useClock(open && !!sent && action.going)
  const active = focus ?? preview?.evidence[0]
  const ready = !!preview && JSON.stringify(selected) === JSON.stringify(Object.keys(preview.sources)) && preview.question === question.trim()
  const args = { project, root: root.trim(), agent, question: question.trim() }
  function scan(next: string, files?: string[]) {
    if (!root.trim() || !next.trim()) return
    mark(undefined)
    void action.run(async () => {
      const view = await call<Preview>("project_question_preview", { ...args, question: next.trim(), files })
      setPreview(view)
      select(Object.keys(view.sources))
      pick(undefined)
      setAnswer(undefined)
    })
  }
  function begin() {
    show(true)
    const starter = (initial !== lastDraft.current && initial?.trim()) || question || "What does this project do?"
    if (!action.going && (!preview || starter !== question)) {
      lastDraft.current = initial
      ask(starter)
      setPreview(undefined)
      scan(starter)
    }
  }
  return <>
    {!dismiss && <Button type="button" variant="outline" size="sm" disabled={!root.trim()} title="Ask a read-only question about the original project"
      onClick={begin}><MessageCircleQuestion/>{compact ? "Ask" : "Ask project"}</Button>}
    <Dialog open={open} onOpenChange={next => { show(next); if (!next) dismiss?.() }}>
      <DialogContent className="sm:max-w-4xl">
        <DialogHeader>
          <DialogTitle>Ask project</DialogTitle>
          <DialogDescription>Inspect local files without interrupting any task. Only the question and reviewed files go to the selected agent.</DialogDescription>
        </DialogHeader>
        <div className="grid min-w-0 grid-cols-1 gap-3 text-xm">
          {dismiss && <Input aria-label="Source folder" placeholder="Path to a local source folder" size="sm"
            autoComplete="off" spellCheck={false} value={root} disabled={action.going}
            onChange={e => { setPath(e.target.value); setPreview(undefined); setAnswer(undefined) }}/>}
          <div className="flex flex-wrap items-center gap-2">
            <Textarea aria-label="Project question" className="max-h-32 min-h-12 min-w-40 flex-1 text-xm" value={question} maxLength={4000} disabled={action.going}
              onChange={e => { ask(e.target.value); setAnswer(undefined) }}/>
            <select aria-label="Project assistant" className={cn(selectStyle, "w-auto")} value={agent} disabled={action.going}
              onChange={e => { choose(e.target.value as typeof agent); setPreview(undefined); setAnswer(undefined) }}>
              <option value="codex">Codex</option><option value="claude">Claude Code</option>
            </select>
            <Button type="button" variant="secondary" size="sm" disabled={action.going || !root.trim() || !question.trim()}
              onClick={() => scan(question)}><Search/>Find sources</Button>
          </div>
          <ProblemNote problem={action.problem}/>
          {action.going && <p role="status" className="text-xs text-muted-foreground">{sent ?
            "Waiting for " + provider[agent] + " · " + elapsed(Math.max(0, Math.floor((now - sent) / 1000))) : "Finding entry points, imports and symbols…"}</p>}
          {preview && active && <>
            <details className="grid min-w-0 gap-2 text-xs">
              <summary className="cursor-pointer rounded-sm font-medium focus-ring">
                {selected.length} / 8 files · {preview.partial ? "Partial local scan" : "Local snapshot"} · Review selection
              </summary>
              <p className="my-2 break-all text-muted-foreground">{preview.root} · Current local files, including uncommitted changes · 128 KiB limit</p>
              <Input aria-label="Filter question files" size="sm" value={filter} onChange={e => search(e.target.value)} placeholder="Filter source files"/>
              <div className="mt-1 grid max-h-32 gap-1 overflow-auto">
                {preview.files.filter(p => p.toLowerCase().includes(filter.toLowerCase())).map(path =>
                  <label key={path} className="flex items-center gap-2 py-1">
                    <input type="checkbox" checked={selected.includes(path)} disabled={action.going || !selected.includes(path) && selected.length >= 8}
                      onChange={e => select(e.target.checked ? [...selected, path] : selected.filter(p => p !== path))}/>
                    <code className="break-all">{path}</code>
                  </label>)}
              </div>
            </details>
            {!ready && <Button variant="outline" size="sm" onClick={() => scan(question, selected)}
              disabled={action.going || !selected.length || !question.trim()}>Review selected files</Button>}
            {answer && ready && <div className="grid min-w-0 gap-2 leading-relaxed [overflow-wrap:anywhere]">
              <HomeReplyText text={answer.answer}/>
              <div className="flex flex-wrap gap-2">
                {answer.references.map(ref => <button key={ref.path+":"+ref.line} className="rounded text-xs text-action-ink focus-ring hover:underline"
                  onClick={() => pick(ref)}>{ref.path}:{ref.line}</button>)}
                {!answer.references.length && <p className="text-xs text-warning">No valid line references returned. Check the source below.</p>}
              </div>
            </div>}
            <div className="grid min-w-0 grid-cols-1 gap-4 border-t pt-4 md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
              <div className="grid min-w-0 content-start gap-2">
                <h3 className="flex items-center gap-2 font-medium"><BookOpen className="size-4"/>Source references</h3>
                <LocalEvidence preview={preview} active={active} pick={pick}/>
              </div>
              <Code source={preview.sources[active.path]} at={active}/>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2 border-t pt-3">
              <span className="mr-auto text-xs text-muted-foreground"><LockKeyhole className="mr-1 inline size-3.5"/>Read only · {preview.account} · Usage charges may apply</span>
              <Button size="sm" disabled={action.going || !ready || !!answer} onClick={() => void action.run(async () => {
                mark(Date.now())
                const result = await call<Answer>("ask_project", { ...args, files: selected, stamp: preview.stamp, approved: true })
                setAnswer(result)
                pick(result.references[0])
              })}>Send to {provider[agent]}</Button>
            </div>
          </>}
        </div>
      </DialogContent>
    </Dialog>
  </>
}
