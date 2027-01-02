import { reports, reportRoute } from "@/lib/tool-reports"
import { useEffect, useId, useLayoutEffect, useRef, useState } from "react"
import {
  ArrowLeft, ArrowRight, BookOpen, Bot, ChartNoAxesCombined, Check, ClipboardCheck, Clock3, CodeXml,
  Database, FileText, FlaskConical, Gauge, GitCompareArrows, HardDrive, House, Layers, ListChecks,
  MessageSquare, Package, Plug, Radio, Route, Rows3, Search, Server, SlidersHorizontal, Target, Upload, Activity, Workflow, X, type LucideIcon,
} from "lucide-react"
import { useCall, type Run } from "@/api"
import { completeOnTab } from "@/lib/completion"
import { Button } from "@/components/ui/button"
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { stages, cycleLink } from "@/parts/cycle"
import { usePreferences } from "@/parts/preferences"
import type { QuestionSummary } from "@/parts/research-questions"
import { taskOutcome, type TraceSummary } from "@/parts/trace"
import { codeRoute, type Workspace } from "@/parts/workspaces"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Destination = { title: string; href: string; icon: LucideIcon; detail: string }
type Entry = Pick<Destination, "title" | "href"> & { returnHref?: string }
type Experiment = { title: string; id: string; subtitle: string; archived: boolean; pinned: boolean }
type Context = { project: string | null; workspace: Workspace; runs: Run[]; subject?: string }
const groups = ["All", "Pages", "Cases", "Experiments", "Runs", "Questions"] as const
const outcomes = { pass: "Passed", fail: "Failed", unknown: "Unverified" }
type Group = typeof groups[number]

function pages({ project, workspace, subject }: Context, windows: boolean) {
  const entries: Destination[] = []
  function add(title: string, icon: LucideIcon, detail: string, ...path: string[]) {
    entries.push({ title, icon, detail, href: at(...path) })
  }
  add("Post-training home", Layers, "Fine-tune models and inspect training logs", "home", "training")
  add("Inference", Gauge, project ? "Compare versions · Server benchmark results" : "Benchmark servers and compare results", "inference")
  add("Experiments", FlaskConical, "Continue experiments across workspaces", "experiments")
  add("Set a goal", Target, "Goal-based experiment", "experiments", "goal")
  add("Compare two files", GitCompareArrows, "Compare versions · Agent or inference JSONL", "experiments", "versions")
  add("Import project", Upload, "Local folder, GitHub, SSH or running service", "overview", "import")
  add("Project overview", Workflow, "Architecture and analysis", "overview")
  add("Explore an SFT example", Activity, "Post-training · Offline", "watch", "example", "sft")
  add("Explore an inference example", Gauge, "Inference · Offline", "benchmark", "example")
  add("Runs", Rows3, "Post-training", "runs")
  if (windows) add("Prepare data", FileText, "Post-training", "prepare")
  else {
    if (project) add("New run", Layers, "Post-training", "new")
    add("Plan runs", Route, "Post-training", "improve")
  }
  add("Compare runs", GitCompareArrows, "Post-training · Practice answers", "training-compare")
  add("Training examples", Database, "Post-training", "examples")
  add("Watch", Activity, "Post-training · Logs", "watch")
  add("Compare files", GitCompareArrows, "Evaluations", "compare")
  add("Inference flow", Workflow, "Tokens, prefill, decode, KV cache and GPU memory", "inference", "flow")
  add("Live monitor", Activity, "Inference · Engine metrics and GPU profiling", "inference", "live")
  if (!windows) {
    add("Inference benchmark", Gauge, "Inference · Model servers", "benchmark")
    add("Optimize inference", SlidersHorizontal, "Inference · Benchmark", "benchmark", "optimize")
  }
  add("Import inference results", Upload, project ? "Inference" : "Compare versions", "baseline", "inference")
  add("Agent home", House, "Agent", "home", "agent")
  if (!windows) {
    add("Agent team", Bot, "Run Codex and Claude Code in parallel", "team")
    const code = {
      agent: ["Agent", "Edit files"], inference: ["Inference", "CUDA, Triton and model serving"],
      training: ["Post-training", "Training scripts, recipes and rewards"],
    }
    for (const key of Object.keys(code) as Workspace[]) {
      const [name, description] = code[key]
      add(workspace === key ? "Code" : name + " code", CodeXml, name + " · " + description, ...codeRoute(key))
    }
  }
  add("Monitor", ChartNoAxesCombined, "Agent · Traces", "eval")
  add("Research", BookOpen, "Reading and evidence", "research")
  for (const stage of stages) {
    if (stage.id === "repeat" && workspace === "training") continue
    const focus = stage.id === "repeat" ? undefined : subject
    entries.push({ title: stage.title, icon: stage.icon, detail: focus?.startsWith("run:") ? "Post-training" : "Agent", href: cycleLink(stage.id, focus) })
  }
  add("Connect an agent", Plug, "Agent", "connect")
  add("Import agent results", ListChecks, project ? "Agent" : "Compare versions", "baseline")
  add("Import a trace", Upload, "Agent", "import")
  add("Live trace", Radio, "Agent", "live")
  add("Regression", ClipboardCheck, project ? "Compare versions · Agent results" : "Agent", "regression")
  add("Tools", Package, "Resources", "tools")
  for (const report of reports) entries.push({ title: report.title, icon: Activity, detail: (report.id === "nsight" ? "GPU profiling · " : "Tools · ") + report.formats, href: reportRoute(report, workspace) })
  if (!windows) {
    add("Agents", Bot, "Resources · Model servers", "agents")
    add("Models", HardDrive, "Resources", "models")
    add("Computers", Server, "Resources", "computers")
  }
  return entries
}

function Finder({ context, recent, open }: { context: Context; recent: Entry[]; open: (href: string) => void }) {
  const { project, runs } = context
  const [query, setQuery] = useState("")
  const [group, setGroup] = useState<Group>("All")
  const [highlight, setHighlight] = useState("")
  const input = useRef<HTMLInputElement>(null)
  const current = useRef<HTMLButtonElement>(null)
  const list = useId()
  const words = query.toLowerCase().trim().split(/\s+/).filter(Boolean)
  const include = (key: Group) => group === key || group === "All" && words.length > 0
  // Only ask the local service for record lists while looking for records. Never send search text.
  const traces = useCall<TraceSummary[]>(include("Cases") && project ? "traces" : null, { project })
  const experiments = useCall<Experiment[]>(include("Experiments") && project ? "project_experiments" : null, { project })
  const questions = useCall<QuestionSummary[]>(include("Questions") ? "research_questions" : null, {})
  const windows = useNativeWindows()
  const items: Destination[] = []
  function add(rows: Destination[]) {
    const matching = rows.filter(r => {
      const full = (r.title + " " + r.detail).toLowerCase()
      return words.every(word => full.includes(word))
    })
    const first = query.trim().toLowerCase()
    if (first) matching.sort((a, b) => Number(b.title.toLowerCase().startsWith(first)) - Number(a.title.toLowerCase().startsWith(first)))
    items.push(...matching.slice(0, group === "All" ? 36 : 100))
  }
  if (group === "All" && !words.length) add(recent.map(entry => ({ ...entry, icon: Clock3, detail: "Recent" })))
  if (group === "All" || group === "Pages") add(pages(context, windows).filter(p => !items.some(row => row.href === p.href)))
  if (include("Cases")) add((traces.data ?? []).map(t => ({
    title: t.name + " · " + t.version, href: at("eval", t.id), icon: ChartNoAxesCombined, detail: "Case · " + outcomes[taskOutcome(t)]
  })))
  if (include("Experiments")) add((experiments.data ?? []).map(e => ({
    title: e.title, href: at("experiments", "all", e.id), icon: FlaskConical,
    detail: (e.archived ? "Archived" : e.pinned ? "Pinned" : "Experiment") + " · " + e.subtitle
  })))
  if (include("Runs")) add([...runs].reverse().map(run => ({
    title: run.run, href: at("runs", run.run), icon: Layers, detail: [run.method?.toUpperCase(), run.state].filter(Boolean).join(" · ")
  })))
  if (include("Questions")) add((questions.data ?? []).map(q => ({
    title: q.topic, href: at("research", "question", q.id), icon: MessageSquare, detail: "Research question"
  })))
  const loading = project && (include("Cases") && !traces.data && !traces.problem || include("Experiments") && !experiments.data && !experiments.problem)
    || include("Questions") && !questions.data && !questions.problem
  const failed = traces.problem || experiments.problem || questions.problem
  const index = Math.max(0, items.findIndex(row => row.href === highlight))
  const active = items[index]
  useLayoutEffect(() => { current.current?.scrollIntoView({ block: "nearest" }) }, [active?.href, group, query])
  return <>
    <DialogTitle className="sr-only">Quick open</DialogTitle>
    <DialogDescription className="sr-only">Search pages, project records and saved research questions on this computer.</DialogDescription>
    <div className="flex items-center gap-3 px-4 py-3">
      <Search className="size-4 shrink-0 text-muted-foreground" />
      <input ref={input} autoFocus autoComplete="off" spellCheck={false} aria-label="Search Yoomi" role="combobox"
        aria-autocomplete="list" aria-controls={list} aria-expanded aria-activedescendant={active ? list + index : undefined}
        className="h-7 min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground"
        placeholder="Search pages, cases, experiments…" value={query} onChange={e => { setHighlight(""); setQuery(e.target.value) }}
        onKeyDown={e => {
          if (e.nativeEvent.isComposing || !active) return
          if (e.key === "Tab") completeOnTab(e, active.title)
          else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault()
            setHighlight(items[(index + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].href)
          } else if (e.key === "Enter") { e.preventDefault(); open(active.href) }
        }} />
      <DialogClose asChild>
        <Button variant="ghost" size="icon-sm" aria-label="Close quick open">
          <X className="sm:hidden" /><kbd className="hidden rounded border px-1.5 py-0.5 text-xs text-muted-foreground sm:inline">Esc</kbd>
        </Button>
      </DialogClose>
    </div>
    <div className="flex flex-wrap gap-1 border-b px-3 pb-2">
      {groups.map(key => <Button key={key} variant="ghost" size="xs" aria-pressed={group === key}
        onClick={() => { setHighlight(""); setGroup(key); input.current?.focus() }}>{key}</Button>)}
    </div>
    <div role="listbox" id={list} aria-label="Destinations" className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-1.5">
      {items.map((item, i) => <button id={list + i} key={item.href + item.title} role="option" type="button" tabIndex={-1}
        ref={index === i ? current : undefined} aria-selected={index === i}
        onMouseMove={() => setHighlight(item.href)} onClick={() => open(item.href)}
        className="flex w-full items-center gap-2.5 rounded-md px-2.5 py-2.5 text-left text-xm aria-selected:bg-(--selection-tint)">
        <item.icon className="size-4 shrink-0 text-muted-foreground" />
        <span className="min-w-0 flex-1 truncate" title={item.title}>{item.title}</span>
        <span className="max-w-[42%] truncate text-xs text-muted-foreground">{item.detail}</span>
        {i === index && <ArrowRight className="size-3.5 shrink-0 text-muted-foreground" />}
      </button>)}
    </div>
    {!active && <p role="status" className="px-4 py-8 text-center text-xm text-muted-foreground">{loading ? "Searching…" :
      !project && ["Cases", "Runs", "Experiments"].includes(group) ? "Open a project to search these records." : "No matches. Try fewer words."}</p>}
    <div className="flex items-center justify-between gap-2 border-t bg-muted/30 px-4 py-2 text-xs text-muted-foreground">
      <span>{failed ? "Some local results are unavailable." : "↑ ↓ Navigate · Tab to fill · Enter to open"}</span>
      <span className="flex items-center gap-1"><Check className="size-3.5" />Local search</span>
    </div>
  </>
}

// A small, per-project trail. No search terms, history, filenames or titles go into browser storage.
export function QuickOpen({ context, entry }: { context: Context; entry: Entry }) {
  const { prefs } = usePreferences()
  const [show, setShow] = useState(false)
  const [trail, setTrail] = useState({ pages: [entry], cursor: 0 })
  const { pages, cursor } = trail
  const previous = pages[cursor - 1], next = pages[cursor + 1]
  const shortcut = /Mac/.test(navigator.platform) ? "⌘ K" : "Ctrl K"
  useLayoutEffect(() => {
    if (pages[cursor].href === entry.href) {
      // Restore the last open panel on Back without adding a history item for every toggle.
      if (pages[cursor].returnHref !== entry.returnHref) {
        setTrail({ pages: pages.map((item, i) => i === cursor ? entry : item), cursor })
      }
      return
    }
    const updated = [...pages.slice(0, cursor + 1), entry].slice(-40)
    setTrail({ pages: updated, cursor: updated.length - 1 })
    setShow(false)
  }, [entry.href, entry.returnHref])
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (event.defaultPrevented || event.repeat || event.isComposing || event.altKey || event.shiftKey || !(event.metaKey || event.ctrlKey) ||
        event.key.toLowerCase() !== "k" || document.querySelector('[role="dialog"],[role="alertdialog"],[role="menu"],[role="listbox"]')) return
      event.preventDefault()
      setShow(true)
    }
    window.addEventListener("keydown", shortcut)
    return () => window.removeEventListener("keydown", shortcut)
  }, [])
  const recent = prefs.showRecent ? [...new Map(pages.slice(0, cursor).reverse().filter(r => r.href !== entry.href).map(r => [r.href, r])).values()].slice(0, 4) : []
  function visit(index: number) {
    if (!pages[index]) return
    setTrail({ pages, cursor: index })
    location.hash = pages[index].returnHref ?? pages[index].href
  }
  return <>
    <div className="hidden items-center gap-0.5 sm:flex">
      <Button size="icon-sm" variant="ghost" aria-label="Go back" title={previous ? "Back to " + previous.title : "Back"} disabled={!previous} onClick={() => visit(cursor - 1)}><ArrowLeft /></Button>
      <Button size="icon-sm" variant="ghost" aria-label="Go forward" title={next ? "Forward to " + next.title : "Forward"} disabled={!next} onClick={() => visit(cursor + 1)}><ArrowRight /></Button>
    </div>
    <Dialog open={show} onOpenChange={setShow}>
      <Button variant="ghost" size="sm" aria-label="Quick open" title={"Quick open (" + shortcut + ")"} onClick={() => setShow(true)}
        className="h-7 gap-2 px-1.5 max-[360px]:hidden text-muted-foreground hover:text-foreground lg:border lg:px-2">
        <Search /><span className="hidden text-xs lg:inline">Quick open</span><kbd className="hidden text-xs lg:inline">{shortcut}</kbd>
      </Button>
      <DialogContent showCloseButton={false} className="top-[12dvh] flex max-h-[76dvh] translate-y-0 flex-col gap-0 overflow-hidden p-0 sm:max-w-xl">
        {show && <Finder context={context} recent={recent} open={href => { setShow(false); location.hash = href }} />}
      </DialogContent>
    </Dialog>
  </>
}
