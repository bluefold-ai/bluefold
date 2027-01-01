import { createRef, type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { Braces, FileCode2, GitBranch, HardDrive, PanelRightClose, RotateCw, Server, X } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select"
import { basename } from "@/lib/project-insights"
import type { ProjectModule, ProjectOverview } from "@/lib/project-overview"
import { cn } from "@/lib/utils"
import { CodeSource, type SourcePosition } from "@/parts/code-source"
import { ProblemNote } from "@/parts/state"

export type SourceReport = Pick<ProjectOverview, "source" | "project" | "revision" | "modules" | "name"> & { watchRoot?: boolean }
export type Location = { path: string; line?: number }
type Tab = Location & { position: RefObject<SourcePosition | null> }
export const metadata = (file: ProjectModule) => file.components.some(c => c.kind === "data" || c.label === "Training logs")
type FileReply = { content: string } | { restore: { destination: string; operation: string; stamp: string } }

// Keep only locations here. File contents belong to the active reader and never enter the project report.
export function useProjectReader() {
  const [tabs, setTabs] = useState<Tab[]>([])
  const [selected, select] = useState<string>()
  const [visible, display] = useState(false)
  const [size, resize] = useState(45)
  const opener = useRef<HTMLElement | null>(null)
  const current = tabs.find(t => t.path === selected)
  function activate(path: string) {
    if (!visible && document.activeElement instanceof HTMLElement) opener.current = document.activeElement
    select(path)
    display(true)
  }
  function open({ path, line }: Location) {
    activate(path)
    if (!line && tabs.some(t => t.path === path)) return
    const next = { path, line, position: createRef<SourcePosition>() }
    setTabs(old => old.some(t => t.path === path)
      ? old.map(t => t.path === path ? next : t) : [...old.slice(-7), next])
  }
  const hide = useCallback(() => {
    display(false)
    const returnTo = opener.current
    requestAnimationFrame(() => returnTo?.focus({ preventScroll: true }))
  }, [])
  function close(path: string) {
    const rest = tabs.filter(t => t.path !== path)
    setTabs(rest)
    if (path === selected) select(rest[Math.min(rest.length - 1, tabs.findIndex(t => t.path === path))]?.path)
    if (!rest.length) hide()
  }
  useEffect(() => {
    if (!visible) return
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing ||
        document.querySelector('[role="dialog"], [role="alertdialog"], [role="listbox"], [role="menu"]')) return
      event.preventDefault()
      hide()
    }
    window.addEventListener("keydown", escape)
    return () => window.removeEventListener("keydown", escape)
  }, [visible, hide])
  function reset() {
    setTabs([])
    select(undefined)
    display(false)
    opener.current = null
  }
  return { tabs, current, visible, size, resize, open, activate, hide, close, reset }
}

type Reader = ReturnType<typeof useProjectReader>

function SourceFile({ report, location }: { report: SourceReport; location: Tab }) {
  const { project, revision, source } = report
  const { path, line } = location
  const args = { project, path, revision }
  const watch = report.watchRoot && source.kind === "local"
  const { data, problem, reload } = useCall<FileReply>(watch ? "code_file" : "project_file",
    watch && source.kind === "local" ? { root: source.path, path } : args)
  const [loaded, setLoaded] = useState<FileReply>()
  const action = useAction()
  const reply = loaded ?? data
  const local = source.kind === "local"
  const Origin = local ? HardDrive : source.kind === "ssh" ? Server : GitBranch
  const origin = local ? "On disk" : (source.kind === "ssh" ? source.computer : "GitHub") + " · " + revision.slice(0, 10)
  return <>
    {problem ? <ProblemNote problem={problem} className="m-3">
      <Button size="sm" variant="outline" onClick={reload}>Try again</Button>
    </ProblemNote> : !reply ? <p className="p-3 text-muted-foreground" role="status">Opening source…</p>
    : "restore" in reply ? <div className="grid min-h-0 content-start gap-3 overflow-y-auto p-4 text-xm">
      <h3 className="font-medium">Reload source for this snapshot</h3>
      <p className="break-all font-mono text-xs">{reply.restore.destination}</p>
      <p className="text-muted-foreground">{reply.restore.operation}</p>
      <p>Yoomi will check that the downloaded files match this scan.</p>
      <ProblemNote problem={action.problem} />
      <Button size="sm" className="justify-self-start" loading={action.going} disabled={action.going}
        onClick={() => void action.run(async () => {
          setLoaded(await call<FileReply>("project_file", { ...args, approved: true, stamp: reply.restore.stamp }))
        })}>Approve and load source</Button>
    </div> : reply.content ? <CodeSource path={path} content={reply.content} line={line} position={location.position} defaultWrap />
    : <p className="p-3 text-muted-foreground">This file is empty.</p>}
    <div className="mt-auto flex min-w-0 shrink-0 items-center gap-2 border-t px-3 py-1.5 text-xs text-muted-foreground">
      <Origin className="size-3.5 shrink-0" />
      <span className="truncate" title={local ? "Current local file. Rescan if the code has changed." : revision}>{origin}</span>
      {local && <Button aria-label="Reload source" title="Reload source from disk" variant="ghost" size="icon-xs" onClick={reload}><RotateCw /></Button>}
      <span className="ml-auto shrink-0">Read-only</span>
      {line && reply && "content" in reply && <span className="shrink-0 border-l pl-2 tabular-nums">Line {line}</span>}
    </div>
  </>
}

export function ProjectReader({ report, reader }: { report: SourceReport; reader: Reader }) {
  const { tabs, open, activate, current, close, hide } = reader
  const panel = useRef<HTMLElement>(null)
  const bar = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const row = bar.current
    const active = row?.querySelector<HTMLElement>('[aria-pressed="true"]')
    if (row && active) {
      const left = active.getBoundingClientRect().left - row.getBoundingClientRect().left
      if (left < 0 || left + active.offsetWidth + 25 > row.clientWidth) row.scrollLeft += left - 8
    }
    const pane = panel.current
    if (pane && pane.getBoundingClientRect().top > window.innerHeight * .5) pane.scrollIntoView({ block: "nearest" })
  }, [current])
  if (!current) return null
  const outline = report.modules?.find(m => m.path === current.path)?.events
    .filter(e => e.kind === "class" || e.kind === "function").sort((a, b) => a.line - b.line) ?? []
  return <section ref={panel} aria-label="Source reader" className="project-reader flex min-h-0 min-w-0 flex-col overflow-hidden rounded-(--radius-panel) border bg-background">
    <div className="flex shrink-0 items-stretch border-b bg-muted/35">
      <div ref={bar} className="flex min-w-0 flex-1 overflow-x-auto [scrollbar-width:thin]" role="group" aria-label="Open files">
        {tabs.map(t => <div key={t.path} className={cn("flex shrink-0 items-center gap-1 border-r border-b-2 pr-1",
          current === t ? "border-b-action-ink bg-background" : "border-b-transparent text-muted-foreground hover:bg-control-hover")}>
          <button type="button" className="flex h-9 max-w-48 items-center gap-1.5 pl-2.5 text-xm focus-ring-inset"
            title={t.path} aria-label={t.path} aria-pressed={current === t} onClick={() => activate(t.path)}>
            <FileCode2 className="size-3.5 shrink-0" /><span className="truncate">{basename(t.path)}</span>
          </button>
          <Button size="icon-xs" variant="ghost" aria-label={"Close " + t.path} title="Close file" onClick={() => close(t.path)}><X /></Button>
        </div>)}
      </div>
      <Button size="icon-sm" variant="ghost" className="mx-1 self-center" aria-label="Hide source reader" title="Hide source reader (Esc)"
        onClick={hide}><PanelRightClose /></Button>
    </div>
    <div className="flex min-w-0 shrink-0 items-center border-b px-1 py-0.5">
      <Select value={current.path} onValueChange={path => open({ path })}>
        <SelectTrigger size="sm" aria-label="Choose project file" className="min-w-0 flex-1 border-transparent bg-transparent px-2 shadow-none">
          <span className="truncate font-mono text-xs text-muted-foreground" title={current.path}>{current.path}</span>
        </SelectTrigger>
        <SelectContent position="popper" className="max-w-[min(36rem,85vw)]">
          {report.modules?.filter(m => !metadata(m)).map(m =>
            <SelectItem key={m.path} value={m.path} className="font-mono text-xs">{m.path}</SelectItem>)}
        </SelectContent>
      </Select>
      {outline.length > 0 && <Select value="" onValueChange={index => open({ path: current.path, line: outline[Number(index)].line })}>
        <SelectTrigger size="sm" aria-label="Jump to symbol" title="Jump to symbol" className="shrink-0 gap-1 border-transparent bg-transparent px-2 shadow-none">
          <Braces className="size-3.5" /><span className="text-xs">Outline</span>
        </SelectTrigger>
        <SelectContent position="popper" align="end" className="max-w-[min(30rem,85vw)]">
          {outline.map((e, i) => <SelectItem key={i} textValue={e.label} value={String(i)} className="font-mono text-xs">
            {e.label} · L{e.line}
          </SelectItem>)}
        </SelectContent>
      </Select>}
    </div>
    <SourceFile key={current.path} report={report} location={current} />
  </section>
}
