import { type CSSProperties, useMemo, useRef, useState } from "react"
import { ArrowLeft, ArrowRight, Bot, CodeXml, FileCode2, GitBranch, PanelRightOpen, Search } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { fileNode, inspectNode, modes, stepSummary, type Evidence, type Mode } from "@/lib/project-insights"
import { mapNotes } from "@/lib/project-map-notes"
import type { ProjectModule, ProjectNode, ProjectOverview } from "@/lib/project-overview"
import { count } from "@/lib/words"
import { useCodeLaunch } from "@/parts/code-launch"
import { CodeDivider } from "@/parts/code-divider"
import { ProjectMap } from "@/parts/project-map"
import { metadata, ProjectReader, useProjectReader, type Location } from "@/parts/project-reader"
import { useNativeWindows } from "@/platform"

type Open = (location: Location) => void
type Analysis = ReturnType<typeof inspectNode>
const kindTitle = { flow: "Workflow", setting: "Configuration", tool: "Tools", call: "Calls", function: "Functions", class: "Classes", import: "Imports" }
const actionLink = "inline-flex max-w-full min-w-0 items-center gap-1 rounded-sm text-left text-action-ink focus-ring hover:underline"

function Citation({ location, open, brief, active }: { location: Location; open: Open; brief?: boolean; active?: Location }) {
  const { path, line } = location
  const ref = path + (line ? ":" + line : "")
  const selected = active?.path === path && active.line === line
  return <button type="button" className={actionLink + (selected ? " bg-action-ink/15 ring-2 ring-action-ink/15" : "")}
    aria-current={selected ? "location" : undefined} aria-label={ref} title={"Read " + ref + " in split view"} onClick={() => open(location)}>
    <span className="truncate font-mono text-xs">{brief ? "L" + line : ref}</span>
    {!brief && <FileCode2 className="size-3.5 shrink-0" />}
  </button>
}

function Details({ events, open, jump, analysis }: {
  events: Evidence[]; open: Open; analysis: Analysis
  jump: (mode: Mode, event: Evidence) => void
}) {
  const [query, setQuery] = useState("")
  const [limit, setLimit] = useState(18)
  const matches = query.trim() ? events.filter(e => [e.path, e.label, e.detail, e.value, e.fromName, e.toName, e.component, e.condition]
    .some(s => s?.toLowerCase().includes(query.trim().toLowerCase()))) : events
  return <>
    {events.length > 18 && <div className="relative">
      <Search className="pointer-events-none absolute top-2 left-2 size-3.5 text-muted-foreground" />
      <Input size="sm" className="pl-7" type="search" aria-label="Find evidence" placeholder="Find a symbol, setting or file"
        value={query} onChange={e => { setQuery(e.target.value); setLimit(18) }} />
    </div>}
    {!matches.length && query && <p className="text-muted-foreground">No matching evidence.</p>}
    {matches.slice(0, limit).map((e, i) => {
      const type = e.kind === "setting" ? "setting" : e.kind === "flow" ? "flow" : "call"
      const canFocus = analysis.views[type] && [...analysis.views[type]!.evidence.values()].some(list => list.includes(e))
      const title = e.fromName && e.toName ? e.fromName + " → " + e.toName : e.label
      return <div key={i} className="grid min-w-0 gap-1 border-t pt-2.5">
        {(!i || e.kind !== matches[i - 1].kind) && <h4 className="mb-1 text-xs font-medium text-muted-foreground">{kindTitle[e.kind]}</h4>}
        <div className="flex min-w-0 items-start justify-between gap-2">
          {canFocus ? <button className={actionLink + " font-medium"} onClick={() => jump(type, e)} title={"Show on " + modes[type].toLowerCase() + " map"}>
            <span>{title}</span><GitBranch className="size-3.5 shrink-0" /></button> : <span className="font-medium">{title}</span>}
          {e.value && <span className="shrink-0 font-medium tabular-nums">{e.value}</span>}
        </div>
        {e.condition && <div className="flex flex-wrap items-center gap-2">
          <span>{e.condition}</span>
          {e.conditionLine && <Citation location={{ path: e.path, line: e.conditionLine }} open={open} />}
        </div>}
        <p className="text-muted-foreground">{e.detail}</p>
        <div className="flex min-w-0"><Citation location={e} open={open} /></div>
      </div>
    })}
    {matches.length > limit && <Button variant="outline" size="sm" onClick={() => setLimit(limit + 24)}>
      Show more · {matches.length - limit} remaining</Button>}
  </>
}

function Files({ analysis, node, choose, open }: {
  analysis: Analysis; node: ProjectNode; choose: (file: ProjectModule) => void; open: Open
}) {
  const [query, setQuery] = useState("")
  const files = analysis.files.filter(f => f.path.toLowerCase().includes(query.trim().toLowerCase()))
  return <>
    {analysis.files.length > 6 && <Input aria-label="Find a file" type="search" size="sm" placeholder="Filter files" value={query} onChange={e => setQuery(e.target.value)} />}
    {files.map(f => {
      const match = f.components.find(c => c.label === node.label && c.kind === node.kind)
      const readable = !metadata(f)
      return <div key={f.path} className="flex min-w-0 items-start gap-2 border-t pt-2.5">
        <button type="button" className="grid min-w-0 flex-1 gap-1 text-left focus-ring hover:text-action-ink"
          aria-label={f.path} title={readable ? "Read in split view" : "Inspect file metadata"}
          onClick={() => readable ? open(f) : choose(f)}>
          <span className="font-mono text-xs">{f.path}</span>
          <span className="text-xs text-muted-foreground">{[match ? match.relation + " " + node.label : f.language, f.entry && "Entry point",
            f.recipe && "Training recipe", f.events.length > 0 && count(f.events.length, "observation")].filter(Boolean).join(" · ")}</span>
        </button>
        {readable && <Button variant="ghost" size="icon-xs" title="Inspect file analysis" aria-label={"Inspect " + f.path}
          onClick={() => choose(f)}><ArrowRight /></Button>}
      </div>
    })}
    {!files.length && <p className="text-muted-foreground">No matching files.</p>}
  </>
}

function Facts({ facts }: { facts: ProjectNode["facts"] }) {
  return facts.length ? <dl className="grid gap-1.5 border-t pt-2.5">
    {facts.map(f => <div key={f.label} className="flex justify-between gap-3">
      <dt className="text-muted-foreground">{f.label}</dt><dd className="max-w-[58%] text-right font-medium tabular-nums">{f.value}</dd>
    </div>)}
  </dl> : null
}

type Props = { report: ProjectOverview; node: ProjectNode; select: (id: string) => void; review: (node: ProjectNode) => void }
export function ProjectInspector({ report, node, select, review }: Props) {
  const [wide, setWide] = useState(false)
  const [expanded, expand] = useState(new Set<string>())
  const [detailed, setDetailed] = useState(true)
  const [mode, setMode] = useState<Mode>("overview")
  const [symbol, setSymbol] = useState<string>()
  const [tab, chooseTab] = useState("analysis")
  const reader = useProjectReader()
  const show = reader.open
  const workspace = useRef<HTMLDivElement>(null)
  const [extra, setExtra] = useState<ProjectModule>()
  const frame = useRef<HTMLDivElement>(null)
  const inspector = useRef<HTMLElement>(null)
  const edit = useCodeLaunch()
  const windows = useNativeWindows()
  const { source, modules } = report
  const live = source.kind === "service"
  const subject = useMemo(() => extra ? fileNode(extra) : node, [extra, node])
  const analysis = useMemo(() => inspectNode(report, subject), [report, subject])
  const graph = analysis.views[mode]
  const notes = useMemo(() => mapNotes(report, graph, mode), [report, graph, mode])
  const current = graph?.nodes.find(n => n.id === symbol)
    ?? graph?.nodes.find(n => mode === "flow" && n.detail === "Function") ?? graph?.nodes[0] ?? subject
  const links = graph?.edges.filter(e => e.target === current.id || e.source === current.id) ?? analysis.links
  const views = Object.keys(analysis.views) as Mode[]
  const selected = graph?.evidence.get(current.id)
  const related = analysis.related
  const events = selected ?? analysis.events
  const localFile = subject.kind === "source" && subject.id !== "source" ? analysis.files[0] : undefined
  const onMap = new Set(report.nodes.filter(n => n.kind === "source" && n.id !== "source").flatMap(n => n.files))
  const others = graph || !localFile ? [] : modules?.filter(m => extra || !onMap.has(m.path)) ?? []
  const parents = others.filter(m => m.references.includes(localFile!.path))
  const children = others.filter(m => localFile!.references.includes(m.path))
  const reset = () => { if (graph) expand(new Set()); setSymbol(undefined); setMode("overview"); chooseTab("analysis") }
  const focus = (id: string, inPlace = false) => {
    if (graph) { setSymbol(id); chooseTab("analysis") }
    else { reset(); setExtra(undefined); select(id) }
    if (!inPlace && !wide && frame.current && frame.current.clientWidth < 880) inspector.current?.scrollIntoView({ block: "start" })
  }
  function pick(id: string, inPlace = false) {
    const next = (graph ?? report).nodes.find(n => n.id === id)
    const path = next?.files[0]
    const file = path && modules?.find(m => m.path === path)
    const reading = !inPlace && file && !metadata(file) && (graph ? next?.detail === "Configuration"
      : next?.kind === "source" && next.id !== "source")
    focus(id, inPlace || !!reading || reader.visible)
    if (reading) show(file)
    else if (reader.visible && !inPlace && graph) {
      const entries = graph.evidence.get(id)
      const at = entries?.find(e => e.label === next?.label && !e.fromName && e.kind !== "import") ?? entries?.[0]
      if (at) show(at)
    } else if (reader.visible && !inPlace && !wide) reader.hide()
  }
  function chooseFile(file: ProjectModule) {
    const visible = report.nodes.find(n => n.kind === "source" && n.id !== "source" && n.files[0] === file.path)
    reset()
    setExtra(visible ? undefined : file)
    if (visible) select(visible.id)
  }
  function jump(next: Mode, event?: Evidence) {
    const view = analysis.views[next]
    const target = view?.nodes.find(n => n.label === (event?.toName ?? event?.label) && view.evidence.get(n.id)?.includes(event!))
      ?? view?.nodes.find(n => event && view.evidence.get(n.id)?.includes(event))
    if (mode !== next) expand(new Set())
    setSymbol(target?.id)
    setMode(next)
    chooseTab("analysis")
    if (!wide && frame.current && frame.current.getBoundingClientRect().top < 0) frame.current.scrollIntoView({ block: "start" })
  }
  const inner = graph || extra
  const summary = selected ? stepSummary(current, selected, mode) : analysis.summary
  const connections = (graph?.nodes ?? report.nodes)
  const allFiles = analysis.files.length
  const primary = current.files[0]
  function drill(id: string, view: Mode) {
    select(id)
    setExtra(undefined)
    setSymbol(undefined)
    expand(new Set())
    setMode(view)
    chooseTab("analysis")
  }
  const header = <SectionHeader title={inner ? "Inside " + subject.label : "Architecture"}
      description={graph ? (mode === "flow" ? "Dashed arrows mark conditional branches. Line numbers point to their declarations." :
        mode === "call" ? "Static calls within each file. Select a symbol to inspect its callers and targets." :
        "Each setting links to its declaration. Compare values across files.") :
        live ? "One runtime sample. Select the engine or a device to inspect its measurements."
          : "Select a file or line number to read its source beside the map."}
      actions={<>
        {!reader.visible && reader.current && <Button variant="ghost" size="sm" onClick={() => reader.activate(reader.current!.path)}>
          <PanelRightOpen />Source ({reader.tabs.length})</Button>}
        {!!views.length && <SegmentedControl aria-label="Architecture view" value={mode} onValueChange={v => jump(v as Mode)}>
          {(["overview" as const, ...views]).map(v => <SegmentedControlItem key={v} value={v}>{modes[v]}</SegmentedControlItem>)}
        </SegmentedControl>}
      </>} />
  const map = <div className="grid min-w-0 gap-2">
    <ProjectMap key={mode + (graph ? subject.id : "")} nodes={graph?.nodes ?? report.nodes}
      edges={graph?.edges ?? report.edges} selected={graph ? current.id : node.id} onSelect={pick}
      mode={mode} notes={notes} drill={drill} wide={wide} setWide={setWide} detailed={detailed} setDetailed={setDetailed}
      expanded={expanded} expand={expand} reading={reader.visible}
      citation={(e, id) => <Citation location={e} brief active={reader.visible ? reader.current : undefined}
        open={location => { focus(id, true); show(location) }} />} />
    {graph?.limited && <p className="text-xs text-muted-foreground">Showing the first 22 nodes or 36 links. Select an individual file to narrow the map.</p>}
  </div>
  const split = <div ref={workspace} className="project-split" data-reading={reader.visible}
    style={{ "--reader-width": reader.size + "%" } as CSSProperties}>
    {map}
    {reader.visible && <>
      <div className="project-reader-divider">
        <CodeDivider container={workspace} label="Source reader width" size={reader.size} initial={45} move={reader.resize} min={32} max={65} />
      </div>
      <ProjectReader reader={reader} report={report} />
    </>}
  </div>
  return <div ref={frame} className="project-inspector grid min-w-0 gap-3">
    {!wide && header}
    {!live && !modules && <p role="status" className="rounded-md bg-muted p-3">This report predates detailed analysis. Rescan to see calls, settings and line numbers.</p>}
    {wide && <Dialog open onOpenChange={setWide}>
      <DialogContent showCloseButton={false} onEscapeKeyDown={event => {
        if (!reader.visible) return
        event.preventDefault()
        if (!document.activeElement?.hasAttribute("data-source-search")) reader.hide()
      }} className="project-map-wide gap-3 p-3 sm:max-w-[calc(100%-2rem)]">
        <DialogTitle className="sr-only">Expanded architecture map</DialogTitle>
        <DialogDescription className="sr-only">Press Escape to restore the inspector.</DialogDescription>
        {header}{split}
      </DialogContent>
    </Dialog>}
    <div className="project-workspace grid min-w-0 grid-cols-1 items-start gap-3" data-reading={reader.visible}>
      {!wide && split}
      <section ref={inspector} aria-label="Component details" className="flex min-w-0 flex-col overflow-hidden rounded-(--radius-panel) border [overflow-wrap:anywhere] @min-[880px]:h-[calc(var(--map-height)+80px)]">
        <div className="grid gap-2.5 border-b p-3">
          <button className={actionLink + " text-xs @min-[880px]:hidden!"} onClick={() => frame.current?.scrollIntoView({ block: "start" })}>
            <ArrowLeft className="size-3.5" />View map</button>
          {inner && <button className={actionLink + " text-xs"} onClick={() => { if (!graph) setExtra(undefined); reset() }}>
            <ArrowLeft className="size-3.5" />Back to {graph ? subject.label : node.label}</button>}
          <div className="flex items-center justify-between gap-2">
            <div aria-live="polite" className="min-w-0">
              <p className="text-xs text-muted-foreground">{current.detail}</p>
              <h3 className="truncate text-base font-semibold" title={current.label}>{current.label}</h3>
            </div>
            {!windows && !inner && (live || report.scanned > 0) &&
              <Button size="sm" variant="ghost" onClick={() => review(node)}><Bot />Ask agent</Button>}
          </div>
          <SegmentedControl aria-label="Component details view" value={tab} onValueChange={chooseTab} className="w-full">
            <SegmentedControlItem className="flex-1" value="analysis">Analysis</SegmentedControlItem>
            <SegmentedControlItem className="flex-1" value="links">Links {links.length + parents.length + children.length}</SegmentedControlItem>
            {!graph && allFiles > 0 && !localFile && <SegmentedControlItem className="flex-1" value="files">Files {allFiles}</SegmentedControlItem>}
          </SegmentedControl>
        </div>
        <div key={current.id + tab} className="grid min-h-0 max-h-[32rem] min-w-0 flex-1 content-start gap-3 overflow-y-auto p-3">
          {tab === "files" ? <Files analysis={analysis} node={subject} choose={chooseFile} open={show} />
          : tab === "links" ? <>
            {links.map((link, i) => {
              const from = link.target === current.id
              const other = connections.find(n => n.id === (from ? link.source : link.target))!
              return <button key={i} className="flex items-center gap-2 text-left focus-ring hover:text-action-ink" onClick={() => pick(other.id)}>
                {from ? <ArrowLeft className="size-4 shrink-0" /> : <ArrowRight className="size-4 shrink-0" />}
                <span>{from ? other.label : current.label} <span className="text-muted-foreground">{link.label}</span> {from ? current.label : other.label}</span>
              </button>
            })}
            {!!localFile && [...parents, ...children].map((file, i) =>
              <button key={i} className={actionLink} onClick={() => metadata(file) ? chooseFile(file) : show(file)}>
                {i < parents.length ? "Used by " : "References "}{file.path}</button>)}
            {!links.length && !(localFile && (parents.length || children.length)) && <p>No direct links in this view.</p>}
          </> : <>
            {(live || modules) && summary && <p>{summary}</p>}
            {graph && <p className="text-xs text-muted-foreground">{count(links.filter(e => e.target === current.id).length, "incoming link")} · {count(links.filter(e => e.source === current.id).length, "outgoing link")}</p>}
            {analysis.files.some(f => f.partial) && <p className="text-xs text-muted-foreground">Some evidence was omitted to keep this scan bounded.</p>}
            {(!events.length || live) && <Facts facts={current.facts} />}
            {localFile && !graph && <div className="grid min-w-0 gap-1">
              {metadata(localFile) ? <span className="font-mono text-xs">{localFile.path}</span> : <Citation location={localFile} open={show} />}
              {localFile.components.length > 0 && <span className="text-muted-foreground">{localFile.components.map(c => c.label).join(" · ")}</span>}
            </div>}
            {!graph && analysis.check && <p className="border-l-2 border-action-ink pl-2 text-muted-foreground">{analysis.check}</p>}
            {events.length > 0 && <Details events={events} open={show} analysis={analysis} jump={jump} />}
            {events.length > 0 && <Facts facts={current.facts} />}
            {!graph && !!related.length && <p className="text-xs text-muted-foreground">Calls inside a registered step can belong to other libraries.</p>}
            {!graph && !localFile && !events.length && allFiles > 0 && <Files analysis={analysis} node={node} choose={chooseFile} open={show} />}
            {!modules && current.files.map(path => <span key={path} className="font-mono text-xs">{path}</span>)}
          </>}
        </div>
        {source.kind === "local" && !windows && <div className="flex flex-wrap items-center justify-between gap-1 border-t p-2">
          <Button variant="ghost" size="sm" onClick={() => edit({ source: source.path, previewFile: current.files.length === 1 &&
            subject.kind !== "data" && !analysis.files.find(f => f.path === primary && metadata(f)) ? primary : undefined })}><CodeXml />Open in Code</Button>
        </div>}
      </section>
    </div>
  </div>
}
