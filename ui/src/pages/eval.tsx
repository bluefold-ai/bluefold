import { lazy, Suspense, useEffect, useState } from "react"
import { ArrowLeft, ChevronRight, Ellipsis, PanelRightOpen } from "lucide-react"
import { call, useAction, useCall, type Project, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Dropzone, DropzoneDescription, DropzoneHeader, DropzoneTitle, DropzoneTrigger } from "@/components/ui/dropzone"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Insights, type Comparison } from "@/parts/insights"
import { ago, count } from "@/lib/words"
import { splitOTLP, type TraceChoice } from "@/lib/otlp-batch"
import { LivePage } from "@/pages/live"
import { RegressionPage } from "@/pages/regression"
import { TracePage } from "@/pages/trace"
import { ExamplesPage, type Handoff } from "@/pages/examples"
import { ProblemNote } from "@/parts/state"
import { changeKinds, elapsed, Overview, sourceName, StatusBadge, taskOutcome, traceSearchFields, type Snapshot, type TraceSummary } from "@/parts/trace"
import { useWorkspaceField } from "@/parts/workspace-memory"
import { CaseReview } from "@/parts/case-review"
import { AgentMap } from "@/parts/agent-map"
import { at, go } from "@/route"

const BaselinePage = lazy(() => import("./baseline"))

type Connection = { project: string | null; ensureProject: () => Promise<string>; onSaved: (id: string) => void }

function ImportPage({ project, ensureProject, onSaved }: Connection) {
  const [log, setLog] = useState<{ text: string; snapshot: Snapshot }>()
  const [choices, setChoices] = useState<TraceChoice[]>()
  const [index, select] = useState("")
  const [name, setName] = useState("")
  const [version, setVersion] = useState("")
  const action = useAction()
  function clear() {
    setLog(undefined)
    setChoices(undefined)
    select("")
    action.clear()
  }
  async function preview(text: string) {
    setLog({ text, snapshot: await call<Snapshot>("preview_trace", { text }) })
  }
  function open(file: File) {
    clear()
    void action.run(async () => {
      if (file.size > 2 * 1024 * 1024) throw Error("Choose a file up to 2 MiB.")
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer())
      const batch = splitOTLP(text)
      if (batch) setChoices(batch)
      else await preview(text)
    })
  }
  return <div className="mx-auto grid min-w-0 w-full max-w-3xl gap-5">
    <PageHeader title="Import a trace" actions={<Button size="sm" variant="ghost" asChild><a href={at("eval")}><ArrowLeft />Back to monitor</a></Button>} description="Yoomi saves steps, timing, status, usage and links between matching calls. Messages, tool names, arguments and original IDs stay out." />
    <Dropzone inputLabel="Runtime log" disabled={action.going} onFiles={([file]) => open(file)}
      className="min-h-0 items-start gap-3 rounded-lg border border-border bg-transparent p-4 text-left sm:flex-row sm:items-center sm:justify-between">
      <DropzoneHeader className="items-start">
        <DropzoneTitle>{choices ? "OpenTelemetry · " + count(choices.length, "trace") : log ? `${sourceName[log.snapshot.source]} · ${count(log.snapshot.events.length, "step")}` : "Drop a local log here"}</DropzoneTitle>
        {!log && !choices && <DropzoneDescription className="text-xm">Codex JSONL, Claude Code stream-json or OpenTelemetry OTLP JSON.<br />Up to 2 MiB and 5,000 lines or spans.</DropzoneDescription>}
      </DropzoneHeader>
      <DropzoneTrigger>{log || choices ? "Change file" : "Choose file"}</DropzoneTrigger>
    </Dropzone>
    {choices && <div className="grid min-w-0 gap-2">
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <select className="settings-select min-w-0 max-w-full truncate focus-ring" aria-label="Trace in batch"
          value={index} disabled={action.going} onChange={e => {
            const next = e.target.value
            select(next)
            setLog(undefined)
            setName("")
            action.clear()
            if (next) void action.run(() => preview(choices[Number(next)].text))
          }}>
          <option value="">Choose a trace</option>
          {choices.map((item, i) => <option key={i} value={i}>Trace {i + 1} · {count(item.steps, "span")} · {count(item.errors, "error")}</option>)}
        </select>
        {!log && <Button size="sm" variant="ghost" disabled={action.going} onClick={clear}>Clear batch</Button>}
      </div>
      <p className="text-xs text-muted-foreground">Traces follow their first appearance in the file. Only the selected trace is previewed and saved.</p>
    </div>}
    {log && <div className="grid min-w-0 gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-2">
        <Overview trace={log.snapshot} />
        <Button variant="ghost" size="sm" disabled={action.going} onClick={clear}>Clear preview</Button>
      </div>
      <form className="grid gap-3" onSubmit={event => {
        event.preventDefault()
        void action.run(async () => {
          const saved = await call<{ id: string }>("import_trace", { project: await ensureProject(), name, version, text: log.text })
          onSaved(saved.id)
        })
      }}>
        <div className="grid items-end gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,0.45fr)_auto]">
          <label className="grid min-w-0 gap-1.5 text-xm font-medium">Case name<Input required maxLength={80} value={name} onChange={e => setName(e.target.value)} placeholder="Refund lookup" /></label>
          <label className="grid min-w-0 gap-1.5 text-xm font-medium">Version<Input required maxLength={40} value={version} onChange={e => setVersion(e.target.value)} placeholder="v1" /></label>
          <Button className="h-field" type="submit" loading={action.going} disabled={!name.trim() || !version.trim()}>Save trace</Button>
        </div>
        <p className="text-xm text-muted-foreground">Use the same case name across versions to compare them. {!project && "Saving creates a new project in your Yoomi folder."}</p>
      </form>
      {log.snapshot.notes.map(n => <p key={n} className="text-sm text-muted-foreground">{n}</p>)}
    </div>}
    <ProblemNote problem={action.problem} />
    {log ? <AgentMap trace={log.snapshot} /> : <>
      <details className="text-xm">
        <summary className="w-fit cursor-pointer rounded-sm font-medium focus-ring">Get a log from your agent</summary>
        <dl className="mt-3 grid gap-x-4 gap-y-1 text-muted-foreground [overflow-wrap:anywhere] sm:grid-cols-[7rem_1fr] sm:gap-y-3 max-sm:[&_dd]:mb-2">
          <dt className="font-medium text-foreground">Codex</dt><dd>Save the event stream from <code>codex exec --json</code> as JSON Lines.</dd>
          <dt className="font-medium text-foreground">Claude Code</dt><dd>Use <code>claude -p --verbose --output-format stream-json</code> for a task you authorize.</dd>
          <dt className="font-medium text-foreground">OpenTelemetry</dt><dd>Export up to 100 traces together as OTLP JSON with resourceSpans, scopeSpans and spans. Select one by its position, span count and errors.</dd>
        </dl>
      </details>
      <p className="text-xs text-muted-foreground">Keep source logs private. They can contain sensitive text.</p>
    </>}
  </div>
}

const defaults = { search: "", source: "", filter: "all", version: "", open: "" }
type Filters = typeof defaults & { comparison?: Comparison }

function Monitor({ project, sample, filters, update }: {
  project: string | null; sample: () => Promise<void>
  filters: Filters; update: (next: Filters) => void
}) {
  const { search, source, filter, version, open } = filters
  const change = (next: Partial<Filters>) => update({ ...filters, open: "", comparison: undefined, ...next })
  const [limit, setLimit] = useState(50)
  const [measurements, showMeasurements] = useState(false)
  const [inspect, setInspect] = useState("")
  const [sort, setSort] = useWorkspaceField("monitor.sort", "recent")
  const action = useAction()
  // Fetch current revisions when returning from a trace, including after deletion.
  const { data, problem } = useCall<TraceSummary[]>(project ? "traces" : null, { project }, 5000)
  if (problem) return <ProblemNote problem={problem} />
  if (project && !data) return <p className="text-sm text-muted-foreground">Loading traces…</p>
  const traces = data ?? []
  const sources = [...new Set(traces.map(t => t.source))]
  const versions = [...new Set(traces.map(t => t.version))]
  const visible = traces.filter(t => (filter === "all" || filter === taskOutcome(t) || filter === "tools" && t.toolErrors ||
    filter === "runtime" && t.status === "error" || filter === "planned" && t.changeKind) &&
    (!source || t.source === source) && (!version || t.version === version) && traceSearchFields(t).join(" ").toLowerCase().includes(search.trim().toLowerCase()))
  const ordered = sort === "recent" ? visible : [...visible]
  if (sort === "duration") ordered.sort((a, b) => (b.durationMs ?? -1) - (a.durationMs ?? -1))
  if (sort === "cost") ordered.sort((a, b) => (b.costUsd ?? -1) - (a.costUsd ?? -1))
  if (sort === "errors") ordered.sort((a, b) => b.toolErrors - a.toolErrors)
  const examplesOnly = traces.length > 0 && traces.every(t => t.example)
  if (!traces.length) return <div className="mx-auto grid min-w-0 w-full max-w-3xl gap-5">
    <PageHeader title="Agent monitor" />
    <section className="grid justify-items-start gap-3 border-t border-border pt-5">
      <SectionHeader title="Inspect your first trace" description="Preview a local Codex or Claude Code session, or open a saved log." />
      <div className="flex flex-wrap items-center gap-2">
        <Button asChild><a href={at("connect")}>Connect an agent</a></Button>
        <Button variant="outline" asChild><a href={at("import")}>Import trace</a></Button>
        <Button variant="ghost" asChild><a href={at("live")}>Live trace</a></Button>
      </div>
      <p className="text-xm text-muted-foreground">Already have answers? <a href={at("baseline")} className="underline underline-offset-2 focus-ring">Import results</a></p>
      <div className="mt-2 flex w-full flex-wrap items-baseline gap-x-3 gap-y-1 border-t border-border pt-4 text-xm">
        <Button variant="link" loading={action.going} onClick={() => void action.run(sample)}>Open sample project</Button>
        <span className="text-muted-foreground">Explore eight simulated cases in a separate project.</span>
      </div>
      <ProblemNote problem={action.problem} />
    </section>
  </div>
  return <div className="@container mx-auto grid min-w-0 w-full max-w-workspace gap-5">
    <PageHeader title="Agent monitor" inlineDescription
      description={examplesOnly ? "Simulated refund agent" : undefined} actions={<>
      <Button variant="ghost" asChild><a href={at("import")}>Import trace</a></Button>
      <Button variant="outline" asChild><a href={at("connect")}>Connect an agent</a></Button>
      <DropdownMenu>
        <DropdownMenuTrigger asChild><Button size="icon-sm" variant="ghost" aria-label="More monitor actions" title="More monitor actions"><Ellipsis /></Button></DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem asChild><a href={at("live")}>Live trace</a></DropdownMenuItem>
          <DropdownMenuItem asChild><a href={at("baseline")}>Import results</a></DropdownMenuItem>
          <DropdownMenuItem asChild><a href={at("regression")}>Compare versions</a></DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </>} />
    <div role="group" aria-label="Monitor filters" className="filter-bar flex min-w-0 flex-wrap items-center gap-2">
      {(sources.length > 1 || source) && <Select value={source || " "} onValueChange={v => change({ source: v.trim() })}>
        <SelectTrigger aria-label="Trace source" size="sm" className="max-w-44"><SelectValue /></SelectTrigger>
        <SelectContent><SelectItem value=" ">All sources</SelectItem>{sources.map(v => <SelectItem key={v} value={v}>{sourceName[v]}</SelectItem>)}</SelectContent>
      </Select>}
      <Input type="search" size="sm" className="w-46 max-w-full" aria-label="Search traces" placeholder="Search traces"
        suggestions={() => ordered.flatMap(traceSearchFields)} value={search} onChange={e => change({ search: e.target.value })} />
      {(versions.length > 1 || version) && <Select value={version || " "} onValueChange={v => change({ version: v.trim() })}>
        <SelectTrigger aria-label="Trace version" size="sm" className="max-w-40"><SelectValue /></SelectTrigger>
        <SelectContent><SelectItem value=" ">All versions</SelectItem>{versions.map(v => <SelectItem key={v} value={v}>{v}</SelectItem>)}</SelectContent>
      </Select>}
      <Select value={filter} onValueChange={filter => change({ filter })}>
        <SelectTrigger size="sm" aria-label="Filter traces"><SelectValue /></SelectTrigger>
        <SelectContent>{Object.entries({ all: "All results", fail: "Failed tasks", unknown: "Unverified", pass: "Passed tasks", tools: "Tool errors", runtime: "Runtime errors", planned: "Planned changes" }).map(([k, v]) => <SelectItem value={k} key={k}>{v}</SelectItem>)}</SelectContent>
      </Select>
      <Select value={sort} onValueChange={setSort}>
        <SelectTrigger size="sm" aria-label="Sort traces"><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value="recent">Most recent</SelectItem><SelectItem value="duration">Longest duration</SelectItem>
          <SelectItem value="cost">Highest cost</SelectItem><SelectItem value="errors">Most tool errors</SelectItem>
        </SelectContent>
      </Select>
      {visible.length > 0 && <Button variant="ghost" size="sm" onClick={() => setInspect(ordered[0].id)}><PanelRightOpen />Review traces</Button>}
      {(source || version || search || filter !== "all") && <Button variant="ghost" size="xs" onClick={() => update(defaults)}>Clear filters</Button>}
      {visible.length > 100 && <span className="text-xs text-muted-foreground">Analyzing the latest 100 of {visible.length} matches</span>}
      {!!visible.length && <Button variant="ghost" size="xs" aria-expanded={measurements} className="ml-auto text-muted-foreground" onClick={() => showMeasurements(!measurements)}>
        How it’s measured <ChevronRight className={measurements ? "size-3.5 rotate-90" : "size-3.5"} />
      </Button>}
    </div>
    <Insights project={project} traces={visible} open={open} measurements={measurements} onOpen={(open, comparison) => change({ open, comparison })}>
      <div className="divide-y divide-border border-b border-border text-xm text-muted-foreground [--columns:minmax(0,1fr)_5rem_7rem_5.5rem_5rem] @3xl:[--columns:minmax(0,1fr)_6rem_9rem_6rem_6rem]">
        <div className="hidden grid-cols-(--columns) gap-3 pr-9 pl-1 py-1.5 @xl:grid">
          <span>Case</span><span>Version</span><span>Activity</span><span className="text-right">{sort === "cost" ? "Cost" : "Duration"}</span><span className="text-right">Result</span>
        </div>
        {ordered.slice(0, limit).map(t => <div key={t.id} className="flex min-w-0 items-center gap-1 hover:bg-muted/70">
          <a href={at("eval", t.id)} aria-label={`${t.name} · ${t.version} · ${taskOutcome(t)}`}
          className="grid min-w-0 flex-1 grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 px-1 py-2 focus-ring @xl:grid-cols-(--columns)">
          <div className="min-w-0 @3xl:flex @3xl:flex-wrap @3xl:items-center @3xl:gap-x-5">
            <div className="flex min-w-0 gap-2 @3xl:min-w-16">
              <span className="truncate font-medium text-foreground" title={t.name}>{t.name}</span>
              {t.example && !examplesOnly && <span>Example</span>}
              <span className="max-w-1/2 truncate @xl:hidden">{t.version}</span>
            </div>
            <div className="truncate text-xs">{t.changeKind && changeKinds[t.changeKind] + " change · "}{sourceName[t.source]} · <time dateTime={t.createdAt} title={new Date(t.createdAt).toLocaleString("en")}>{ago(t.createdAt)}</time></div>
          </div>
          <span className="hidden truncate tabular-nums @xl:block" title={t.version}>{t.version}</span>
          <div className="flex flex-wrap gap-x-2 @xl:flex-col">
            <span className={t.toolErrors ? "text-warning" : undefined}>{t.toolErrors ? count(t.toolErrors, "tool error") : count(t.steps, "step")}</span>
            {t.status === "error" && <span className="text-destructive">Runtime error</span>}
          </div>
          <span className="min-w-0 text-right tabular-nums [overflow-wrap:anywhere]">{sort === "cost" ? t.costUsd == null ? "—" : "$" + t.costUsd : elapsed(t.durationMs)}</span>
          <span className="col-start-2 row-start-1 justify-self-end @xl:col-auto @xl:row-auto"><StatusBadge task value={taskOutcome(t)} /></span>
          </a>
          <Button size="icon-sm" variant="ghost" className="text-muted-foreground" title="Preview trace"
            aria-label={"Preview " + t.name + " · " + t.version} onClick={() => setInspect(t.id)}><PanelRightOpen /></Button>
        </div>)}
      </div>
      {inspect && project && <CaseReview project={project} id={inspect} select={setInspect}
        items={ordered.map(t => ({ id: t.id, name: t.name, before: t }))} />}
      {!visible.length && <p className="text-sm text-muted-foreground">No traces match these filters.</p>}
      {visible.length > limit && <Button variant="outline" onClick={() => setLimit(limit + 50)}>Show more</Button>}
    </Insights>
  </div>
}

export function EvalPage({ page, detail, project, runs, refresh, handoff, research }: {
  research: import("@/parts/assistance").ResearchAction
  page: string; detail?: string; project: string | null; runs: Run[]; refresh: () => void; handoff: (data: Handoff) => void
}) {
  // Keep a comparison intact when inspecting a finding and returning to Monitor.
  const [filters, setFilters] = useState<Filters>(defaults)
  useEffect(() => { if (page !== "eval") setFilters(defaults) }, [page])
  const needsList = page === "examples" || page === "regression"
  const { data, reload, problem } = useCall<TraceSummary[]>(project && needsList ? "traces" : null, { project })
  const newProject = async (name: string) => (await call<Project>("make_project", { name: `${name} ${crypto.randomUUID().slice(0, 6)}` })).folder
  const connection = { project, ensureProject: async () => project ?? await newProject("Agent eval"), onSaved: (id: string) => { refresh(); reload(); go("eval", id) } }
  if (page === "baseline") return <Suspense fallback={<p role="status">Loading import…</p>}>
    <BaselinePage {...connection} inference={detail === "inference"} onSaved={id => { refresh(); if (detail === "inference") go("inference"); else if (detail === "improve") go("regression", "auto-improve"); else go("cycle", "evaluate", id) }} />
  </Suspense>
  if (page === "import") return <ImportPage {...connection} />
  if (page === "live") return <LivePage {...connection} />
  if (project && page === "eval" && detail) return <TracePage research={research} key={detail} project={project} id={detail} comparison={filters.comparison} onChange={reload} />
  if (problem) return <ProblemNote problem={problem} />
  if (project && needsList && !data) return <p className="text-sm text-muted-foreground">Loading traces…</p>
  if (page === "examples") return <ExamplesPage traces={data ?? []} project={project} handoff={handoff} />
  if (page === "regression" && project) {
    const changeId = detail?.startsWith("case-") ? detail.slice(5) : undefined
    return <RegressionPage key={detail} changeId={changeId} autoImprove={detail === "auto-improve"} selectedRun={changeId || detail === "auto-improve" ? undefined : detail} project={project} runs={runs} traces={data ?? []} reload={reload} />
  }
  if (page === "regression") return <PageHeader title="Regression" description="Import labelled agent results to compare versions or train a classifier." actions={<Button asChild><a href={at("baseline", "improve")}>Import agent results</a></Button>} />
  return <Monitor project={project} filters={filters} update={setFilters} sample={async () => {
    const project = await newProject("Refund example")
    await call("example_traces", { project })
    refresh(); go("eval")
  }} />
}
