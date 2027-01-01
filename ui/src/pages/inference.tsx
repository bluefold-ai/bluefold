import { PlanWithTeam } from "@/parts/team-launch"
import { reports, reportRoute } from "@/lib/tool-reports"
import { LiveInference, type LiveService } from "./live-inference"
import { matching, NoMatches, RecordSearch } from "@/parts/model-review"
import { useState, type ReactNode } from "react"
import { ArrowLeftRight, ArrowUpRight, ChevronRight, RefreshCw } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { count } from "@/lib/words"
import { cycleLink } from "@/parts/cycle"
import { usePreferences } from "@/parts/preferences"
import { ProblemNote } from "@/parts/state"
import { issues } from "@/parts/verification-evidence"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

type Version = { version: string; cases: number; sample: boolean; mixed: boolean; trial: boolean }
type Metrics = {
  count: number; passed: number; failed: number; unverified: number
  elapsedCount: number; generationCount: number; tokenCount: number; costCount: number
  p95Ms: number | null; generationP95Ms: number | null; tokensPerPass: number | null; costPerPass: number | null
  totalTokens: number | null; totalCostUsd: number | null
}
const outcomes = { regressed: "Regression", failed: "Still failing", fixed: "Fixed", missing: "Missing", changed: "Input or reference changed", unknown: "Unverified" }
type Result = {
  before: string; after: string; sample: boolean; cases: number; excluded: number; regressed: number
  complete: boolean; telemetry: boolean; pooled: boolean; repeated: boolean
  metrics: { before: Metrics; after: Metrics }; notes: string[]; status: "review" | "attention"
  rows: { id: string; name: string; change: keyof typeof outcomes; reason: keyof typeof issues | null }[]
  stamp?: string; stale?: boolean; createdAt?: string
}

const numeric = (n: number) => n.toLocaleString("en", { maximumFractionDigits: 2 })
const dollars = (n: number) => n > 0 && n < .000001 ? "<$0.000001" :
  n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 6 })
const sign = (value: number) => value > 0 ? "+" : value < 0 ? "−" : ""
function delta(a: number, b: number, rate: boolean) {
  if (!rate && a === 0) return "—"
  const change = rate ? 100 * (b - a) : 100 * ((b - a) / a)
  if (!Number.isFinite(change)) return "—"
  const amount = Math.abs(change)
  return sign(change) + (amount && amount < .01 ? "<0.01" : numeric(amount)) + (rate ? " pp" : "%")
}

function Measurements({ data }: { data: Result }) {
  const { before: a, after: b } = data.metrics
  const comparable = data.complete && !data.sample
  const quantity = (n: number) => numeric(n)
  const time = (n: number) => numeric(n) + " ms"
  function row(title: string, field: "passed" | "p95Ms" | "generationP95Ms" | "tokensPerPass" | "costPerPass",
    coverage: "elapsedCount" | "generationCount" | "tokenCount" | "costCount" | null, format = quantity) {
    const value = (side: Metrics) => field === "passed"
      ? side.count ? side.passed / side.count : null
      : side[field]
    const cell = (side: Metrics) => {
      const n = value(side)
      const seen = coverage ? side[coverage] : side.count - side.unverified
      const total = field === "tokensPerPass" ? side.totalTokens : field === "costPerPass" ? side.totalCostUsd : null
      return <td className="py-2 pl-1 align-top">
        {n === null ? "—" : field === "passed" ? side.passed + " / " + side.count : format(n)}
        {total != null && side.count > 1 && <small className="block text-xs text-muted-foreground">{format(total)} total</small>}
        {seen < side.count && <small className="block text-xs text-muted-foreground">{seen}/{side.count} {coverage ? "reported" : "graded"}</small>}
      </td>
    }
    const left = value(a), right = value(b)
    return <tr>
      <th scope="row" className="py-2 text-left align-top font-normal">{title}</th>
      {cell(a)}{cell(b)}
      <td className="py-2 pl-1 align-top">{comparable && left != null && right != null ? delta(left, right, field === "passed") : "—"}</td>
    </tr>
  }
  return <section className="grid min-w-0 gap-2">
    <SectionHeader title={count(data.cases, "matched case")} actions={<>
      {!!data.excluded && <span className="text-xs text-muted-foreground">{data.excluded} excluded</span>}
      {!!data.regressed && <span className="text-xs text-destructive">{count(data.regressed, "regression")}</span>}
    </>} />
    <table aria-label="Inference measurements" className="w-full table-fixed text-right tabular-nums [overflow-wrap:anywhere]">
      <thead className="text-xs text-muted-foreground">
        <tr><th scope="col" className="w-[31%] py-2 text-left font-medium">Measure</th>
          {["Baseline", "Candidate", "Change"].map(label => <th scope="col" key={label} className="pl-1 font-medium">{label}</th>)}</tr>
      </thead>
      <tbody className="border-y border-border [&>tr:hover]:bg-muted/50">
        {row(data.pooled ? "Attempts passed" : "Tasks passed", "passed", null)}
        {row("P95 duration", "p95Ms", "elapsedCount", time)}
        {!!(a.generationCount || b.generationCount) && row("P95 generation", "generationP95Ms", "generationCount", time)}
        {row("Tokens per pass", "tokensPerPass", "tokenCount")}
        {row("Cost per pass", "costPerPass", "costCount", dollars)}
      </tbody>
    </table>
    <p className="text-xs leading-5 text-muted-foreground">
      {data.sample ? "Change values are hidden for samples." :
        !data.complete ? "Changes are hidden until the same cases and checks are available on both sides." :
          "Pass rates change in percentage points. Resource changes are relative to the baseline."}
      {" "}Per-pass figures include failures. A dash means the measure is unavailable.
    </p>
    {data.repeated && <p className="text-xs text-muted-foreground">{data.pooled
      ? "Totals include all workflow attempts. Case links below show the selected attempts."
      : "Only the selected attempts are shown. Compare complete workflows to check efficiency."}</p>}
    {(a.generationCount > 0 || b.generationCount > 0) && <p className="text-xs text-muted-foreground">Generation measures model time alone. Duration covers the whole request.</p>}
  </section>
}

function Findings({ data }: { data: Result }) {
  const [shown, show] = useState(8)
  const [query, setQuery] = useState("")
  const [filter, setFilter] = useState("all")
  const fields = (r: Result["rows"][number]) => [r.name, outcomes[r.change], r.reason && issues[r.reason][0]]
  const matches = matching(query)
  const visible = data.rows.filter(r => (filter === "all" || filter === r.change) && matches(fields(r)))
  return <>
    {data.status === "attention" && <section className="grid gap-1">
      <SectionHeader title="Before you decide" />
      {data.notes.map(note => <p key={note}>{note}</p>)}
      {!data.telemetry && <p>Include duration, generation time, token counts or cost for each request on both sides.</p>}
    </section>}
    {!!data.rows.length && <section className="grid min-w-0 gap-2">
      <SectionHeader title="Cases to inspect" />
      {data.rows.length > 1 && <RecordSearch label="Find a case" query={query} change={v => { setQuery(v); show(8) }}
        total={data.rows.length} suggestions={() => visible.flatMap(fields)} found={visible.length}>
        <Select value={filter} onValueChange={value => { setFilter(value); show(8) }}>
          <SelectTrigger size="sm" className="max-w-full" aria-label="Case change"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All changes</SelectItem>
            {[...new Set(data.rows.map(r => r.change))].map(key => <SelectItem key={key} value={key}>{outcomes[key]}</SelectItem>)}
          </SelectContent>
        </Select>
      </RecordSearch>}
      {!visible.length && <NoMatches reset={() => { setFilter("all"); setQuery("") }} />}
      <div className="divide-y divide-border border-t border-border">
        {visible.slice(0, shown).map(row => <a key={row.id} href={cycleLink("diagnose", row.id)}
          className="flex flex-wrap items-center gap-2 rounded-sm py-2 focus-ring hover:bg-muted">
          <span className="min-w-0 flex-1 truncate" title={row.name}>{row.name}</span>
          <span className={row.change === "regressed" ? "text-destructive" : "text-muted-foreground"}>
            {row.reason ? issues[row.reason][0] : outcomes[row.change]}
          </span><ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        </a>)}
      </div>
      {shown < visible.length && <Button className="justify-self-start" variant="ghost" size="sm" onClick={() => show(shown + 30)}>Show more cases</Button>}
    </section>}
  </>
}

function Review({ data, children }: { data: Result; children?: ReactNode }) {
  const inspect = !!data.rows.length || data.status === "attention"
  return <div className={inspect ? "grid min-w-0 items-start gap-5 @min-[49rem]/results:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]" : "min-w-0"}>
    <div className="grid min-w-0 gap-3">
      <Measurements data={data} />
      {children}
    </div>
    {inspect && <div className="grid min-w-0 gap-4 @min-[49rem]/results:border-l @min-[49rem]/results:pl-5">
      <Findings data={data} />
    </div>}
  </div>
}

function VersionChoice({ label, value, versions, choose }: {
  label: string; value: string; versions: Version[]; choose: (value: string) => void
}) {
  return <div className="grid min-w-0 gap-1.5">
    <span className="text-xs text-muted-foreground">{label}</span>
    <Select value={value} onValueChange={choose}>
      <SelectTrigger aria-label={label} className="w-full min-w-0"><SelectValue /></SelectTrigger>
      <SelectContent position="popper" className="max-w-[min(24rem,85vw)]">
        {versions.map(v => <SelectItem key={v.version} value={v.version}>
          <span className="truncate">{v.version} · {count(v.cases, "case")}{v.sample && " · Sample"}</span>
        </SelectItem>)}
      </SelectContent>
    </Select>
  </div>
}

function Comparison({ project, versions }: { project: string; versions: Version[] }) {
  const [pair, setPair] = useState<string[]>([])
  const action = useAction()
  const candidates = (name: string) => {
    const source = versions.find(v => v.version === name)
    return versions.filter(v => v.version !== name && v.sample === source?.sample)
  }
  const last = versions[versions.length - 1].version
  const before = pair[0] ?? candidates(last).at(-1)!.version
  const after = pair[1] ?? last
  const { data, problem, reload } = useCall<Result>("inference_preview", { project, before, after })
  function choose(a: string, b: string) {
    action.clear()
    setPair([a, candidates(a).some(v => v.version === b) ? b : candidates(a).at(-1)!.version])
  }
  return <>
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-end gap-2">
      <VersionChoice label="Baseline" value={before} versions={versions} choose={a => choose(a, a === after ? before : after)} />
      <Button size="icon-sm" variant="ghost" aria-label="Swap versions" onClick={() => choose(after, before)}><ArrowLeftRight /></Button>
      <VersionChoice label="Candidate" value={after} versions={candidates(before)} choose={b => choose(before, b)} />
    </div>
    <ProblemNote problem={problem ?? action.problem}>
      <Button variant="outline" size="sm" onClick={() => { action.clear(); reload() }}><RefreshCw />Refresh comparison</Button>
    </ProblemNote>
    {!data && !problem && <p role="status">Comparing results…</p>}
    {data && <Review key={data.stamp} data={data}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground">Save version names and totals in this project.</p>
        <Button size="sm" disabled={!data.cases} loading={action.going} onClick={() => void action.run(async () => {
          const { id } = await call<{ id: string }>("save_inference_comparison", { project, before, after, stamp: data.stamp })
          go("inference", id)
        })}>Save comparison</Button>
      </div>
    </Review>}
  </>
}

type Recent = { id: string; title: string; subtitle: string; detail: string; status: string; updatedAt: string }

function RecentBenchmarks({ project }: { project: string }) {
  const { data, problem } = useCall<Recent[]>("recent_benchmarks", { project },
    items => items?.some(row => row.status === "running") ? 2000 : undefined)
  if (problem) return <ProblemNote problem={problem} />
  if (!data?.length) return null
  return <section className="grid min-w-0 grid-cols-1 gap-2">
    <SectionHeader title="Recent benchmarks" />
    <div className="divide-y divide-border">
      {data.map(row => <a key={row.id} href={at("benchmark", row.id)}
        className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 rounded-sm py-2 focus-ring hover:bg-muted/50 @xl:grid-cols-[minmax(0,1fr)_auto_auto]">
        <div className="grid min-w-0 items-baseline gap-x-4 @3xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <p className="truncate font-medium" title={row.title}>{row.title}</p>
          <p className="truncate text-xs text-muted-foreground" title={row.subtitle + " · " + new Date(row.updatedAt).toLocaleString("en")}>
            {row.subtitle} · {new Date(row.updatedAt).toLocaleString("en")}
          </p>
        </div>
        <span className={row.status === "attention" ? "text-xs text-warning" : "text-xs text-muted-foreground"}>{row.detail}</span>
        <ChevronRight className="col-start-2 row-span-2 row-start-1 size-3.5 text-muted-foreground @xl:col-start-3 @xl:row-span-1" aria-hidden />
      </a>)}
    </div>
  </section>
}

function Choose({ project }: { project: string | null }) {
  const windows = useNativeWindows()
  const { prefs } = usePreferences()
  const { data, problem } = useCall<Version[]>(project ? "inference_versions" : null, { project })
  const recorded = (data ?? []).filter(v => !v.trial && !v.mixed)
  const samples = recorded.filter(v => v.sample).length
  const eligible = (v: Version) => (v.sample ? samples : recorded.length - samples) > 1
  const versions = recorded.filter(eligible)
  const waiting = recorded.find(v => !eligible(v))
  return <>
    <PageHeader title="Inference" description={windows ? "Compare task quality, latency and cost on recorded runs." :
      "Find a configuration that meets your quality, latency and cost goals. Repeat the benchmark to verify it."} actions={<>
      <Button size="sm" variant="ghost" asChild><a href={at("experiments", "inference")}>All experiments</a></Button>
      <Button size="sm" variant="outline" asChild><a href={at("baseline", "inference")}>Import results</a></Button>
      {!windows && <Button size="sm" asChild><a href={at("benchmark", "optimize")}>Optimize inference</a></Button>}
      {!windows && <Button size="sm" variant="outline" asChild><a href={at("benchmark")}>New benchmark</a></Button>}
    </>} />
    {project && prefs.showRecent && <RecentBenchmarks project={project} />}
    {(!project || !!data) && <section className="grid min-w-0 gap-3 border-y border-border py-4">
      <SectionHeader title="Where does a request spend its time?"
        description="Follow tokens from the scheduler through prefill and decode. Inspect KV blocks, GPU caches and compute on one map."
        actions={<Button variant="outline" size="sm" asChild><a href={at("inference", "flow")}>Explore inference flow<ChevronRight /></a></Button>} />
      <SectionHeader title="What’s running on your server?"
        description="Detect the inference engine, track latency and queue depth, and inspect GPU activity or a CUDA kernel profile."
        actions={<Button variant="outline" size="sm" asChild><a href={at("inference", "live")}>Open live monitor<ChevronRight /></a></Button>} />
      <SectionHeader title="How many correct answers arrive on time?"
        description="Test a 250 ms deadline on eight simulated refunds. One model responds faster but gets a previously correct answer wrong."
        actions={<Button variant="outline" size="sm" asChild><a href={at("benchmark", "example")}>Explore example<ChevronRight /></a></Button>} />
      <SectionHeader title="Already running vLLM?"
        description="Inspect a detailed benchmark JSON locally. Find slow requests and test timing limits without another GPU run."
        actions={<Button variant="outline" size="sm" asChild><a href={at("benchmark", "vllm")}>Analyze vLLM report<ChevronRight /></a></Button>} />
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xm">
        <span className="text-muted-foreground">Analyze saved reports</span>
        {reports.filter(r => !("workspace" in r)).map(r => <a key={r.id} className="underline underline-offset-4 focus-ring" href={reportRoute(r, "inference")}>{r.id === "serving" ? "vLLM / SGLang" : r.title}</a>)}
      </div>
    </section>}
    {project && versions.length > 0 && <SectionHeader title="Recorded results" />}
    <ProblemNote problem={problem} />
    {project && !data && !problem && <p role="status">Loading recorded versions…</p>}
    {versions.length > 0 && waiting && <p className="text-muted-foreground [overflow-wrap:anywhere]">
      To compare <strong>{waiting.version}</strong>, import a second {waiting.sample ? "sample" : "recorded"} version.
    </p>}
    {project && versions.length > 0 ? <Comparison key={project} project={project} versions={versions} /> :
      (!project || data) && <section className="grid gap-2 pt-2">
        {!windows && <>
          <SectionHeader title="Benchmark a model server" />
          <p>Test a saved endpoint or SSH server with eight sample cases or your regression suite.</p>
          <p className="mb-4 text-muted-foreground">Compare concurrency levels, then verify the recommended setting on the same tasks. Each sweep needs approval.</p>
        </>}
        <SectionHeader title={recorded.length ? "Add another version" : "Compare recorded results"} />
        <p>{recorded.length ? "Import a JSONL file for the next run" : "Import two JSONL files"} with the same case IDs, inputs and expected answers. Give each run a different version name.</p>
        {!!recorded.length && <p>Recorded so far · {recorded.map(v => v.version).join(", ")}</p>}
        <p className="text-muted-foreground">Include durationMs, generationMs, inputTokens, outputTokens and costUsd where available. Recorded results stay local.</p>
      </section>}
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-border pt-3 text-xs text-muted-foreground">
      <span>Samples stay separate. Prompt simulations are excluded.</span>
      <a className="inline-flex items-center gap-1 rounded-sm focus-ring hover:text-foreground" href={at("compare")}>Compare eval files<ArrowUpRight className="size-3" /></a>
      {!windows && <a className="inline-flex items-center gap-1 rounded-sm focus-ring hover:text-foreground" href={at("agents")}>Model servers<ArrowUpRight className="size-3" /></a>}
    </div>
  </>
}

function Saved({ project, id }: { project: string | null; id: string }) {
  const { data, problem } = useCall<Result>(project ? "inference_comparison" : null, { project, id })
  return <>
    <PageHeader title="Saved comparison" description={data && data.before + " → " + data.after + " · " + new Date(data.createdAt!).toLocaleString("en")}
      actions={<>
        <Button size="sm" variant="ghost" asChild><a href={at("experiments", "inference")}>All experiments</a></Button>
        {data && !data.stale && <PlanWithTeam intent={{ area: "inference", sourceId: "inference:" + id,
          goal: (data.regressed ? "Identify the source of the regressions and recover the affected cases."
            : data.complete ? "Improve P95 latency without losing any passing cases."
            : "Make the two measurements comparable and identify missing workload coverage.") +
            " Compare quality, latency and cost per successful request on matching inputs." }} />}
        <Button size="sm" variant="outline" asChild><a href={at("inference")}>New comparison</a></Button>
      </>} />
    <ProblemNote problem={problem} />
    {!project ? <p>Open the project where you saved this comparison.</p> : !data && !problem && <p role="status">Loading comparison…</p>}
    {data && <>
      {data.stale && <p className="text-warning">The source records changed. These saved figures describe the earlier run. Compare again to inspect current cases.</p>}
      <Review key={id} data={data} />
      <p className="border-t border-border pt-3 text-xs text-muted-foreground">To archive this comparison, open All experiments.</p>
    </>}
  </>
}

export default function InferencePage({ project, id, initialService }: { project: string | null; id?: string; initialService?: LiveService }) {
  return <div className="@container/results mx-auto grid min-w-0 max-w-workspace grid-cols-1 gap-5 text-xm [overflow-wrap:anywhere]">
    {id === "live" ? <LiveInference initialService={initialService} project={project} /> : id ? <Saved project={project} id={id} /> : <Choose project={project} />}
  </div>
}
