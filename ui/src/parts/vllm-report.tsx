import { useMemo, useState } from "react"
import { Workflow } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dropzone, DropzoneDescription, DropzoneHeader, DropzoneTitle, DropzoneTrigger } from "@/components/ui/dropzone"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { InferenceMetrics } from "@/parts/inference-metrics"
import { FlowChoicePicker } from "@/parts/inference-flow-import"
import { FlowMap } from "@/parts/inference-flow-map"
import { requestChoices } from "@/lib/inference-flow-import"
import { distribution, parseVllm, type Distribution, type VllmResult } from "@/lib/vllm"
import { count } from "@/lib/words"
import { latency, number } from "@/parts/benchmark-results"
import { at } from "@/route"

type Timing = "elapsed" | "ttft" | "tpot"
type Diagnostic = "clientQueue" | "serverQueue" | "serverTtft"
type Metric = Timing | Diagnostic
type Row = VllmResult["rows"][number]
const fields: Timing[] = ["elapsed", "ttft", "tpot"]
const diagnostics: Diagnostic[] = ["clientQueue", "serverQueue", "serverTtft"]
const labels = { elapsed: "Total time", ttft: "First token", tpot: "Time per output token",
  clientQueue: "Load generator queue", serverQueue: "Server queue", serverTtft: "Time to first token on the server" }
const short = { elapsed: "Total", ttft: "TTFT", tpot: "TPOT", clientQueue: "Client queue", serverQueue: "Server queue", serverTtft: "Server TTFT" }
const display = (v: number | null) => v == null ? "—" : latency(v)

function nextCheck(row: Row, sort: Metric) {
  if (sort === "clientQueue")
    return "This delay happened before dispatch. Check the load generator and its concurrency limit before tuning the model server."
  if (sort === "serverQueue")
    return "Repeat the same workload at a lower arrival rate. Check how much server queue time and client TTFT change together."
  if (sort === "serverTtft")
    return "Compare requests with similar input lengths. Check the server's prefill and prefix cache metrics for the same window."
  if (sort === "ttft" && row.serverQueue != null)
    return "The server reported " + latency(row.serverQueue) + " in its queue for this request. Sort by server queue to compare the longest waits."
  if (row.ttft == null)
    return "First-token timing is missing for this request. Repeat with streaming enabled to separate the initial wait from generation."
  if (sort === "ttft" || (sort === "elapsed" && row.ttft >= row.elapsed / 2))
    return "Check server queue and prefill times for the same window. Repeat at a lower concurrency with the same inputs to test for queueing."
  if (row.tpot == null)
    return "This reply has too few output tokens to estimate generation time per token. Include longer replies in the next test."
  return "Compare requests with similar output lengths. Repeat with the same prompts and a smaller output limit, then check for truncated or incorrect answers."
}

function TimingTable({ rows, stats }: { rows: Row[]; stats: Record<Metric, Distribution> }) {
  const [sort, setSort] = useState<Metric>("elapsed")
  const extra = diagnostics.filter(key => stats[key].count > 0).map(key => ({ key, n: stats[key].count, p95: stats[key].p95 }))
  const columns = [...fields, ...extra.map(item => item.key)]
  const [limit, show] = useState(10)
  const ordered = useMemo(() => [...rows].sort((a, b) => (b[sort] ?? -1) - (a[sort] ?? -1)), [rows, sort])
  const longest = useMemo(() => rows.reduce((max, r) => Math.max(max, r.elapsed), 0), [rows])
  const first = ordered[0]
  return <section className="grid min-w-0 gap-3 border-t pt-4">
    <SectionHeader title="Request timings" description="Slowest first · Original request numbers"
      actions={<SegmentedControl className="grid h-auto grid-cols-3 @3xl:flex @3xl:flex-wrap" value={sort} aria-label="Sort request timings" onValueChange={key => { setSort(key as Metric); show(10) }}>
        {columns.map(key => <SegmentedControlItem className="min-h-6 px-2 text-xs" value={key} key={key} disabled={!rows.some(row => row[key] != null)}>{short[key]}</SegmentedControlItem>)}
      </SegmentedControl>} />
    {extra.length > 0 && <div className="grid gap-1 text-xs text-muted-foreground">
      <div className="flex flex-wrap gap-x-5 gap-y-1 tabular-nums">
        {extra.map(({ key, n, p95 }) => <span key={key}>{short[key]} P95 {display(p95)} · {n}/{rows.length} measured</span>)}
      </div>
      <p>Client queue time precedes dispatch and is excluded from total time. Server readings use the endpoint’s own clock. Only client response timings count toward the selected limits.</p>
    </div>}
    <p className="border-l-2 border-chart-4 pl-3 leading-5"><strong className="font-medium">Request {first.index} · {display(first[sort])} {labels[sort].toLowerCase()}. </strong>{nextCheck(first, sort)}</p>
    <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground">
      <span><span className="mr-1.5 inline-block size-2 rounded-sm bg-chart-4" />Time to first token</span>
      <span><span className="mr-1.5 inline-block size-2 rounded-sm bg-foreground/50" />Time after first token</span>
      {rows.some(row => row.ttft == null) && <span><span className="mr-1.5 inline-block size-2 rounded-sm border" />Total only</span>}
    </div>
    <div className="overflow-x-auto">
      <table aria-label="Slowest requests" className="w-full text-right text-xs tabular-nums">
        <thead className="text-muted-foreground"><tr className="border-b [&>th]:pb-2 [&>th]:font-medium">
          <th className="text-left" scope="col">Request</th><th scope="col">Tokens in / out</th>
          <th className="w-[27%]" scope="col" aria-label="Elapsed time breakdown" />
          {columns.map(key => <th key={key} className={key !== sort ? "hidden @3xl:table-cell" : ""} scope="col" aria-sort={sort === key ? "descending" : undefined}>{short[key]}</th>)}
        </tr></thead>
        <tbody>{ordered.slice(0, limit).map(row => <tr key={row.index} className="border-b hover:bg-muted/50 [&>td]:py-2">
          <th scope="row" className="text-left font-medium">#{row.index}</th><td>{number(row.input)} / {number(row.output)}</td>
          <td className="px-3"><div aria-hidden className="flex h-2 overflow-hidden rounded-sm" style={{width: 100 * row.elapsed / longest + "%"}}>
            {row.ttft == null ? <div className="w-full border border-muted-foreground/50" /> : <>
              <div className="bg-chart-4" style={{width: 100 * row.ttft / row.elapsed + "%"}} />
              <div className="flex-1 bg-foreground/50" />
            </>}
          </div></td>
          {columns.map(key => <td key={key} className={key !== sort ? "hidden @3xl:table-cell" : ""}>{display(row[key])}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    {limit < rows.length && <Button size="sm" variant="outline" className="justify-self-start" onClick={() => show(limit + 20)}>Show more requests</Button>}
    <p className="text-xs leading-5 text-muted-foreground">TTFT is the client’s wait for the first token. TPOT divides the remaining duration by the remaining output tokens. It needs streaming timing and at least two output tokens. Client timings alone cannot identify the server bottleneck.</p>
  </section>
}

function ReportFlow({ data }: { data: VllmResult }) {
  const choices = useMemo(() => requestChoices(data), [data])
  const [rank, setRank] = useState(0)
  const s = useMemo(() => choices.pick(rank), [choices, rank])
  return <section aria-label="Request flow" className="flow-page grid min-w-0 grid-cols-1 gap-3 text-xm [overflow-wrap:anywhere]">
    <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs text-muted-foreground">
      <FlowChoicePicker choices={choices} label="Completed request" rank={rank} choose={setRank} />
      <span>Longest total time first</span>
      {!data.gapsMs && <span className="text-warning">Invalid stream intervals omitted.</span>}
    </div>
    <FlowMap key={s.label} s={s} profile={null} />
  </section>
}

function Analysis({ data }: { data: VllmResult }) {
  const { rows, duration, failed } = data
  const [showFlow, setShowFlow] = useState(false)
  const [limits, setLimits] = useState({ elapsed: "", ttft: "", tpot: "" })
  const active = fields.filter(key => limits[key] !== "")
  const valid = active.every(key => Number.isFinite(+limits[key]) && +limits[key] > 0)
  const measured = useMemo(() => {
    const stats = (key: Exclude<keyof Row, "index">) => distribution(rows.map(row => row[key]))
    return { elapsed: stats("elapsed"), ttft: stats("ttft"), tpot: stats("tpot"), input: stats("input"), output: stats("output"),
      clientQueue: stats("clientQueue"), serverQueue: stats("serverQueue"), serverTtft: stats("serverTtft") }
  }, [rows])
  const stats = fields.map(key => ({ key, n: measured[key].count, p95: measured[key].p95 }))
  let missing = 0, late = 0
  for (const row of rows) {
    if (active.some(k => row[k] != null && row[k]! > +limits[k])) late++
    else if (active.some(k => row[k] == null)) missing++
  }
  const onTime = rows.length - missing - late
  return <>
    <section className="grid min-w-0 gap-3">
      <SectionHeader title="Completed requests" description={count(rows.length, "completion") + " · " + failed + " failed · " + number(duration) + " s · " + number(rows.length / duration) + " completed/s"}
        actions={<>
          <Button size="sm" variant="outline" aria-expanded={showFlow} onClick={() => setShowFlow(!showFlow)}>
            <Workflow />{showFlow ? "Hide flow" : "View flow"}
          </Button>
          <InferenceMetrics expected={rows.length + failed} samples={[{ name: "Report", measurements: {
            latencyMs: measured.elapsed, ttftMs: measured.ttft, tpotMs: measured.tpot, inputTokens: measured.input, outputTokens: measured.output,
            clientQueueMs: measured.clientQueue, serverQueueMs: measured.serverQueue, serverTtftMs: measured.serverTtft,
          } }]} />
        </>} />
      {showFlow && <ReportFlow data={data} />}
      <div className="grid gap-3 @xl:grid-cols-3">
        {stats.map(({ key, n, p95 }) => <label key={key} className="grid min-w-0 gap-1.5">
          <span className="font-medium">{labels[key]}</span>
          <span className="text-xs text-muted-foreground tabular-nums">P95 {display(p95)} · {n}/{rows.length} measured</span>
          <Input size="sm" type="number" min={0} step="any" placeholder="No limit (ms)" disabled={!n}
            aria-label={labels[key] + " limit (ms)"} value={limits[key]} onChange={e => setLimits({...limits, [key]: e.target.value})} />
        </label>)}
      </div>
      {!valid ? <p role="alert" className="text-warning">Enter positive timing limits in milliseconds.</p> :
        !active.length ? <p>Enter one or more limits in milliseconds to test them against every completed request.</p> :
          <div role="status" className="grid gap-1 border-l-2 border-chart-4 pl-3 tabular-nums">
            <strong className="font-medium">{onTime} of {rows.length + failed} requests met all selected limits · {number(onTime / duration)} confirmed/s</strong>
            <span className="text-muted-foreground">{late} over limit · {missing} missing timing · {failed} failed</span>
          </div>}
      <p className="text-xs text-muted-foreground">Timing only. This report has no correctness labels. Failed requests and missing timings cannot count toward the confirmed rate.</p>
    </section>
    <TimingTable rows={rows} stats={measured} />
  </>
}

export function VllmReport() {
  const [result, setResult] = useState<VllmResult>()
  const [problem, setProblem] = useState("")
  const [busy, setBusy] = useState(false)
  async function read(file: File) {
    setProblem("")
    setResult(undefined)
    if (file.size > 32 * 1024 * 1024) { setProblem("Choose a JSON file of at most 32 MiB."); return }
    setBusy(true)
    try {
      const text = new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer())
      try { setResult(parseVllm(text, { includeFlow: true })) }
      catch {
        // A malformed optional interval series must not prevent reading an otherwise valid summary.
        try { setResult(parseVllm(text)) }
        catch (e) { setProblem(e instanceof Error ? e.message : "Check the benchmark file.") }
      }
    } catch { setProblem("Choose a readable UTF-8 JSON file.") }
    finally { setBusy(false) }
  }
  return <>
    <PageHeader title="Analyze vLLM report" description="Inspect a detailed serving benchmark locally. This view keeps only numeric measurements and sends nothing to a server."
      actions={<Button size="sm" variant="ghost" asChild><a href={at("inference")}>Back to inference</a></Button>} />
    <Dropzone inputLabel="vLLM report JSON" accept=".json" disabled={busy} onFiles={([file]) => void read(file)}
      onReject={() => { setResult(undefined); setProblem("Choose one detailed JSON report.") }}
      className="min-h-0 flex-wrap items-start gap-3 rounded-lg border bg-transparent p-4 text-left sm:flex-row sm:items-center sm:justify-between">
      <DropzoneHeader className="min-w-0 items-start sm:flex-1 sm:basis-56">
        <DropzoneTitle>{busy ? "Reading measurements…" : result ? "Detailed serving report" : "Drop a vLLM JSON report here"}</DropzoneTitle>
        <DropzoneDescription>Run vllm bench serve with --save-result --save-detailed · Up to 32 MiB</DropzoneDescription>
      </DropzoneHeader>
      <DropzoneTrigger>{result ? "Change file" : "Choose file"}</DropzoneTrigger>
    </Dropzone>
    {problem && <p role="alert" className="text-destructive">{problem}</p>}
    {result && <Analysis data={result} />}
  </>
}
