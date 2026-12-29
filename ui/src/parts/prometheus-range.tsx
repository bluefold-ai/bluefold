import { useState } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dropzone, DropzoneTrigger } from "@/components/ui/dropzone"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { number } from "@/lib/words"
import { planSweep } from "@/lib/diagnosis-sweep"
import { useNativeWindows } from "@/platform"
import { MetricDiagnosis, type Analysis } from "./metric-diagnosis"
import { ProblemNote } from "./state"

export type RangeReport = {
  framework: string; start: number; end: number; count: number; excluded: number; notes: string[]; analysis: Analysis
}
type Scope = {
  start: number; end: number; step: number; stamp: string; address: string; host: string | null; query: string
}
const when = (ms: number) => new Date(ms).toLocaleString("en-GB")

function History({ report }: { report: RangeReport }) {
  const { analysis, end, framework } = report
  const windows = useNativeWindows()
  const latest = (key: string) => analysis.tracks.find(t => t.key === key)?.points.find(([ts]) => ts === end)?.[1] ?? null
  return <div className="grid min-w-0 gap-3 text-xs leading-5">
    <p role="status" className="font-medium">{framework} · {report.count} evaluations · {when(report.start)} – {when(end)}</p>
    {report.excluded > 0 && <p className="text-warning">{report.excluded} earlier evaluations excluded after a gap, restart or source change.</p>}
    {report.notes.map(note => <p className="text-muted-foreground" key={note}>{note}</p>)}
    <Table aria-label="Historical metrics" className="text-xs tabular-nums">
      <TableHeader><TableRow>
        <TableHead>Metric</TableHead>
        {["Readings", "Low", "High", "Latest"].map(text => <TableHead key={text} className="text-right">{text}</TableHead>)}
      </TableRow></TableHeader>
      <TableBody>{analysis.tracks.map(t => {
        const values = t.points.map(p => p[1])
        return <TableRow key={t.key}>
          <TableCell>{t.label}{t.unit && " · " + t.unit}</TableCell>
          <TableCell className="text-right">{values.length}</TableCell>
          {[Math.min(...values), Math.max(...values), latest(t.key)].map((value, i) =>
            <TableCell key={i} className="text-right">{value == null ? "—" : number(value)}</TableCell>)}
        </TableRow>
      })}</TableBody>
    </Table>
    <p className="text-muted-foreground">Times are Prometheus evaluations. Repeated values can reflect an earlier scrape. Rates use consecutive points. A dash means no reading at the last evaluation.</p>
    <MetricDiagnosis analysis={analysis} source={{}} live actions={finding =>
      !windows && framework !== "Triton" && finding.code !== "prefix_reuse" &&
      <Button size="sm" onClick={() => planSweep({
        title: finding.title, evidence: finding.detail, experiment: finding.experiment, guardrail: finding.guardrail,
        target: {}, reviewedModel: null, metricsURL: null, running: latest("running"), waiting: latest("waiting"), goal: "latency",
      })}>Plan concurrency test</Button>} />
  </div>
}

export function PrometheusRange({ initial }: { initial?: RangeReport }) {
  const { data } = useCall<{ computers: { name: string; host: string }[] }>("inference_live_options")
  const [host, choose] = useState("local")
  const [port, setPort] = useState("9090")
  const [instance, setInstance] = useState("")
  const [model, setModel] = useState("")
  const [minutes, setMinutes] = useState("15")
  const [review, setReview] = useState<Scope>()
  const [report, setReport] = useState(initial)
  const action = useAction()
  const target = host === "local" ? { localPort: Number(port) } : { computer: host.slice(4), port: Number(port) }
  const args = { target, instance: instance.trim(), minutes: Number(minutes), model: model.trim() || null }
  function read(file: File) {
    void action.run(async () => {
      if (file.size > 4 * 1024 ** 2) throw new Error("Choose a Prometheus report of at most 4 MiB.")
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer())
      setReport(await call<RangeReport>("inference_range_import", { text, model: args.model }))
    })
  }
  return <section className="grid min-w-0 gap-3 text-xm" aria-labelledby="prometheus-title">
    <SectionHeader titleId="prometheus-title" title="Prometheus history"
      description="Inspect a previous serving window from a single replica. Query once or open a saved range without connecting."
      actions={report && <Button size="sm" variant="ghost" onClick={() => { setReport(undefined); setReview(undefined); action.clear() }}>Clear history</Button>} />
    {report ? <History report={report} /> : review ? <div className="grid min-w-0 gap-2 text-xs leading-5">
      <p className="font-medium">{review.host ? "SSH to " + review.host : "This computer"} · GET {review.address}/api/v1/query_range</p>
      <p>{when(review.start * 1000)} – {when(review.end * 1000)} · {review.step} s step and lookback · No credentials</p>
      <code className="max-h-32 overflow-y-auto rounded-md bg-muted p-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{review.query}</code>
      <p>Fetch metrics for all models on this instance. {args.model ? "Filter locally to " + args.model + "." : "The instance must expose one model."} No prompts or model requests.</p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" loading={action.going} onClick={() => void action.run(async () => {
          setReport(await call<RangeReport>("inference_range", { ...args, stamp: review.stamp, end: review.end, approved: true }))
        })}>Fetch history</Button>
        <Button size="sm" variant="outline" disabled={action.going} onClick={() => { setReview(undefined); action.clear() }}>Edit query</Button>
      </div>
    </div> : <>
      <fieldset disabled={action.going} className="flex min-w-0 flex-wrap items-end gap-3">
        <div className="grid min-w-0 flex-1 basis-40 gap-1">
          <span>Prometheus host</span>
          <Select value={host} onValueChange={choose} disabled={action.going}>
            <SelectTrigger aria-label="Prometheus host" className="w-full"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="local">This computer</SelectItem>
              {data?.computers.map(c => <SelectItem key={c.name} value={"ssh:" + c.name}>{c.name} · SSH</SelectItem>)}
            </SelectContent>
          </Select>
        </div>
        <label className="grid w-28 gap-1">Metrics port<Input type="number" min="1" max="65535" value={port} onChange={e => setPort(e.target.value)} /></label>
        <label className="grid min-w-0 flex-1 basis-40 gap-1">Instance label<Input placeholder="worker:8000" value={instance} maxLength={256} autoComplete="off" onChange={e => setInstance(e.target.value)} /></label>
        <label className="grid min-w-0 flex-1 basis-32 gap-1">Model label<Input placeholder="Auto" value={model} maxLength={256} autoComplete="off" onChange={e => setModel(e.target.value)} /></label>
        <div className="grid gap-1">
          <span>Last</span>
          <Select value={minutes} onValueChange={setMinutes} disabled={action.going}>
            <SelectTrigger aria-label="History window"><SelectValue /></SelectTrigger>
            <SelectContent>{[5, 15, 30, 60].map(n => <SelectItem key={n} value={String(n)}>{n} minutes</SelectItem>)}</SelectContent>
          </Select>
        </div>
        <Button size="sm" disabled={!args.instance || action.going} onClick={() => void action.run(async () => {
          setReview(await call<Scope>("inference_range_preview", args))
        })}>Review query</Button>
      </fieldset>
      <Dropzone inputLabel="Prometheus range JSON" accept=".json" disabled={action.going} onFiles={([file]) => read(file)}
        onReject={() => void action.run(async () => { throw new Error("Choose one JSON report.") })}
        className="min-h-0 flex-row flex-wrap justify-between gap-2 rounded-lg border-border bg-transparent p-3 text-left">
        <span className="min-w-0 flex-1 basis-56 text-xs leading-5 text-muted-foreground">Prometheus query_range JSON · 4 MiB max · Parsed by Loopomi’s local service. Only the model filter applies.</span>
        <DropzoneTrigger size="sm">Open range JSON</DropzoneTrigger>
      </Dropzone>
    </>}
    <ProblemNote problem={action.problem} />
  </section>
}
