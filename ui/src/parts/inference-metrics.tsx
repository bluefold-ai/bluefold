import type { Distribution } from "@/lib/vllm"
import { number } from "@/lib/words"
import { MetricExplorer } from "./metric-explorer"

const catalog = [
  ["latencyMs", "Total latency", "Client timing", "Time from sending the request to receiving the complete reply, including transport."],
  ["ttftMs", "First token (TTFT)", "Client timing", "Client wait for the start of the response. Loopomi times the first visible text. Imported reports use the benchmark client’s own clock."],
  ["tpotMs", "Time per output token", "Client timing", "TPOT divides the time after the first token by the remaining token count. It includes trailing overhead and requires first-token timing and at least two output tokens."],
  ["maxTextGapMs", "Longest text pause", "Client timing", "Longest interval between consecutive visible text chunks per reply. One chunk may contain multiple tokens."],
  ["clientQueueMs", "Client queue", "Client timing", "Time waiting at the load generator before dispatch. This delay is separate from total request latency."],
  ["inputTokens", "Input tokens", "Workload", "Prompt length per request. Compare similar prompt lengths before investigating a change in first-token time."],
  ["outputTokens", "Output tokens", "Workload", "Generated tokens per reply. Shorter replies can reduce latency. Check truncation and correctness on the same cases."],
  ["serverQueueMs", "Server queue", "Engine timing", "Time the request waited in the scheduler queue. Compare with arrival rate and running requests over the same window."],
  ["serverTtftMs", "Server TTFT", "Engine timing", "The server’s time to first output token. The first token can be hidden reasoning. Subtracting two percentiles cannot isolate network time."],
] as const

export type Distributions = Partial<Record<typeof catalog[number][0], Distribution>>
type Sample = { name: string; measurements: Distributions }
const stats = [["mean", "Mean"], ["p50", "P50"], ["p95", "P95"], ["p99", "P99"]] as const

function Breakdown({ series, expected, unit }: {
  series: { name: string; data: Distribution | undefined }[]
  expected: number; unit: string
}) {
  const peak = Math.max(0, ...series.flatMap(({ data }) => stats.map(([stat]) => data?.[stat] ?? 0)))
  const partial = series.some(s => s.data?.count !== expected)
  const sparse = series.some(s => s.data && s.data.count > 0 && s.data.count < 100)
  return <>
    <div className="flex flex-wrap gap-x-5 gap-y-1 border-y py-2 text-xs tabular-nums">
      {series.map(({ name, data }, i) => <span key={name} className="inline-flex items-center gap-1.5">
        <span className={"size-2 rounded-sm " + (i ? "bg-foreground/55" : "bg-chart-4")} />
        {name} · {data?.count ?? 0}/{expected} measured
      </span>)}
    </div>
    <table className="w-full text-right text-xs tabular-nums" aria-label="Request distribution">
      <thead className="text-muted-foreground"><tr className="[&>th]:pb-1.5 [&>th]:font-medium">
        <th className="text-left" scope="col">Statistic</th><th className="w-[39%]" aria-label="Relative magnitude" scope="col" />
        {series.map(({ name }) => <th scope="col" key={name}>{name}</th>)}
      </tr></thead>
      <tbody>{stats.map(([stat, label]) => <tr key={stat} className="border-t">
        <th scope="row" className="py-3.5 text-left font-medium">{label}</th>
        <td className="px-3"><div className="grid gap-1" aria-hidden>
          {series.map(({ name, data }, i) => <div key={name} className="h-1.5 overflow-hidden rounded-sm bg-muted">
            {data?.[stat] != null && <div className={i ? "h-full bg-foreground/55" : "h-full bg-chart-4"}
              style={{ width: (peak ? data[stat] * 100 / peak : 0) + "%" }} />}
          </div>)}
        </div></td>
        {series.map(({ name, data }) => <td key={name} className="pl-1">{data?.[stat] == null ? "—" :
          number(Number(data[stat].toPrecision(5))) + unit}</td>)}
      </tr>)}</tbody>
    </table>
    <div className="grid gap-1 text-xs leading-5 text-muted-foreground">
      <p>Percentiles use the nearest rank across measured completions only. Missing readings stay unavailable.</p>
      {partial && <p className="text-warning">Partial coverage. Check the measured counts before comparing these values.</p>}
      {sparse && <p>With fewer than 100 readings, P99 is the slowest or largest measured value.</p>}
    </div>
  </>
}

export function InferenceMetrics({ samples, expected }: { samples: Sample[]; expected: number }) {
  const items = catalog.flatMap(([key, label, group, detail]) => {
    const series = samples.map(s => ({ name: s.name, data: s.measurements[key] }))
    const tokens = key === "inputTokens" || key === "outputTokens"
    return series.some(s => s.data?.count) ? [{ key, label, group, detail, series, tokens, source: key === "tpotMs" ? "TPOT" : key }] : []
  })
  return <MetricExplorer title="Inference metrics" description="Select a measurement to inspect the distribution and sample coverage." items={items}>
    {m => <>
      <div className="grid gap-1">
        <h3 className="text-sm font-medium">{m.label} · {m.tokens ? "tokens per request" : "milliseconds"}</h3>
        <p className="text-xs leading-5 text-muted-foreground">{m.detail}</p>
      </div>
      <Breakdown series={m.series} expected={expected} unit={m.tokens ? "" : " ms"} />
    </>}
  </MetricExplorer>
}
