import { useLayoutEffect, useState } from "react"
import { ended, useCall } from "@/api"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { fmt } from "@/lib/inference-flow"
import { benchmarkLevels, benchmarkSnapshot, outcomes, type RequestPair, type SavedBenchmark, type Side } from "@/lib/inference-flow-benchmark"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { ProblemNote } from "@/parts/state"
import { at, go } from "@/route"

type Change = (snapshot: FlowSnapshot | null) => void
type Entry = {
  id: string; workspace: string; kind: string; status: string; archived: boolean; title: string; updatedAt: string
}
const link = "rounded-sm text-action-ink underline-offset-2 focus-ring hover:underline"

export function FlowPicker({ label, value, options, change }: {
  label: string; value: string; options: [string, string][]; change: (next: string) => void
}) {
  const selected = options.some(([key]) => key === value)
  return <Select value={selected ? value : ""} onValueChange={change} disabled={selected && options.length === 1}>
    <SelectTrigger size="sm" aria-label={label} className="min-w-0 max-w-[min(20rem,100%)] text-xs">
      <SelectValue placeholder={label} />
    </SelectTrigger>
    <SelectContent position="popper" className="max-w-[min(32rem,90vw)]">
      {options.map(([key, text]) => <SelectItem key={key} value={key} className="*:last:min-w-0">
        <span className="truncate" title={text}>{text}</span>
      </SelectItem>)}
    </SelectContent>
  </Select>
}

function PairTiming({ pair, side, choose }: { pair: RequestPair; side: Side; choose: (side: Side) => void }) {
  const { before, after } = pair
  if (!before || !after || before.status === "error" || after.status === "error") return null
  const columns = [
    ["outputTokens", "Output", " tok"], ["prefillMs", "Prefill", " ms"], ["decodeMs", "Decode", " ms"],
    ["serverTtftMs", "Server TTFT", " ms"], ["elapsedMs", "Client total", " ms"],
  ] as const
  const visible = columns.filter(([key]) => before[key] != null || after[key] != null)
  return <div className="flow-pair" role="group" aria-label="Same case comparison">
    <table>
      <thead><tr><th>Target</th><th>Answer</th>
        {visible.map(([key, title]) => <th key={key}>{title}</th>)}
      </tr></thead>
      <tbody>{(["before", "after"] as const).map(key => {
        const row = pair[key]!
        return <tr key={key}>
          <th scope="row"><button onClick={() => choose(key)} aria-pressed={side === key}
            className="text-action-ink hover:underline aria-pressed:font-semibold focus-ring">
            {key === "before" ? "Baseline" : "Candidate"}</button></th>
          <td className={row.status === "failed" || row.status === "capped" ? "font-medium text-warning" : ""}>
            {row.status !== "error" && outcomes[row.status]}</td>
          {visible.map(([field, , unit]) => <td key={field}>{fmt(row[field], unit)}</td>)}
        </tr>
      })}</tbody>
    </table>
  </div>
}

function Requests({ project, run, onChange }: { project: string; run: SavedBenchmark; onChange: Change }) {
  const levels = benchmarkLevels(run)
  const [level, setLevel] = useState(levels[0])
  const [index, setIndex] = useState(0)
  const [attempt, setAttempt] = useState(0)
  const [side, setSide] = useState<Side>("before")
  const { data, problem } = useCall<RequestPair>("benchmark_case", { project, id: run.id, case: index, attempt, level })

  useLayoutEffect(() => {
    onChange(data ? benchmarkSnapshot(run, data, side, index, attempt, level) : null)
    return () => onChange(null)
  }, [run, data, side, index, attempt, level, onChange])

  return <>
    <FlowPicker label="Target" value={side} options={[["before", "Baseline"], ["after", "Candidate"]]}
      change={next => setSide(next === "before" ? "before" : "after")} />
    {levels.length > 0 && <FlowPicker label={run.readingLoop ? "Candidate concurrency" : "Concurrency"} value={String(level)}
      options={levels.map(n => [String(n), (run.readingLoop ? "Candidate load " : "Concurrency ") + n])}
      change={next => setLevel(Number(next))} />}
    <FlowPicker label="Case" value={String(index)} options={run.names.map((_, i) => [String(i), "Case " + (i + 1)])}
      change={next => setIndex(Number(next))} />
    {run.config.repeats > 1 && <FlowPicker label="Attempt" value={String(attempt)}
      options={Array.from({ length: run.config.repeats }, (_, i) => [String(i), "Attempt " + (i + 1)])}
      change={next => setAttempt(Number(next))} />}
    {problem ? <ProblemNote problem={problem} /> : !data ? <span role="status">Loading request…</span>
      : !data[side] ? <span role="status">No saved request here. Choose another target or case.</span>
      : data[side].status === "error" ? <span role="status">This request failed. Check the error in results or choose another request.</span>
      : <PairTiming pair={data} side={side} choose={setSide} />}
  </>
}

export function FlowBenchmark({ project, id, onChange }: { project: string | null; id?: string; onChange: Change }) {
  const entries = useCall<Entry[]>(project ? "project_experiments" : null, { project })
  const runs = entries.data?.filter(row => row.workspace === "inference" && ["benchmark", "optimization"].includes(row.kind) &&
    (row.id === id || (!row.archived && row.status !== "running")))
  const selected = id ?? runs?.[0]?.id
  const { data, problem } = useCall<SavedBenchmark>(project && selected ? "benchmark_result" : null, { project, id: selected })

  if (!project) return <p className="text-xs text-muted-foreground">Open a project to inspect its saved benchmark requests.</p>
  if (!selected && entries.problem) return <ProblemNote problem={entries.problem} />
  if (!selected && !runs) return <p role="status">Loading benchmarks…</p>
  if (!selected) return <p className="text-xs text-muted-foreground">No completed benchmarks in this project.{" "}
    <a className={link} href={at("benchmark")}>Set up a benchmark</a></p>
  return <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs text-muted-foreground">
    {!!runs?.length && <FlowPicker label="Benchmark run" value={selected}
      options={runs.map(row => [row.id, new Date(row.updatedAt).toLocaleString("en") + " · " + row.title])}
      change={next => go("inference", "flow", next)} />}
    {problem ? <ProblemNote problem={problem} /> : !data ? <span role="status">Loading benchmark…</span>
      : !ended(data.state) ? <span>Reopen this flow when the benchmark finishes.</span>
      : data.readingLoop && !data.readingLoop.rounds.length ? <span>No rounds were recorded.</span>
      : <Requests key={selected} project={project} run={data} onChange={onChange} />}
    <a className={link} href={at("benchmark", selected)}>View results</a>
    {data?.stale && <span className="text-warning">The workload changed. Measurements reflect the saved run.</span>}
  </div>
}
