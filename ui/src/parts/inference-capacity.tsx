import { useState } from "react"
import { FlaskConical, RotateCcw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  bounds, capacity, capacityTrial, dimensions, poolLimit, startingShape, trafficModel, variables,
  type CapacityTrial, type Change, type Inputs,
} from "@/lib/inference-codesign"
import { fmt, size } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { ResourceBars } from "./inference-stage-evidence"
import { FlowPicker } from "./inference-flow-benchmark"

const fields = Object.keys(dimensions) as (keyof Inputs)[]

function Field({ label, value, set, hint }: { label: string; value: string; set: (n: string) => void; hint?: string }) {
  return <label className="grid min-w-0 gap-1 text-xs">
    <span>{label}</span>
    <Input type="number" size="sm" aria-label={label} value={value} placeholder={hint ?? "Unknown"} min="0"
      step="any" onChange={e => set(e.target.value)} />
  </label>
}

export function Capacity({ s, review }: { s: FlowSnapshot; review: (trial: CapacityTrial) => void }) {
  const [draft, edit] = useState<Partial<Record<keyof Inputs, string>>>({})
  const [variable, setVariable] = useState<Change>("batch")
  const [target, setTarget] = useState("")
  const [pool, setPool] = useState("")
  const [weights, setWeights] = useState("")
  const [speed, setSpeed] = useState<string>()
  const original = startingShape(s)
  const value = (k: keyof Inputs) => draft[k] ?? String(original[k] ?? "")
  const base = Object.fromEntries(fields.map(k => [k, Number(value(k))])) as Inputs
  const candidate = { ...base, [variable]: Number(target) }
  const qHeads = s.trace?.report.heads ?? (typeof s.config.queryHeads === "number" ? s.config.queryHeads : undefined)
  const first = capacity(base, qHeads)
  const next = target ? capacity(candidate, qHeads) : undefined
  const board = s.gpu?.architecture.profile
  const bandwidth = speed ?? String(board?.bandwidthGBs ?? "")
  const valid = first.reserved != null
  const model = valid ? trafficModel(first.payload, Number(weights), Number(bandwidth)) : null
  const changed = next?.payload ? trafficModel(next.payload, Number(weights), Number(bandwidth)) : null
  const notes = [...new Set([...bounds(base, s.config), ...target ? bounds(candidate, s.config) : []])]
  const peak = Math.max(first.reserved ?? 0, next?.reserved ?? 0)
  const max = first.reserved && poolLimit(first.reserved / base.batch, Number(pool))
  const alt = next?.reserved && poolLimit(next.reserved / candidate.batch, Number(pool))
  const plan = next && capacityTrial(base, variable, candidate[variable], qHeads)
  const rows = [
    ["KV heads / rank", fmt(first.localHeads), fmt(next?.localHeads)],
    ["Bytes / token / rank", size(first.perToken), size(next?.perToken)],
    ["Blocks / sequence", fmt(first.blocks), fmt(next?.blocks)],
    ["KV payload / rank", size(first.payload), size(next?.payload)],
    ["Block padding / rank", size(first.waste), size(next?.waste)],
    ["Reserved / rank", size(first.reserved), size(next?.reserved)],
    ["Across all ranks", size(first.total), size(next?.total)],
  ]
  return <section className="cd-body" aria-label="KV capacity model">
    <div className="cd-row"><h3>KV capacity per rank</h3>
      <Button variant="ghost" size="xs" onClick={() => { edit({}); setTarget(""); setSpeed(undefined); setWeights(""); setPool(""); setVariable("batch") }}>
        <RotateCcw />Reset model</Button></div>
    <p>What if all sequences held the same context? Edit the assumptions below. The server stays unchanged.</p>
    <p className="cd-muted">{s.trace ? "This trace uses FP16. A one-token block models the payload without padding. " +
      (s.trace.trial.cache ? "" : "KV is off in this trial. These are hypothetical KV-on values.") :
      "Uniform full attention only. Excludes prefix sharing, sliding windows, MLA, allocator overhead and weights."}</p>
    <div className="cd-fields">{fields.map(k => <Field key={k} label={dimensions[k]} value={value(k)}
      set={v => edit(old => ({ ...old, [k]: v }))} />)}</div>
    <p className="cd-muted">From {s.source === "example" ? "the example" : s.trace ? "the trace" : "this capture"} · {fields.filter(k => original[k] != null && draft[k] == null).map(k => dimensions[k]).join(", ") || "No automatic values"}</p>
    {first.error ? <p role="status">{first.error}</p> : <>
      <div className="cd-change">
        <div className="grid min-w-0 gap-1 text-xs">Change one input
          <FlowPicker label="Change one input" options={variables.map(k => [k, dimensions[k]])} value={variable}
            change={k => { setVariable(k as Change); setTarget("") }} /></div>
        <Field label="Candidate value" hint={"Current " + base[variable]} value={target} set={setTarget} />
      </div>
      {next?.error && <p role="status">{next.error}</p>}
      {first.reserved != null && next?.reserved != null && <ResourceBars rows={[
        ["Current / rank", size(first.reserved), first.reserved / peak],
        ["Candidate / rank", size(next.reserved), next.reserved / peak],
      ]}/>}
      {plan && <Button variant="secondary" onClick={() => review({ ...plan, model: [plan.model, ...notes].join("\n") })}>
        <FlaskConical/>Review modeled change</Button>}
      <table className="cd-table"><thead><tr><th>Estimate</th><th>Current</th><th>Candidate</th></tr></thead>
        <tbody>{rows.map(([name, a, b]) => <tr key={name}><th scope="row">{name}</th><td>{a}</td><td>{b}</td></tr>)}</tbody></table>
      {first.reserved != null && next?.reserved != null && <p className="cd-emphasis" role="status">
        {fmt((next.reserved / first.reserved - 1) * 100, "%")} change per rank · {fmt(base.tp * base.pp)} → {fmt(candidate.tp * candidate.pp)} ranks
      </p>}
      {Math.max(first.copies ?? 0, next?.copies ?? 0) > 1 && <p>TP exceeds the KV head count. The model replicates heads, so per-rank KV cannot shrink below one head per layer.</p>}
      {notes.map(note => <p key={note} className="text-warning">{note}</p>)}
      <details><summary>How the estimate works</summary><p>Each token stores keys and values. Multiply 2 × layers per stage × local KV heads × head dimension × bytes. Round each sequence up to whole blocks. This assumes even sharding and no context parallelism. Confirm query-head divisibility and available memory on every rank.</p></details>
      <h3>How many sequences fit?</h3>
      <p className="cd-muted">Use the KV pool available to one rank after reserving space for weights and other allocations. Read it from the worker. Total VRAM and free VRAM cannot determine this budget.</p>
      <Field label="Usable KV pool / rank (GiB)" value={pool} set={setPool}/>
      {pool && (max == null ? <p>Enter a positive pool size within the supported range.</p> :
        <p className="cd-emphasis" role="status">Memory-only limit · {fmt(max)}{alt != null && <> → {fmt(alt)}</>} sequences at the same budget.
          {max < base.batch && " Current batch exceeds this pool."}
          {alt != null && alt < candidate.batch && " Candidate exceeds this pool."}
          {typeof s.config.maxSequences === "number" && " Scheduler limit · " + s.config.maxSequences + "."}</p>)}
      <h3>Decode traffic model</h3>
      <p>Assume one read of active local weights and all resident K/V per decode step. Supply weight size per rank and a bandwidth reference.</p>
      <div className="cd-change">
        <Field label="Active weights / rank (GiB)" value={weights} set={setWeights} />
        <Field label="Bandwidth (GB/s)" value={bandwidth} set={setSpeed} />
      </div>
      {board && speed == null && <p className="cd-muted">Catalog peak for {board.name}. Replace with sustained bandwidth for this workload.</p>}
      {model ? <p role="status">Read volume · {size(model.total)} per rank ({fmt(model.kvShare, "%")} KV). Transfer time at this rate · {fmt(model.ms, " ms")}{changed && variable !== "tp" && variable !== "pp" && <> → {fmt(changed.ms, " ms")}</>}.</p>
        : weights && bandwidth && <p>Use positive values within the supported range.</p>}
      {model && changed && (variable === "tp" || variable === "pp") && <p>Per-rank weights and available bandwidth can change with placement. Only the current traffic model is shown.</p>}
      <p className="cd-muted">This estimates traffic only. Cache reuse, extra reads, synchronization, compute and communication can change measured latency.</p>
    </>}
  </section>
}
