import { useLayoutEffect, useMemo, useState } from "react"
import { Button } from "@/components/ui/button"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { fmt, size } from "@/lib/inference-flow"
import type { TraceSelection } from "@/lib/inference-trace-flow"
import { TraceKernels } from "./inference-trace-detail"

export type Cell = { token: number; layer: number }
const operations = ["Block", "Attention", "MLP"]
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n))

export function LayerMap({ trace, prefill, cursor, move }: {
  trace: TraceSelection; prefill: boolean; cursor?: Cell; move: (point: Cell) => void
}) {
  const [op, focus] = useState(0)
  const rows = trace.profile.layerUs!
  const start = prefill ? 0 : 1
  const layers = trace.report.layers
  const tokens = prefill ? 1 : rows.length - 1
  // Draw a bounded number of paths even for 128 tokens × 128 layers.
  const { paths, low, high, slowest } = useMemo(() => {
    const data = rows.slice(start, start + tokens).flatMap(row => row.map(cell => cell[op]))
    const low = Math.min(...data), high = Math.max(...data)
    const slow = data.indexOf(high)
    const paths = Array.from({ length: 20 }, () => "")
    data.forEach((n, i) => {
      const k = high > low ? Math.round((paths.length - 1) * (n - low) / (high - low)) : 0
      paths[k] += "M" + i % layers + " " + Math.floor(i / layers) + "h.97v.95h-.97Z"
    })
    const slowest = { token: start + Math.floor(slow / layers), layer: slow % layers }
    return { low, high, slowest, paths }
  }, [rows, layers, start, tokens, op])
  useLayoutEffect(() => {
    if (!cursor) move(slowest)
  }, [cursor, move, slowest])
  const { token, layer } = cursor ?? slowest
  const [block, attention, mlp] = rows[token][layer]
  const description = "Token " + (token + 1) + " · Layer " + (layer + 1)
  return <section aria-label="Token and layer timings" className="cd-map">
    <div className="cd-row">
      <h4>Time by token and layer</h4>
      <SegmentedControl aria-label="Timed operation" value={String(op)} onValueChange={v => focus(Number(v))}>
        {operations.map((o, i) => <SegmentedControlItem value={String(i)} key={o}>{o}</SegmentedControlItem>)}
      </SegmentedControl>
    </div>
    <div className="cd-row cd-muted">
      <span>Layers 1–{layers} →</span><span>{prefill ? "Token 1" : "Tokens 2–" + rows.length + " ↓"}</span>
    </div>
    <svg role="img" aria-label={operations[op] + " time in microseconds. " + description + ". Use the controls below to explore."}
      viewBox={"0 0 " + layers + " " + tokens} preserveAspectRatio="none"
      style={{ height: clamp(tokens * 10, 32, 250) }} onClick={event => {
        const rect = event.currentTarget.getBoundingClientRect()
        move({ layer: clamp(Math.floor((event.clientX - rect.left) / rect.width * layers), 0, layers - 1),
          token: start + clamp(Math.floor((event.clientY - rect.top) / rect.height * tokens), 0, tokens - 1) })
      }}>
      {paths.map((d, i) => d && <path key={i} fill="currentColor" opacity={.1 + .9 * i / (paths.length - 1)} d={d}/>)}
      <rect x={layer} y={token - start} width="1" height="1" fill="none" stroke="var(--foreground)" strokeWidth="2"
        vectorEffect="non-scaling-stroke"/>
    </svg>
    <div className="cd-row cd-muted">
      <div className="cd-scale">{fmt(low)}<i/>{fmt(high, " µs")}</div>
      <Button size="xs" variant="ghost" onClick={() => move(slowest)}>Slowest {operations[op].toLowerCase()}</Button>
    </div>
    <div className="cd-change">
      {!prefill && <label>Token {token + 1}<input type="range" aria-label="Profiled token" value={token + 1} min={2}
        max={rows.length} onChange={e => move({ token: Number(e.target.value) - 1, layer })}/></label>}
      <label>Layer {layer + 1}<input type="range" aria-label="Profiled layer" value={layer + 1} min={1}
        max={layers} onChange={e => move({ token, layer: Number(e.target.value) - 1 })}/></label>
    </div>
    <div role="status"><b>{description}</b>
      <p>Block {fmt(block, " µs")} · Attention {fmt(attention, " µs")} · MLP {fmt(mlp, " µs")}</p>
      <p className="cd-muted">Profiled forward {fmt(trace.profile.forwardMs[token], " ms")} · KV {size(trace.profile.kvBytes[token])}</p>
    </div>
    <TraceKernels trace={trace} index={token} layer={layer}/>
  </section>
}
