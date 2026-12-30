import { useLayoutEffect, useMemo, useRef, useState } from "react"
import { ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { fmt, size } from "@/lib/inference-flow"
import { kernelTotals, type KernelCapture, type KernelLaunch, type KernelStats } from "@/lib/inference-kernels"
import { KernelTimeline } from "./inference-kernel-timeline"

const us = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 })
export const time = (ns: number) => ns >= 1e6 ? us.format(ns / 1e6) + " ms" :
  ns >= 1000 ? us.format(ns / 1000) + " µs" : fmt(ns, " ns")

function symbol(name: string) {
  const plain = name.replace(/^(?:void |std::enable_if<.*?>::type )/, "").replace("at::native::(anonymous namespace)::", "")
  return plain.split(/[<(]/, 1)[0] || name
}

type Props = { capture: KernelCapture; stats: KernelStats }

function Inspector({ capture, stats, row }: Props & { row: KernelLaunch }) {
  const [, , module, index, stream, , , duration] = row
  const spec = capture.specs[index]
  const totals = useMemo(() => kernelTotals(stats.launches), [stats])
  const group = totals.find(t => t.specIndex === index)!
  const fields = [
    ["CPU API", spec.api ?? "—"],
    ["GPU duration", us.format(duration / 1000) + " µs"],
    ["Device / stream", spec.device + " / " + stream],
    ["Share of kernel time", fmt(stats.totalNs ? 100 * duration / stats.totalNs : null, "%")],
    ["Grid · blocks", spec.grid.join(" × ")],
    ["Block · threads", spec.block.join(" × ")],
    ["Registers / thread", fmt(spec.registers)],
    ["Shared / block", size(spec.sharedBytes)],
    ["Threads / block", fmt(spec.block.reduce((a, b) => a * b))],
    ["Est. occupancy", fmt(spec.occupancy, "%")],
  ]
  return <section className="kernel-inspector grid min-w-0 grid-cols-1 content-start gap-2.5" aria-label="Launch details">
    <div className="flex flex-wrap items-center gap-1.5 font-mono">
      <strong>{module}</strong><ArrowRight className="size-3.5 text-muted-foreground" /><span>{spec.op}</span>
    </div>
    <div>
      <div className="flex items-start justify-between gap-2">
        <strong className="font-mono text-success">{symbol(spec.name)}</strong>
        <CopyButton size="icon-xs" label="Copy kernel name" value={spec.name} />
      </div>
      {symbol(spec.name) !== spec.name && <details>
        <summary className="cursor-pointer text-muted-foreground focus-ring">Full kernel name</summary>
        <code className="mt-1 block max-h-24 overflow-y-auto">{spec.name}</code>
      </details>}
    </div>
    <div className="grid grid-cols-1 gap-1 border-y py-2">
      <span className="text-muted-foreground">Operator inputs</span>
      {spec.shapes.length ? <div className="flex max-h-28 flex-wrap gap-x-3 gap-y-1 overflow-auto font-mono">
        {spec.shapes.map((dims, i) => <span key={i}>[{dims.join(", ")}]</span>)}
      </div> : <span>Shapes unavailable</span>}
    </div>
    <dl className="grid grid-cols-2 gap-x-3 gap-y-2">
      {fields.map(([label, value]) => <div key={label}>
        <dt className="text-muted-foreground">{label}</dt><dd className="font-medium">{value}</dd>
      </div>)}
    </dl>
    {group.count > 1 && <p className="border-t pt-2 text-muted-foreground">Same operator, shapes and launch configuration · {fmt(group.count)} calls · {time(group.totalNs)} total</p>}
  </section>
}

// Keep the visible list bounded for custom captures. Selection uses the original
// launch object, even when a correlation ID repeats in another profiler window.
const pageSize = 64
export function Launches({ capture, stats, initial }: Props & { initial?: KernelLaunch }) {
  const { launches } = stats
  const [selected, choose] = useState(() => initial ?? launches.reduce((a, b) => a[7] >= b[7] ? a : b))
  const [query, search] = useState("")
  const [sort, order] = useState("time")
  const [page, jump] = useState<number>()
  const list = useRef<HTMLDivElement>(null)
  const { rows, suggestions } = useMemo(() => {
    const terms = new Set<string>()
    const names = new Map<number, string>()
    const rows = launches.map((row, i) => {
      const spec = capture.specs[row[3]]
      if (!names.has(row[3])) names.set(row[3], symbol(spec.name))
      const name = names.get(row[3])!
      terms.add(row[2]).add(spec.op).add(name)
      return { row, i, spec, name }
    })
    return { rows, suggestions: Array.from(terms) }
  }, [capture, launches])
  const results = useMemo(() => {
    const terms = query.trim().toLowerCase().split(/\s+/)
    const names = new Map<number, string>()
    const hits = query.trim() ? rows.filter(({ row, spec }) => {
      if (!names.has(row[3])) names.set(row[3], (spec.op + " " + spec.name).toLowerCase())
      const op = names.get(row[3])!
      const module = row[2].toLowerCase()
      return terms.every(t => op.includes(t) || module.includes(t))
    }) : [...rows]
    if (sort === "time") hits.sort((a, b) => b.row[7] - a.row[7])
    return hits
  }, [query, rows, sort])
  const position = results.findIndex(hit => hit.row === selected)
  const current = position < 0 ? 0 : Math.floor(position / pageSize)
  const shown = page ?? current
  const max = useMemo(() => launches.reduce((peak, row) => Math.max(peak, row[7]), 1), [launches])
  useLayoutEffect(() => {
    const box = list.current
    if (!box) return
    const active = box.querySelector<HTMLButtonElement>('[aria-pressed="true"]')
    if (!active) { box.scrollTop = 0; return }
    const y = active.offsetTop - box.scrollTop
    if (y < 0 || y + active.offsetHeight > box.clientHeight) box.scrollTop = active.offsetTop - box.clientHeight / 2
  }, [shown, results, selected])
  function select(row: KernelLaunch) {
    if (!results.some(hit => hit.row === row)) search("")
    jump(undefined)
    choose(row)
  }
  return <>
    <KernelTimeline capture={capture} launches={launches} selected={selected} onSelect={select} focusOnMount={!!initial} />
    <div className="kernel-launches border-t">
      <section className="grid min-w-0 grid-cols-1 content-start gap-2 pt-3" aria-label="CUDA launches">
        <div className="flex flex-wrap items-center gap-2">
          <div className="min-w-0 flex-1 basis-52">
            <Input type="search" size="sm" placeholder="Find module, operator or kernel" aria-label="Find CUDA kernels"
              value={query} maxLength={180} suggestions={suggestions} onChange={e => { search(e.target.value); jump(0) }} />
          </div>
          <SegmentedControl aria-label="Launch order" value={sort} onValueChange={value => { order(value); jump(undefined) }}>
            <SegmentedControlItem className="text-xs" value="time">Slowest</SegmentedControlItem>
            <SegmentedControlItem className="text-xs" value="sequence">Sequence</SegmentedControlItem>
          </SegmentedControl>
        </div>
        <div className="flex flex-wrap justify-between gap-x-2 text-muted-foreground">
          <span>{results.length} of {launches.length} launches</span>
          <span>GPU sum {time(stats.totalNs)}{stats.activeNs < stats.totalNs && " · Active " + time(stats.activeNs)}</span>
        </div>
        <div ref={list} className="kernel-rows">
          {!results.length && <p className="py-5 text-center">No matches. Try another operator or clear the search.</p>}
          {results.slice(shown * pageSize, (shown + 1) * pageSize).map(({ row, i, spec, name }) =>
            <button className="focus-ring" key={i} aria-pressed={selected === row} onClick={() => select(row)}
              title={row[2] + " → " + spec.op + " → " + name}>
              <span className="text-muted-foreground">#{i + 1}</span>
              <span className="grid min-w-0 grid-cols-1 text-left">
                <span className="truncate">{row[2]} · {spec.op}</span>
                <span className="truncate font-mono text-muted-foreground">{name}</span>
              </span>
              <span className="kernel-elapsed">{time(row[7])}
                <span style={{ width: row[7] * 100 / max + "%" }} />
              </span>
            </button>)}
        </div>
        {results.length > pageSize && <div className="flex flex-wrap items-center justify-between">
          <Button size="xs" variant="outline" disabled={!shown} onClick={() => jump(shown - 1)}>Previous</Button>
          {position >= 0 && shown !== current && <Button size="xs" variant="ghost" onClick={() => jump(current)}>Show selected</Button>}
          <span>{shown + 1} / {Math.ceil(results.length / pageSize)}</span>
          <Button size="xs" variant="outline" disabled={(shown + 1) * pageSize >= results.length} onClick={() => jump(shown + 1)}>Next</Button>
        </div>}
      </section>
      <Inspector capture={capture} stats={stats} row={selected} />
    </div>
  </>
}
