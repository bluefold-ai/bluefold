import { useState } from "react"
import { aligned } from "@/lib/inference-codesign"
import { fmt } from "@/lib/inference-flow"
import type { Axis, Path } from "@/lib/inference-paths"
import { FlowPicker } from "./inference-flow-benchmark"

export type SeriesPoint = { at: number; path: Path }
const clock = (at: number) => new Date(at).toLocaleTimeString("en-GB")
const candidates = (rows: Axis[], series: SeriesPoint[], side: "software" | "hardware") =>
  rows.flatMap(([label, , unit, kind], i) => {
    if (kind === "spec") return []
    const values = new Set(series.flatMap(p => {
      const point = p.path[side][i]
      return point?.[0] === label && point[2] === unit && point[1] != null ? [point[1]] : []
    }))
    return values.size ? [{ i, label, varying: values.size > 1 }] : []
  })

function counter(options: ReturnType<typeof candidates>, picked: string) {
  return (options.find(x => String(x.i) === picked) ?? options.find(x => x.varying) ?? options[0]).i
}

export function PairChart({ path, series, stamp, select, interval }: {
  path: Path; series: SeriesPoint[]; stamp: number; select: (index: number) => void; interval: number
}) {
  const [first, setFirst] = useState("")
  const [second, setSecond] = useState("")
  const software = candidates(path.software, series, "software")
  const hardware = candidates(path.hardware, series, "hardware")
  if (!software.length || !hardware.length) return <p className="cd-muted">
    {!software.length ? "No engine samples for this path. Check the serving metrics endpoint." :
      path.id === "links" ? "Collect GPU topology and link counters to compare transfers." :
      "Collect GPU readings on the worker. SM, tensor and DRAM activity require DCGM counters."}
  </p>
  const a = counter(software, first), b = counter(hardware, second)
  function match(p: Path, side: "software" | "hardware", index: number) {
    const axis = p[side][index], expected = path[side][index]
    return axis?.[0] === expected[0] && axis[2] === expected[2] ? axis[1] : undefined
  }
  const points = series.map(({ at, path }) => ({ at, a: match(path, "software", a), b: match(path, "hardware", b) }))
  const { n, r } = aligned(points)
  const start = points[0].at, end = points.at(-1)!.at
  const x = (at: number) => 100 * (at - start) / Math.max(1, end - start)
  const active = points.findIndex(p => p.at === stamp)
  const plot = (key: "a" | "b", field: Axis) => {
    const max = field[2] === "%" ? 100 : Math.max(.001, ...points.map(p => p[key] ?? 0))
    const y = (v: number) => 44 - 40 * v / max
    return <div className={"cd-track cd-track-" + key}>
      <div className="cd-row">
        <FlowPicker label={key === "a" ? "Software counter" : "Hardware counter"} options={(key === "a" ? software : hardware).map(o => [String(o.i), o.label])}
          value={String(key === "a" ? a : b)} change={key === "a" ? setFirst : setSecond} />
        <strong>{fmt(field[1], field[2])}</strong>
      </div>
      <svg viewBox="0 0 100 48" preserveAspectRatio="none" aria-hidden="true" onClick={event => {
        const rect = event.currentTarget.getBoundingClientRect()
        const t = start + (end - start) * (event.clientX - rect.left) / rect.width
        select(points.reduce((best, p, i) => Math.abs(p.at - t) < Math.abs(points[best].at - t) ? i : best, 0))
      }}>
        {points.map((p, i) => {
          const v = p[key], prev = points[i - 1], before = prev?.[key]
          if (v == null) return null
          const gap = before == null || p.at - prev.at > 1000 * (interval + 8)
          return <line key={i} x1={gap ? x(p.at) : x(prev.at)} x2={x(p.at)} y1={y(gap ? v : before!)} y2={y(v)}
            stroke="currentColor" strokeLinecap="round" vectorEffect="non-scaling-stroke" strokeWidth={gap ? 3 : 1.8} />
        })}
        {active >= 0 && <path d={"M" + x(stamp) + " 0V48"} vectorEffect="non-scaling-stroke" stroke="var(--foreground)" opacity=".5" />}
      </svg>
    </div>
  }
  return <section className="cd-pair" aria-label="Aligned engine and GPU readings">
    {plot("a", path.software[a])}
    {plot("b", path.hardware[b])}
    <div className="cd-row cd-muted"><span>{clock(start)}</span><span>{clock(end)}</span></div>
    {points.length > 1 && <input type="range" aria-label="Inspect aligned sample" min={0} max={points.length - 1} step={1}
      value={Math.max(0, active)} aria-valuetext={active < 0 ? "Outside window" : clock(stamp)}
      onChange={e => select(Number(e.target.value))} />}
    <p className="cd-muted">{n} matched polls · {n < 6 ? "Need 6 for correlation" : r == null ? "One series is constant" :
      "Pearson r = " + r.toFixed(2) + " · Association only"}. Independent scales. {active < 0 && "Pinned sample outside the current window."}</p>
  </section>
}

export function Readings({ label, axes, before }: { label: string; axes: Axis[]; before?: Axis[] }) {
  const missing: string[] = []
  return <section className="cd-readings">
    <h4>{label}</h4>
    <dl>{axes.map(([name, v, unit], i) => {
      const previous = before?.[i]
      if (v == null && previous?.[1] == null) {
        if (axes[i][3] !== "spec") missing.push(name)
        return null
      }
      return <div key={name}><dt>{name}</dt><dd>
        {previous && previous[0] === name && previous[2] === unit && <span className="cd-muted">{fmt(previous[1], unit)} → </span>}
        {fmt(v, unit)}
      </dd></div>
    })}</dl>
    {missing.length > 0 && <details className="cd-muted"><summary>{missing.length} unavailable</summary><p>{missing.join(" · ")}</p></details>}
  </section>
}
