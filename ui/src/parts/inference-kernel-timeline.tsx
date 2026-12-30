import { useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from "react"
import { ChevronLeft, ChevronRight, ZoomIn, ZoomOut } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { KernelCapture, KernelLaunch } from "@/lib/inference-kernels"
import "@/styles/inference-kernel-timeline.css"

type Props = {
  capture: KernelCapture
  launches: KernelLaunch[]
  selected: KernelLaunch
  focusOnMount?: boolean
  onSelect: (launch: KernelLaunch) => void
}

const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 })
const duration = (ns: number) => ns < 1000 ? number.format(ns) + " ns" : number.format(ns / 1000) + " µs"
const laneHeight = 31

function bounds(capture: KernelCapture, launches: KernelLaunch[]) {
  let first = Infinity, last = 0
  const devices = new Set<number>()
  for (const [, , , spec, , , start, time, api, length] of launches) {
    first = Math.min(first, start, api ?? start)
    last = Math.max(last, start + time, (api ?? 0) + (length ?? 0))
    devices.add(capture.specs[spec].device)
  }
  const stream = (l: KernelLaunch) => devices.size > 1 ? "GPU " + capture.specs[l[3]].device + " · " + l[4] : "Stream " + l[4]
  const streams = [...new Set(launches.map(stream))]
  return { first, span: Math.max(1, last - first), stream, streams }
}

type Mark = { launch: KernelLaunch; lane: number; x: number; width: number }

// Limit the DOM for dense imports. Keep the widest visible event starting
// in each horizontal bin. Keyboard navigation still visits every launch.
function timeline(launches: KernelLaunch[], selected: KernelLaunch, zoom: number, data: ReturnType<typeof bounds>) {
  const { stream, streams, first, span } = data
  const activeStream = stream(selected)
  const visible = streams.length <= 3 ? streams :
    [streams[0], streams[0] === activeStream ? streams[1] : activeStream, "+" + (streams.length - 2) + " streams"]
  const lanes = ["CPU API", ...visible]
  const width = span / zoom
  const left = Math.min(span - width, Math.max(0, selected[6] - first - width / 3))
  const marks = new Map<number, Mark>()
  const active: Mark[] = []
  function add(launch: KernelLaunch, lane: number, start: number, length: number) {
    const x = (start - first - left) / width
    const w = length / width
    if (x > 1 || x + w < 0) return
    const mark = { launch, lane, x: Math.max(0, x), width: Math.min(1, x + w) - Math.max(0, x) }
    if (launch === selected) active.push(mark)
    else {
      const key = lane * 1025 + Math.floor(mark.x * 1024)
      if (mark.width > (marks.get(key)?.width ?? -1)) marks.set(key, mark)
    }
  }
  for (const l of launches) {
    if (l[8] != null && l[9] != null) add(l, 0, l[8], l[9])
    const lane = visible.indexOf(stream(l))
    add(l, lane < 0 ? visible.length : lane + 1, l[6], l[7])
  }
  return { lanes, left, width, active, marks: [...marks.values(), ...active] }
}

export function KernelTimeline({ capture, launches, selected, onSelect, focusOnMount }: Props) {
  const [zoom, setZoom] = useState(1)
  const chart = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => { if (focusOnMount) chart.current?.focus() }, [focusOnMount])
  const data = useMemo(() => bounds(capture, launches), [capture, launches])
  const maxZoom = 2 ** Math.min(16, Math.max(0, Math.floor(Math.log2(data.span / 100))))
  const scale = Math.min(zoom, maxZoom)
  const { lanes, left, width, marks, active } = useMemo(
    () => timeline(launches, selected, scale, data), [launches, selected, scale, data])
  const index = launches.indexOf(selected)
  const next = (i: number) => onSelect(launches[Math.max(0, Math.min(launches.length - 1, i))])
  const zoomBy = (factor: number) => setZoom(Math.max(1, Math.min(maxZoom, scale * factor)))
  function keyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.altKey || e.ctrlKey || e.metaKey) return
    switch (e.key) {
      case "ArrowLeft": case "ArrowDown": next(index - 1); break
      case "ArrowRight": case "ArrowUp": next(index + 1); break
      case "Home": next(0); break
      case "End": next(launches.length - 1); break
      case "+": case "=": zoomBy(2); break
      case "-": zoomBy(.5); break
      case "0": setZoom(1); break
      default: return
    }
    e.preventDefault()
    e.stopPropagation()
  }
  // In the gaps allow a few pixels of hit slop, without stretching the timed bars.
  function pick(e: MouseEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    const lane = Math.floor((e.clientY - rect.top - 1) / laneHeight)
    const x = (e.clientX - rect.left) / rect.width
    let nearest: Mark | undefined
    let limit = 6 / rect.width
    for (const mark of marks) {
      if (mark.lane !== lane) continue
      const distance = Math.max(0, mark.x - x, x - mark.x - mark.width)
      if (distance <= limit) { nearest = mark; limit = distance }
    }
    if (nearest) onSelect(nearest.launch)
  }
  const [api, gpu] = active
  const description = (launch: KernelLaunch, lane = 1) => capture.specs[launch[3]].op +
    (lane ? " · GPU " + duration(launch[7]) : " · CPU API " + duration(launch[9]!)) +
    " · Correlation " + launch[5]
  return <section className="kernel-time grid min-w-0 gap-1.5 text-xs tabular-nums" aria-label="CUDA launch timeline">
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
      <div className="flex items-center gap-1">
        <strong>Launch {index + 1} / {launches.length}</strong>
        <Button size="icon-xs" variant="ghost" aria-label="Previous CUDA launch" disabled={!index} onClick={() => next(index - 1)}><ChevronLeft /></Button>
        <Button size="icon-xs" variant="ghost" aria-label="Next CUDA launch" disabled={index === launches.length - 1} onClick={() => next(index + 1)}><ChevronRight /></Button>
      </div>
      <div className="flex items-center gap-1">
        <Button size="icon-xs" variant="ghost" aria-label="Zoom out of launch" disabled={scale === 1} onClick={() => zoomBy(.5)}><ZoomOut /></Button>
        <span>{scale}×</span>
        <Button size="icon-xs" variant="ghost" aria-label="Zoom into launch" disabled={scale >= maxZoom} onClick={() => zoomBy(2)}><ZoomIn /></Button>
        <Button size="xs" variant="ghost" aria-label="Fit timeline" disabled={scale === 1} onClick={() => setZoom(1)}>Fit</Button>
      </div>
    </div>
    <div ref={chart} className="kernel-time-chart focus-ring" tabIndex={0} role="slider" aria-label="CUDA launch"
      aria-valuemin={1} aria-valuemax={launches.length} aria-valuenow={index + 1} aria-valuetext={description(selected)}
      aria-keyshortcuts="ArrowLeft ArrowRight Home End + - 0" onKeyDown={keyDown}>
      <div aria-hidden>
        {lanes.map(name => <div key={name} className="flex items-center truncate" style={{ height: laneHeight }} title={name}>{name}</div>)}
      </div>
      <div className="kernel-time-plot" aria-hidden onClick={pick}>
        {lanes.map(name => <div key={name} style={{ height: laneHeight }} className="border-b" />)}
        {[0, 25, 50, 75, 100].map(x => <span className="kernel-time-tick" key={x} style={{ left: x + "%" }} />)}
        {gpu && <svg className="pointer-events-none absolute inset-0 size-full overflow-visible">
          <line x1={api.x * 100 + "%"} x2={gpu.x * 100 + "%"} y1={laneHeight - 6} y2={gpu.lane * laneHeight + 6}
            stroke="currentColor" strokeWidth="1.5" />
        </svg>}
        {marks.map(({ launch, lane, x, width: w }, i) => <span key={i} data-active={launch === selected}
          className="kernel-time-mark" title={description(launch, lane)}
          style={{ top: lane * laneHeight, height: laneHeight,
            left: x * 100 + "%", width: w * 100 + "%", color: lane ? "var(--success)" : "var(--action-ink)" }} />)}
        <div className="kernel-time-axis">
          <span>{duration(left)}</span><span>{duration(left + width / 2)}</span><span>{duration(left + width)}</span>
        </div>
      </div>
    </div>
    <div className="flex flex-wrap items-center gap-x-4 gap-y-0.5 text-muted-foreground">
      <span>CPU API · {selected[9] == null ? "Unreported" : duration(selected[9]) + (gpu ? "" : " · outside zoom")}</span>
      <span>GPU · {duration(selected[7])}</span>
      <span>Correlation {selected[5]}</span>
      <span className="ml-auto">Start from first event · {selected[8] != null && <>CPU +{duration(selected[8] - data.first)} · </>}GPU +{duration(selected[6] - data.first)}</span>
    </div>
  </section>
}
