import { useId, useLayoutEffect, useMemo, useRef, useState } from "react"
import {
  ArrowRight, Bot, Box, Braces, ChartNoAxesCombined, ChevronLeft, ChevronRight, Cpu, Database,
  FolderGit2, Gauge, GraduationCap, Maximize, Minus, Plus,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import type { ProjectEdge, ProjectNode } from "@/lib/project-overview"
import "@/styles/project-map.css"

type Graph = { nodes: ProjectNode[]; edges: ProjectEdge[] }
type Props = Graph & { inner?: boolean; selected: string | null; onSelect: (id: string) => void }
type Vertex = { node: ProjectNode; column: number; x: number; y: number }
const cardWidth = 168, cardHeight = 58, gap = 54, pitch = 76, margin = 26
const kinds = {
  source: [Braces, "Source"], agent: [Bot, "Agent"], inference: [Gauge, "Inference"],
  training: [GraduationCap, "Post-training"], model: [Box, "Model"], data: [Database, "Data"],
  infra: [Cpu, "Infrastructure"], evidence: [ChartNoAxesCombined, "Evidence"],
} as const

// Rank by distance from a root. Seed each remaining cycle once. Preserve the
// scanner's direction even for imports within a column or back to an entry.
function layout({ nodes, edges }: Graph) {
  const byId = new Map(nodes.map(node => [node.id, node]))
  const links = edges.filter(e => byId.has(e.source) && byId.has(e.target))
  const targets = new Set(links.map(e => e.target))
  const queue = nodes.filter(n => !targets.has(n.id))
  const ranks = new Map(queue.map(n => [n.id, 0]))
  const columns: ProjectNode[][] = []
  for (let i = 0; i < nodes.length; i++) {
    if (i === queue.length) {
      const seed = nodes.find(n => !ranks.has(n.id))!
      queue.push(seed)
      ranks.set(seed.id, 0)
    }
    const node = queue[i]
    const rank = ranks.get(node.id)!
    const column = columns[rank] ??= []
    column.push(node)
    for (const e of links) if (e.source === node.id && !ranks.has(e.target)) {
      queue.push(byId.get(e.target)!)
      ranks.set(e.target, rank + 1)
    }
  }
  if (!links.length) {
    // A compact grid of independent observations. Never invent relationships.
    const rows = Math.ceil(nodes.length / Math.ceil(Math.sqrt(nodes.length)))
    columns.length = 0
    for (let i = 0; i < nodes.length; i += rows) columns.push(nodes.slice(i, i + rows))
  } else if (columns.length === 2 && columns[0].length === 1 && columns[1].length > 5) {
    // Balance a wide fan around its single root.
    columns.unshift(columns[1].splice(0, Math.floor(columns[1].length / 2)))
  }
  const height = Math.max(1, ...columns.map(c => c.length)) * pitch + margin
  const width = columns.length * (cardWidth + gap) - gap + 2 * margin
  const vertices = new Map<string, Vertex>()
  columns.forEach((col, column) => col.forEach((node, row) => vertices.set(node.id, {
    node, column, x: margin + column * (cardWidth + gap),
    y: Math.round(margin / 2 + (row + .5) * (height - margin) / col.length),
  })))
  return { width, height, vertices, links: links.map(e => ({
    a: vertices.get(e.source)!, b: vertices.get(e.target)!, label: e.label,
  })) }
}

// Adjacent ranks use Bézier curves. Route longer links in the margin so they
// never disappear behind an intermediate node.
function path(a: Vertex, b: Vertex, reciprocal: boolean) {
  const offset = reciprocal ? (a.x < b.x ? -9 : 9) : 0
  const diff = b.column - a.column
  if (a === b) return `M${a.x + cardWidth - 25} ${a.y - 29} c0 -27 47 -22 27 15`
  if (!diff) {
    if (reciprocal && a.y > b.y) return `M${a.x} ${a.y - 8} C${a.x - 26} ${a.y - 8} ${b.x - 26} ${b.y + 8} ${b.x - 3} ${b.y + 8}`
    const x = a.x + cardWidth
    return `M${x} ${a.y - 8} C${x + 26} ${a.y - 8} ${x + 26} ${b.y + 8} ${x + 3} ${b.y + 8}`
  }
  const direction = Math.sign(diff)
  const start = a.x + (diff > 0 ? cardWidth : 0)
  const end = b.x + (diff > 0 ? 0 : cardWidth) - direction * 3
  const half = gap * direction / 2
  if (Math.abs(diff) === 1) return `M${start} ${a.y + offset} C${start + half} ${a.y + offset} ${end - half} ${b.y + offset} ${end} ${b.y + offset}`
  const r = 10 * direction
  return `M${start} ${a.y} h${half - r} q${r} 0 ${r} -10 V20 q0 -10 ${r} -10 H${end - half - r} q${r} 0 ${r} 10 V${b.y - 10} q0 10 ${r} 10 H${end}`
}

export function ProjectMap({ nodes, edges, selected, onSelect, inner }: Props) {
  const { vertices, links, width, height } = useMemo(() => layout({ nodes, edges }), [nodes, edges])
  const wire = useMemo(() => {
    const forward = new Set(links.map(e => JSON.stringify([e.a.node.id, e.b.node.id])))
    return links.map(e => path(e.a, e.b, forward.has(JSON.stringify([e.b.node.id, e.a.node.id]))))
  }, [links])
  const id = useId()
  const viewport = useRef<HTMLDivElement>(null)
  const drag = useRef<{ id: number; x: number; y: number } | null>(null)
  const pinch = useRef<{ x: number; y: number } | null>(null)
  const [fit, setFit] = useState(1)
  const [zoom, setZoom] = useState<number | "fit">()
  const [link, setLink] = useState(0)
  const [hovered, setHovered] = useState<number>()
  const focus = (selected && vertices.get(selected)) || vertices.get(nodes[0]?.id)
  const nearby = links.filter(e => e.a === focus || e.b === focus)
  const highlighted = hovered == null ? undefined : links[hovered]
  const active = highlighted ?? nearby[link]
  const scale = zoom === "fit" ? fit : zoom ?? Math.max(.8, fit)
  const minScale = Math.min(.5, fit)
  const limit = (n: number) => Math.max(minScale, Math.min(2, n))

  useLayoutEffect(() => {
    const el = viewport.current
    if (!el) return
    const resize = () => setFit(Math.max(.1, Math.min(1, el.clientWidth / width, el.clientHeight / height)))
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    resize()
    return () => observer.disconnect()
  }, [width, height])

  useLayoutEffect(() => {
    setLink(0)
    setHovered(undefined)
  }, [focus?.node.id])

  useLayoutEffect(() => {
    const el = viewport.current
    if (!el || !focus) return
    if (pinch.current) {
      el.scrollTo(pinch.current.x, pinch.current.y)
      pinch.current = null
      return
    }
    const x = (focus.x + cardWidth / 2) * scale, y = focus.y * scale
    const outside = (pos: number, offset: number, size: number, extent: number) =>
      Math.min(pos - offset, offset + size - pos) < extent * scale / 2 + 6
    if (outside(x, el.scrollLeft, el.clientWidth, cardWidth)) el.scrollLeft = x - el.clientWidth / 2
    if (outside(y, el.scrollTop, el.clientHeight, cardHeight)) el.scrollTop = y - el.clientHeight / 2
  }, [focus, scale, fit])

  // Native scroll handles unmodified trackpad and touch movement. A trackpad
  // pinch in Chromium arrives as a cancelable Ctrl+wheel gesture.
  useLayoutEffect(() => {
    const el = viewport.current
    if (!el) return
    const wheel = (event: WheelEvent) => {
      if (!event.ctrlKey) return
      event.preventDefault()
      const next = limit(scale * Math.exp(-event.deltaY / 200))
      if (next === scale) return
      const rect = el.getBoundingClientRect()
      const anchor = (pointer: number, scroll: number, size: number, extent: number) => {
        const offset = Math.max(0, size - extent * scale) / 2
        return (scroll + pointer - offset) * next / scale - pointer
      }
      pinch.current = {
        x: anchor(event.clientX - rect.left, el.scrollLeft, el.clientWidth, width),
        y: anchor(event.clientY - rect.top, el.scrollTop, el.clientHeight, height),
      }
      setZoom(next)
    }
    el.addEventListener("wheel", wheel, { passive: false })
    return () => el.removeEventListener("wheel", wheel)
  }, [scale, minScale, width, height])

  if (!focus) return <p className="text-xm text-muted-foreground">No components were detected.</p>
  const caption = (v: Vertex) => v.node.label
  const endpoint = (v: Vertex) => <button type="button" className="truncate focus-ring" title={caption(v)}
    aria-label={"Select linked component " + caption(v)} onClick={() => onSelect(v.node.id)}>{caption(v)}</button>

  return <section className="project-map" aria-label={inner ? "Component architecture" : "Project architecture"}
    onKeyDown={event => {
      if (event.metaKey || event.ctrlKey || event.altKey) return
      if (event.key === "0") setZoom("fit")
      else if (event.key === "+" || event.key === "=") setZoom(limit(scale + .2))
      else if (event.key === "-") setZoom(limit(scale - .2))
      else return
      event.preventDefault()
    }}>
    <div className="project-map-tools">
      <span>{nodes.length} {inner ? "node" : "component"}{nodes.length === 1 ? "" : "s"} · {links.length} link{links.length === 1 ? "" : "s"}</span>
      <div className="flex items-center">
        <Button type="button" size="icon-xs" variant="ghost" title="Zoom out (−)" aria-label="Zoom out"
          disabled={scale <= minScale} onClick={() => setZoom(limit(scale - .2))}><Minus /></Button>
        <Button type="button" size="xs" variant="ghost" className="w-12 tabular-nums" title="Actual size" aria-label="Actual size"
          onClick={() => setZoom(1)}>{Math.round(scale * 100)}%</Button>
        <Button type="button" size="icon-xs" variant="ghost" title="Zoom in (+)" aria-label="Zoom in"
          disabled={scale >= 2} onClick={() => setZoom(limit(scale + .2))}><Plus /></Button>
        <Button type="button" size="icon-xs" variant="ghost" title="Fit to view (0)" aria-label="Fit to view"
          onClick={() => setZoom("fit")}><Maximize /></Button>
      </div>
    </div>
    <div ref={viewport} role="group" aria-label="Architecture canvas" tabIndex={0}
      className="project-map-viewport focus-ring" data-pan={scale > fit}
      onPointerDown={event => {
        if (event.button || event.pointerType === "touch" || (event.target as Element).closest("button")) return
        const el = event.currentTarget
        drag.current = { id: event.pointerId, x: el.scrollLeft + event.clientX, y: el.scrollTop + event.clientY }
        el.setPointerCapture(event.pointerId)
      }}
      onPointerMove={event => {
        const start = drag.current
        if (!start || start.id !== event.pointerId) return
        event.currentTarget.scrollTo(start.x - event.clientX, start.y - event.clientY)
      }}
      onLostPointerCapture={() => { drag.current = null }}>
      <div className="relative m-auto flex-none overflow-clip" style={{ width: width * scale, height: height * scale }}>
        <div className="absolute origin-top-left" style={{ width, height, transform: `scale(${scale})` }}>
          <svg width={width} height={height} aria-hidden="true" fill="none">
            <defs>{["muted", "highlight"].map(color => <marker key={color} id={id + color}
              markerWidth="8" markerHeight="9" refX="7" refY="4.5" orient="auto" markerUnits="userSpaceOnUse">
              <path d="M1 1.5 7 4.5 1 7.5" stroke={color === "muted" ? "var(--wire)" : "var(--action-ink)"}
                strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </marker>)}</defs>
            {links.map((e, i) => {
              const related = e.a === focus || e.b === focus || e === active
              return <path key={i} d={wire[i]} stroke={related ? "var(--action-ink)" : "var(--wire)"}
                strokeWidth={active === e ? 2 : 1.35} opacity={e === active ? 1 : related ? .75 : .7}
                markerEnd={`url(#${id}${related ? "highlight" : "muted"})`} />
            })}
            {links.map((e, i) => <path key={i} d={wire[i]} stroke="transparent" strokeWidth="12"
              onPointerEnter={() => setHovered(i)} onPointerLeave={() => setHovered(undefined)}>
              <title>{caption(e.a)} → {e.label} → {caption(e.b)}</title>
            </path>)}
          </svg>
          {[...vertices.values()].map(v => {
            const { node } = v
            const [Icon, label] = node.kind === "source" && node.id === "source" ? [FolderGit2, "Project"] as const : kinds[node.kind]
            return <button type="button" key={node.id} className="project-map-node focus-ring"
              data-node={node.id} data-kind={node.kind} data-linked={active?.a === v || active?.b === v}
              aria-pressed={v === focus} aria-label={node.label} title={node.label + " · " + node.detail}
              onClick={() => onSelect(node.id)}
              style={{ left: v.x, top: v.y - cardHeight / 2, width: cardWidth, height: cardHeight }}>
              <Icon aria-hidden="true" />
              <span className="min-w-0">
                <strong className="block truncate font-semibold">{node.label}</strong>
                <span className="block truncate text-xs text-muted-foreground">{inner ? node.detail : label}</span>
              </span>
            </button>
          })}
        </div>
      </div>
    </div>
    <div className="project-map-relationships">
      {active ? <div className="project-map-link" aria-live="polite">
        {endpoint(active.a)}<ArrowRight aria-hidden /><span>{active.label}</span><ArrowRight aria-hidden />{endpoint(active.b)}
      </div> : <span className="min-w-0 truncate">No links detected for {focus.node.label}.</span>}
      {nearby.length > 1 && <div className="flex shrink-0 items-center gap-0.5 tabular-nums">
        <Button type="button" size="icon-xs" variant="ghost" aria-label="Previous link" title="Previous link"
          onClick={() => setLink((link + nearby.length - 1) % nearby.length)}><ChevronLeft /></Button>
        <span>{link % nearby.length + 1} / {nearby.length}</span>
        <Button type="button" size="icon-xs" variant="ghost" aria-label="Next link" title="Next link"
          onClick={() => setLink((link + 1) % nearby.length)}><ChevronRight /></Button>
      </div>}
    </div>
  </section>
}
