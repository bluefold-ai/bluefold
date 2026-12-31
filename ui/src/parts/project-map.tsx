import { type ReactNode, useId, useLayoutEffect, useMemo, useRef, useState } from "react"
import {
  ArrowRight, Bot, Box, Braces, ChartNoAxesCombined, ChevronLeft, ChevronRight, Cpu, Database,
  ChevronDown, ChevronUp, Expand, FolderGit2, Gauge, GraduationCap, Maximize, Minus, Play, Plus, Shrink, Square, Wrench,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import type { ProjectEdge, ProjectNode } from "@/lib/project-overview"
import { modes, type Evidence, type Mode } from "@/lib/project-insights"
import { captions, layout, type Vertex } from "@/lib/project-map-layout"
import type { MapNote } from "@/lib/project-map-notes"
import "@/styles/project-map.css"

type Props = {
  nodes: ProjectNode[]; edges: ProjectEdge[]; selected: string
  mode: Mode; notes: Map<string, MapNote>; citation: (e: Evidence, node: string) => ReactNode
  onSelect: (id: string, inPlace?: boolean) => void; drill: (id: string, view: Mode) => void
  detailed: boolean; setDetailed: (on: boolean) => void
  expanded: Set<string>; expand: (nodes: Set<string>) => void
  reading: boolean; wide: boolean; setWide: (on: boolean) => void
}
const kinds = {
  source: [Braces, "Source"], agent: [Bot, "Agent"], inference: [Gauge, "Inference"],
  training: [GraduationCap, "Post-training"], model: [Box, "Model"], data: [Database, "Data"],
  infra: [Cpu, "Infrastructure"], evidence: [ChartNoAxesCombined, "Evidence"],
} as const

export function ProjectMap({ nodes, edges, selected, onSelect, mode, notes, drill, citation,
  detailed, setDetailed, reading, wide, setWide, expanded, expand }: Props) {
  const inner = mode !== "overview"
  const [heights, measure] = useState(new Map<string, number>())
  const { vertices, links, width, height } = useMemo(() => layout({ nodes, edges }, heights, mode, detailed),
    [nodes, edges, heights, mode, detailed])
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
  const scale = zoom === "fit" ? fit : zoom ?? Math.max(reading ? .73 : detailed ? .85 : .8, fit)
  const minScale = Math.min(.5, fit)
  const limit = (n: number) => Math.max(minScale, Math.min(2, n))

  // Measure unscaled heights so wrapped labels, larger fonts and expanded
  // evidence reflow their own column without moving links off their endpoints.
  useLayoutEffect(() => {
    const el = viewport.current
    if (!el || !detailed) return
    const observer = new ResizeObserver(entries => {
      measure(previous => {
        const next = new Map(previous)
        for (const entry of entries) {
          const card = entry.target as HTMLElement
          next.set(card.dataset.node!, card.offsetHeight)
        }
        return entries.some(e => {
          const id = (e.target as HTMLElement).dataset.node!
          return previous.get(id) !== next.get(id)
        }) ? next : previous
      })
    })
    el.querySelectorAll("[data-node]").forEach(card => observer.observe(card))
    return () => observer.disconnect()
  }, [nodes, detailed])

  useLayoutEffect(() => {
    const el = viewport.current
    if (!el) return
    const resize = () => setFit(Math.max(.1, Math.min(wide ? 1.2 : 1, el.clientWidth / width, el.clientHeight / height)))
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    resize()
    return () => observer.disconnect()
  }, [width, height, wide])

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
    const x = (focus.x + focus.width / 2) * scale, y = focus.y * scale
    const outside = (pos: number, offset: number, size: number, extent: number) =>
      Math.min(pos - offset, offset + size - pos) < extent * scale / 2 + 6
    if (outside(x, el.scrollLeft, el.clientWidth, focus.width)) el.scrollLeft = x - el.clientWidth / 2
    if (outside(y, el.scrollTop, el.clientHeight, focus.height)) el.scrollTop = y - el.clientHeight / 2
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
  const labels = detailed ? captions(links, focus, active) : []
  const caption = (v: Vertex) => v.node.label
  const endpoint = (v: Vertex) => <button type="button" className="truncate focus-ring" title={caption(v)}
    aria-label={"Select linked component " + caption(v)} onClick={() => onSelect(v.node.id)}>{caption(v)}</button>

  return <section className="project-map" data-detailed={detailed} aria-label={inner ? "Component architecture" : "Project architecture"}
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
        <Button type="button" size="xs" variant="ghost" aria-pressed={detailed} aria-label="Show details on map"
          title="Show evidence on nodes and relationships on arrows" className="mr-1 aria-pressed:bg-muted"
          onClick={() => setDetailed(!detailed)}>Details</Button>
        <Button type="button" size="icon-xs" variant="ghost" title="Zoom out (−)" aria-label="Zoom out"
          disabled={scale <= minScale} onClick={() => setZoom(limit(scale - .2))}><Minus /></Button>
        <Button type="button" size="xs" variant="ghost" className="w-12 tabular-nums" title="Actual size" aria-label="Actual size"
          onClick={() => setZoom(1)}>{Math.round(scale * 100)}%</Button>
        <Button type="button" size="icon-xs" variant="ghost" title="Zoom in (+)" aria-label="Zoom in"
          disabled={scale >= 2} onClick={() => setZoom(limit(scale + .2))}><Plus /></Button>
        <Button type="button" size="icon-xs" variant="ghost" title="Fit to view (0)" aria-label="Fit to view"
          onClick={() => setZoom("fit")}><Maximize /></Button>
        <Button type="button" size="icon-xs" variant="ghost" title={wide ? "Restore map" : "Expand map"}
          aria-label={wide ? "Restore map" : "Expand map"} onClick={() => setWide(!wide)}>{wide ? <Shrink /> : <Expand />}</Button>
      </div>
    </div>
    <div ref={viewport} role="group" aria-label="Architecture canvas" tabIndex={0}
      className="project-map-viewport focus-ring" data-pan={scale > fit}
      onPointerDown={event => {
        if (event.button || event.pointerType === "touch" || (event.target as Element).closest("button, a, [data-node]")) return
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
              return <path key={i} d={e.path} stroke={related ? "var(--action-ink)" : "var(--wire)"}
                strokeDasharray={detailed && e.conditional ? "4 3" : undefined} strokeWidth={active === e ? 2 : 1.35} opacity={e === active ? 1 : related ? .75 : .7}
                markerEnd={`url(#${id}${related ? "highlight" : "muted"})`} />
            })}
            {links.map((e, i) => <path key={i} d={e.path} stroke="transparent" strokeWidth="12"
              onPointerEnter={() => setHovered(i)} onPointerLeave={() => setHovered(undefined)}>
              <title>{caption(e.a)} → {e.label} → {caption(e.b)}{e.conditional && " · " + e.text}</title>
            </path>)}
          </svg>
          {labels.map(e => <span key={links.indexOf(e)} className="project-map-caption" data-active={active === e}
            data-conditional={e.conditional} style={{ left: e.labelAt!.x, top: e.labelAt!.y, maxWidth: e.labelAt!.width }}>
            {e.text}</span>)}
          {[...vertices.values()].map((v, i) => {
            const { node } = v
            const note = notes.get(node.id)!
            const [TypeIcon, label] = node.kind === "source" && node.id === "source" ? [FolderGit2, "Project"] as const : kinds[node.kind]
            const Icon = mode !== "flow" ? TypeIcon : node.label === "START" ? Play : node.label === "END" ? Square :
              node.detail === "Tool" ? Wrench : TypeIcon
            const open = expanded.has(node.id)
            const rows = note.rows.slice(0, open ? undefined : note.visible)
            const more = note.rows.length > note.visible || node.label.length > 16 ||
              rows.some(r => r.kind !== "description" && r.text.length + (r.value?.length ?? 0) > (v.width - 54) / 7)
            return <div key={node.id} className="project-map-node" data-node={node.id} data-kind={node.kind}
              data-linked={active?.a === v || active?.b === v} data-selected={v === focus} data-expanded={detailed && open}
              style={{ left: v.x, top: v.y, width: v.width }}>
              <button type="button" className="project-map-main focus-ring"
                aria-pressed={v === focus} aria-label={node.label} aria-describedby={detailed ? id + "-" + i : undefined}
                title={node.label + " · " + node.detail} onClick={() => onSelect(node.id)}>
                <Icon aria-hidden="true" />
                <span className="min-w-0">
                  <strong className="block font-semibold">{node.label}</strong>
                  {!detailed && <span className="block truncate text-xs text-muted-foreground">{inner ? node.detail : label}</span>}
                </span>
              </button>
              {detailed && <>
                {more && <button className="project-map-disclosure focus-ring" aria-expanded={open}
                  aria-label={(open ? "Collapse " : "Expand ") + node.label + " evidence"}
                  title={open ? "Show fewer details" : "Show all details"} onClick={() => {
                    const next = new Set(expanded)
                    if (open) next.delete(node.id)
                    else next.add(node.id)
                    onSelect(node.id, true)
                    expand(next)
                  }}>{open ? <ChevronUp /> : <ChevronDown />}</button>}
                <div className="project-map-rows" id={id + "-" + i}>
                  {rows.map((r, i) => <div key={i} data-row={r.kind ?? "fact"}>
                    <span>{r.text}</span>
                    {r.value != null && <strong>{r.value}</strong>}
                    {r.origin && citation(r.origin, node.id)}
                  </div>)}
                </div>
                {!!note.views.length && <div className="project-map-actions">
                  {note.views.map(view => <button type="button" className="focus-ring" key={view}
                    aria-label={"Show " + modes[view] + " for " + node.label}
                    onClick={() => drill(node.id, view)}>{modes[view]}<ArrowRight /></button>)}
                </div>}
              </>}
            </div>
          })}
        </div>
      </div>
    </div>
    <div className="project-map-relationships">
      {active ? <div className="project-map-link" aria-live="polite">
        {endpoint(active.a)}<ArrowRight aria-hidden /><span>{active.conditional && active.text !== "branch" ? active.text : active.label}</span><ArrowRight aria-hidden />{endpoint(active.b)}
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
