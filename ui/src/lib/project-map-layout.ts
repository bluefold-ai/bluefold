import type { Mode } from "./project-insights"
import type { ProjectEdge, ProjectNode } from "./project-overview"

type Graph = { nodes: ProjectNode[]; edges: ProjectEdge[] }
export type Vertex = { node: ProjectNode; column: number; x: number; y: number; width: number; height: number }
const margin = 26

// Rank by distance from a root. Seed each remaining cycle once. Preserve the
// scanner's direction even for imports within a column or back to an entry.
export function layout({ nodes, edges }: Graph, heights: Map<string, number>, mode: Mode, detailed: boolean) {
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
  const flow = detailed && mode === "flow"
  // Keep the exit above returning siblings so the loop can use the bottom margin.
  if (flow) for (const column of columns) column.sort((a, b) => Number(b.label === "END") - Number(a.label === "END"))
  const spacing = flow ? 52 : detailed ? 16 : 18
  const rowHeight = (n: ProjectNode) => detailed ? heights.get(n.id) ?? 94 : 58
  const sizes = columns.map(col => col.reduce((h, n) => h + rowHeight(n) + spacing, -spacing))
  const height = Math.max(58, ...sizes) + 2 * margin
  let width = margin
  const vertices = new Map<string, Vertex>()
  columns.forEach((col, column) => {
    const terminal = (n: ProjectNode) => n.label === "START" || n.label === "END"
    const decision = col.some(n => links.some(e => e.source === n.id && e.label === "may route to"))
    const w = !detailed ? 168 : !flow ? 206 : col.every(terminal) ? 146 : decision ? 242 : 184
    if (column) {
      const conditional = flow && links.some(e => e.label === "may route to" && col.some(n => n.id === e.target))
      width += conditional ? 118 : !detailed ? 54 : mode === "overview" ? 76 : 64
    }
    // Center short columns, spreading siblings apart to leave space for return paths.
    const extra = (height - 2 * margin - sizes[column]) / col.length
    let top = margin + extra / 2
    for (const node of col) {
      const h = rowHeight(node)
      vertices.set(node.id, { node, column, x: width, y: top + h / 2, width: w, height: h })
      top += h + spacing + extra
    }
    width += w
  })
  const directions = new Set(links.map(e => JSON.stringify([e.source, e.target])))
  let bottom = height
  const connections = links.map(e => {
    const a = vertices.get(e.source)!, b = vertices.get(e.target)!
    const reciprocal = a !== b && directions.has(JSON.stringify([e.target, e.source]))
    const back = a.column > b.column
    const text = e.condition ?? (mode !== "flow" ? e.label : e.label === "may route to" ? "branch" :
      back && reciprocal ? "returns" : a.node.label === "START" ? "starts" : "next")
    const reply = flow && reciprocal && a.column === b.column + 1 &&
      columns[a.column].at(-1) === a.node && columns[b.column].at(-1) === b.node
    if (reply) bottom = height + 42
    return { a, b, label: e.label, text, conditional: e.label === "may route to",
      ...route(a, b, reciprocal, detailed, reply ? height + 16 : 0) }
  })
  return { width: width + margin, height: bottom, vertices, links: connections }
}

function route(a: Vertex, b: Vertex, reciprocal: boolean, detailed: boolean, loop: number) {
  const diff = b.column - a.column
  const right = a.x + a.width
  if (a === b) return { path: `M${right - 25} ${a.y - a.height / 2} c0 -26 47 -22 27 15` }
  if (!diff) {
    const x = a.x
    const path = reciprocal && a.y > b.y
      ? `M${x} ${a.y - 8} C${x - 26} ${a.y - 8} ${x - 26} ${b.y + 8} ${x - 3} ${b.y + 8}`
      : `M${right} ${a.y - 8} C${right + 26} ${a.y - 8} ${right + 26} ${b.y + 8} ${right + 3} ${b.y + 8}`
    return { path }
  }
  const direction = Math.sign(diff)
  const start = diff > 0 ? right : a.x
  const end = (diff > 0 ? b.x : b.x + b.width) - direction * 3
  if (loop) {
    const x1 = a.x + a.width / 2, x2 = b.x + b.width / 2
    return { path: `M${x1} ${a.y + a.height / 2} V${loop - 12} q0 12 -12 12 H${x2 + 12} q-12 0 -12 -12 V${b.y + b.height / 2 + 3}`,
      labelAt: { x: (x1 + x2) / 2, y: loop, width: 120 } }
  }
  if (Math.abs(diff) === 1) {
    const offset = reciprocal ? -direction * (detailed ? 16 : 9) : 0
    const spread = detailed ? Math.sign(b.y - a.y) * Math.min(Math.abs(b.y - a.y) * .33, a.height * .22) : 0
    const y1 = a.y + spread + offset, y2 = b.y + offset
    const x = (end + start) / 2
    return { path: `M${start} ${y1} C${x} ${y1} ${x} ${y2} ${end} ${y2}`,
      labelAt: { x, y: (y1 + y2) / 2, width: Math.abs(end - start) - 12 } }
  }
  // Long links run along the outer margin, clear of intermediate nodes.
  const half = 26 * direction, r = 10 * direction
  return { path: `M${start} ${a.y} h${half - r} q${r} 0 ${r} -10 V20 q0 -10 ${r} -10 H${end - half - r} q${r} 0 ${r} 10 V${b.y - 10} q0 10 ${r} 10 H${end}` }
}

type Link = ReturnType<typeof layout>["links"][number]

// In a dense fan, keep the focused and conditional captions first. Every edge
// remains inspectable via hover, keyboard link navigation and the inspector.
export function captions(links: Link[], focus: Vertex, active?: Link) {
  const priority = (e: Link) => e === active ? 0 : e.conditional ? 1 : e.a === focus || e.b === focus ? 2 : 3
  const visible: Link[] = []
  for (const e of [...links].sort((a, b) => priority(a) - priority(b))) {
    const p = e.labelAt
    if (!p || visible.some(v => Math.abs(v.labelAt!.x - p.x) < (p.width + v.labelAt!.width) / 2 &&
      (Math.abs(v.labelAt!.y - p.y) < 36 || !e.conditional && v.text === e.text && (e.a === v.a || e.b === v.b)))) continue
    visible.push(e)
  }
  return visible
}
