import { basename, nodeEvidence, type Evidence, type InnerGraph, type Mode } from "./project-insights"
import type { ProjectNode, ProjectOverview } from "./project-overview"
import { count } from "./words"

export type MapRow = { text: string; value?: string; origin?: Evidence; kind?: "symbol" | "route" | "description" }
export type MapNote = { rows: MapRow[]; views: Mode[]; visible: number }
const facts = (node: ProjectNode) => node.facts.map(f => ({ text: f.label, value: f.value }))
const setting = (e: Evidence): MapRow => ({ text: e.label, value: e.value, origin: e })
const symbol = (e: Evidence): MapRow => ({ text: e.label, kind: "symbol", origin: e })
const description = (text: string): MapRow => ({ text, kind: "description" })

// Display lines are a projection of the same scoped evidence as the inspector.
// Keep distinct declarations, even if two files use the same symbol or setting.
function overview(report: ProjectOverview, node: ProjectNode): MapNote {
  const views: Mode[] = []
  const rows: MapRow[] = []
  const metrics = facts(node)
  const file = node.kind === "source" && node.id !== "source"
  if (report.source.kind === "service") {
    const priority = ["Running requests", "Queued requests", "KV cache (%)", "Batch size",
      "Utilization (%)", "Used (MiB)", "Free (MiB)", "Power (W)"]
    if (node.kind === "infra") rows.push({ text: node.detail })
    for (const label of priority) rows.push(...metrics.filter(f => f.text === label))
    rows.push(...metrics.filter(f => !priority.includes(f.text)))
    if (node.id === "source") {
      rows.push(description("One runtime sample"))
      const devices = report.nodes.filter(n => n.kind === "infra").length
      if (devices) rows.push({ text: "Visible GPUs", value: String(devices) })
    }
    return { rows: rows.length ? rows : [description(node.detail)], views, visible: 5 }
  }
  if (!report.modules) return { rows: metrics.length ? metrics : [description(node.detail)], views, visible: 3 }
  const { files, evidence, flows, settings, calls } = nodeEvidence(report, node)
  if (flows.length) views.push("flow")
  if (calls.length) views.push("call")
  if (settings.length) views.push("setting")
  if (node.id === "source") {
    rows.push(...metrics)
    const entries = files.filter(f => f.entry)
    if (entries.length) rows.push({ text: "Entry points", value: String(entries.length) })
  } else {
    const definitions = evidence.filter(e => e.kind === "function" || e.kind === "class")
    if (file) {
      if (files[0]?.entry || files[0]?.recipe) rows.push({ text: node.detail })
      rows.push(...definitions.map(symbol))
    }
    for (const flow of flows) rows.push({ text: flow.fromName + " → " + flow.toName, kind: "route", origin: flow })
    rows.push(...settings.map(setting))
    if (file && !rows.length) {
      const verb = ["Python", "TypeScript", "JavaScript"].includes(files[0]?.language) ? "Imports " : "References "
      for (const ref of files[0]?.references ?? []) rows.push({ text: verb + basename(ref) })
    }
    // Prefer demonstrated use over a dependency declaration or a count.
    const names = new Set<string>()
    for (const e of [...evidence.filter(e => e.kind === "tool" || e.kind === "call"), ...evidence.filter(e => e.kind === "import")]) {
      const key = e.path + "/" + e.label
      if (names.has(key)) continue
      names.add(key)
      rows.push({ ...symbol(e), text: (e.kind === "import" ? "Imports " : e.toName ? "Calls " : "Tool ") + e.label })
    }
    if (!rows.length && node.kind === "model") {
      for (const f of files) rows.push({ text: basename(f.path) })
    }
    if (!rows.length) rows.push({ text: node.detail })
    for (const metric of metrics) {
      if (rows.some(r => r.text === metric.text && r.value === metric.value)) continue
      if (metric.value === "Multiple values") rows.unshift(metric)
      else if (!file || metric.value !== "0") rows.push(metric)
    }
  }
  return { rows, views, visible: file ? 2 : flows.length ? 4 : 3 }
}

function step(node: ProjectNode, mode: Mode, events: Evidence[]): MapNote {
  const rows: MapRow[] = []
  let visible = 3
  const name = node.label
  const definition = events.find(e => !e.fromName && e.label === name && ["function", "class", "tool"].includes(e.kind))
  const incoming = events.filter(e => e.toName === name)
  const outgoing = events.filter(e => e.fromName === name)
  if (mode === "setting") {
    if (node.detail === "Configuration") {
      rows.push({ text: count(events.length, "declared setting") })
      rows.push(...events.map(setting))
    } else {
      const item = events[0]
      rows.push({ text: basename(item.path), value: item.value, origin: item }, description(item.detail))
    }
  } else {
    const calls = outgoing.filter(e => e.kind === "tool" || e.kind === "call")
    const registration = events.find(e => !e.fromName && e.label === name && e.kind === "flow")
    const source = definition ?? registration ?? incoming[0] ?? outgoing[0]
    if (source) rows.push({ text: basename(source.path), origin: source })
    if (definition) rows.push(description(definition.detail.split(". Calls ")[0].replace(/\.$/, "")
      .replace("Asynchronous function with ", "Async function · ").replace("Function with ", "Function · ").replace(" named parameter", " parameter")))
    else if (mode === "flow" && name === "START") rows.push(description("Workflow entry"))
    else if (mode === "flow" && name === "END") rows.push(description("Workflow exit"))
    else if (mode === "call" && incoming[0]) rows.push(description(incoming[0].detail))
    // Prioritize model calls in a step. Preserve line order within each group.
    const important = (e: Evidence) => Number(e.kind === "tool" || /\b(?:invoke|ainvoke|stream|astream|generate|fit|train|serve|load_chat_model)\b/.test(e.label))
    calls.sort((a, b) => important(b) - important(a) || a.line - b.line)
    const called = calls.map(e => ({ ...symbol(e), text: "Calls " + e.toName }))
    if (mode === "flow") {
      rows.push(...called.slice(0, 3))
      const routes = outgoing.filter(e => e.kind === "flow")
      const decisions = new Set<string>()
      for (const e of routes) {
        if (e === source && name === "START") continue
        if (/branch|condition|route/i.test(e.detail) && !decisions.has(e.detail)) {
          decisions.add(e.detail)
          rows.push({ text: e.detail.replace(/^Possible branch selected by /, "Routes via ").replace(/\.$/, ""),
            kind: "description", origin: e })
        }
        rows.push({ text: (e.condition ?? (routes.length > 1 ? "Branch" : "Next")) + " → " + e.toName, kind: "route",
          origin: e.conditionLine ? { ...e, line: e.conditionLine } : e })
      }
      visible = Math.min(9, rows.length)
      rows.push(...called.slice(3))
    } else {
      rows.push(...called)
      for (const e of incoming) rows.push({ text: "Called by " + e.fromName, origin: e === source ? undefined : e })
    }
  }
  return { rows, views: [], visible }
}

export function mapNotes(report: ProjectOverview, graph: InnerGraph | undefined, mode: Mode) {
  return new Map((graph ?? report).nodes.map(node =>
    [node.id, graph ? step(node, mode, graph.evidence.get(node.id)!) : overview(report, node)]))
}
