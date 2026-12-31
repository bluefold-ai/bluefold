import type { ModuleEvent, ProjectEdge, ProjectModule, ProjectNode, ProjectOverview } from "./project-overview"
import { count } from "./words"

export type Evidence = ModuleEvent & { path: string }
export type Mode = "overview" | "flow" | "call" | "setting"
export type InnerGraph = {
  nodes: ProjectNode[]; edges: ProjectEdge[]; evidence: Map<string, Evidence[]>; limited: boolean
}
export const modes = { overview: "Overview", flow: "Workflow", call: "Calls", setting: "Settings" }
export const basename = (path: string) => path.split("/").at(-1)!
const fact = (node: ProjectNode, key: string) => node.facts.find(f => f.label === key)?.value
const list = (items: string[]) => [...new Set(items)].slice(0, 4).join(", ")
const transition = (e: ModuleEvent) => !!e.fromName && !!e.toName
const alternatives = new Intl.ListFormat("en", { type: "disjunction" })

export function firstComponent(report: ProjectOverview) {
  const active = report.modules?.flatMap(m => m.events).find(e => e.kind === "flow" && e.component && transition(e))
  return report.nodes.find(n => n.kind !== "source" && n.label === active?.component)
    ?? report.nodes.find(n => n.kind !== "source") ?? report.nodes[0]
}

export function stepSummary(node: ProjectNode, events: Evidence[], mode: Mode) {
  const definition = events.find(e => e.label === node.label && ["function", "class", "tool"].includes(e.kind))
  const outgoing = events.filter(e => e.fromName === node.label && e.toName)
  if (mode === "setting") return node.detail === "Configuration" ? count(events.length, "setting") + " declared in this file." : undefined
  const calls = outgoing.filter(e => e.kind === "tool" || e.kind === "call")
  const routes = outgoing.filter(e => e.kind === "flow")
  const invokes = calls.find(e => /\b(?:ainvoke|invoke|stream|astream|generate)\b/.test(e.label))
  if (invokes) {
    const tools = calls.some(e => /bind_?tools/i.test(e.label))
    return (tools ? "Binds tools and calls " : "Calls ") + invokes.label + ". " +
      (routes.length > 1 ? "A routing decision selects the next step." : "Measure time spent waiting for the response.")
  }
  if (definition) return definition.detail
  if (routes.length) return "The next declared step is " + alternatives.format(routes.map(e => e.toName!)) + "."
  if (calls.length) return "Calls " + list(calls.map(e => e.toName!)) + "."
  if (node.label === "END" && mode === "flow") return "The workflow can finish here."
  return events.find(e => e.toName === node.label)?.detail
}

export function fileNode(file: ProjectModule): ProjectNode {
  return {
    id: "file/" + file.path, label: basename(file.path), kind: "source", files: [file.path],
    detail: file.entry ? "Entry point" : file.recipe ? "Training recipe" : file.language || "Project file",
    facts: [{ label: "Local references", value: String(file.references.length) },
      { label: "Detected components", value: String(file.components.length) }],
  }
}

export function nodeEvidence(report: ProjectOverview, node: ProjectNode) {
  const root = node.id === "source"
  const files = (report.modules ?? []).filter(file => node.kind === "source"
    ? root || node.files.includes(file.path)
    : file.components.some(c => c.label === node.label && c.kind === node.kind))
  const all = files.flatMap(file => file.events.map(event => ({ ...event, path: file.path })))
  const evidence = node.kind === "source" ? all : all.filter(e => e.component === node.label)
  // Include calls made by a registered step, but keep other libraries in the same file separate.
  const steps = new Set<string>()
  for (const e of evidence) if (e.kind === "flow" || e.kind === "tool") {
    for (const name of [e.fromName, e.toName, e.label]) if (name) steps.add(e.path + "/" + name)
  }
  const related = all.filter(e => node.kind !== "source" && e.component !== node.label &&
    (steps.has(e.path + "/" + e.fromName) || e.kind === "function" && steps.has(e.path + "/" + e.label)))
  const events = [...evidence, ...related]
  const flows = evidence.filter(e => e.kind === "flow" && transition(e))
  const calls = events.filter(e => (e.kind === "call" || e.kind === "tool") && transition(e))
  const settings = evidence.filter(e => e.kind === "setting")
  return { files, evidence, events, flows, calls, settings, related }
}

export function inspectNode(report: ProjectOverview, node: ProjectNode) {
  const { files, evidence, events, flows, calls, settings, related } = nodeEvidence(report, node)
  const views: Partial<Record<Mode, InnerGraph>> = {}
  if (flows.length) views.flow = inside(flows, events, "flow")
  if (calls.length) views.call = inside(calls, events, "call")
  if (settings.length) views.setting = inside(settings, events, "setting")
  const links = report.edges.filter(e => (e.target === node.id || e.source === node.id) && (node.id === "source" || e.label !== "contains"))
  const details = describe(report, node, files, evidence, flows, calls, settings)
  return { ...details, files, events, views, links, related, flows, settings, calls }
}

// Use file-scoped identifiers. Two unrelated functions called "run" must never become a single step.
function inside(records: Evidence[], context: Evidence[], mode: Exclude<Mode, "overview">): InnerGraph {
  const nodes: ProjectNode[] = [], edges: ProjectEdge[] = []
  const evidence = new Map<string, Evidence[]>()
  const seen = new Set<string>()
  let limited = false
  function add(id: string, label: string, path: string, detail: string, kind: ProjectNode["kind"], record: Evidence) {
    if (!evidence.has(id)) {
      nodes.push({ id, kind, label, detail, files: [path], facts: [] })
      evidence.set(id, [])
    }
    const events = evidence.get(id)!
    if (!events.includes(record)) events.push(record)
  }
  for (const record of records) {
    const { path, label, value, line } = record
    const setting = mode === "setting"
    const from = setting ? basename(path) : record.fromName!
    const to = setting ? label : record.toName!
    const source = path + "/" + (setting ? "file" : from)
    const target = path + "/" + (setting ? line + "/" + label + "/" + value : to)
    const relation = setting ? "sets" : mode === "call" ? "calls" : /branch|condition|route/i.test(record.detail) ? "may route to" : "routes to"
    const key = JSON.stringify([source, target, relation, record.condition])
    if (nodes.length + Number(!evidence.has(source)) + Number(!evidence.has(target)) > 22 || edges.length >= 36) {
      limited = true
      continue
    }
    const type = mode === "flow" ? "Workflow step" : "Symbol"
    add(source, from, path, setting ? "Configuration" : type, mode === "flow" ? "agent" : "source", record)
    add(target, to, path, setting ? value ?? "Setting" : type, mode === "flow" ? "agent" : "source", record)
    if (!seen.has(key)) edges.push({ source, target, label: relation, condition: record.condition })
    seen.add(key)
  }
  for (const n of nodes) {
    if (mode === "setting") continue
    const entries = evidence.get(n.id)!
    const extra = context.filter(e => e.path === n.files[0] && !entries.includes(e) &&
      (e.fromName === n.label || e.label === n.label && !e.fromName))
    if (extra.some(e => e.kind === "tool" && e.label === n.label)) n.detail = "Tool"
    else if (extra.some(e => e.kind === "function")) n.detail = "Function"
    entries.push(...extra)
  }
  return { nodes, edges, evidence, limited }
}

function describe(report: ProjectOverview, node: ProjectNode, files: ProjectModule[], evidence: Evidence[],
  flows: Evidence[], calls: Evidence[], settings: Evidence[]) {
  const live = report.source.kind === "service"
  const name = node.label
  let summary = "", check = ""
  if (live) {
    if (node.kind === "infra") {
      const free = fact(node, "Free (MiB)"), busy = fact(node, "Utilization (%)")
      summary = [free && free + " MiB of memory was free.", busy && "GPU utilization was " + busy + "%."].filter(Boolean).join(" ")
        || "This GPU was visible to the host during the sample."
      check = "Confirm which process owns the GPU. Compare memory use and utilization over multiple requests."
    } else if (node.kind === "inference") {
      const waiting = fact(node, "Queued requests"), running = fact(node, "Running requests")
      summary = name + " reported " + [running && running + " running", waiting && waiting + " queued"].filter(Boolean).join(" and ") +
        (running || waiting ? " requests in one sample." : "its engine identity without request counts.")
      check = Number(waiting) > 0 ? "Check whether queue depth stays high as time to first token rises. One sample cannot establish sustained saturation."
        : "Measure request rates and time to first token under load before changing concurrency."
    } else {
      summary = "One engine observation and " + count(report.nodes.filter(n => n.kind === "infra").length, "visible GPU") + "."
      check = "A host inventory alone cannot assign a request to a specific GPU."
    }
  } else if (node.id === "source") {
    const entries = files.filter(f => f.entry)
    summary = count(entries.length, "explicit entry point") + ", " + count(files.filter(f => f.recipe).length, "training recipe") +
      " and " + count(files.reduce((n, f) => n + f.references.length, 0), "local reference") + " in the scanned files."
    check = "Inspect an entry point to follow imports, calls and configured components."
  } else if (node.detail === "Declared dependency") {
    summary = name + " is declared in " + count(files.length, "dependency file") + ". The scan found no direct usage."
    check = "Check the active entry point before instrumenting this dependency."
  } else if (flows.length) {
    const start = flows.find(e => /^(?:__)?start(?:__)?$/i.test(e.fromName!))
    const flow = flows.filter(e => e.path === (start ?? flows[0]).path)
    const destinations = new Map<string, Set<string>>()
    for (const e of flow) {
      if (!destinations.has(e.fromName!)) destinations.set(e.fromName!, new Set())
      destinations.get(e.fromName!)!.add(e.toName!)
    }
    const branch = flow.find(e => destinations.get(e.fromName!)!.size > 1)
    const loop = flow.find(e => e.fromName !== e.toName && destinations.get(e.toName!)?.has(e.fromName!))
    const choices = branch && Array.from(destinations.get(branch.fromName!)!, n => n === "END" ? "finish" : "run " + n)
    summary = [
      start && "The workflow begins at " + start.toName + ".",
      choices && "From " + branch.fromName + " it can " + alternatives.format(choices.slice(0, 5)) + ".",
      loop && "The " + loop.toName + " step can return to " + loop.fromName + ".",
    ].filter(Boolean).join(" ") || count(flows.length, "declared transition") + " across " + count(files.length, "file") + "."
    check = loop ? "Trace the return path and count repeat visits. Check the exit condition before increasing the step limit."
      : "Compare the declared routes with a trace of one successful task and one failure."
  } else if (node.kind === "source") {
    const symbols = evidence.filter(e => e.kind === "function" || e.kind === "class")
    const uses = list(files.flatMap(f => f.components.map(c => c.label)))
    const primary = calls.find(c => c.fromName !== "Module")?.fromName ?? calls[0]?.fromName
    summary = [symbols.length && "Defines " + list(symbols.map(s => s.label)) + ".",
      primary && (primary === "Module" ? "Module initialization" : primary) + " calls " + list(calls.filter(e => e.fromName === primary).map(e => e.toName!)) + ".",
      uses && "References " + uses + "."].filter(Boolean).join(" ") || "No supported definitions or direct calls were detected in this file."
    check = files[0]?.entry ? "Start tracing here and compare the observed calls with this static scan." : ""
  } else if (node.kind === "data" || name === "Training logs") {
    summary = count(files.length, "matching filename") + ". Only filenames were inspected. Contents and schema remain unverified."
    check = node.kind === "data" ? "Check field mapping, split overlap and sample quality before training." : "Compare training and validation loss at the same steps."
  } else if (node.kind === "model") {
    const uses = list(files.flatMap(f => f.components.filter(c => ["inference","training"].includes(c.kind)).map(c => c.label)))
    summary = name + " appears in " + count(files.length, "file") + (uses ? " alongside " + uses : "") + "."
    check = "Confirm the exact checkpoint, revision and tokenizer before comparing outputs."
  } else if (settings.length) {
    const differing = node.facts.filter(f => f.value === "Multiple values")
    summary = differing.length ? "Conflicting values for " + list(differing.map(f => f.label.toLowerCase())) + ". Check which configuration is loaded."
      : name + " has " + count(settings.length, "explicit setting") + " in " + count(new Set(settings.map(s => s.path)).size, "file") + "."
    check = node.kind === "training" ? "Verify the effective batch size and compare validation loss at equal token counts."
      : "Compare launch settings with the live engine before tuning."
  } else {
    const actions = list(evidence.filter(e => ["tool","call"].includes(e.kind)).map(e => e.label))
    const imports = list(evidence.filter(e => e.kind === "import").map(e => e.label))
    const verbs = list(files.flatMap(f => f.components.filter(c => c.label === name).map(c => c.relation)))
    summary = actions ? "Detected calls and tools include " + actions + "." : imports ? "Imports " + imports + " from " + name + "."
      : name + " appears in " + count(files.length, "file") + (verbs ? " (" + verbs + ")" : "") + "."
    check = report.findings.find(f => f.node === node.id)?.detail ??
      (node.kind === "infra" ? "Measure device activity during a representative request to confirm this dependency is active." : "")
  }
  return { summary, check }
}
