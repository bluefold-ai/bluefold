import type { AgentFrame } from "./agent-stream"
import type { ProjectModule } from "./project-overview"

export type Answer = { observation: string; experiment: string; verification: string }
export const sections = [
  { key: "observation", title: "Findings" },
  { key: "experiment", title: "Experiment" },
  { key: "verification", title: "How to verify" },
] as const

/** One approved request. `heard` is the last sign of life, so a silent provider does not look busy. */
export type Running = {
  id: string; agent: string; since: number; heard: number; stopping?: boolean
  sent?: number; thinking?: boolean; tokens?: number; writing?: number; text: Partial<Answer>
}
export type Step = { key: string; title: string; state: "done" | "active" | "next"; seconds?: number; note?: string; text?: string }

export function advance(run: Running, frame: AgentFrame, now: number): Running {
  const next = { ...run, heard: now, sent: run.sent ?? now }
  if (frame.type === "reset") return { ...next, writing: undefined, text: {} }
  if (frame.type === "phase") return frame.state === "thinking" ? { ...next, thinking: true, tokens: frame.tokens ?? run.tokens } : next
  const section = sections.find(s => s.key === frame.field)
  return section ? { ...next, writing: run.writing ?? now, text: { ...run.text, [section.key]: (run.text[section.key] ?? "") + frame.text } } : next
}

const between = (from: number, to: number) => Math.max(0, Math.floor((to - from) / 1000))

/** Only steps that were observed. An agent without a thinking signal is shown as waiting. */
export function steps(run: Running, now: number): Step[] {
  const last = sections.reduce((found, s, i) => run.text[s.key] ? i : found, -1)
  return [
    run.sent != null ? { key: "sent", title: "Summary sent to " + run.agent, state: "done" }
      : { key: "sent", title: "Sending the summary to " + run.agent, state: "active" },
    { key: "thinking", state: run.writing != null ? "done" : run.sent != null ? "active" : "next",
      title: run.thinking ? "Thinking" : run.writing != null ? "First words received" : "Waiting for the first words",
      seconds: run.sent != null ? between(run.sent, run.writing ?? now) : undefined,
      note: run.tokens ? "About " + run.tokens.toLocaleString("en") + " tokens of reasoning" : undefined },
    ...sections.map((s, i): Step => ({ key: s.key, title: s.title, text: run.text[s.key],
      state: i < last ? "done" : i === last ? "active" : "next" })),
  ]
}

/** How long nothing has arrived, once that is long enough to mention. */
export function quiet(run: Running, now: number) {
  const seconds = between(run.heard, now)
  return seconds >= 20 ? seconds : undefined
}

export const clock = (seconds: number) => Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0")

/** The agent only knew numbers. Put the file names back on this device, as inline code. */
export function named(text: string, modules: ProjectModule[] | undefined, full = false) {
  if (!modules) return text
  const base = (path: string) => path.slice(path.lastIndexOf("/") + 1)
  const label = (id: string) => {
    const path = modules[Number(id) - 1]?.path
    if (!path) return
    return full || modules.some(m => m.path !== path && base(m.path) === base(path)) ? path : base(path)
  }
  // Inside code or bold text, a second pair of backticks would end the formatting.
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/).map((part, i) => part.replace(/\bfile-(\d{1,4})\b/gi, (match, id) => {
    const name = label(id)
    return !name ? match : i % 2 ? name : "`" + name + "`"
  })).join("")
}
