import type { Agent, AgentTarget, Use } from "../api.ts"

export type Purpose = Exclude<Use, "test">
export type HomeRouting = { task: Purpose; images: boolean; project: string | null }
export type ModelRule = { target: AgentTarget; tasks: Purpose[]; vision: boolean; costUsd: number | null; binding?: string }
export type Policy = { automatic: boolean; routes: ModelRule[]; maxCostUsd: number | null }
export type Recommendation = {
  task: Purpose
  ranked: {
    target: AgentTarget; specialist: boolean; reasoning: boolean; usedPercent: number | null
    costUsd: number | null; answered: number; attempts: number; helpful: number; rated: number
  }[]
  skipped: { target: AgentTarget; reason: string }[]
}

export const purposes: Record<Purpose, string> = {
  analysis: "Analysis", code: "Coding", draft: "Drafting", improve: "Training", research: "Research", review: "Review", trial: "Experiments",
}

const byPicker: Record<string, Purpose> = {
  Training: "improve", "Auto training": "improve", Research: "research", Guide: "research", Report: "research",
  Reading: "research", Translation: "research", Plan: "research", Comparison: "research",
  Code: "code", "Patch agent": "code", "Auto improve": "code", Draft: "draft", Optimization: "draft",
  Review: "review", Trial: "trial", Experiment: "trial",
}
export function taskForPicker(label: string): Purpose {
  return byPicker[label] ?? "analysis"
}

// Recheck automatic selections against the current routing policy at launch.
// An explicit chat profile may differ from the app default, so omit _account for manual picks.
export function investigationRouting(task?: Purpose, account?: string) {
  return task ? { _route: task, _account: account } : {}
}

// Only the category leaves the composer. Never include question text or file contents in a ranking request.
export function homePurpose(question: string): Purpose {
  if (/\b(review|audit|critique)\b|审查|评审|审计/i.test(question)) return "review"
  if (/\b(debug|implement|refactor|patch|code|kernel)\b|代码|调试|重构|实现/i.test(question)) return "code"
  if (/\b(research|literature|papers?|arxiv|citations?)\b|论文|研究|调研|文献/i.test(question)) return "research"
  if (/\b(training|train|fine[- ]?tun(?:e|ing)|lora|sft|dpo)\b|训练|微调/i.test(question)) return "improve"
  if (/\b(experiments?|trials?|benchmarks?)\b|实验|基准测试/i.test(question)) return "trial"
  if (/\b(draft|rewrite|compose)\b|起草|改写|撰写/i.test(question)) return "draft"
  return "analysis"
}

export function matchesTarget(a: Agent, target: AgentTarget) {
  return a.id === target.agent && (a.profile?.id ?? null) === target.account &&
    (!a.models || !!target.model && a.models.includes(target.model))
}

export function candidates(ready: Agent[], policy: Policy, automatic: boolean, fallback: (a: Agent) => AgentTarget) {
  const configured = policy.routes.map(r => r.target).filter(t => ready.some(a => matchesTarget(a, t)))
  if (automatic) return configured
  // Include the last model used with each connection, even before any rules are configured.
  return [...configured, ...ready.map(fallback).filter(t => !configured.some(c => c.agent === t.agent && c.model === t.model))]
}

export function evaluationCases(text: string) {
  const lines = text.split(/\r?\n/).map(s => s.trim()).filter(Boolean)
  if (!lines.length || lines.length > 50) throw new Error("Provide 1 to 50 tasks, one JSON object per line.")
  return lines.map((line, i) => {
    let item
    try { item = JSON.parse(line) } catch { throw new Error(`Check the JSON for task ${i + 1}.`) }
    if (typeof item?.prompt !== "string" || typeof item.expected !== "string" ||
        Object.keys(item).some(key => !["id", "prompt", "expected", "task"].includes(key))) {
      throw new Error(`Task ${i + 1} needs a text prompt and expected answer. Only id and task are optional.`)
    }
    return { id: item.id ?? String(i + 1), task: item.task ?? homePurpose(item.prompt), prompt: item.prompt, expected: item.expected }
  })
}
