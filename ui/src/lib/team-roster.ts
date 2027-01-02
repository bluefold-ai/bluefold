import type { Worker, WorkerSpec } from "./team"

type Assignment = "engineer" | "reviewer"
type PlanMember = { worker: WorkerSpec; reviewer: boolean; dependsOn?: number[] }
type ReviewOptions = { blind: boolean; repair: boolean }
type Routing = { reviewers: number[]; dependencies?: number[][]; blind?: boolean; repair?: boolean }

// Infer the initial stage once. Renaming a role or changing access must never move a member.
export function planMembers(workers: WorkerSpec[]): PlanMember[] {
  return workers.map(worker => ({ worker, reviewer: /\breviewer$/i.test(worker.role.trim()) }))
}

export function removeMember(members: PlanMember[], index: number) {
  return members.filter((_, i) => i !== index).map(member => ({
    ...member, dependsOn: member.dependsOn?.filter(i => i !== index).map(i => i > index ? i - 1 : i),
  }))
}

export function planRouting(members: PlanMember[], managed: boolean, options?: ReviewOptions): {
  workers: WorkerSpec[]; manager?: Routing; canBlind?: boolean
} {
  const workers = members.map(member => member.worker)
  if (!managed) return { workers }
  // Without a first group there is nothing to wait for.
  const reviewers = members.every(m => m.reviewer) ? [] : members.flatMap((m, i) => m.reviewer ? [i] : [])
  if (!options) return { workers, manager: { reviewers } }

  const first = members.flatMap((_, i) => reviewers.includes(i) ? [] : [i])
  const dependencies = members.map((member, i) => {
    const slot = reviewers.indexOf(i)
    if (slot < 0) return []
    const chosen = first.filter(j => member.dependsOn?.includes(j))
    if (chosen.length) return chosen
    // A single reviewer sees everyone. Multiple reviewers can start independently.
    const assigned = first.filter((_, j) => j % reviewers.length === slot)
    return assigned.length ? assigned : [first[slot % first.length]]
  })
  const canBlind = reviewers.length > 0 && reviewers.every(i => !workers[i].edit && dependencies[i].some(j => workers[j].edit))
  const blind = options.blind && canBlind
  return { workers, canBlind, manager: { reviewers, dependencies, blind, repair: blind && options.repair } }
}

// These are editable starting points. A name never grants tool or edit access.
const suggestions = {
  engineer: [
    ["Test engineer", "Build a minimal reproduction and a regression test. Keep an existing passing case as a control."],
    ["Performance engineer", "Find the most expensive step and propose one change with a repeatable measurement."],
    ["Integration engineer", "Check the interfaces between components and address one integration risk."],
  ],
  reviewer: [
    ["Correctness reviewer", "Look for a counterexample and identify the smallest test that would catch it."],
    ["Reliability reviewer", "Review failure handling, retries and recovery. Identify a failure that could cause lasting side effects."],
    ["Evidence reviewer", "Check whether the evidence supports the conclusion. Identify a confounder and a test to rule it out."],
  ],
}

export function newAssignment(workers: WorkerSpec[], kind: Assignment, hasFiles: boolean): WorkerSpec {
  const source = workers.find(w => w.role.toLowerCase().includes(kind)) ?? workers[0]
  const used = new Set(workers.map(w => w.role.trim().toLowerCase()))
  const [role, instruction] = suggestions[kind].find(([name]) => !used.has(name.toLowerCase()))
    ?? (kind === "engineer" ? ["Engineer", "Develop an independent solution and describe how to test it."]
      : ["Reviewer", "Check for overlooked assumptions and explain the most important risk."])
  return {
    agent: source.agent, account: source.account, model: source.model, effort: source.effort,
    role, instruction, edit: kind === "engineer" && hasFiles && source.edit, tools: false, budget: source.budget,
  }
}

export function teammateName(workers: Worker[], worker: Worker) {
  return workers.some(w => w.id !== worker.id && w.role === worker.role)
    ? (workers.findIndex(w => w.id === worker.id) + 1) + " · " + worker.role : worker.role
}
