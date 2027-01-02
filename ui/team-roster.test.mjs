import assert from "node:assert/strict"
import test from "node:test"
import { newAssignment, planMembers, planRouting, removeMember, teammateName } from "./src/lib/team-roster.ts"

const engineer = { role: "Inference engineer", agent: "codex", account: "dev", model: "a", effort: "high", edit: true, tools: true }
const reviewer = { role: "Benchmark reviewer", agent: "claude", account: "review", model: "b", effort: "medium", edit: true, tools: true }

test("reuse the matching profile and give each teammate a distinct assignment", () => {
  const team = [engineer, reviewer]
  const second = newAssignment(team, "engineer", true)
  const third = newAssignment([...team, second], "engineer", true)
  assert.equal(second.agent, engineer.agent)
  assert.equal(second.edit, true)
  assert.equal(second.tools, false)
  assert.notEqual(second.role, third.role)
  assert.notEqual(second.instruction, third.instruction)
  const extra = newAssignment(team, "reviewer", true)
  assert.equal(extra.agent, reviewer.agent)
  assert.equal(extra.account, reviewer.account)
  assert.equal(extra.model, reviewer.model)
  assert.equal(extra.effort, reviewer.effort)
  assert.equal(extra.edit, false)
  assert.equal(extra.tools, false)
})

test("adding an engineer respects read-only work and empty file selections", () => {
  assert.equal(newAssignment([{ ...engineer, edit: false }], "engineer", true).edit, false)
  assert.equal(newAssignment([engineer], "engineer", false).edit, false)
})

test("identical role names use the same roster positions in tabs and results", () => {
  const workers = [{ id: "a", ...engineer }, { id: "b", ...reviewer }, { id: "c", ...engineer }]
  assert.deepEqual(workers.map(w => teammateName(workers, w)), [
    "1 · Inference engineer", "Benchmark reviewer", "3 · Inference engineer",
  ])
})

test("managed reviews follow assignments through renames and removals without changing access", () => {
  const readOnly = { ...engineer, edit: false }
  const members = planMembers([readOnly, reviewer, engineer, reviewer])
  const original = { workers: [readOnly, reviewer, engineer, reviewer], manager: { reviewers: [1, 3] } }
  assert.deepEqual(planRouting(members, true), original)
  assert.deepEqual(planRouting(members, false), { workers: original.workers })
  members[1].worker = { ...reviewer, role: "Analyst" }
  members[2].worker = { ...engineer, role: "Custom reviewer" }
  assert.deepEqual(planRouting(members.slice(1), true).manager, { reviewers: [0, 2] })
  members[1].reviewer = false
  assert.deepEqual(planRouting(members.slice(1), true).manager, { reviewers: [2] })
  assert.equal(members[1].worker.edit, reviewer.edit)
})

test("a manager never puts every member on hold", () => {
  for (const team of [[engineer], [reviewer], [reviewer, reviewer], [engineer, engineer]]) {
    assert.deepEqual(planRouting(planMembers(team), true), { workers: team, manager: { reviewers: [] } })
  }
})

const review = { ...reviewer, edit: false }
const defaults = { blind: true, repair: true }

test("blind reviewers start after their own assignments and the user can disable each automatic step", () => {
  const members = planMembers([engineer, review, engineer, review])
  const expected = { ...defaults, reviewers: [1, 3], dependencies: [[], [0], [], [2]] }
  assert.deepEqual(planRouting(members, true, defaults).manager, expected)
  assert.deepEqual(planRouting(members, true, { blind: true, repair: false }).manager, { ...expected, repair: false })
  assert.deepEqual(planRouting(members, true, { blind: false, repair: true }).manager, { ...expected, blind: false, repair: false })
  assert.deepEqual(planRouting(members, false, defaults), { workers: members.map(m => m.worker) })
  assert.deepEqual(planRouting(members.slice(0, 3), true, defaults).manager.dependencies, [[], [0, 2], []])
  assert.deepEqual(planRouting(members.slice(1), true, defaults).manager.dependencies, [[1], [], [1]])
})

test("custom assignments follow the chosen workers after removals and skip other reviewers", () => {
  const members = planMembers([engineer, review, engineer, engineer])
  members[1].dependsOn = [2, 3]
  const dependencies = roster => planRouting(roster, true, defaults).manager.dependencies
  assert.deepEqual(dependencies(members), [[], [2, 3], [], []])
  assert.deepEqual(dependencies(removeMember(members, 0)), [[1, 2], [], []])
  assert.deepEqual(dependencies(removeMember(members, 2)), [[], [2], []])
  members[2].reviewer = true
  assert.deepEqual(dependencies(members), [[], [3], [3], []])
  assert.deepEqual(dependencies(removeMember(members, 3)), [[], [0], [0]])
})

test("read-only results stay visible, editable reviewers retain access, and no repair is scheduled", () => {
  const reader = { ...engineer, edit: false }
  for (const team of [[reader, review], [engineer, reviewer], [reader, engineer, review, review], [engineer], [review, review]]) {
    const { manager, canBlind, workers } = planRouting(planMembers(team), true, defaults)
    assert.equal(canBlind, false)
    assert.equal(manager.blind, false)
    assert.equal(manager.repair, false)
    assert.deepEqual(workers, team)
    assert.ok(manager.reviewers.length < workers.length)
  }
})

test("custom budgets survive routing and adding a member never enables tools", () => {
  const member = { ...engineer, budget: 8 }
  const extra = newAssignment([member], "engineer", true)
  assert.equal(extra.budget, 8)
  assert.equal(extra.tools, false)
  assert.equal(planRouting(planMembers([member, review]), true, defaults).workers[0].budget, 8)
})
