import assert from "node:assert/strict"
import test from "node:test"
import { newAssignment, teammateName } from "./src/lib/team-roster.ts"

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
