import test from "node:test"
import assert from "node:assert/strict"
import { candidates, evaluationCases, homePurpose, investigationRouting, taskForPicker } from "./src/lib/agent-routing.ts"

test("Home uses local task signals including Chinese requests, with review before implementation", () => {
  assert.equal(homePurpose("Review this code change"), "review")
  assert.equal(homePurpose("调研一下推理优化的论文"), "research")
  assert.equal(homePurpose("帮我修复这段代码"), "code")
  assert.equal(homePurpose("重新微调模型"), "improve")
  assert.equal(homePurpose("Run an experiment"), "trial")
  assert.equal(homePurpose("What's the difference?"), "analysis")
  assert.equal(taskForPicker("Draft"), "draft")
  assert.equal(taskForPicker("Training"), "improve")
  assert.equal(taskForPicker("Code"), "code")
  assert.equal(taskForPicker("Reading"), "research")
})

test("Investigation launches recheck routed accounts without overriding an explicit chat profile", () => {
  assert.deepEqual(investigationRouting(undefined, "lab"), {})
  assert.deepEqual(investigationRouting("analysis", "work"), { _route: "analysis", _account: "work" })
  assert.deepEqual(investigationRouting(taskForPicker("Research")), { _route: "research", _account: undefined })
})

test("Automatic choices match the active profile and model, and never expand to an unlisted destination", () => {
  const profile = { id: "claude", profile: { id: "work" } }
  const server = { id: "ollama", models: ["small", "medium"] }
  const target = { agent: "ollama", model: "small", account: null, effort: null }
  const policy = { routes: [{ target }, { target: { ...target, model: "deleted" } },
    { target: { ...target, agent: "claude", account: "other" } }] }
  const fallback = a => ({ ...target, agent: a.id, account: a.profile?.id ?? null })
  assert.deepEqual(candidates([profile, server], policy, true, fallback), [target])
  assert.deepEqual(candidates([profile, server], policy, false, fallback), [target, fallback(profile)])
  assert.deepEqual(candidates([profile], policy, true, fallback), [])
})

test("Evaluation labels use only the input or an explicit task type", () => {
  const data = [
    { prompt: "2 + 2", expected: "research" },
    { id: "B", prompt: "调研论文", expected: "a" },
    { id: "C", prompt: "review this", task: "draft", expected: "text" },
  ]
  const rows = evaluationCases(data.map(row => JSON.stringify(row)).join("\r\n"))
  assert.deepEqual(rows.map(r => [r.id, r.task]), [["1", "analysis"], ["B", "research"], ["C", "draft"]])
  for (const bad of ["", "{bad", "null", '{"prompt":"x"}', '{"prompt":"x","expected":"y","agent":"z"}']) {
    assert.throws(() => evaluationCases(bad))
  }
})
