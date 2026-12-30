import assert from "node:assert/strict"
import test from "node:test"
import { experimentGoal, investigationRequest } from "./src/lib/inference-agent.ts"

const launch = ["PRIVATE_SYMBOL"]
const source = {
  source: "recording",
  rows: [{ label: "Selected launch", metrics: { gpuUs: 164.509 }, launch, token: 12, node: "decode" }],
  checks: [
    { id: "attention_work", label: "Compare", rows: [{ label: "Copy total", metrics: { launches: 1288 }, launch }] },
    { id: "other", label: "Rank", rows: [{ label: "UNREQUESTED", metrics: { us: 22 } }] },
  ],
}
const prior = { hypothesis: "Repeat", experiment: "Change layout", verification: "Compare tokens", reason: "Measure" }
const first = {
  agent: "PRIVATE_ACCOUNT", rows: source.rows, question: "What should change?",
  finding: { ...prior, evidence: [1], check: "attention_work", observation: "OLD_TEXT", alternative: "OLD_TEXT" },
  check: source.checks[0],
}

test("first turn shares only the summary and local menu, preserving navigation locally", () => {
  const { args, rows } = investigationRequest(source, "  Why? ")
  assert.deepEqual(args.rows, [{ label: "Selected launch", metrics: { gpuUs: 164.509 } }])
  assert.equal(args.question, "Why?")
  assert.equal(args.checked, 0)
  assert.equal(args.checks.length, 2)
  assert.equal(rows[0].launch, launch)
  assert.doesNotMatch(JSON.stringify(args), /PRIVATE|Copy total|UNREQUESTED|decode/)
})

test("review and custom follow-ups scope local evidence to the chosen check", () => {
  const { args, rows } = investigationRequest(source, "Which layout?", first)
  assert.equal(args.checked, 1)
  assert.deepEqual(args.prior, prior)
  assert.deepEqual(args.checks, [])
  assert.equal(args.rows[0].label, "Copy total")
  assert.equal(rows[0].launch, launch)
  assert.doesNotMatch(JSON.stringify(args), /PRIVATE|UNREQUESTED|OLD_TEXT/)
  const next = investigationRequest(source, "Why?", { ...first, rows, check: undefined })
  assert.equal(next.args.checked, 0)
  assert.deepEqual(next.args.rows, args.rows)
  assert.equal(next.args.checks.length, 2)
  const again = investigationRequest(source, "Compare", { ...first, rows, check: source.checks[1] })
  assert.deepEqual(again.args.rows.map(r => r.label), ["UNREQUESTED", "Selected launch"])
})

test("the editable handoff keeps citations and quality gates within the team goal limit", () => {
  const long = "x".repeat(900)
  const row = { label: "a".repeat(110), metrics: Object.fromEntries(
    Array.from({ length: 16 }, (_, i) => ["field" + i, 23456789])) }
  const goal = experimentGoal(source.source, { ...first, question: long.slice(0, 600),
    rows: [row, row, row], finding: { ...first.finding, hypothesis: long, evidence: [1, 2, 3],
      experiment: long, verification: "Output IDs " + long } })
  assert.ok(goal.length < 4000)
  assert.match(goal, /#3 /)
  assert.match(goal, /Verify · Output IDs/)
  const draft = experimentGoal(source.source, first)
  assert.match(draft, /Modal T4 recording/)
  assert.match(draft, /164.509/)
  assert.doesNotMatch(draft, /PRIVATE|UNREQUESTED|Copy total/)
})
