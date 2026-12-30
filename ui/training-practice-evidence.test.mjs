import assert from "node:assert/strict"
import test from "node:test"
import { practiceEvidence, practiceFilter, withPracticeEvidence } from "./src/lib/training-practice-evidence.ts"
import { experimentGoal, investigationRequest, suggestedGoal } from "./src/lib/inference-agent.ts"

const pair = {
  candidate: "PRIVATE_candidate", baseline: "PRIVATE_baseline", comparable: true,
  changes: [{ key: "maxSteps", label: "PRIVATE_label", before: 4, after: 8 }],
  loss: { before: .906, after: .544, delta: -.362 },
  practice: { total: 40, paired: 40, before: 9, after: 10, fixed: 10, regressed: 9, retained: 0, failing: 21, capped: 0, unverified: 0 },
  cases: [{ id: "PRIVATE_case", outcome: "regressed" }], notes: ["PRIVATE_note"], test: { matches: 99999 },
}

test("an investigation from a linked run replaces independent scores with verified pairs", () => {
  const snapshot = { source: "training", rows: [{ stage: "validate", label: "Validation", metrics: { step: 8 } }],
    checks: ["validation_curve", "practice_scores", "optimizer_path", "hardware_window"].map(id => ({ id })) }
  const data = withPracticeEvidence(snapshot, pair)
  assert.equal(data.rows[0].stage, "validate")
  assert.equal(data.rows[1].metrics.pairedCases, 40)
  assert.equal(data.rows[1].metrics.baselineMaxSteps, 4)
  assert.equal(data.rows[1].metrics.candidateMaxSteps, 8)
  assert.deepEqual(data.checks.map(c => c.id), ["paired_outcomes", "validation_curve", "optimizer_path", "hardware_window"])
  const blocked = withPracticeEvidence(snapshot, { ...pair, comparable: false, practice: { ...pair.practice, paired: 0, unverified: 40 } })
  assert.deepEqual(blocked.checks.map(c => c.id), ["missing_pairs", "trial_controls", "validation_curve", "optimizer_path"])
  assert.equal(blocked.rows[1].metrics.baselineMatches, undefined)
})

test("a team handoff preserves the local review decision even if the agent cites only loss", () => {
  const data = practiceEvidence(pair)
  const text = "x".repeat(900)
  const goal = experimentGoal(data.source, {
    question: "Q".repeat(600), rows: data.rows,
    finding: { evidence: [3], hypothesis: text, experiment: text, verification: text },
  })
  assert.match(goal, /Practice regressions detected/)
  assert.match(goal, /#3 Practice loss/)
  assert.doesNotMatch(goal, /PRIVATE_|99999/)
  assert.ok(goal.length <= 4000)
})

test("falling loss and higher total cannot hide a complete loss of baseline passes", () => {
  const data = practiceEvidence(pair)
  const goal = suggestedGoal(data)
  assert.match(goal, /paired practice/)
  const first = investigationRequest(data, goal)
  assert.equal(first.args.rows[1].metrics.passesPracticeGate, false)
  assert.equal(practiceFilter(first.rows[1]), "regressed")
  assert.doesNotMatch(JSON.stringify(first.args), /PRIVATE_|99999|"regressed"|stage|setting":/)
  const check = first.checks.find(c => c.id === "paired_outcomes")
  const review = investigationRequest(data, goal, { finding: {}, rows: first.rows, check })
  assert.equal(review.args.checked, 2)
  assert.deepEqual(review.args.checks, [])
  assert.deepEqual(review.args.rows[0].metrics, { regressed: 9, retained: 0 })
  assert.deepEqual(review.args.rows[1].metrics, { fixed: 10, stillFailing: 21 })
  assert.equal(practiceFilter(review.rows[1]), "fixed")
  assert.doesNotMatch(JSON.stringify(review.args), /PRIVATE_|99999/)
})

test("unmatched engines reveal only a difference flag and never imply zero regressions", () => {
  const data = practiceEvidence({ ...pair, comparable: false, loss: null, changes: [
    ...pair.changes, { key: "engine", before: "PRIVATE_hash", after: "PRIVATE_hash2" },
    { key: "PRIVATE_custom", before: 99999, after: 0 }, { key: "batch", before: 3, after: NaN },
  ], practice: { ...pair.practice, before: null, after: null, paired: 0, unverified: 40, regressed: 0, fixed: 0 } })
  assert.equal(data.rows[0].metrics.baselineMatches, undefined)
  assert.equal(data.rows[1].metrics.hasRegression, undefined)
  assert.equal(data.rows[1].metrics.passesPracticeGate, false)
  assert.ok(!data.checks.some(c => c.id === "paired_outcomes"))
  const controls = data.checks.find(c => c.id === "trial_controls")
  assert.equal(controls.rows[0].metrics.answerEngineChanged, true)
  assert.equal(controls.rows.length, 2)
  assert.equal(practiceFilter(data.checks.find(c => c.id === "missing_pairs").rows[0]), "unverified")
  assert.doesNotMatch(JSON.stringify(data), /PRIVATE_|99999/)
})

test("only a complete comparable set with fixes and no regressions clears the practice gate", () => {
  const practice = { ...pair.practice, after: 19, regressed: 0, retained: 9 }
  assert.equal(practiceEvidence({ ...pair, practice }).rows[1].metrics.passesPracticeGate, true)
  for (const overrides of [{ fixed: 0 }, { paired: 39, capped: 1 }])
    assert.equal(practiceEvidence({ ...pair, practice: { ...practice, ...overrides } }).rows[1].metrics.passesPracticeGate, false)
  const example = practiceEvidence({ ...pair, example: true, comparable: false, practice })
  assert.equal(example.source, "training_example")
  assert.equal(example.rows[1].metrics.passesPracticeGate, false)
})

test("an agent can inspect repetition without exposing answers or sending the counts in advance", () => {
  const data = practiceEvidence({ ...pair, responseCounts: {
    reference: { mostFrequent: 10, distinct: 5, blank: 0 },
    baseline: { mostFrequent: 33, distinct: 6, blank: 0 },
    candidate: { mostFrequent: 39, distinct: 2, blank: 0, text: "PRIVATE_label" },
  } })
  const request = investigationRequest(data, "Explain the increase")
  assert.doesNotMatch(JSON.stringify(request.args), /mostFrequentNonempty|PRIVATE_/)
  const check = request.checks.find(c => c.id === "answer_repetition")
  const review = investigationRequest(data, "Check for repetitive answers", { finding: {}, rows: request.rows, check })
  assert.equal(review.args.checked, 3)
  assert.deepEqual(review.args.rows.slice(0, 3).map(r => r.metrics.mostFrequentNonempty), [10, 33, 39])
  assert.doesNotMatch(JSON.stringify(review.args), /PRIVATE_/)
})
