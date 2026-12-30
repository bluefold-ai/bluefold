import assert from "node:assert/strict"
import test from "node:test"
import { trainingEvidence } from "./src/lib/training-agent-evidence.ts"
import { investigationRequest } from "./src/lib/inference-agent.ts"

const sample = {
  state: "finished", step: 120, remote: false, data: { train: 960, practice: 40 }, practice: {}, findings: [],
  recipe: { method: "SFT", tuning: "LoRA", settings: { maxSteps: 120, learningRate: .0002, seed: 0, batch: 4 } },
  metrics: [
    { key: "loss", count: 13, first: 2.25, last: .48, firstStep: 0, lastStep: 120, bestStep: 120, best: .48 },
    { key: "evalLoss", count: 5, first: 2.3, last: 1.26, firstStep: 0, lastStep: 120, bestStep: 60, best: 1.07 },
  ],
  metricSeries: [
    { key: "loss", phase: "train", points: [[0, 2.25], [60, .91], [120, .48]] },
    { key: "eval_loss", phase: "validate", points: [[0, 2.3], [30, 1.45], [60, 1.07], [90, 1.12], [120, 1.26]] },
    { key: "eval_mean_token_accuracy", phase: "validate", points: [[60, .78], [120, .71]] },
    { key: "learning_rate", phase: "train", points: [[0, .0002], [100, .00001], [120, 0]] },
  ],
}
const check = (d, id) => d.checks.find(c => c.id === id)

function validate(d) {
  assert.doesNotMatch(JSON.stringify(d), /PRIVATE|99999/)
  assert.ok(d.checks.length <= 4)
  assert.equal(d.checks.length, new Set(d.checks.map(c => c.id)).size)
  for (const c of d.checks) {
    assert.ok(c.rows.length > 0 && c.rows.length + d.rows.length <= 16)
    assert.ok(c.label.length <= 110)
    assert.match(c.id, /^[a-z][a-z0-9_]{0,35}$/)
    for (const r of c.rows) assert.ok(!d.rows.includes(r))
  }
  for (const { rows } of [d, ...d.checks]) for (const r of rows) {
    assert.ok(r.stage)
    assert.ok(r.label.length > 0 && r.label.length <= 110)
    const fields = Object.entries(r.metrics)
    assert.ok(fields.length > 0 && fields.length <= 16)
    for (const [key, value] of fields) {
      assert.match(key, /^[a-z][a-zA-Z0-9]{0,47}$/)
      assert.ok(Number.isFinite(value) || typeof value === "boolean")
    }
  }
}

test("stage-specific review shares only chosen local measurements and preserves real steps", () => {
  const d = trainingEvidence(sample, "validate", true)
  validate(d)
  assert.equal(d.source, "training_example")
  assert.equal(d.rows[0].stage, "validate")
  assert.equal(d.rows.find(r => r.stage === "recipe").metrics.seed, 0)
  assert.equal(d.checks[0].id, "validation_curve")
  const first = investigationRequest(d, "Why?").args
  assert.doesNotMatch(JSON.stringify(first), /TokenAccuracyRatio|loggedLearningRate|"stage":/)
  const { rows, args } = investigationRequest(d, "Why?", { check: d.checks[0] })
  assert.equal(args.checked, 5)
  assert.equal(rows[0].step, 0)
  assert.equal(rows[1].metrics.trainingLoss, undefined)
  assert.equal(rows[2].stage, "validate")
  assert.equal(rows[2].step, 60)
  assert.deepEqual(rows[2].metrics, { step: 60, trainingLoss: .91, validationLoss: 1.07, validationTokenAccuracyRatio: .78 })
  assert.equal(rows[4].metrics.trainingLoss, .48)
  assert.doesNotMatch(JSON.stringify(args), /loggedLearningRate|"stage":/)
  const recipe = trainingEvidence(sample, "recipe", false)
  assert.equal(recipe.checks[0].id, "optimizer_path")
  assert.equal(recipe.checks[0].rows.at(-1).metrics.loggedLearningRate, 0)
  assert.equal(recipe.checks[0].rows[1].metrics.trainingLoss, undefined)
})

test("aggregate practice scores and one linked setting exclude held-out data, answers and arbitrary text", () => {
  const d = trainingEvidence({
    ...sample, data: { ...sample.data, test: 99999 }, projectHint: "PRIVATE",
    recipe: { method: "PRIVATE", tuning: "PRIVATE", settings: { PRIVATE: 99999, seed: 0 }, signals: ["PRIVATE"] },
    findings: [{ code: "PRIVATE", detail: "PRIVATE" }], metrics: [...sample.metrics, { key: "test", last: 99999 }],
    practice: { test: { rows: 99999 }, "practice-before": { matches: 99999 } },
    metricSeries: [...sample.metricSeries, { key: "rewards/PRIVATE/mean", phase: "train", points: [[0, 99999]] }],
    comparison: { run: "PRIVATE", setting: "maxSteps", before: 120, after: 60, scores: [
      { matches: 0, rows: 40, answers: ["PRIVATE"] }, { matches: 13, rows: 40, practiceLossAfter: .4 },
    ] },
  }, "verify", false)
  validate(d)
  assert.equal(d.source, "training")
  assert.equal(d.checks[0].id, "practice_scores")
  assert.deepEqual(d.checks[0].rows.map(r => r.metrics), [
    { before: 120, after: 60 }, { rows: 40, matches: 0 }, { rows: 40, matches: 13, practiceLoss: .4 },
  ])
  assert.equal(d.rows[0].metrics.linkedTrial, true)
  assert.doesNotMatch(JSON.stringify(investigationRequest(d, "Compare").args), /practiceLoss|matches/)
})

test("sampled curves keep the validation low, never align ambiguous or whole-run means", () => {
  const d = trainingEvidence({ ...sample, metricSeries: [
    { key: "train_loss", phase: "train", points: [[60, 99999]] },
    { key: "loss", phase: "train", points: [[60, 99999]] },
    { key: "training/loss", phase: "train", points: [[60, 99999]] },
    { key: "eval_loss", phase: "validate", points: Array.from({ length: 120 }, (_, i) => [i + 1, i === 59 ? 1.07 : 2]) },
    { key: "val_mean_token_accuracy", phase: "validate", points: [[60, 99999]] },
  ] }, "validate", false)
  validate(d)
  assert.equal(d.checks[0].rows.find(r => r.step === 60).metrics.validationLoss, 1.07)
  assert.ok(d.checks[0].rows.every(r => r.metrics.trainingLoss === undefined))
})

test("hardware is joined only on matching steps and keeps distinct resource units", () => {
  const d = trainingEvidence({ ...sample, findings: [{ code: "out_of_memory" }], hardware: { metrics: [
    { key: "tokensPerSecond", points: [[0, 12], [10, 9]] },
    { key: "tokensPerGpuSecond", points: [[10, 3]] },
    { key: "memoryUsedGiB", points: [[10, 12], [20, 22]] },
    { key: "memoryTotalGiB", points: [[10, 24]] },
    { key: "PRIVATE", points: [[10, 99999]] },
  ] } }, "train", false)
  validate(d)
  assert.equal(d.checks[0].id, "hardware_window")
  assert.deepEqual(d.checks[0].rows.map(r => r.metrics), [
    { step: 0, tokensPerSecond: 12 },
    { step: 10, tokensPerSecond: 9, tokensPerGpuSecond: 3, memoryUsedGiB: 12, memoryTotalGiB: 24 },
    { step: 20, memoryUsedGiB: 22 },
  ])
})

test("policy and sparse logs with no validation keep unknowns separate", () => {
  const d = trainingEvidence({ ...sample, recipe: { method: "GRPO", settings: {} }, metrics: [
    { key: "reward", first: 0, firstStep: 0, last: .32, lastStep: 80 },
    { key: "responseAtLimit", first: 0, firstStep: 50, last: .4, lastStep: 70 },
    { key: "completionTruncation", first: 0, firstStep: 30, last: .1, lastStep: 60 },
  ], metricSeries: [], practice: { practice: { matches: 0, rows: 1 } } }, "train", false)
  validate(d)
  assert.equal(d.rows[0].metrics.hasValidationLoss, false)
  assert.equal(d.checks[0].id, "policy_signals")
  assert.deepEqual(d.checks[0].rows.map(r => r.step), [80, 70, 60])
  assert.equal(check(d, "practice_scores").rows.length, 1)
  assert.equal(check(d, "validation_curve"), undefined)
  const empty = trainingEvidence({ ...sample, step: null, metrics: [], metricSeries: [], data: {} }, "data", false)
  validate(empty)
  assert.equal(empty.checks.length, 0)
  assert.equal(empty.rows[0].metrics.snapshotStep, undefined)
})

test("training-only logs offer an objective curve but never infer checkpoint loss from a whole-run mean", () => {
  const base = { ...sample, metrics: [sample.metrics[0]], metricSeries: [sample.metricSeries[0]] }
  const d = trainingEvidence(base, "train", false)
  validate(d)
  assert.deepEqual(check(d, "training_curve").rows.map(r => r.metrics.trainingLoss), [2.25, .91, .48])
  const aggregate = trainingEvidence({ ...base, metricSeries: [{ ...sample.metricSeries[0], key: "train_loss" }] }, "train", false)
  assert.equal(aggregate.checks.length, 0)
  assert.ok(aggregate.rows.some(r => r.label === "Whole-run training loss"))
})

test("duplicate policy signals and invalid fractions never become a trend", () => {
  const d = trainingEvidence({ ...sample, metrics: [
    { key: "reward", first: 0, last: 99999 },
    { key: "reward", first: 99999, last: .7 },
    { key: "rewardAccuracy", first: 0, last: 99999 },
  ] }, "train", false)
  validate(d)
  assert.equal(check(d, "policy_signals"), undefined)
})

test("native MLX counters are available without inferring a rate from elapsed time", () => {
  const d = trainingEvidence({ ...sample, metrics: [
    { key: "seconds", firstStep: 0, first: 3.31, lastStep: 8, last: 11.81 },
    { key: "tokens", firstStep: 1, first: 0, lastStep: 8, last: 200 },
  ], metricSeries: [] }, "train", false)
  validate(d)
  const rows = check(d, "hardware_window").rows
  assert.deepEqual(rows.map(r => r.metrics.last), [11.81, 200])
  assert.doesNotMatch(JSON.stringify(rows), /perSecond/i)
})

test("Megatron loss tags support same-step local checks", () => {
  for (const [train, validateTag] of [["train/gpt_loss", "eval/gpt_loss"], ["train/loss_mean", "eval/eval gpt_loss"]]) {
    const d = trainingEvidence({ ...sample, metricSeries: [
      { ...sample.metricSeries[0], key: train }, { ...sample.metricSeries[1], key: validateTag },
    ] }, "validate", false)
    assert.deepEqual(check(d, "validation_curve").rows[2].metrics, { step: 60, trainingLoss: .91, validationLoss: 1.07 })
  }
})
