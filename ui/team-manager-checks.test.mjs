import assert from "node:assert/strict"
import test from "node:test"
import { checkQuestion, managerCheck } from "./src/lib/team-manager-checks.ts"

const evidence = { verdict: "matched", total: 8, passed: 5, candidatePassed: 7, workloadMatched: true }
const check = { stamp: "patch", evidence, baseline: { code: 0 }, candidate: { code: 0 }, memorySaved: true }
const row = { changed: ["engine.py"], patchStamp: "patch", comparisons: [check] }

test("a manager reports memory and case counts for the latest current comparison only", () => {
  assert.deepEqual(managerCheck(row), { label: "5 → 7 of 8 passed", warning: false, saved: true })
  assert.equal(managerCheck({ ...row, changed: [] }), undefined)
  assert.deepEqual(managerCheck({ ...row, applied: true }), { label: "Applied · 5 → 7 of 8 passed", warning: false, saved: true })
  assert.deepEqual(managerCheck({ ...row, applied: true, comparisons: [] }), { label: "Applied" })
  assert.deepEqual(managerCheck({ ...row, comparisons: [] }), { label: "Not checked" })
  assert.deepEqual(managerCheck({ ...row, patchStamp: null }), { label: "Patch changed" })
  assert.deepEqual(managerCheck({ ...row, comparisons: [{ ...check, stamp: "different" }, check] }), { label: "Patch changed" })
})

test("successful exits do not imply a measured gain or matching workload", () => {
  const result = patch => managerCheck({ ...row, comparisons: [{ ...check, memorySaved: false, ...patch }] })
  assert.deepEqual(result({ evidence: null }), { label: "Commands passed · No case data", warning: true, saved: false })
  assert.match(result({ evidence: { ...evidence, workloadMatched: false } }).label, /Workload ID missing/)
  assert.equal(result({ evidence: { verdict: "inconclusive" } }).label, "Inconclusive")
  assert.equal(result({ evidence: { verdict: "regression", lost: 1 } }).label, "1 case regressed")
  assert.equal(result({ evidence: { verdict: "regression" } }).label, "Regression detected")
  assert.equal(result({ baseline: { code: 1 } }).label, "Baseline failed")
  assert.equal(result({ candidate: { code: 1 } }).label, "Candidate failed")
  assert.equal(result({ baseline: { code: 1 }, candidate: { code: 1 } }).label, "Both checks failed")
})

test("a verification draft contains aggregate measurements only", () => {
  const draft = checkQuestion("Engineer", { ...evidence, lost: 1, lostCases: ["private-id"], reason: "private output",
    metrics: [{ name: "p95_ms", before: 182, after: 153 }, { name: "private metric", before: 1, after: 2 }] })
  assert.match(draft, /p95_ms 182 → 153/)
  assert.match(draft, /Passes 5 → 7 of 8 · lost 1/)
  assert.doesNotMatch(draft, /private/)
})
