// Run with node --experimental-strip-types --test ui/inference-trace.test.mjs
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"
import { parseTrace, tracePairs } from "./src/lib/inference-trace.ts"
import { medianDuration, traceStep, traceSnapshot } from "./src/lib/inference-trace-flow.ts"
import { inspectFlow } from "./src/lib/inference-flow.ts"

const sample = readFileSync(new URL("./src/lib/modal-t4-sample.json", import.meta.url), "utf8")
const load = () => JSON.parse(sample)

test("timed forward passes, host arrivals and instrumented layers stay on their own clocks", () => {
  const report = parseTrace(load())
  const { on, off, onProfile } = tracePairs(report, 1492)
  const trial = on[0]
  const selection = { trial, paired: off[0], profile: onProfile, report }
  const s = traceSnapshot(selection, true)
  assert.equal(s.elapsedMs, trial.elapsedMs)
  assert.equal(s.ttftMs, trial.arrivalsMs[0])
  assert.equal(s.prefillMs, trial.forwardMs[0])
  assert.equal(s.decodeMs, trial.forwardMs.slice(1).reduce((a, b) => a + b))
  assert.equal(s.tpotMs, (trial.arrivalsMs.at(-1) - trial.arrivalsMs[0]) / 23)
  assert.equal(s.queueMs, undefined)
  assert.equal(s.textChunks, undefined)
  assert.equal(s.layout, undefined)
  assert.equal(inspectFlow(s).id, "decode")
  assert.equal(medianDuration(on).toFixed(2), "872.65")
  assert.equal((medianDuration(off) / medianDuration(on)).toFixed(2), "6.73")
  assert.equal(medianDuration([{ elapsedMs: 4 }, { elapsedMs: 2 }, { elapsedMs: 8 }]), 4)
  selection.paired.sameTokens = false
  assert.equal(inspectFlow(s).id, "stream")
})

test("each cached step consumes the previous token, while uncached steps reprocess the context", () => {
  const { on, off } = tracePairs(parseTrace(load()), 172)
  const first = traceStep(on[0], 0)
  assert.equal(first.processed, 172)
  assert.equal(first.gap, null)
  assert.equal(first.written, 172 * 28672)
  const last = traceStep(on[0], 23)
  assert.equal(last.reuse, 194)
  assert.equal(last.processed, 1)
  assert.equal(last.written, 28672)
  assert.equal(last.kv, 195 * 28672)
  assert.equal(traceStep(off[0], 23).processed, 195)
  assert.equal(traceStep(off[0], 23).kv, 0)
})

test("recorded T4 measurements keep the two lengths, timed pairs and profiled passes separate", () => {
  const raw = load()
  raw.trials.reverse()
  const report = parseTrace(raw)
  assert.equal(report.gpu, "Tesla T4")
  for (const length of [172, 1492]) {
    const { on, off, onProfile, offProfile } = tracePairs(report, length)
    for (const [rows, profile, cache] of [[on, onProfile, true], [off, offProfile, false]]) {
      assert.deepEqual(rows.map(t => t.trial), [1, 2, 3, 4])
      assert.ok(rows.every(t => t.cache === cache && t.inputTokens === length && !t.layerUs))
      assert.equal(profile.cache, cache)
      assert.equal(profile.layerUs.length, 24)
      assert.equal(profile.layerUs[0].length, 28)
      assert.equal(profile.kvBytes.at(-1), cache ? (length + 23) * 28672 : 0)
    }
  }
  assert.throws(() => tracePairs(report, 1))
})

test("a token mismatch is a result, not a validation error", () => {
  const raw = load()
  raw.trials[1].sameTokens = false
  assert.equal(tracePairs(parseTrace(raw), 172).on[0].sameTokens, false)
})

function rejectEdits(...edits) {
  for (const edit of edits) {
    const data = load()
    edit(data, data.trials[0], data.trials.find(t => t.cache && t.layerUs))
    assert.throws(() => parseTrace(data), e => e instanceof Error && !e.message.includes("PRIVATE"), String(edit))
  }
}

test("invalid metadata, unrelated fields and unbounded dimensions fail without echoing file contents", () => {
  for (const value of [null, 1, "PRIVATE", [], {}]) assert.throws(() => parseTrace(value))
  rejectEdits(
    d => d.format = "other", d => d.model = "https://host/?token=PRIVATE",
    d => d.gpu = "PRIVATE".repeat(200), d => d.prompts = ["PRIVATE"], (_, t) => t.generated = "PRIVATE",
    d => d.layers = 129, d => d.kvHeads = 5, d => d.memoryBytes = Infinity,
    d => d.device.l2Bytes = d.memoryBytes + 1, d => d.device.warpSize = 0, d => d.device.compute = "PRIVATE",
    (_, t) => t.transferMs = t.arrivalsMs[0], (_, t) => t.detokenizeMs = t.elapsedMs,
    d => d.trials = [], d => d.trials = Array(177).fill(d.trials[0]),
    (_, t) => t.arrivalsMs = Array(129).fill(1),
  )
})

test("older captures never invent transfer times or device limits", () => {
  const raw = load()
  delete raw.device
  for (const t of raw.trials) {
    delete t.transferMs
    delete t.detokenizeMs
  }
  const report = parseTrace(raw)
  assert.equal(report.device, undefined)
  assert.equal(report.trials[0].transferMs, undefined)
})

test("incomplete pairs and duplicate trial numbers cannot contribute to medians", () => {
  rejectEdits(
    d => d.trials.pop(), d => d.trials.shift(), (_, t) => t.cache = true, (_, t) => t.trial = 2,
    (_, t) => t.inputTokens++, (_, t) => t.sameTokens = 1,
    (_, t, profile) => t.layerUs = profile.layerUs, (_, t, profile) => delete profile.layerUs,
    d => d.trials = d.trials.filter(t => t.trial === 1 || t.layerUs),
  )
})

test("check units, array alignment, nested CUDA intervals and actual FP16 payloads", () => {
  rejectEdits(
    (_, t) => t.forwardMs[1] = NaN, (_, t) => t.arrivalsMs[1] = t.arrivalsMs[0],
    (_, t) => t.elapsedMs = t.arrivalsMs.at(-1) - 1, (_, t) => t.tokenizeMs = t.arrivalsMs[0] + 1,
    (_, t) => t.forwardMs.pop(), (_, t) => t.kvBytes[0] = 1,
    (_, t, p) => p.kvBytes[5]++, (_, t, p) => p.peakBytes = 1,
    (_, t, p) => p.layerUs.pop(), (_, t, p) => p.layerUs[0].pop(), (_, t, p) => p.layerUs[0][0].pop(),
    (_, t, p) => p.layerUs[0][0][1] = p.layerUs[0][0][0], (_, t, p) => p.forwardMs[2] *= .5,
  )
})
