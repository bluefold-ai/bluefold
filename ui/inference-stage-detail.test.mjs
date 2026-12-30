import assert from "node:assert/strict"
import test from "node:test"
import { exampleFlow } from "./src/lib/inference-flow.ts"
import { stageBreakdown } from "./src/lib/inference-stage-detail.ts"

function values(stage, s) {
  return stageBreakdown(stage, s).rows.map(([, value]) => value).filter(v => v != null)
}

test("reuse requires a reported cache count and keeps measured zero", () => {
  assert.deepEqual(values("input", exampleFlow), [25, 75])
  const request = { source: "benchmark", inputTokens: 20, outputTokens: 5 }
  assert.deepEqual(stageBreakdown("input", request).rows, [["Prompt share", 80]])
  assert.deepEqual(values("input", { ...request, cachedTokens: 0 }), [0, 100])
  assert.deepEqual(values("input", { inputTokens: 0, cachedTokens: 0 }), [])
})

test("keeps generator delay, scheduler delay and first output clocks separate", () => {
  const report = { source: "vllm", config: {}, clientQueueMs: 200, queueMs: 0, serverTtftMs: 40, ttftMs: 100 }
  assert.deepEqual(values("queue", report), [200, 0])
  assert.deepEqual(values("prefill", report), [40, 100])
  assert.deepEqual(values("queue", { ...report, queueMs: null }), [200])
})

test("tail rate requires positive intervals and excludes single-token replies", () => {
  const s = { source: "benchmark", outputTokens: 3, tpotMs: 10, serverMeanItlMs: 4 }
  assert.deepEqual(values("decode", s), [100, 250])
  assert.deepEqual(values("decode", { ...s, tpotMs: 0 }), [250])
  assert.deepEqual(values("decode", { ...s, outputTokens: 1 }), [])
})

test("text gap average uses chunk count and excludes trailing completion time", () => {
  const s = { source: "benchmark", ttftMs: 20, lastTextMs: 100, elapsedMs: 103, outputTokens: 25, textChunks: 5 }
  assert.deepEqual(values("stream", s), [20, 3])
  assert.deepEqual(values("stream", { ...s, lastTextMs: 20, textChunks: 1 }), [83])
  assert.deepEqual(values("stream", { ...s, lastTextMs: 104 }), [])
})

test("live details keep independent percentiles separate from per-request timings", () => {
  const live = { source: "live", metrics: { queueP95Ms: 70, prefillP95Ms: 60, ttftP95Ms: 90,
    running: 9, waiting: 1, prefixCacheHitPct: 0, outputTokensPerSecond: 180, itlP95Ms: 5 } }
  assert.deepEqual(values("input", live), [0])
  assert.deepEqual(values("queue", live), [10])
  assert.deepEqual(values("prefill", live), [70, 60, 90])
  assert.deepEqual(values("decode", live), [5])
  assert.deepEqual(values("stream", live), [180])
  assert.deepEqual(values("queue", { source: "live", metrics: { queueMeanMs: 1, requestMeanMs: 4 } }), [25])
})
