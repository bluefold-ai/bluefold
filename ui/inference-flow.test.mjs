import assert from "node:assert/strict"
import test from "node:test"
import { clientTime, chunkPeaks, exampleFlow, fmt, inspectFlow, kernelSignal, kvEstimate, size } from "./src/lib/inference-flow.ts"

test("non-streaming requests keep server timing without implying a client time split or a quality win", () => {
  const s = { source: "benchmark", elapsedMs: 420, serverTtftMs: 45, prefillMs: 40, decodeMs: 22 }
  assert.equal(clientTime(s), null)
  assert.equal(inspectFlow(s).id, "prefill")
  assert.equal(inspectFlow({ ...s, decodeMs: 50 }).id, "decode")
  assert.equal(inspectFlow({ ...s, outcome: "failed" }).title, "Answer mismatch")
  assert.equal(inspectFlow({ ...s, outcome: "capped" }).title, "Output limit reached")
})

test("KV includes the prompt at first output and rounds only the block allocation", () => {
  const { layout } = exampleFlow
  const one = kvEstimate(layout, 2048, 1)
  assert.equal(one.perToken, 131072)
  assert.equal(one.blocks, 128)
  assert.equal(size(one.payload), "256 MiB")
  assert.deepEqual(kvEstimate(layout, 2048, 0), one)
  const two = kvEstimate(layout, 2048, 2)
  assert.equal(two.tokens, 2049)
  assert.equal(two.blocks, 129)
  assert.equal(two.payload, one.payload + one.perToken)
  assert.equal(size(two.reserved), "258 MiB")
  assert.equal(kvEstimate({ ...layout, bytes: 1 }, 2048, 2).payload, two.payload / 2)
  assert.equal(kvEstimate({ ...layout, blockSize: 0 }, 2, 2), null)
  assert.equal(kvEstimate({ ...layout, layers: 1e13 }, 2000, 1), null)
  assert.equal(kvEstimate(undefined, 2048, 1), null)
  assert.equal(kvEstimate(layout, null, 1), null)
})

test("keeps client time separate from server intervals, missing values and service percentiles", () => {
  const s = { ...exampleFlow, elapsedMs: 800, ttftMs: 200 }
  assert.deepEqual(clientTime(s), { first: 200, after: 600, fraction: .25 })
  assert.equal(clientTime({ ...s, source: "live" }), null)
  assert.equal(clientTime({ ...s, ttftMs: 801 }), null)
  assert.equal(clientTime({ ...s, ttftMs: null }), null)
  assert.equal(fmt(null, "%"), "—")
  assert.equal(fmt(0, "%"), "0%")
  assert.equal(fmt(.0001, " ms"), "<0.01 ms")
  assert.equal(size(0), "0 B")
  assert.equal(size(1024), "1 KiB")
})

test("suggests tests from corresponding measurements, without adding percentiles", () => {
  const s = { ...exampleFlow, source: "benchmark", metrics: undefined }
  assert.equal(inspectFlow({ ...s, queueMs: 180, serverTtftMs: 30 }).id, "queue")
  assert.equal(inspectFlow({ ...s, serverTtftMs: 50 }).id, "decode")
  assert.equal(inspectFlow({ ...s, ttftMs: 900 }).id, "prefill")
  assert.equal(inspectFlow({ ...s, ttftMs: null }).id, "decode")
  assert.equal(inspectFlow({ ...s, ttftMs: null, decodeMs: null, prefillMs: null, serverTtftMs: null }).id, "stream")
  const live = { source: "live", metrics: { prefillP95Ms: 80, decodeP95Ms: 700, ttftP95Ms: 75 } }
  assert.match(inspectFlow(live).title, /Independent/)
  assert.equal(inspectFlow({ ...live, metrics: { waiting: 7 } }).id, "queue")
  assert.equal(inspectFlow({ ...live, metrics: { waiting: 7, preemptions: 3 } }).id, "kv")
  assert.match(kernelSignal({ dram: 90, sm: 25 }), /DRAM throughput is closer/)
  assert.match(kernelSignal({ dram: null, sm: 25 }), /Collect/)
})

test("chunk chart downsampling preserves stalls and their actual indices", () => {
  const gaps = Array(12345).fill(12)
  gaps[4242] = 900
  const bins = chunkPeaks(gaps)
  assert.equal(bins.length, 100)
  assert.deepEqual(bins.find(b => b.ms === 900), { index: 4243, ms: 900 })
  assert.deepEqual(chunkPeaks([0, 4]), [{ index: 1, ms: 0 }, { index: 2, ms: 4 }])
  assert.deepEqual(chunkPeaks([]), [])
})
