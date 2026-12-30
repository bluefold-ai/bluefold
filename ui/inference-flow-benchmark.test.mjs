import assert from "node:assert/strict"
import test from "node:test"
import { benchmarkLevels, benchmarkSnapshot } from "./src/lib/inference-flow-benchmark.ts"

const secret = "PRIVATE_INPUT"
const run = {
  id: "trial", names: [secret], state: "done", stale: false,
  before: { model: "a", transport: "server", address: secret, keyEnv: secret },
  after: { model: "b", transport: "ssh", host: secret },
  config: {
    concurrency: 2, timeout: 20, warmup: 1, repeats: 2,
    before: { maxTokens: 16, temperature: 0, servingNote: secret },
    after: { maxTokens: 32, temperature: 0.5, quantization: "int8" },
  },
}
const sweep = { ...run, config: { ...run.config, optimization: { levels: [2, 4], stream: true } } }
const pair = {
  before: { status: "failed", inputTokens: 0, outputTokens: 1, elapsedMs: 50, response: secret },
  after: { status: "passed", inputTokens: 32, outputTokens: 5, elapsedMs: 120, ttftMs: 40, response: secret,
    serverQueueMs: 0, serverTtftMs: 35, textChunks: 3, lastTextMs: 100, maxTextGapMs: 50 },
  prompt: secret, expected: secret,
}

test("saved request keeps client and server times separate and omits text and connection details", () => {
  assert.deepEqual(benchmarkLevels(sweep), [2, 4])
  const s = benchmarkSnapshot(sweep, pair, "after", 0, 1, 4)
  assert.equal(s.model, "b")
  assert.equal(s.label, "Candidate · Case 1 · Attempt 2")
  assert.equal(s.config["Concurrency limit"], 4)
  assert.equal(s.config["Output limit"], 32)
  assert.equal(s.config.Streaming, true)
  assert.equal(s.queueMs, 0)
  assert.equal(s.ttftMs, 40)
  assert.equal(s.serverTtftMs, 35)
  assert.equal(s.tpotMs, 20)
  assert.equal(s.prefillMs, undefined)
  assert.equal(s.decodeMs, undefined)
  assert.equal(s.maxTextGapMs, 50)
  assert.equal(s.textChunks, 3)
  assert.equal(s.gapsMs, undefined)
  assert.ok(!JSON.stringify(s).includes(secret))
})

test("a wrong answer is measurable, missing and failed requests are not", () => {
  assert.deepEqual(benchmarkLevels(run), [])
  const s = benchmarkSnapshot(run, pair, "before", 0, 0)
  assert.ok(!JSON.stringify(s).includes(secret))
  assert.match(s.scope, /mismatch/)
  assert.equal(s.inputTokens, 0)
  assert.equal(s.config.Streaming, false)
  assert.equal(s.config.Temperature, 0)
  assert.equal(s.tpotMs, null)
  assert.equal(s.ttftMs, undefined)
  assert.equal(s.maxTextGapMs, null)
  assert.equal(benchmarkSnapshot(run, { before: null }, "before", 0, 0), null)
  assert.equal(benchmarkSnapshot(run, { after: { status: "error", error: secret } }, "after", 0, 0), null)
})

test("research benchmarks pair unequal loads and use recorded rounds as slots", () => {
  const paired = { ...sweep, readingMethod: { original: 3, concurrency: 4 } }
  const loop = { ...paired, readingLoop: { rounds: [{ level: 4 }, { level: 6 }] } }
  assert.deepEqual(benchmarkLevels(paired), [])
  assert.deepEqual(benchmarkLevels(loop), [4, 6])
  const limit = (source, side, level) => benchmarkSnapshot(source, pair, side, 0, 0, level).config["Concurrency limit"]
  assert.equal(limit(paired, "before"), 3)
  assert.equal(limit(paired, "after"), 4)
  assert.equal(limit(loop, "before", 6), 3)
  assert.equal(limit(loop, "after", 6), 6)
})

test("one chunk is not a gap and a single output token gives no TPOT", () => {
  const after = { ...pair.after, textChunks: 1, outputTokens: 1 }
  const s = benchmarkSnapshot(sweep, { after }, "after", 0, 0, 2)
  assert.equal(s.tpotMs, null)
  assert.equal(s.maxTextGapMs, null)
})
