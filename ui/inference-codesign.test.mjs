import assert from "node:assert/strict"
import test from "node:test"
import { aligned, bounds, capacity, capacityTrial, compareSettings, poolLimit, startingShape, trafficModel } from "./src/lib/inference-codesign.ts"
import { findingPath, pathsFor } from "./src/lib/inference-paths.ts"
import { liveFlow } from "./src/lib/inference-flow-live.ts"

const shape = { layers: 32, kvHeads: 8, headDim: 128, blockSize: 16, bytes: 2,
  batch: 24, context: 2111, tp: 1, pp: 1 }
const shapeOf = overrides => capacity({ ...shape, ...overrides }, 32)

test("account for unshared KV blocks by rank and stop dividing at one local KV head", () => {
  const single = shapeOf({})
  assert.equal(single.perToken, 128 * 1024)
  assert.equal(single.blocks, 132)
  assert.equal(single.waste, 3 * 2 ** 20)
  assert.equal(single.reserved, single.total)
  assert.equal(shapeOf({ context: 2112 }).waste, 0)
  assert.equal(shapeOf({ batch: 12 }).reserved, single.reserved / 2)
  assert.equal(shapeOf({ tp: 4, pp: 2 }).reserved, single.reserved / 8)
  const replicated = shapeOf({ tp: 16, pp: 2 })
  assert.equal(replicated.copies, 2)
  assert.equal(replicated.reserved, shapeOf({ tp: 8, pp: 2 }).reserved)
  assert.equal(replicated.total, single.total * 2)
})

test("model a one-variable experiment and check the per-rank pool independently of free GPU memory", () => {
  const perSequence = shapeOf({}).reserved / shape.batch
  assert.equal(poolLimit(perSequence, 6), 23)
  assert.equal(poolLimit(perSequence, .01), 0)
  assert.equal(poolLimit(perSequence, -6), null)
  assert.equal(poolLimit(0, 6), null)
  assert.equal(capacityTrial(shape, "tp", 3), null)
  assert.equal(capacityTrial(shape, "batch", 24), null)
  const choice = capacityTrial(shape, "tp", 2)
  assert.equal(choice.path, "links")
  assert.match(choice.change, /from 1 to 2/)
  assert.match(choice.model, /6643777536 → 3321888768/)
  assert.match(choice.check, /output quality/)
})

test("reject invalid sharding, unsupported values and imprecise byte counts", () => {
  for (const change of [{ tp: 3 }, { pp: 3 }, { batch: 0 }, { context: 4.5 }, { bytes: 3 },
    { bytes: NaN }, { tp: 64 }, { context: Number.MAX_SAFE_INTEGER }, { kvHeads: 7 }]) {
    assert.ok(shapeOf(change).error, JSON.stringify(change))
  }
  assert.ok(capacity({ ...shape, kvHeads: 6, tp: 4 }).error)
  assert.equal(bounds(shape, { maxModelLen: 2000, maxSequences: 16, maxBatchedTokens: 20 }).length, 3)
  assert.equal(bounds(shape, { maxBatchedTokens: 64 }).length, 0)
})

test("differentiate a single request from live cumulative counts, ceilings and instantaneous gauges", () => {
  const engine = {
    framework: "vLLM", settings: { maxModelLen: 4096, kvCacheDtype: "auto", blockSize: 16, tensorParallel: 2,
      kvHeads: 4, layers: 24, queryHeads: 16, headDim: 128, chunkedPrefill: false, attentionBackend: "flash_attn",
      gpuMemoryUtilization: .9, apiKey: "PRIVATE" },
    metrics: { running: 7, inputTokens: 9000, outputTokens: 2000, ttftP95Ms: 50, tpotP95Ms: 7 },
  }
  const s = liveFlow({ at: 1, engine }, undefined, "test")
  const derived = startingShape(s)
  assert.equal(derived.context, undefined)
  assert.equal(derived.batch, undefined)
  assert.equal(derived.bytes, undefined)
  assert.equal(derived.layers, 24)
  assert.equal(derived.tp, 2)
  assert.equal(s.config.chunkedPrefill, false)
  assert.doesNotMatch(JSON.stringify(s), /PRIVATE/)
  const request = { config: { kvCacheDtype: "fp8_e4m3" }, inputTokens: 80, outputTokens: 10 }
  assert.equal(startingShape(request).context, 89)
  assert.equal(startingShape(request).bytes, 1)
  assert.equal(startingShape({ config: { kvCacheDtype: "constructor" } }).bytes, undefined)
  const p = pathsFor({ s })
  assert.deepEqual(p.find(v => v.id === "decode").software[0], ["Per token P95", 7, " ms"])
  assert.ok(!p.find(v => v.id === "kv").software.some(([, v]) => v === 9000))
  assert.equal(findingPath({ code: "memory_capacity" }), "kv")
  assert.equal(findingPath({ code: "decode_traffic" }), "decode")
  assert.equal(findingPath({ code: "unknown" }), undefined)
})

test("decode traffic uses the payload without padding, binary GiB and decimal GB/s", () => {
  const m = trafficModel(2 ** 30, 3, 1000)
  assert.equal(m.ms, 4.294967296)
  assert.equal(m.kvShare, 25)
  assert.equal(trafficModel(1, 1, 0), null)
  assert.equal(trafficModel(2 ** 30, 3, Infinity), null)
  assert.equal(trafficModel(1, Number.MAX_VALUE, 100), null)
})

test("pair only measured finite observations including zero, require six and reject constants", () => {
  const polls = Array.from({ length: 6 }, (_, at) => ({ at, a: at, b: 5 - at }))
  assert.ok(Math.abs(aligned(polls).r + 1) < 1e-10)
  assert.deepEqual(aligned([...polls.slice(1), { a: 0 }, { a: 0, b: NaN }, { a: null, b: 6 }]), { n: 5, r: null })
  assert.equal(aligned(polls.map(p => ({ ...p, a: .1 }))).r, null)
  assert.ok(Math.abs(aligned(polls.map(p => ({ ...p, a: p.a * 1e300 }))).r + 1) < 1e-10)
})

test("compare only scoped declarations, preserve ambiguities, normalize flags and dtype aliases", () => {
  const setting = (label, value, component = "vLLM") => ({ kind: "setting", component, label, value, line: 3 })
  const project = { modules: [{ path: "serve.sh", events: [
    setting("Precision", "bf16"), setting("Chunked prefill", "disabled"), setting("Tensor parallel", "2"),
    setting("Max sequences", "64"), setting("Max sequences", "128"), setting("Tensor parallel", "4", "SGLang"),
    setting("KV cache dtype", "fp16", "Serving settings"), setting("Precision", "PRIVATE", "Trainer"),
  ] }] }
  const s = { source: "live", framework: "vLLM", config: { dtype: "bfloat16", chunkedPrefill: false,
    tensorParallel: 4, maxSequences: 128, kvCacheDtype: "half", attentionBackend: "flashinfer" } }
  const rows = compareSettings(s, project)
  assert.deepEqual(Object.fromEntries(rows.map(r => [r.key, r.status])), {
    dtype: "Match", maxSequences: "Multiple", tensorParallel: "Different", chunkedPrefill: "Match",
    kvCacheDtype: "Unverified", attentionBackend: "Runtime only",
  })
  assert.doesNotMatch(JSON.stringify(rows), /PRIVATE|SGLang/)
  assert.ok(compareSettings({ ...s, source: "example" }, project).every(r => !r.declarations.length))
})
