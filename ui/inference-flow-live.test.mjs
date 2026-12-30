import assert from "node:assert/strict"
import test from "node:test"
import { getLiveFlow, liveFlow, openLiveFlow } from "./src/lib/inference-flow-live.ts"

const gpu = {
  index: "1", name: "NVIDIA H100", uuid: "GPU-PRIVATE", smActive: 80, smOccupancy: 25, dramActive: 55,
  usedMemoryMiB: 42000, totalMemoryMiB: 81559, tensorActive: null,
  architecture: { status: "matched", profile: { l2MB: 50 } },
}
const sample = {
  at: 1700000000000, notes: ["PRIVATE"], host: { devices: [{ name: "PRIVATE" }, gpu] },
  engine: {
    framework: "vLLM", version: "0.11.1", notes: ["PRIVATE"], evidence: ["PRIVATE"],
    settings: { dtype: "bfloat16", prefixCaching: false, tensorParallel: 2, blockSize: 16, apiKey: "PRIVATE" },
    metrics: {
      ttftP95Ms: 94, prefillP95Ms: 75, decodeP95Ms: 280, e2eP95Ms: 325, queueP95Ms: 0,
      inputTokens: 56000, outputTokens: 12000, outputTokensPerSecond: 48, kvCachePct: 23, running: 5, waiting: 0,
    },
  },
}

test("live engine totals and independent P95 estimates stay off the request timeline", () => {
  const flow = liveFlow(sample, gpu, "org/tiny")
  assert.equal(flow.source, "live")
  assert.ok(flow.label.includes(new Date(sample.at).toLocaleString("en-GB")))
  assert.match(flow.scope, /independent interval P95/)
  assert.match(flow.scope, /GPU 1 across all processes/)
  assert.equal(flow.framework, "vLLM")
  assert.equal(flow.model, "org/tiny")
  assert.deepEqual(flow.metrics, sample.engine.metrics)
  for (const key of ["ttftMs", "prefillMs", "decodeMs", "queueMs", "elapsedMs", "inputTokens", "outputTokens"]) {
    assert.equal(flow[key], undefined)
  }
  assert.deepEqual(flow.config, { version: "0.11.1", dtype: "bfloat16", prefixCaching: false, tensorParallel: 2, blockSize: 16 })
  assert.equal(flow.gpu.index, "1")
  assert.equal(flow.gpu.architecture.profile.l2MB, 50)
  assert.equal(flow.gpu.smOccupancy, 25)
  assert.equal(flow.gpu.tensorActive, null)
  assert.doesNotMatch(JSON.stringify(flow), /PRIVATE/)
})

test("device-only and first-scrape snapshots preserve missing measurements", () => {
  const device = liveFlow({ ...sample, engine: null }, gpu, "PRIVATE")
  assert.equal(device.metrics, undefined)
  assert.equal(device.model, null)
  assert.doesNotMatch(device.scope, /Server|P95/)
  const first = liveFlow({ ...sample, engine: { ...sample.engine, metrics: { running: 0, ttftP95Ms: null } } },
    undefined, "https://PRIVATE/path")
  assert.deepEqual(first.metrics, { running: 0, ttftP95Ms: null })
  assert.equal(first.gpu, null)
  assert.doesNotMatch(first.scope, /GPU|P95/)
  assert.doesNotMatch(JSON.stringify(first), /PRIVATE/)
  const partial = liveFlow({ ...sample, engine: { ...sample.engine, metrics: { ttftP95Ms: null } } }, gpu, null)
  assert.match(partial.scope, /Server metrics unavailable/)
  assert.equal(partial.gpu.smActive, 80)
})

test("navigation only carries an in-memory snapshot until leaving the flow", () => {
  const events = new EventTarget()
  globalThis.location = { hash: "#/inference/live" }
  globalThis.addEventListener = events.addEventListener.bind(events)
  globalThis.removeEventListener = events.removeEventListener.bind(events)
  try {
    const path = "#/inference/flow/live"
    const flow = liveFlow(sample, gpu, "org/tiny")
    assert.equal(getLiveFlow(), null)
    openLiveFlow(path, flow)
    assert.equal(location.hash, path)
    events.dispatchEvent(new Event("hashchange"))
    assert.equal(getLiveFlow(), flow)
    location.hash = "#/inference"
    events.dispatchEvent(new Event("hashchange"))
    location.hash = path
    assert.equal(getLiveFlow(), null)
  } finally {
    delete globalThis.location
    delete globalThis.addEventListener
    delete globalThis.removeEventListener
  }
})
