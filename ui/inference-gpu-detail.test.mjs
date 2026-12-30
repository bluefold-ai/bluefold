// Run with node --experimental-strip-types --test ui/inference-gpu-detail.test.mjs
import assert from "node:assert/strict"
import test from "node:test"
import { cacheLookups, captureMetrics, dramTraffic, launchWork, traceMemory } from "./src/lib/inference-gpu-detail.ts"
import { parseNsight } from "./src/lib/nsight.ts"
import { exampleCsv } from "./src/lib/nsight-example.ts"

const [decode, prefill] = parseNsight(exampleCsv).kernels
const launch = (header, units, values) => parseNsight(["Kernel Name," + header, "," + units, "launch," + values].join("\n")).kernels[0]

test("trace peaks compare only the timed pair, always KV on minus KV off, separately from final KV", () => {
  const on = { cache: true, peakBytes: 600, kvBytes: [30, 50] }
  const off = { cache: false, peakBytes: 700, kvBytes: [0, 0] }
  const trace = { report: { memoryBytes: 1000 }, profile: { ...on, peakBytes: 900 } }
  const measured = traceMemory({ ...trace, trial: on, paired: off })
  assert.deepEqual(measured, { delta: -100, runs: [
    { label: "KV on", peak: 600, pct: 60, lastKV: 50 },
    { label: "KV off", peak: 700, pct: 70, lastKV: 0 },
  ] })
  assert.deepEqual(traceMemory({ ...trace, trial: off, paired: on }), measured)
})

test("drilldowns use the counters of the selected launch and keep both cache boundaries separate", () => {
  const { read, write } = dramTraffic(decode)
  assert.equal(read.gbPerSecond, 1160)
  assert.equal(write.gbPerSecond, 40)
  assert.equal(read.share + write.share, 100)
  assert.equal(dramTraffic(prefill).read.share, 80)
  assert.deepEqual(cacheLookups(decode, "l1"), { hits: 4_680_000, misses: 13_320_000, hitPct: 26 })
  assert.deepEqual(cacheLookups(decode, "l2"), { hits: 4_080_000, misses: 7_920_000, hitPct: 34 })
  assert.deepEqual(cacheLookups(prefill, "l2"), { hits: 3_000_000, misses: 1_000_000, hitPct: 75 })
})

test("unreported bytes and zero traffic never become fabricated percentages or bandwidth", () => {
  const partial = launch("gpu__time_duration.sum,dram__bytes.sum,dram__bytes_read.sum", "usecond,byte,byte", "2,5000,4000")
  assert.deepEqual(dramTraffic(partial), { read: { bytes: 4000, share: null, gbPerSecond: 2 }, write: null })
  const pair = values => dramTraffic(launch("gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum", "ns,B,B", values))
  assert.deepEqual(pair("0,0,4000").read, { bytes: 0, share: 0, gbPerSecond: null })
  assert.deepEqual(pair("200,0,0").write, { bytes: 0, share: null, gbPerSecond: 0 })
})

test("a hit ratio alone cannot recover counts and an empty cache trace has no distribution", () => {
  const ratio = launch("lts__t_sector_hit_rate.pct", "%", "75")
  assert.deepEqual(cacheLookups(ratio, "l2"), { hits: null, misses: null, hitPct: 75 })
  assert.equal(cacheLookups(ratio, "l1"), null)
  assert.equal(cacheLookups(launch(captureMetrics.l2.join(","), "sector,%", "0,0"), "l2"), null)
  assert.deepEqual(cacheLookups(launch(captureMetrics.l1.join(","), "sector,%", "2,0"), "l1"),
    { hits: 0, misses: 2, hitPct: 0 })
})

test("logical warps round up per block, and FLOP rates stay separate even for zero operations", () => {
  const k = launch("gpu__time_duration.sum,launch__grid_size,launch__block_size", "ns,block,thread", "30,7,33")
  assert.deepEqual(launchWork(k).warps, { blocks: 7, perBlock: 2, total: 14 })
  assert.deepEqual(launchWork(decode).paths, [{ name: "FP32", tflops: 2.4 }, { name: "Tensor BF16 → FP32", tflops: 0 }])
  assert.deepEqual(launchWork({ ...prefill, durationNs: null }).paths, [])
})

test("each suggested collection captures columns the importer recognizes", () => {
  const [header, units, row] = exampleCsv.split("\n").map(line => line.split(","))
  const subset = id => {
    const columns = ["Kernel Name", "gpu__time_duration.sum", ...captureMetrics[id]]
    const extract = fields => columns.map(key => fields[header.indexOf(key)]).join(",")
    return parseNsight([header, units, row].map(extract).join("\n")).kernels[0]
  }
  assert.deepEqual(dramTraffic(subset("dram")), dramTraffic(decode))
  for (const id of ["l1", "l2"]) assert.deepEqual(cacheLookups(subset(id), id), cacheLookups(decode, id))
  const sm = subset("sm")
  assert.deepEqual(launchWork(sm).warps, launchWork(decode).warps)
  assert.deepEqual([sm.sm, sm.occupancy, sm.dram, sm.counters.registers], [30, 43, 80, 68])
})
