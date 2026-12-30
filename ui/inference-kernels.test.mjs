// Run with node --experimental-strip-types --test ui/inference-kernels.test.mjs
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"
import { gunzipSync } from "node:zlib"
import { indexKernels, kernelStats, kernelTotals, operatorBreakdown, parseKernelCapture } from "./src/lib/inference-kernels.ts"

test("recorded Qwen T4 run maps every launch to a token and preserves attention input shapes", () => {
  const bytes = readFileSync(new URL("./src/lib/modal-t4-kernels.json.gz", import.meta.url))
  const capture = parseKernelCapture(JSON.parse(gunzipSync(bytes).toString("utf8")))
  assert.equal(capture.layers, 28)
  assert.equal(capture.sameTokens, true)
  assert.equal(capture.unmapped, 0)
  const { all, steps } = indexKernels(capture)
  assert.equal(all.launches.length, 28700)
  assert.ok(capture.specs.every(spec => spec.api === "cudaLaunchKernel"))
  assert.equal(steps.size, 24)
  for (let n = 1; n <= 24; n++) {
    const step = steps.get(n)
    assert.equal(step.launches.length, n === 1 ? 1169 : 1197)
    assert.equal(step.layers.size, 29)
    assert.ok(step.layers.get(0).launches.some(row => row[2] === "sampling"))
    for (let layer = 1; layer <= 28; layer++) {
      const rows = step.layers.get(layer).launches
      const attention = rows.find(row => capture.specs[row[3]].op === "aten::_efficient_attention_forward")
      assert.equal(attention[2], "self_attn")
      const spec = capture.specs[attention[3]]
      assert.match(spec.name, /fmha_cutlass/)
      assert.deepEqual(spec.shapes[0], [1, n === 1 ? 1492 : 1, 12, 128])
      assert.deepEqual(spec.shapes[1], [1, 1492 + n - 1, 12, 128])
    }
  }
  // Device execution can start before the host dispatch returns.
  assert.ok(all.launches.some(row => row[8] !== null && row[6] < row[8] + row[9]))
  const { totals, rows, decodeSteps } = operatorBreakdown(capture)
  assert.deepEqual(totals, { prefill: 203659487, decode: 598846809 })
  assert.equal(decodeSteps, 23)
  const cat = rows.find(item => item.module === "self_attn" && item.op === "aten::cat")
  assert.equal(cat.prefill.count, 56)
  assert.equal(cat.decode.count, 2576)
  assert.equal(cat.decode.totalNs, 21133750)
  assert.deepEqual(cat.decode.slowest.slice(0, 2), [2, 10])
  assert.deepEqual(capture.specs[cat.decode.slowest[3]].shapes, [[1, 2, 1492, 128], [1, 2, 1, 128]])
})

function fixture() {
  const gemm = {
    name: "void at::native::kernel<" + "tensor<float, 4>, ".repeat(100) + "int>()",
    op: "aten::mm", shapes: [[1, 1536], [1536, 2048]], grid: [128, 1, 1], block: [32, 8, 1],
    registers: 88, sharedBytes: 49152, occupancy: 31.25, device: 0,
  }
  return {
    format: "yoomi.kineto.v1", project: "Hugging Face Transformers", model: "Qwen/Qwen2.5-1.5B-Instruct",
    revision: "a".repeat(40), torch: "2.7.1+cu126", cuda: "12.6", gpu: "Tesla T4", framework: "4.53.3",
    attention: "sdpa", layers: 2, inputTokens: 172, outputTokens: 2, cache: true, sameTokens: true,
    specs: [gemm, { ...gemm, op: "aten::addmm", shapes: [], sharedBytes: 0, registers: null, occupancy: null }],
    launches: [
      [2, 0, "lm_head", 0, 7, 101, 210, 5, null, null],
      [1, 1, "self_attn.q_proj", 0, 7, 101, 100, 50, 70, 2],
      [1, 1, "self_attn.k_proj", 1, 8, 102, 110, 10, 80, 3],
      [1, 2, "mlp.up_proj", 0, 8, 103, 130, 40, 90, 1],
      [1, 2, "mlp.down_proj", 1, 7, 104, 190, 20, 150, 4],
    ],
    unmapped: 2,
  }
}

test("index by marked token and layer, preserving non-layer work and overlapping streams", () => {
  const capture = parseKernelCapture(fixture())
  const { all, steps } = indexKernels(capture)
  assert.equal(all.startNs, 100)
  assert.equal(all.endNs, 215)
  assert.equal(all.totalNs, 125)
  assert.equal(all.activeNs, 95)
  assert.deepEqual(all.launches.map(row => row[6]), [100, 110, 130, 190, 210])
  assert.equal(capture.launches[0][6], 210)
  const prefill = steps.get(1)
  assert.equal(prefill.activeNs, 90)
  assert.equal(prefill.layers.get(1).activeNs, 50)
  assert.equal(prefill.layers.get(2).activeNs, 60)
  assert.equal(steps.get(2).layers.get(0).launches[0][2], "lm_head")
  assert.equal(steps.get(2).layers.get(1), undefined)
  assert.equal(capture.unmapped, 2)
})

test("kernel totals distinguish the same symbol with different launch metadata", () => {
  const { launches, specs } = parseKernelCapture(fixture())
  assert.equal(specs[0].name, specs[1].name)
  assert.equal(specs[1].sharedBytes, 0)
  assert.equal(specs[1].occupancy, null)
  assert.deepEqual(kernelTotals(launches), [
    { specIndex: 0, count: 3, totalNs: 95, maxNs: 50 },
    { specIndex: 1, count: 2, totalNs: 30, maxNs: 20 },
  ])
  assert.deepEqual(kernelStats([]), { launches: [], startNs: 0, endNs: 0, totalNs: 0, activeNs: 0 })
  assert.equal(kernelStats(launches.filter(row => row[4] === 8)).activeNs, 50)
})

test("profiling mismatches, absent CPU measurements and repeated correlation IDs survive import", () => {
  const raw = fixture()
  raw.sameTokens = false
  raw.launches[0][6] += 1_000_000_000_000
  const capture = parseKernelCapture(raw)
  assert.equal(capture.sameTokens, false)
  assert.equal(capture.launches[0][8], null)
  assert.equal(capture.launches[0][5], capture.launches[1][5])
  assert.equal(indexKernels(capture).all.activeNs, 95)
})

function reject(...changes) {
  for (const change of changes) {
    const data = fixture()
    change(data, data.specs[0], data.launches[0])
    assert.throws(() => parseKernelCapture(data), e => e instanceof Error && !e.message.includes("PRIVATE"), String(change))
  }
}

test("reject unrelated traces, extra fields and invalid dimensions without echoing input", () => {
  for (const bad of [null, [], 3, "PRIVATE", {}, { traceEvents: [] }]) assert.throws(() => parseKernelCapture(bad))
  reject(c => c.format = "other", c => c.prompt = "PRIVATE", c => c.revision = "PRIVATE",
    c => c.outputTokens = 0, c => c.cache = 0, c => c.sameTokens = 1, c => c.unmapped = -1,
    c => c.launches = [], c => c.launches = Array(160001).fill(c.launches[0]), c => c.specs = [],
    (_, s) => s.source = "PRIVATE", (_, s) => s.name = "PRIVATE\n", (_, s) => s.name = "x".repeat(32769),
    (_, s) => s.shapes = [[-1]], (_, s) => s.shapes = [[1, "PRIVATE"]], (_, s) => s.shapes = [Array(65).fill(1)],
    (_, s) => s.grid = [1, 0, 1], (_, s) => s.block = [1024, 2, 1], (_, s) => s.block.pop(),
    (_, s) => s.occupancy = 100.1, (_, s) => s.occupancy = NaN, (_, s) => s.sharedBytes = -1,
    (_, s) => s.device = null, (_, s) => s.registers = 0.5)
})

test("launch references and timestamps must be in bounds and exactly representable", () => {
  for (const [i, bad] of [[0, 0], [0, 3], [1, 3], [1, -1], [2, "PRIVATE/path"], [3, 2], [4, -1], [5, 2.5],
    [6, Infinity], [6, Number.MAX_SAFE_INTEGER], [7, -2], [8, 0], [9, 2], [10, "PRIVATE"]])
    reject((_, __, row) => row[i] = bad)
  reject((_, __, row) => row.pop(), (_, __, row) => row.splice(8, 2, -1, 4),
    (_, __, row) => row.splice(8, 2, 4, Number.MAX_SAFE_INTEGER),
    (_, __, row) => row.splice(6, 2, 0, Number.MAX_SAFE_INTEGER))
})
