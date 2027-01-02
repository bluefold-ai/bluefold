import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"
import { gunzipSync } from "node:zlib"
import { investigationRequest } from "./src/lib/inference-agent.ts"
import { designEvidence, flowEvidence, kernelEvidence } from "./src/lib/inference-agent-evidence.ts"
import { exampleFlow } from "./src/lib/inference-flow.ts"
import { parseKernelCapture } from "./src/lib/inference-kernels.ts"
import { parseNsight } from "./src/lib/nsight.ts"
import { parseTrace, tracePairs } from "./src/lib/inference-trace.ts"
import { traceSnapshot } from "./src/lib/inference-trace-flow.ts"

function validate(data) {
  assert.ok(data.checks.length > 0 && data.checks.length <= 4)
  assert.equal(new Set(data.checks.map(c => c.id)).size, data.checks.length)
  for (const c of data.checks) {
    for (const r of c.rows) assert.ok(!data.rows.includes(r), "checks must not repeat base rows")
    assert.match(c.id, /^[a-z][a-z0-9_]{0,35}$/)
    assert.ok(c.label.length && c.label.length <= 110)
  }
  for (const { rows } of [data, ...data.checks]) {
    assert.ok(rows.length > 0 && rows.length <= 8)
    for (const { label, metrics } of rows) {
      assert.ok(label.length && label.length <= 110)
      const fields = Object.entries(metrics)
      assert.ok(fields.length >= 1 && fields.length <= 16)
      for (const [k, v] of fields) {
        assert.match(k, /^[a-z][a-zA-Z0-9]{0,47}$/)
        assert.ok(Number.isFinite(v) || typeof v === "boolean")
      }
    }
  }
  assert.doesNotMatch(JSON.stringify(data), /PRIVATE/)
}
const check = (d, id) => d.checks.find(c => c.id === id).rows

test("T4 measurements retain precise chart anchors while distinguishing GPU sums from wall time", () => {
  const capture = parseKernelCapture(JSON.parse(gunzipSync(readFileSync(new URL("./src/lib/modal-t4-kernels.json.gz", import.meta.url)))))
  const selected = capture.launches.find(l => l[5] === 179700)
  const d = kernelEvidence(capture, selected, true)
  validate(d)
  assert.equal(d.source, "recording")
  assert.equal(d.rows[0].launch, selected)
  assert.match(d.rows[0].label, /self_attn aten::_efficient_attention_forward CUTLASS/)
  assert.equal(d.rows[0].metrics.gpuUs, 164.509)
  assert.equal(d.rows[0].metrics.cpuApiUs, 8.079)
  assert.equal(d.rows[0].metrics.estimatedOccupancyPct, 4)
  assert.equal(d.rows[2].metrics.gpuSumUs, 820.853)
  assert.equal(d.rows[4].metrics.gpuSumUs, 598846.809)
  const attention = check(d, "attention_work")
  const copy = attention.find(r => r.label === "Decode self_attn aten::copy_")
  const cat = attention.find(r => r.label === "Decode self_attn aten::cat")
  assert.equal(copy.metrics.gpuSumUs, 59076.848)
  assert.equal(cat.metrics.gpuSumUs, 21133.75)
  assert.equal(cat.launch[5], 21354)
  const append = attention.find(r => r.label.includes("aten::cat subset"))
  const expanded = attention.find(r => r.label.includes("aten::copy_ subset"))
  assert.equal(append.metrics.launches, 1288)
  assert.equal(append.metrics.gpuSumUs, 14748.747)
  assert.equal(append.metrics.peakFirstInputLength, 1492)
  assert.equal(append.metrics.peakSecondInputLength, 1)
  assert.equal(expanded.metrics.launches, 1288)
  assert.equal(expanded.metrics.gpuSumUs, 59076.848)
  assert.equal(expanded.metrics.peakContext, 1508)
  assert.equal(expanded.launch[5], 255748)
  assert.deepEqual(check(d, "layer_spread").map(r => r.metrics.rank), [1, 14, 28])
  assert.equal(check(d, "launch_context").filter(r => r.metrics.dim1 === 1503).length, 2)
  const launches = new Set(capture.launches)
  for (const { rows } of [d, ...d.checks]) for (const r of rows) assert.ok(launches.has(r.launch))
  assert.doesNotMatch(JSON.stringify(d), /Qwen|179700|fmha_cutlass|launch":/)
})

test("attention subsets exclude the wrong context length, unrelated axes and unequal copy shapes", () => {
  const shapes = [
    ["aten::cat", [1, 2, 1491, 128], [1, 2, 1, 128]],
    ["aten::cat", [1, 2, 1492, 128], [1, 12, 1, 128]],
    ["aten::cat", [1, 2, 1492, 128], [1, 2, 2, 128]],
    ["aten::copy_", [1, 2, 6, 1493, 128], [1, 2, 4, 1493, 128]],
    ["aten::copy_", [1, 2, 6, 1492, 128], [1, 2, 6, 1492, 128]],
  ]
  const capture = {
    inputTokens: 1492, outputTokens: 2, layers: 1, cache: true, sameTokens: true, unmapped: 0,
    specs: shapes.map(([op, a, b]) => ({ name: "test", op, shapes: [a, b], grid: [1, 1, 1], block: [32, 1, 1] })),
    launches: shapes.map((_, i) => [2, 1, "self_attn", i, 0, i, i * 100, 100, null, null]),
  }
  const d = kernelEvidence(capture, capture.launches[0], false)
  validate(d)
  assert.equal(check(d, "attention_work").length, 2)
  assert.ok(check(d, "attention_work").every(r => !r.label.includes("subset")))
})

test("sparse imported traces keep unknown measurements missing and custom names local", () => {
  const capture = parseKernelCapture({
    format: "yoomi.kineto.v1", project: "PRIVATE", model: "PRIVATE", revision: "d".repeat(40),
    torch: "2.7", cuda: "12.6", gpu: "PRIVATE", framework: "PRIVATE", attention: "PRIVATE",
    layers: 1, inputTokens: 2, outputTokens: 2, cache: false, sameTokens: false, unmapped: 1,
    specs: [{ name: "PRIVATE gemm", op: "aten::PRIVATE", shapes: [Array(64).fill(2)], grid: [2, 1, 1],
      block: [4, 1, 1], registers: null, sharedBytes: 0, occupancy: null, device: 3 }],
    launches: [[2, 0, "self_attn.PRIVATE", 0, 17, 8812, 10800, 0, null, null]],
  })
  const d = kernelEvidence(capture, capture.launches[0], false)
  validate(d)
  assert.equal(d.source, "kernels")
  assert.equal(d.rows[0].launch, capture.launches[0])
  assert.equal(d.rows[0].metrics.cpuApiUs, undefined)
  assert.equal(d.rows[0].metrics.estimatedOccupancyPct, undefined)
  assert.equal(d.rows[0].metrics.sharedBytesPerBlock, 0)
  assert.equal(d.rows[1].metrics.sameTokensAsReference, false)
  assert.ok(d.rows.every(r => !r.label.includes("Prefill")))
  assert.equal(check(d, "operator_mix")[0].metrics.phaseSharePct, undefined)
})

test("KV comparisons use matched timed trials and mark separately instrumented layer times", () => {
  const report = parseTrace(JSON.parse(readFileSync(new URL("./src/lib/modal-t4-sample.json", import.meta.url))))
  const { on, off, onProfile } = tracePairs(report, 1492)
  const flow = traceSnapshot({ report, trial: on[0], paired: off[0], profile: onProfile }, true)
  const d = flowEvidence(flow, "layers", 12)
  const choice = flowEvidence(flow, "layers", 12, null, 8).rows.at(-1)
  assert.equal(choice.metrics.layer, 9)
  assert.equal(choice.metrics.totalUs, onProfile.layerUs[11][8][0])
  assert.equal(choice.token, 12)
  assert.match(choice.label, /separate profiled pass/)
  validate(d)
  assert.equal(d.rows[3].metrics.stepMs, on[0].forwardMs[11])
  const trials = check(d, "kv_trials")
  assert.equal(trials[0].metrics.trials, on.length)
  assert.equal(trials[1].metrics.trials, off.length)
  assert.equal(trials[0].node, "kv")
  assert.equal(trials[1].node, undefined)
  assert.equal(check(d, "token_progress")[0].token, 12)
  assert.equal(check(d, "token_progress")[1].token, undefined)
  assert.equal(trials[0].metrics.maxMs, Math.max(...on.map(t => t.elapsedMs)))
  assert.deepEqual(check(d, "token_progress").slice(0, 2).map(r => r.metrics.forwardMs),
    [on[0].forwardMs[11], off[0].forwardMs[11]])
  const layer = check(d, "layer_costs")[0]
  assert.equal(layer.token, 12)
  assert.equal(layer.metrics.totalUs, Math.max(...onProfile.layerUs[11].map(l => l[0])))
})

test("live device-wide readings do not acquire request or timing data from aggregate counters", () => {
  const flow = { source: "live", scope: "PRIVATE", label: "PRIVATE", config: { version: "PRIVATE", tensorParallel: 2 },
    metrics: { waiting: 0, e2eP95Ms: 500, ttftP95Ms: null, inputTokens: 88000, outputTokens: 32000, PRIVATE: 12 },
    gpu: { index: "PRIVATE", uuid: "PRIVATE", name: "PRIVATE", smActive: 56, dramActive: Infinity } }
  const d = flowEvidence(flow, "dram", 0)
  validate(d)
  assert.doesNotMatch(JSON.stringify(d), /inputTokens|outputTokens|dramActivePct|ttftP95Ms|elapsedMs/)
  assert.equal(d.rows.find(r => r.node === "kv").metrics.waiting, 0)
  assert.equal(check(d, "device_activity")[0].metrics.hasMemoryReadings, false)
  const withMemory = flowEvidence({ ...flow, gpu: { usedMemoryMiB: 100, totalMemoryMiB: 400 } }, "dram", 0)
  assert.deepEqual(check(withMemory, "device_activity")[1].metrics, { freeMiB: 300, freePct: 75 })
  validate(flowEvidence({ ...flow, gpu: null, metrics: {} }, "queue", 0))
})

test("simulated, benchmark and vLLM evidence remove identifiers and preserve known quality failures", () => {
  const example = flowEvidence(exampleFlow, "prefill", 1)
  validate(example)
  assert.equal(example.rows[0].metrics.simulated, true)
  for (const source of ["benchmark", "vllm"]) {
    const d = flowEvidence({ source, label: "PRIVATE", scope: "PRIVATE", benchmarkId: "PRIVATE", model: "PRIVATE",
      config: { Temperature: "PRIVATE", "Output limit": 50, PRIVATE: 1 }, inputTokens: 9,
      elapsedMs: 89, ttftMs: 22, outcome: source === "benchmark" ? "failed" : undefined }, "stream", 0)
    validate(d)
    assert.equal(check(d, "time_split")[1].metrics.afterFirstTokenMs, 67)
    assert.equal(d.rows[1].metrics.answerMatched, source === "benchmark" ? false : undefined)
  }
})

test("only an explicit Nsight Compute import offers a check and only review shares launch counters", () => {
  const base = flowEvidence(exampleFlow, "l2", 1)
  assert.deepEqual(flowEvidence(exampleFlow, "l2", 1, null), base)
  assert.ok(!base.checks.some(c => c.id === "nsight_profile"))
  const [profile, blank] = parseNsight([
    "Kernel Name,gpu__time_duration.sum,launch__registers_per_thread,lts__t_sector_hit_rate.pct,dram__bytes_read.sum",
    ",us,reg,%,byte", "PRIVATE,123,42,0,512", "PRIVATE,,,,",
  ].join("\n")).kernels
  assert.deepEqual(flowEvidence(exampleFlow, "l2", 1, blank), base)
  const d = flowEvidence(exampleFlow, "l2", 1, profile)
  validate(d)
  const first = investigationRequest(d, "Compare").args
  const menu = first.checks.find(c => c.id === "nsight_profile")
  assert.match(menu.label, /separate Nsight Compute launch.*unmatched/)
  assert.deepEqual(first.rows, investigationRequest(base, "Compare").args.rows)
  assert.doesNotMatch(JSON.stringify(first), /PRIVATE|registersPerThread|dramReadBytes|123000/)
  const selected = d.checks.find(c => c.id === menu.id)
  const review = investigationRequest(d, "Compare", { check: selected }).args
  assert.equal(review.checked, 3)
  assert.deepEqual(selected.rows.map(r => r.node), ["sm", "l2", "dram"])
  assert.ok(review.rows.slice(0, review.checked).every(r => /Compute launch.*unmatched/.test(r.label)))
  assert.deepEqual(review.rows.slice(0, review.checked).map(r => r.metrics), [
    { durationNs: 123000, registersPerThread: 42 }, { l2SectorHitPct: 0 }, { dramReadBytes: 512 },
  ])
})

test("Compute tensor counts stay separate by precision and sparsity within the check budget", () => {
  const fields = ["gpu__time_duration.sum", "l1tex__t_bytes.sum", "lts__t_bytes.sum", "dram__bytes.sum"]
  for (const src of ["bf16", "tf32", "fp8", "fp16", "fp32", "fp64"]) {
    for (const dst of ["fp16", "fp32", "fp64"]) {
      for (const mode of ["", "_sparsity_off", "_sparsity_on"]) {
        fields.push("sm__ops_path_tensor_src_" + src + "_dst_" + dst + mode + ".sum")
      }
    }
  }
  const [profile] = parseNsight([
    "Kernel Name," + fields.join(","),
    ",ns,byte,byte,byte" + ",op".repeat(54),
    "PRIVATE,100,100,100,100," + Array.from({ length: 54 }, (_, i) => i).join(","),
  ].join("\n")).kernels
  profile.counters.flops["Tensor PRIVATE → FP32"] = 81
  const d = flowEvidence(exampleFlow, "sm", 1, profile)
  validate(d)
  const paths = check(d, "nsight_profile").filter(r => r.label.includes("Tensor paths"))
  const counts = Object.assign({}, ...paths.map(r => r.metrics))
  assert.equal(Object.keys(counts).length, 54)
  assert.equal(counts.tensorBf16ToFp16Ops, 0)
  assert.equal(counts.tensorBf16ToFp16DenseOps, 1)
  assert.equal(counts.tensorFp64ToFp64SparseOps, 53)
})

test("Nsight Systems check keeps unmatched launch totals distinct from timed trace and Compute counters", () => {
  const report = parseTrace(JSON.parse(readFileSync(new URL("./src/lib/modal-t4-sample.json", import.meta.url))))
  const { on, off, onProfile } = tracePairs(report, 1492)
  const flow = traceSnapshot({ report, trial: on[0], paired: off[0], profile: onProfile }, true)
  const [profile] = parseNsight("Name,Instances,Total Time (ns),Time (%)\nPRIVATE,21,420000,77").kernels
  const d = flowEvidence(flow, "sm", 1, profile)
  validate(d)
  assert.equal(d.checks.length, 4)
  assert.ok(d.checks.every(c => c.rows.length + d.rows.length <= 16))
  const [summary] = check(d, "nsight_profile")
  assert.match(summary.label, /Nsight Systems kernel totals.*unmatched/)
  assert.deepEqual(summary.metrics, { launches: 21, totalGpuNs: 420000 })
})

test("co-design shares only explicit numeric fields and keeps references on the same device", () => {
  const current = { at: 20, s: { source: "live", framework: "vLLM", model: "PRIVATE", label: "PRIVATE",
    config: { tensorParallel: 2, chunkedPrefill: false, queryHeads: 32, apiKey: "PRIVATE", PRIVATE: 52 },
    metrics: { ttftP95Ms: 90, waiting: 4, preemptions: 0 },
    gpu: { index: "0", name: "PRIVATE", uuid: "PRIVATE", smActive: 75, usedMemoryMiB: 1200,
      architecture: { profile: { name: "PRIVATE", units: 132, bandwidthGBs: 3350 } } } },
    topology: { note: "PRIVATE" }, traffic: { nvlinkTxGBs: 41, device: "PRIVATE" } }
  const reference = { at: 10, s: { ...current.s, gpu: { index: "0", smActive: 25 }, metrics: { ttftP95Ms: 40, PRIVATE: 9 } } }
  const d = designEvidence(current, reference, "queue", 0)
  validate(d)
  assert.equal(d.rows.find(r => r.label.includes("runtime settings")).metrics.chunkedPrefill, false)
  assert.equal(d.rows.find(r => r.label.includes("Reference poll - GPU")).metrics.smActivePct, 25)
  assert.equal(check(d, "device_limits")[0].metrics.peakBandwidthGBs, 3350)
  assert.equal(check(d, "device_limits")[1].metrics.nvlinkTxGBs, 41)
  assert.doesNotMatch(JSON.stringify(investigationRequest(d, "Investigate").args), /PRIVATE/)
  reference.s.gpu.index = "1"
  assert.doesNotMatch(JSON.stringify(designEvidence(current, reference, "queue", 0)), /Reference poll/)
})
