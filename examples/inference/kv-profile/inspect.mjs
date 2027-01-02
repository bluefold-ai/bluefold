// Run the same operator comparison and local evidence checks as Yoomi Desktop.
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { kernelEvidence } from "../../../ui/src/lib/inference-agent-evidence.ts"
import { operatorBreakdown, parseKernelCapture } from "../../../ui/src/lib/inference-kernels.ts"

const file = new URL("../../../site/assets/runs/t4-long.json", import.meta.url)
const capture = parseKernelCapture(JSON.parse(readFileSync(file, "utf8")))
assert.equal(capture.cache, true)
const { totals, rows, decodeSteps } = operatorBreakdown(capture)
const copies = rows.find(row => row.module === "self_attn" && row.op === "aten::copy_").decode
const check = kernelEvidence(capture, copies.slowest, false).checks.find(item => item.id === "attention_work")
const subset = check.rows.find(row => row.label.includes("aten::copy_ subset"))
assert.equal(subset.metrics.launches, copies.count)
assert.equal(subset.metrics.gpuSumUs, copies.totalNs / 1000)
const [token, layer, , index] = copies.slowest
console.log(JSON.stringify({
  decodeSteps, layers: capture.layers, decodeKernelSumMs: totals.decode / 1e6,
  expandedCopies: subset.metrics.launches, copyKernelSumMs: copies.totalNs / 1e6,
  shareOfDecodeKernelTimePct: 100 * copies.totalNs / totals.decode,
  slowestCopy: { token, layer, shape: capture.specs[index].shapes[0], us: copies.slowest[7] / 1000 },
}, null, 2))
