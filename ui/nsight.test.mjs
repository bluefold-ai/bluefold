// Run with node --experimental-strip-types --test ui/nsight.test.mjs
import assert from "node:assert/strict"
import test from "node:test"
import { bandwidth, parseNsight, profileByteLimit, roofline } from "./src/lib/nsight.ts"

const occupancy = "sm__warps_active.avg.pct_of_peak_sustained_active"
const sm = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
const dram = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
const duration = "gpu__time_duration.sum"
const systems = "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
const summary = '100,"2,400,000",2,1200000,1200000,1200000,1200000,0,"gemm<float, int>"'
const header = ["ID", "Process Name", "Kernel Name", duration, occupancy, sm, dram]
const raw = "\uFEFF" + header.map(key => '"' + key + '"').join(",") + '\r\n"","","","nsecond","%","%","%"\r\n'

test("Compute extracts measured fields per launch, preserving missing readings, zero and quoted names", () => {
  const csv = raw + '0,PRIVATE,"gemm<""A"", B>","12,000",45.6,0,N/A\r\n' +
    '1,PRIVATE,"gemm<""A"", B>",4.5e4,0,,80.3\r\n'
  assert.deepEqual(parseNsight(csv), { source: "compute", kernels: [
    { name: 'gemm<"A", B>', durationNs: 12000, occupancy: 45.6, sm: 0, dram: null, instances: null },
    { name: 'gemm<"A", B>', durationNs: 45000, occupancy: 0, sm: null, dram: 80.3, instances: null },
  ] })
})

test("Compute normalizes time units and accepts an occupancy-only profile without inventing duration", () => {
  for (const [unit, expected] of [["nsecond", 2], ["usecond", 2000], ["msecond", 2e6], ["second", 2e9]]) {
    const csv = "Kernel Name," + duration + "\n," + unit + "\nlaunch,2"
    assert.equal(parseNsight(csv).kernels[0].durationNs, expected)
  }
  const csv = "Kernel Name," + occupancy + '\n,%\n"matrix\nmul",62'
  assert.deepEqual(parseNsight(csv).kernels[0], {
    name: "matrix\nmul", durationNs: null, occupancy: 62, sm: null, dram: null, instances: null,
  })
})

test("Systems retains totals and launch counts, never treating time share as a hardware counter", () => {
  assert.deepEqual(parseNsight(systems + summary), { source: "systems", kernels: [
    { name: "gemm<float, int>", durationNs: 2400000, occupancy: null, sm: null, dram: null, instances: 2 },
  ] })
})

test("rejects unrelated reports, truncated exports, invalid units and invalid numbers without echoing input", () => {
  for (const csv of [
    "", raw, "Kernel Name,Metric Name,Metric Value\nPRIVATE,Duration,1",
    systems.replace("Instances", "Num Calls") + summary,
    systems.replace("Total Time (ns)", "Total Time (s)") + summary,
    systems + summary.replace(",2,", ",0,"),
    systems + summary.slice(0, -1),
    raw + '0,PRIVATE,"foo"x,1,1,1,1',
    raw + "0,PRIVATE,foo,1,1,1",
    raw + "0,PRIVATE,foo,,,,",
    raw + "0,PRIVATE,foo,NaN,0,1,1",
    raw + "0,PRIVATE,foo,0,120,1,1",
    raw + "0,PRIVATE,foo,0,-1,1,1",
    raw + "0,PRIVATE,foo,1e999,1,1,1",
    raw + "0,PRIVATE,foo,0,1,1,PRIVATE",
    raw.replace("nsecond", "cycles") + "0,PRIVATE,foo,1,2,3,4",
    raw.replace(sm, dram) + "0,PRIVATE,foo,1,2,3,4",
    raw.replace("%", "count") + "0,PRIVATE,foo,1,2,3,4",
    raw + "0,PRIVATE,\0,1,2,3,4",
    "a".repeat(profileByteLimit + 1),
  ]) {
    assert.throws(() => parseNsight(csv), error => error instanceof Error && !error.message.includes("PRIVATE"))
  }
})

function launch(fields, time = "1000") {
  const csv = [
    ["Kernel Name", duration, ...fields.map(f => f[0])],
    ["", "nsecond", ...fields.map(f => f[1])],
    ["example", time, ...fields.map(f => f[2])],
  ]
  return parseNsight(csv.map(row => row.join(",")).join("\n")).kernels[0]
}
const fp = (prefix, a, m, fma, sm = "smsp") => ["add", "mul", "fma"].map((op, i) =>
  [sm + "__sass_thread_inst_executed_op_" + prefix + op + "_pred_on.sum", "inst", [a, m, fma][i]])
const tensor = "sm__ops_path_tensor_src_bf16_dst_fp32"
const traffic = ["dram__bytes.sum", "byte", 1e6]

test("shared memory is measured per block and direction-specific DRAM counts remain independent", () => {
  const kernel = launch([
    ["launch__shared_mem_per_block_static", "byte/block", 0],
    ["launch__shared_mem_per_block_dynamic", "byte/block", 16384],
    ["dram__bytes_read.sum", "byte", 300], ["dram__bytes_write.sum", "byte", 700],
    ["dram__bytes.sum", "byte", 1100],
  ])
  const { staticSharedBytes, dynamicSharedBytes, dramReadBytes, dramWriteBytes, memory } = kernel.counters
  assert.deepEqual([staticSharedBytes, dynamicSharedBytes, dramReadBytes, dramWriteBytes], [0, 16384, 300, 700])
  assert.equal(memory.DRAM.bytes, 1100)

  const partial = launch([
    ["launch__shared_mem_per_block_static", "Kbyte/block", 32],
    ["launch__shared_mem_per_block_dynamic", "byte/second", 42],
    ["dram__bytes_read.sum", "byte", 0], ["dram__bytes_write.sum", "Gbyte", 22],
  ], "N/A")
  assert.equal(partial.counters.staticSharedBytes, null)
  assert.equal(partial.counters.dynamicSharedBytes, null)
  assert.equal(partial.counters.dramReadBytes, 0)
  assert.equal(partial.counters.dramWriteBytes, null)
  assert.equal(partial.counters.memory.DRAM.bytes, null)
  assert.equal(launch([["launch__shared_mem_per_block_static", "byte/block", 99]], "N/A").counters.staticSharedBytes, 99)
})

test("a roofline uses operation counts for one precision and bytes at exactly one boundary", () => {
  const kernel = launch([
    ...fp("f", 1e6, 2e6, 1e6), ...fp("d", 0, 0, 5, "sm"),
    [tensor + ".sum", "op", 4e7], [tensor + "_sparsity_off.sum", "op", 3e7],
    [tensor + ".sum.per_second", "op/second", 8e10],
    ["l1tex__t_sectors.sum", "sector", 125000], ["l1tex__t_sector_hit_rate.pct", "%", 51.3],
    ["lts__t_bytes.sum", "byte", 2e6], ["lts__t_sector_hit_rate.pct", "%", 0],
    traffic, ["dram__bytes_read.sum", "byte", 1e6], ["dram__bytes_write.sum", "byte", 0],
    ["launch__grid_size", "block", 40], ["launch__registers_per_thread", "register/thread", 56],
    ["launch__block_size", "thread", 128],
  ])
  const { flops, memory, grid, threads, registers } = kernel.counters
  assert.deepEqual(flops, { FP32: 5e6, FP64: 10, "Tensor BF16 → FP32": 4e7, "Tensor BF16 → FP32 · dense": 3e7 })
  assert.deepEqual([grid, threads, registers], [40, 128, 56])
  assert.deepEqual(memory, {
    "L1/TEX": { bytes: 4e6, hit: 51.3 }, L2: { bytes: 2e6, hit: 0 }, DRAM: { bytes: 1e6, hit: null },
  })
  assert.equal(bandwidth(kernel, "L1/TEX"), 4000)
  assert.equal(bandwidth(kernel, "L2"), 2000)
  assert.equal(bandwidth(kernel, "DRAM"), 1000)
  assert.deepEqual(roofline(kernel, "DRAM", "FP32", 20, 1250), {
    intensity: 5, achieved: 5, limit: { ridge: 16, roof: 6.25, fraction: .8, peakTF: 20, peakGB: 1250 },
  })
  const compute = roofline(kernel, "DRAM", "Tensor BF16 → FP32", 50, 2000)
  assert.equal(compute.limit.roof, 50)
  assert.equal(compute.limit.fraction, .8)
  assert.equal(roofline(kernel, "L2", "FP32", 20, 4000).intensity, 2.5)
  assert.equal(roofline(kernel, "L1/TEX", "FP32", 20, 8000).intensity, 1.25)
})

test("missing or zero counters never produce a log-scale point, throughput is independent of FLOPs", () => {
  for (const time of [0, "N/A", ""]) {
    const kernel = launch([traffic, ...fp("f", 1, 0, 0)], time)
    assert.equal(roofline(kernel, "DRAM", "FP32", 1, 2), null)
    assert.equal(bandwidth(kernel, "DRAM"), null)
  }
  for (const fields of [
    [traffic, ...fp("f", 1, 0, "N/A")], [traffic, ...fp("f", 1, 2, 3).slice(0, 2)],
    [traffic, ...fp("f", 0, 0, 0)], [traffic, [sm, "%", 100]],
    [["dram__bytes_read.sum", "byte", 12], ...fp("f", 1, 2, 3)],
    [["dram__bytes.sum", "Gbyte/s", 9], ...fp("f", 1, 2, 3)],
    [["dram__bytes.sum", "byte", 0], ...fp("f", 1, 2, 3)],
  ]) assert.equal(roofline(launch(fields), "DRAM", "FP32", 1, 1), null)

  const kernel = launch([["dram__bytes_read.sum", "byte", 4e5], ["dram__bytes_write.sum", "byte", 6e5]])
  assert.equal(bandwidth(kernel, "DRAM"), 1000)
  assert.equal(bandwidth(kernel, "L2"), null)
  assert.equal(bandwidth(launch([["dram__bytes.sum", "byte", 0]]), "DRAM"), 0)
  assert.throws(() => launch([["lts__t_sector_hit_rate.pct", "%", 103]]))
})

test("unsupported units and unrelated rates cannot masquerade as operation counts", () => {
  const kernel = launch([traffic, [tensor + ".sum", "op/second", 5], [tensor + ".sum.per_second", "op", 4],
    ["sm__ops_path_tensor_src_int8_dst_int32.sum", "op", 1e6], ["PRIVATE", "op", 40]])
  assert.deepEqual(kernel.counters.flops, {})
  assert.ok(!JSON.stringify(kernel).includes("PRIVATE"))
})

test("unknown ceilings retain the measured point and an implausibly low ceiling remains visible", () => {
  const kernel = launch([traffic, ...fp("f", 2e6, 1e6, 1e6)])
  for (const bad of [0, -5, NaN, Infinity, 1e308]) {
    const point = roofline(kernel, "DRAM", "FP32", bad, 2)
    assert.deepEqual(point, { intensity: 5, achieved: 5, limit: null })
  }
  assert.equal(roofline(kernel, "DRAM", "FP32", 2.5, 1000).limit.fraction, 2)
})
