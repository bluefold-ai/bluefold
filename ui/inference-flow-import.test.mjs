// Run with node --experimental-strip-types --test ui/inference-flow-import.test.mjs
import assert from "node:assert/strict"
import test from "node:test"
import { requestChoices, kernelChoices } from "./src/lib/inference-flow-import.ts"
import { parseVllm } from "./src/lib/vllm.ts"
import { parseNsight } from "./src/lib/nsight.ts"

const secret = "PRIVATE_TOKEN"
const sample = {
  duration: 3, completed: 2, failed: 1,
  input_lens: [11, 0, 500], output_lens: [1, 0, 9],
  ttfts: [0, 0, 0.125], latencies: [0.125, 0, 0.625], itls: [[], [], [0.25, 0, 0.125]],
  queue_times: [null, null, 0.5], server_queue_times: [null, null, 0], server_ttfts: [null, null, 0.1],
  request_rate: "inf", max_concurrency: 12, burstiness: 1,
  errors: ["", secret, ""], prompts: [secret], generated_texts: [secret], model_id: secret, endpoint: secret,
}
const report = (data = sample) => parseVllm(JSON.stringify(data), { includeFlow: true })

test("selects the longest completion first and keeps request IDs, clocks and chunks independent", () => {
  const parsed = report()
  const choices = requestChoices(parsed)
  assert.equal(choices.size, 2)
  assert.match(choices.option(0), /^Request #3 · 625 ms/)
  assert.deepEqual(parsed.rows.map(r => r.index), [1, 3])
  const first = choices.pick(0)
  assert.equal(first.label, "Request #3")
  assert.equal(first.source, "vllm")
  assert.equal(first.config["Target requests/s"], "Unlimited")
  assert.equal(first.config["Max concurrency"], 12)
  assert.equal(first.framework, undefined)
  assert.deepEqual([first.inputTokens, first.outputTokens], [500, 9])
  assert.deepEqual([first.clientQueueMs, first.elapsedMs, first.ttftMs, first.tpotMs], [500, 625, 125, 62.5])
  assert.deepEqual([first.queueMs, first.serverTtftMs, first.prefillMs, first.decodeMs], [0, 100, undefined, undefined])
  assert.deepEqual(first.gapsMs, [250, 0, 125])
  assert.equal(first.maxTextGapMs, 250)
  const last = choices.pick(1)
  assert.equal(last.label, "Request #1")
  assert.equal(last.ttftMs, null)
  assert.equal(last.gapsMs, undefined)
  assert.equal(last.queueMs, null)
  assert.ok(!JSON.stringify({ parsed, first, last }).includes(secret))
})

test("old reports work without intervals and only valid traffic settings are retained", () => {
  const parsed = report({ ...sample, itls: undefined, max_concurrency: secret, request_rate: 15, burstiness: secret })
  const request = requestChoices(parsed).pick(0)
  assert.equal(request.gapsMs, undefined)
  assert.equal(request.config["Target requests/s"], 15)
  assert.ok(!JSON.stringify({ parsed, request }).includes(secret))
})

test("invalid stream gaps fail locally, with no new constraints on the original summary reader", () => {
  for (const itls of [[[0.001], [], []], [], {}, [[], [], 0], [[], [], [0.51]], [[], [], [-0.1]], [[], [], [secret]]]) {
    const data = { ...sample, itls }
    assert.throws(() => report(data), error => error instanceof Error && !error.message.includes(secret))
    assert.equal(parseVllm(JSON.stringify(data)).rows.length, 2)
  }
})

test("Nsight Compute retains the launch identity, measured zero and optional counters for each row", () => {
  const profile = parseNsight([
    "Process Name,Kernel Name,gpu__time_duration.sum,l1tex__t_sectors.sum,lts__t_sector_hit_rate.pct",
    ",,usecond,sector,%",
    secret + ",same_kernel,,12,",
    secret + ",same_kernel,50,20,0",
  ].join("\n"))
  const choices = kernelChoices(profile)
  assert.match(choices.option(0), /^#2 · 50 µs/)
  assert.equal(choices.pick(0), profile.kernels[1])
  assert.equal(choices.pick(0).counters.memory.L2.hit, 0)
  assert.equal(choices.pick(0).counters.memory["L1/TEX"].bytes, 640)
  assert.equal(choices.pick(1).durationNs, null)
  assert.equal(choices.pick(1).counters.memory.L2.hit, null)
  assert.ok(!JSON.stringify(choices.pick(0)).includes(secret))
})

test("Nsight Systems timing stays a launch aggregate with no fabricated hardware counters", () => {
  const choices = kernelChoices(parseNsight("Time (%),Total Time (ns),Instances,Name\n100,5000000,5,matmul"))
  assert.match(choices.note, /Kernel total/)
  assert.equal(choices.pick(0).durationNs, 5000000)
  assert.equal(choices.pick(0).instances, 5)
  assert.equal(choices.pick(0).counters, undefined)
})
