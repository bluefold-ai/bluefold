import test from "node:test"
import assert from "node:assert/strict"
import { inferenceGoal, suggestGoalArea } from "./src/lib/team-inference.ts"

test("a performance question offers measurement in the correct workspace", () => {
  assert.equal(suggestGoalArea("Why is my model slow on this GPU?"), "inference")
  assert.equal(suggestGoalArea("Why is my model slow on this GPU?"), "inference")
  assert.equal(suggestGoalArea("GPU is slow during LoRA post-training"), "training")
  assert.equal(suggestGoalArea("Fine-tuning throughput is low"), "training")
  assert.equal(suggestGoalArea("What does this project do?"), undefined)
})

test("reviewed evidence distinguishes device counters, server statistics and kernel observations", () => {
  const sample = {
    source: "live", model: "org/model-v1", framework: "vLLM", inputTokens: 0, outputTokens: 4,
    config: { maxSequences: 32, url: "PRIVATE_URL", blockSize: Infinity },
    gpu: { name: "NVIDIA H100", uuid: "PRIVATE_UUID", utilization: 0, smOccupancy: 48, usedMemoryMiB: 8120 },
    metrics: { ttftP95Ms: 180, e2eP95Ms: 370, outputTokensPerSecond: 29, queueP95Ms: 120 },
  }
  const goal = inferenceGoal(sample, "Test one change.", { name: "PRIVATE_KERNEL", durationNs: 8500 })
  for (const reading of ["org/model-v1", "vLLM", "NVIDIA H100", "maxSequences = 32", "GPU busy (%) 0",
    "GPU memory (MiB) 8120", "SM occupancy (%) 48", "TTFT P95 (ms) 180", "Output tokens/s 29", "Kernel duration (ns) 8500",
    "Input tokens 0", "Unreported · TTFT (ms)", "Queue P95 (ms) 120", "End-to-end P95 (ms) 370"]) assert.ok(goal.includes(reading), reading)
  assert.doesNotMatch(goal, /PRIVATE|Infinity|undefined|null|TTFT \(ms\) 180/)
  const empty = inferenceGoal({source:"example", model:"/Users/PRIVATE/model", config:{}}, "")
  assert.match(empty, /Simulated example/)
  assert.doesNotMatch(empty, /PRIVATE|GPU busy \(%\) 0/)
})
