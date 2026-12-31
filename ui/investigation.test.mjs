import assert from "node:assert/strict"
import test from "node:test"
import { compareWindow, complete, inferenceStreams, pairedTraining, singleChange, sources, trainingStreams } from "./src/lib/investigation.ts"

const point = (at, value) => ({ at, value })
const baseline = [point(1, 10), point(2, 11), point(3, 9)]
const check = { baseline, metric: "loss", action: "train", start: 4, startValue: 8 }
const evaluate = more => compareWindow(check, [{ key: "loss", points: [...baseline, point(4, 8), ...more] }])

test("pin and candidate windows remain distinct across delayed, missing or repeated steps", () => {
  assert.equal(evaluate([point(5, 10)]).count, 1)
  assert.ok(evaluate([point(5, null)]).invalid)
  assert.ok(evaluate([point(5, 1), point(5, 1), point(6, 2)]).invalid)
  assert.ok(compareWindow(check, [{ key: "loss", points: [point(4, 100)] }]).invalid)
  assert.ok(compareWindow(check, []).invalid)
  const record = evaluate([point(5, 5), point(6, 3), point(7, 4), point(8, 1)]).record
  assert.deepEqual(record.times, [1, 2, 3, 5, 6, 7])
  assert.deepEqual(record.after, [5, 3, 4])
  assert.equal(complete([point(1, 1), point(1001, 1), point(8000, 1)], 1), false)
})

test("keep missing inference samples and quality guards in their original scope", () => {
  const samples = [1, 2, 3, 4, 5, 6].map(at => ({
    at: at * 1000, s: { metrics: { requestsPerSecond: 5, ttftP95Ms: 20, failedPerSecond: at === 6 ? 1 : 0,
      preemptionsPerSecond: 0, tpotP95Ms: at === 5 ? null : 6 }, gpu: { usedMemoryMiB: 123 } },
  }))
  const streams = inferenceStreams(samples, "prefill")
  assert.equal(streams[0].key, "ttftP95Ms")
  assert.equal(inferenceStreams(samples, "kv")[0].key, "usedMemoryMiB")
  const result = key => compareWindow({ metric: key, baseline: streams.find(s => s.key === key).points.slice(0, 3),
    start: 3000, startValue: samples[2].s.metrics[key], action: "prefill" }, streams, 1)
  assert.ok(result("tpotP95Ms").invalid)
  assert.deepEqual(result("ttftP95Ms").record.load, Array(6).fill(5))
  assert.ok(result("ttftP95Ms").record.failed)
})

test("pair only matching sources and steps, independent of chart sampling", () => {
  const config = batch => ({ method: "SFT", settings: { batch, maxSteps: 1000 } })
  const series = (source, shift = 0) => ({ source, points: [[1, 9], [15, 1]], recent: [[13, 4], [14, 3], [15 + shift, 2]] })
  const base = { metricSeries: [series("loss"), series("eval_loss")], recipe: config(8), findings: [] }
  const candidate = { ...base, recipe: config(4) }
  const paired = pairedTraining(base, candidate, "train", "loss")
  assert.deepEqual(paired.times, [13, 14, 15, 13, 14, 15])
  assert.deepEqual(paired.values, [8, 4])
  assert.deepEqual(paired.validation, [2, 2])
  assert.equal(pairedTraining(base, { ...candidate, metricSeries: [series("loss", 1)] }, "train", "loss"), null)
  assert.equal(pairedTraining(base, { ...candidate, metricSeries: [series("train/loss")] }, "train", "loss"), null)
  assert.equal(trainingStreams([series("loss"), series("train/loss")]).length, 0)
  assert.equal(singleChange({ batch: 2, seed: 7 }, { batch: 4, seed: 8 }), undefined)
  assert.equal(singleChange({}, { batch: 4 }), undefined)
})

test("keep data out of the reader and prefer nearby recipes and matching launch settings", () => {
  const module = (path, kind, label, events = []) => ({ path, components: [{ kind, label }], events })
  const files = [module("data.json", "data", "Dataset files"), module("file.py", "agent", "Agent"),
    module("server.py", "inference", "vLLM", [{ kind: "setting", label: "Max sequences", line: 21 }]),
    module("train.yaml", "training", "TRL"), module("metrics.jsonl", "evidence", "Training logs")]
  const ranked = sources(files, "inference", ["Max sequences"], "vllm")
  assert.equal(ranked.length, 3)
  assert.equal(ranked[0].path, "server.py")
  assert.equal(ranked[0].line, 21)
  assert.equal(sources(files, "training", [], null, ["train.yaml"])[0].path, "train.yaml")
})
