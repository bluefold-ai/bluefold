import type { FlowSnapshot } from "./inference-flow-types"
import type { Kernel } from "./nsight"

// A manually selected area always wins. Keep ambiguous requests in the current workspace.
export function suggestGoalArea(goal: string) {
  if (/\b(?:post[- ]?training|training|fine[- ]?tuning|sft|dpo|lora|grpo)\b|\u8bad\u7ec3|\u5fae\u8c03/i.test(goal)) return "training"
  if (/\b(?:inference|vllm|sglang|ttft|prefill|kv cache)\b|\u63a8\u7406/i.test(goal) ||
    /gpu|cuda|\u663e\u5361|\u663e\u5b58/i.test(goal) && /slow|latency|throughput|bottleneck|\u6162|\u5ef6\u8fdf|\u541e\u5410|\u74f6\u9888/i.test(goal)) return "inference"
}

export function inferenceSnapshot(s: FlowSnapshot, title?: string) {
  const m = s.metrics
  const fields: [string, number | null | undefined, string][] = [
    m?.ttftP95Ms != null ? ["TTFT P95", m.ttftP95Ms, "ms"] : ["First token", s.ttftMs ?? s.serverTtftMs, "ms"],
    ["End-to-end P95", m?.e2eP95Ms, "ms"],
    ["Throughput", m?.outputTokensPerSecond ?? s.serverTokensPerSecond, "tokens/s"],
    ["GPU busy", s.gpu?.utilization, "%"],
    ["GPU memory", s.gpu?.usedMemoryMiB, "MiB"],
  ]
  const readings = fields.flatMap(([label, value, unit]) => value != null && Number.isFinite(value) ?
    [{ label, value: value.toLocaleString("en-US", { maximumSignificantDigits: 5 }) + (unit === "%" ? "" : " ") + unit }] : [])
  return { title: title || (s.source === "example" ? "Simulated inference" : "Inference snapshot"), readings }
}

// Never forward endpoints, GPU IDs, arbitrary configuration strings, prompts or kernel symbols.
export function inferenceGoal(s: FlowSnapshot, experiment: string, kernel?: Kernel | null) {
  const g = s.gpu, m = s.metrics
  const readings: [string, number | undefined | null][] = [
    ["TTFT (ms)", s.ttftMs ?? s.serverTtftMs], ["TTFT P95 (ms)", m?.ttftP95Ms],
    ["End-to-end P95 (ms)", m?.e2eP95Ms], ["Output tokens/s", m?.outputTokensPerSecond ?? s.serverTokensPerSecond],
    ["Queue P95 (ms)", m?.queueP95Ms], ["Prefill P95 (ms)", m?.prefillP95Ms], ["Decode P95 (ms)", m?.decodeP95Ms],
    ["Input tokens", s.inputTokens], ["Output tokens", s.outputTokens],
    ["Batch size", m?.batchSize ?? m?.batchMean], ["GPU busy (%)", g?.utilization], ["GPU memory (MiB)", g?.usedMemoryMiB],
    ["SM occupancy (%)", g?.smOccupancy], ["Kernel duration (ns)", kernel?.durationNs],
    ["Kernel occupancy (%)", kernel?.occupancy], ["Kernel DRAM (%)", kernel?.dram],
  ]
  const label = (s?: string | null) => s && /^[\w-][\w. ()+-]{0,99}$/.test(s) ? s : "unknown"
  const model = s.model && /^[\w-][\w.-]*(?:\/[\w-][\w.-]*)?$/.test(s.model) ? s.model : "unknown"
  const missing = readings.filter(([,v]) => !Number.isFinite(v)).map(([k]) => k)
  const config = ["maxSequences","maxBatchedTokens","tensorParallel","pipelineParallel","maxModelLen","blockSize"].flatMap(k =>
    Number.isFinite(s.config[k]) ? [k + " = " + s.config[k]] : [])
  return ["Investigate why this model is slow on this GPU. Locate the bottleneck in source before editing.",
    s.source === "example" ? "Simulated example. Retest on actual hardware." :
      s.source === "live" ? "Live interval. Percentiles are independent. Device counters cover all processes. Placement unverified." : "Single request or profiling snapshot.",
    "Model " + model + " · Framework " + label(s.framework) + " · GPU " + label(g?.name),
    config.join(" · "),
    ...readings.filter(([,v]) => Number.isFinite(v)).map(([k,v]) => k + " " + Number(v!.toPrecision(7))),
    missing.length && "Unreported · " + missing.join(", "),
    "Check missing evidence before attributing latency. Hold model, device, prompts, load and warmup fixed. Reject lost passes.",
    experiment].filter(Boolean).join("\n")
}
