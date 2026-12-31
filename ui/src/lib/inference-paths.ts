import type { NodeId } from "./inference-flow"
import type { FlowSnapshot } from "./inference-flow-types"
import type { Parameter } from "./inference-codesign"
import type { Bottleneck } from "@/parts/gpu-architecture"
import type { Topology } from "@/parts/gpu-topology"

export type Capture = {
  s: FlowSnapshot; at?: number; traffic?: Topology["traffic"][number]
  topology?: Topology; finding?: Bottleneck
}
type Reading = number | null | undefined
export type Axis = [label: string, value: Reading, unit: string, kind?: "spec"]
export type PathId = "queue" | "prefill" | "kv" | "decode" | "links" | "power"
export type Path = {
  id: PathId; node: NodeId; title: string; resource: string
  software: Axis[]; hardware: Axis[]
  settings: Parameter[]; question: string; inspect: string; change: string; check: string
}
export function findingPath(finding?: Bottleneck): PathId | undefined {
  switch (finding?.code) {
    case "queue": return "queue"
    case "prefill": return "prefill"
    case "decode_traffic": return "decode"
    case "memory_capacity": return "kv"
    case "thermal_clock": return "power"
  }
}

const pct = (a: Reading, b: Reading) => a != null && b && a >= 0 && a <= b ? a * 100 / b : undefined

// Keep host scope, interval percentiles and single-request timings distinct. These links
// are hypotheses to investigate. They do not assign a request to a particular GPU.
export function pathsFor({ s, traffic }: Capture): Path[] {
  const live = s.source === "live"
  const triton = s.framework === "Triton"
  const m = s.metrics ?? {}, g = s.gpu, board = g?.architecture?.profile
  const vram = pct(g?.usedMemoryMiB, g?.totalMemoryMiB)
  const ttft: Axis = live ? triton ? ["Request mean", m.requestMeanMs, " ms"] :
    ["First token P95", m.ttftP95Ms, " ms"] : [s.trace ? "Host TTFT" : "Client TTFT", s.ttftMs, " ms"]
  const latency: Axis = live ? triton ? ["Queue mean", m.queueMeanMs, " ms"] :
    ["Queue P95", m.queueP95Ms, " ms"] : ["Server queue", s.queueMs, " ms"]
  const rate: Axis = triton ? ["Inferences", m.inferencesPerSecond, " /s"] :
    ["Output rate", live ? m.outputTokensPerSecond : s.serverTokensPerSecond, " tok/s"]
  const step: Axis = live ? ["Per token P95", m.tpotP95Ms, " ms"] : ["Per token", s.tpotMs, " ms"]
  const sm: Axis = ["SM occupancy", g?.smOccupancy, "%"]
  const memory: Axis = ["DRAM active", g?.dramActive, "%"]
  const busy: Axis = ["GPU busy", g?.utilization, "%"]
  const noTopology = !traffic || [traffic.nvlinkTxGBs, traffic.nvlinkRxGBs, traffic.pcieTxGBs, traffic.pcieRxGBs].every(x => x == null)
  return [
    { id: "queue", node: "queue", title: "Scheduling", resource: "GPU dispatch",
      software: [ttft, ["Waiting", m.waiting, ""], latency, ["Running", m.running, ""],
        triton ? ["Mean batch", m.batchMean, ""] : ["Batch", m.batchSize, ""], ["Tokens / step", m.tokensPerStep, ""]],
      hardware: [busy, sm, ["SM active", g?.smActive, "%"]],
      settings: ["maxSequences", "maxBatchedTokens", "chunkedPrefill", "enforceEager"],
      question: m.waiting != null && m.waiting > 0 ? "Do queued requests explain the delay?" : "Is the scheduler keeping the GPU fed?",
      inspect: "Compare queue time with first-token latency across loads. If the GPU is idle while requests wait, inspect CPU scheduling, transfer gaps and admission limits.",
      change: "Sweep client concurrency on one endpoint. Hold prompt lengths, arrival pattern within each level, model revision and sampling settings fixed.",
      check: "Repeat the sweep. Compare queue time, tail latency and on-time correct replies per second. Reject new answer regressions." },
    { id: "prefill", node: "prefill", title: "Prefill", resource: "Tensor cores",
      software: [live ? ["Prefill P95", m.prefillP95Ms, " ms"] : [s.trace ? "CUDA prefill" : "Server prefill", s.prefillMs, " ms"],
        ttft, live ? ["Input rate", m.inputTokensPerSecond, " tok/s"] : ["Input tokens", s.inputTokens, ""],
        live ? ["Prefix hits", m.prefixCacheHitPct, "%"] : ["Cached tokens", s.cachedTokens, ""], ["Tokens / step", m.tokensPerStep, ""]],
      hardware: [["Tensor active", g?.tensorActive, "%"], ["SM active", g?.smActive, "%"], sm,
        ["Matrix units", board?.matrixUnits, "", "spec"], ["SM count", board?.units, "", "spec"]],
      settings: ["maxBatchedTokens", "maxPrefillTokens", "chunkedPrefill", "prefixCaching", "attentionBackend", "dtype"],
      question: "Do long prompts delay the first token?",
      inspect: "Separate queueing from prompt processing with a matched trace. Check attention and GEMM shapes, tensor instructions and cache reuse. Tensor activity alone cannot give FLOP/s.",
      change: "Vary only the prefill token budget on a separate candidate. Group prompts by length and prefix reuse. Fix precision, parallelism and load.",
      check: "Repeat on the same prompts. Check prefill and first-token P95, inter-token delay and answer quality for both short and long prompts." },
    { id: "kv", node: "kv", title: "KV cache", resource: "Device memory",
      software: [["KV used", m.kvCachePct, "%"], ["Preemptions", m.preemptions, ""], ["Prefix hits", m.prefixCacheHitPct, "%"],
        ["Active sequences", m.running, ""], ["Request tokens in", s.inputTokens, ""], ["Request tokens out", s.outputTokens, ""]],
      hardware: [["VRAM used", vram, "%"], ["Allocated on GPU", g?.usedMemoryMiB, " MiB"], ["Visible capacity", g?.totalMemoryMiB, " MiB", "spec"], memory],
      settings: ["kvCacheDtype", "blockSize", "gpuMemoryUtilization", "maxModelLen", "maxSequences", "prefixCaching"],
      question: m.preemptions ? "Is cache pressure interrupting generation?" : "How many KV blocks does one rank need?",
      inspect: "Compare engine block usage, preemptions and active sequence lengths. The KV pool is one allocation inside VRAM. A full board alone does not show cache pressure.",
      change: "Lower the active sequence limit on a candidate. Keep the prompt and output lengths, prefix reuse, KV format and client load fixed.",
      check: "Check preemptions, first-token P95, per-token latency and goodput. Reject OOMs, truncation or quality loss." },
    { id: "decode", node: "decode", title: "Decode", resource: "L2 and DRAM",
      software: [step, rate, live ? ["Inter-token P95", m.itlP95Ms, " ms"] : ["Server mean ITL", s.serverMeanItlMs, " ms"],
        live ? ["Decode P95", m.decodeP95Ms, " ms"] : [s.trace ? "CUDA decode" : "Server decode", s.decodeMs, " ms"], ["Running", m.running, ""]],
      hardware: [memory, ["Memory busy", g?.memoryBusy, "%"], sm, ["Memory clock", g?.memoryClockMHz, " MHz"],
        ["L2 capacity", board?.l2MB, " MB", "spec"], ["Peak bandwidth", board?.bandwidthGBs, " GB/s", "spec"]],
      settings: ["attentionBackend", "quantization", "kvCacheDtype", "dtype", "blockSize", "maxSequences"],
      question: "Does moving data limit decode?",
      inspect: "Match a decode launch to a trace. Compare DRAM bytes, L2 hit rate, arithmetic intensity and duration. DRAM active is a time fraction, not achieved bandwidth.",
      change: "Test one alternative attention implementation at fixed precision, context length, batch and GPU. Profile identical shapes for both implementations.",
      check: "Compare kernel time and DRAM bytes per output, then measure per-token P95 outside the profiler. Check numerical agreement and end-to-end throughput." },
    { id: "links", node: "engine", title: "Parallelism", resource: "NVLink and PCIe",
      software: [step, rate, ttft, ["TP ranks", typeof s.config.tensorParallel === "number" ? s.config.tensorParallel : null, "", "spec"],
        ["PP stages", typeof s.config.pipelineParallel === "number" ? s.config.pipelineParallel : null, "", "spec"]],
      hardware: [["NVLink TX", traffic?.nvlinkTxGBs, " GB/s"], ["NVLink RX", traffic?.nvlinkRxGBs, " GB/s"],
        ["PCIe TX", traffic?.pcieTxGBs, " GB/s"], ["PCIe RX", traffic?.pcieRxGBs, " GB/s"]],
      settings: ["tensorParallel", "pipelineParallel", "quantization"],
      question: "Does synchronization dominate a decode step?",
      inspect: (noTopology ? "Enable topology and DCGM link counters on the worker. " : "") +
        "Confirm rank placement, then correlate NCCL collectives with gaps between kernels. Device traffic can include other jobs.",
      change: "Vary only TP width between two separately deployed endpoints that both fit. Record rank placement. Hold batch, pipeline stages, weights, precision and input lengths fixed.",
      check: "Compare collective duration, overlap, P95 per token and goodput per GPU. Keep the smaller deployment if extra GPUs do not improve the target." },
    { id: "power", node: "sm", title: "Throughput", resource: "Clocks and power",
      software: [rate, ttft, ["Requests", m.requestsPerSecond, " /s"]],
      hardware: [["Power", g?.powerWatts, " W"], ["SM clock", g?.smClockMHz, " MHz"], ["Temperature", g?.temperatureC, " °C"], busy,
        ["Board rating", board?.powerW, " W", "spec"]],
      settings: ["maxSequences", "dtype", "quantization", "enforceEager"],
      question: "Does performance drift as the GPU warms up?",
      inspect: "Check stable load, clock and temperature together. Confirm clock-limit reasons and isolate other processes before attributing a slowdown to power or heat.",
      change: "Repeat a fixed workload before and after a sustained warm-up. Keep placement, batch, clocks policy and model fixed.",
      check: "Compare steady-state throughput, P95 and integrated energy per correct reply using the same workers and interval." },
  ]
}
