import { useState, type ReactNode } from "react"
import { ArrowUp, SlidersHorizontal } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { fmt, kernelSignal, kvEstimate, size, type NodeId } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { bandwidth, type Kernel } from "@/lib/nsight"
import { GpuDrilldown } from "./inference-gpu-detail"
import { StageDrilldown } from "./inference-stage-detail"
import { LayerDrilldown, traceDetails, type LayerSelection } from "./inference-trace-detail"

type Field = [string, ReactNode]
function Fields({ rows }: { rows: Field[] }) {
  const missing = rows.filter(([, value]) => value === "—")
  if (missing.length > 2) return <div className="grid gap-2">
    {missing.length < rows.length && <Fields rows={rows.filter(([, value]) => value !== "—")} />}
    <details className="text-muted-foreground">
      <summary className="cursor-pointer focus-ring">{missing.length} unreported measurements</summary>
      <p className="mt-1">{missing.map(([label]) => label).join(", ")}</p>
    </details>
  </div>
  return <dl className="grid gap-1.5 tabular-nums">
    {rows.map(([name, value]) => <div key={name} className="flex flex-wrap items-baseline justify-between gap-x-2">
      <dt className="text-muted-foreground">{name}</dt><dd className="min-w-0 font-medium">{value}</dd>
    </div>)}
  </dl>
}

export function useKvSizing(s: FlowSnapshot, emitted: number) {
  const [draft, update] = useState<Record<string, string>>({})
  const number = (key: string, fallback?: number | null) => key in draft ? Number(draft[key] || NaN) : fallback ?? NaN
  const layout = { layers: number("layers", s.layout?.layers), kvHeads: number("kvHeads", s.layout?.kvHeads),
    headDim: number("headDim", s.layout?.headDim), bytes: number("bytes", s.layout?.bytes),
    blockSize: number("blockSize", s.layout?.blockSize ?? Number(s.config.blockSize)) }
  const input = number("input", s.inputTokens)
  return { draft, update, input, layout, emitted, estimate: kvEstimate(layout, input, emitted) }
}

type Sizing = ReturnType<typeof useKvSizing>

function Estimate({ draft, update, input, layout, emitted, estimate }: Sizing) {
  const fields = [
    ["layers", "Layers"], ["kvHeads", "KV heads"], ["headDim", "Head size"],
    ["bytes", "Bytes / value"], ["blockSize", "Block tokens"], ["input", "Prompt tokens"],
  ] as const
  return <div className="grid gap-2 border-t pt-3">
    <strong className="font-medium">KV estimate · {emitted ? fmt(emitted) + " emitted" : "prompt only"}</strong>
    <p className="text-muted-foreground">Change a value to size one sequence. The recorded configuration stays unchanged.</p>
    <div className="grid grid-cols-2 gap-2">
      {fields.map(([key, label]) => {
        const value = key === "input" ? input : layout[key]
        return <label key={key} className="grid gap-1 text-muted-foreground">{label}
          <Input type="number" min={key === "input" ? 0 : 1} step={1} className="h-7 w-full text-foreground"
            value={draft[key] ?? (Number.isFinite(value) ? value : "")}
            onChange={e => update({ ...draft, [key]: e.currentTarget.value })} />
        </label>
      })}
    </div>
    {estimate ? <Fields rows={[
      ["K + V per token", size(estimate.perToken)], ["Cached positions", fmt(estimate.tokens)],
      ["Logical payload", size(estimate.payload)], ["Blocks", fmt(estimate.blocks)],
      ["Rounded payload", size(estimate.reserved)],
    ]} /> : <p>Enter whole numbers for a single sequence. Use the total KV heads across devices.</p>}
    <p className="text-muted-foreground">2 × layers × KV heads × head size × bytes per value. Assumes full attention and uniform layers. Excludes metadata, eviction, sharing and replication. The latest output enters KV on the next step.</p>
    {Object.keys(draft).length > 0 && <Button size="xs" variant="outline" className="justify-self-start" onClick={() => update({})}>Reset estimate</Button>}
  </div>
}

type Details = { title: string; body: string; rows: Field[]; next?: string }
const ms = (n?: number | null) => fmt(n, " ms")
const pct = (n?: number | null) => fmt(n, "%")
const rate = (n?: number | null) => fmt(n, " tok/s")

function details(id: NodeId, s: FlowSnapshot, k: Kernel | null): Details {
  const m = s.metrics ?? {}
  const g = s.gpu
  const spec = g?.architecture?.profile
  const trace = k ? undefined : s.trace
  const limits = trace?.report.device
  const live = s.source === "live"
  const time = (name: string, value: number | undefined | null, key: string): Field =>
    live ? [name + " · P95", ms(m[key + "P95Ms"])] : [name, ms(value)]
  const labels: Record<string, string> = {
    dtype: "Precision", kvCacheDtype: "KV precision", tensorParallel: "Tensor parallelism",
    pipelineParallel: "Pipeline parallelism", maxSequences: "Sequence limit", maxBatchedTokens: "Token budget / batch",
    maxModelLen: "Context limit", maxPrefillTokens: "Prefill token limit", prefixCaching: "Prefix caching",
    blockSize: "Tokens / KV block", quantization: "Quantization", chunkedPrefill: "Chunked prefill",
    gpuMemoryUtilization: "GPU memory target", attentionBackend: "Attention backend",
    version: "Engine version", temperature: "Temperature", topP: "Top P",
  }
  const config = Object.entries(s.config).map(([key, value]): Field =>
    [labels[key] ?? key, value == null ? "—" : typeof value === "boolean" ? value ? "On" : "Off" : String(value)])
  switch (id) {
    case "engine": return {
      title: "Runtime configuration",
      body: "Only reported settings appear here. Client options and engine limits can differ.",
      rows: [["Framework", s.framework || "Unknown"], ["Model", s.model || "Unknown"], ...config],
      next: "Keep the model, sampling settings and workload fixed when comparing engine changes.",
    }
    case "input": return {
      title: "Request & tokenization",
      body: "The client formats messages. The tokenizer turns the resulting prompt into IDs, including any special tokens.",
      rows: live ? [["Input rate", rate(m.inputTokensPerSecond)], ["Cumulative input", fmt(m.inputTokens)], ["Requests / s", fmt(m.requestsPerSecond)]]
        : [["Prompt tokens", fmt(s.inputTokens)], ["Client queue", ms(s.clientQueueMs)], ["Client TTFT", ms(s.ttftMs)], ["Server TTFT", ms(s.serverTtftMs)]],
      next: "Compare token counts with the same chat template. A longer prompt can add work before generation begins.",
    }
    case "queue": return {
      title: "Scheduling & batching",
      body: "The scheduler admits requests under sequence, token and KV limits. Chunked prefill can share a batch with decode work.",
      rows: [...(m.queueMeanMs != null ? [["Queue · mean", ms(m.queueMeanMs)] as Field] : [time("Server queue", s.queueMs, "queue")]),
        ["Waiting", fmt(m.waiting)], ["Running", fmt(m.running)], ["Batch size", fmt(m.batchSize)],
        ["Tokens / step · mean", fmt(m.tokensPerStep)], ["Preemptions / s", fmt(m.preemptionsPerSecond)]],
      next: "Sweep concurrency. If the queue shrinks, check how much throughput you give up.",
    }
    case "prefill": return {
      title: "Prefill & first token",
      body: "The model processes uncached prompt positions and stores keys and values. Sampling from the final logits can produce the first token.",
      rows: [time("Prefill", s.prefillMs, "prefill"), time(live ? "Time to first token" : "Client TTFT", s.ttftMs, "ttft"),
        ...(s.serverTtftMs != null ? [["Server TTFT", ms(s.serverTtftMs)] as Field] : []),
        ...(live ? [["Input rate", rate(m.inputTokensPerSecond)]] as Field[] :
          [["Prompt tokens", fmt(s.inputTokens)], ["Cached prefix", fmt(s.cachedTokens)], ["New positions", fmt(s.inputTokens != null && s.cachedTokens != null ? s.inputTokens - s.cachedTokens : null)]] as Field[]),
        ["Prefix hit rate · engine", pct(m.prefixCacheHitPct)]],
      next: "Client TTFT also includes queueing and delivery. Compare cold and warm prefixes under the same load.",
    }
    case "decode": return {
      title: "Autoregressive decode",
      body: "Each standard step reads prior KV, appends the previous token’s KV and samples the next token. Speculative decoding can emit several tokens per step.",
      rows: [time("Server decode", s.decodeMs, "decode"), time(live ? "Time / output token" : "Mean TPOT · derived", s.tpotMs, "tpot"),
        ...(live ? [["Inter-token · P95", ms(m.itlP95Ms)], ["Output rate", rate(m.outputTokensPerSecond)]] as Field[]
          : [["Output tokens", fmt(s.outputTokens)], ["Server mean ITL", ms(s.serverMeanItlMs)],
            ["Server generation rate", rate(s.serverTokensPerSecond)], ["Longest text gap", ms(s.maxTextGapMs)]] as Field[])],
      next: live ? "Compare the same load across windows. Percentiles can describe different requests." :
        "Mean TPOT divides client time after the first token by remaining output tokens. Hold output length fixed and vary batch size.",
    }
    case "stream": return s.config.Streaming === false ? {
      title: "Non-streaming output",
      body: "The client received a single response. The server can still report when it generated the first token.",
      rows: [["Client elapsed", ms(s.elapsedMs)], ["Server TTFT", ms(s.serverTtftMs)], ["Server mean ITL", ms(s.serverMeanItlMs)],
        ["Output tokens", fmt(s.outputTokens)], ["Output limit", s.config["Output limit"]]],
      next: "Open results to compare the response with its expected answer. Enable streaming in an optimization run to inspect delivery.",
    } : {
      title: "Sampling & delivery",
      body: "Logits become token IDs. Detokenization and buffering turn them into text chunks before they reach the client. A chunk can contain several tokens.",
      rows: live ? [time("End to end", null, "e2e"), ["Mean request", ms(m.requestMeanMs)], ["Output rate", rate(m.outputTokensPerSecond)], ["Failures / s", fmt(m.failedPerSecond)]]
        : [["Client elapsed", ms(s.elapsedMs)], ["Client TTFT", ms(s.ttftMs)], ["Last text", ms(s.lastTextMs)],
          ["Text chunks", fmt(s.textChunks)], ["Reported gaps", fmt(s.gapsMs?.length)], ["Longest gap", ms(s.maxTextGapMs)]],
      next: "Compare server timing with client gaps. Repeat without a buffering proxy to isolate delivery delays.",
    }
    case "kv": return {
      title: "KV cache",
      body: "The engine maps logical token blocks to memory pages. Prefix reuse can share pages across requests. Hardware cache hit rates measure different traffic.",
      rows: [["Engine pool used", pct(m.kvCachePct)], ["Prefix hit rate", pct(m.prefixCacheHitPct)], ["Preemptions", fmt(m.preemptions)]],
      next: "If preemptions rise with pool usage, compare a smaller concurrency limit and check queue times.",
    }
    case "layers": return {
      title: "Transformer execution",
      body: "Embeddings enter repeated decoder blocks. Attention projects queries, keys and values, reads KV and mixes context. Output projection and the feed-forward network update the residual stream. The language head produces logits.",
      rows: [["Layers", fmt(s.layout?.layers)], ["KV heads", fmt(s.layout?.kvHeads)], ["Activation dtype", s.config.dtype ?? "—"],
        ["Attention", s.config.attentionBackend ?? "—"], ["Tensor parallel", s.config.tensorParallel ?? "—"], ["Pipeline parallel", s.config.pipelineParallel ?? "—"]],
      next: "For multiple devices, inspect collectives between projections and transfers between pipeline stages in a distributed trace.",
    }
    case "sm": return {
      title: "SM execution",
      body: "Streaming multiprocessors schedule warps. Thread registers hold operands and accumulators. Eligible matrix operations can run on Tensor Cores.",
      rows: [["GPU utilization", pct(g?.utilization)], ["SM count · device", fmt(trace?.report.sms ?? spec?.units)],
        ...(limits ? [["Compute capability", limits.compute], ["Registers / SM", fmt(limits.registersPerSM)],
          ["Max threads / SM", fmt(limits.threadsPerSM)], ["Warp size", fmt(limits.warpSize, " threads")],
          ["Max warps / SM", fmt(limits.threadsPerSM / limits.warpSize)]] as Field[] : []),
        ["SM active · device", pct(g?.smActive)], ["Tensor active · device", pct(g?.tensorActive)],
        ["SM occupancy · device", pct(g?.smOccupancy)], ["SM clock", fmt(g?.smClockMHz, " MHz")], ["Power", fmt(g?.powerWatts, " W")],
        ["SM throughput · kernel", pct(k?.sm)], ["Occupancy · kernel", pct(k?.occupancy)],
        ["Registers / thread", fmt(k?.counters?.registers)], ["Threads / block", fmt(k?.counters?.threads)],
        ["Static shared / block", size(k?.counters?.staticSharedBytes)], ["Dynamic shared / block", size(k?.counters?.dynamicSharedBytes)],
        ["Grid blocks", fmt(k?.counters?.grid)], ...Object.entries(k?.counters?.flops ?? {}).map(([key, n]): Field => [key + " FLOPs", fmt(n)])],
      next: k ? kernelSignal(k) : "Use Nsight Compute to check register pressure, active warps and instructions for a launch.",
    }
    default: {
      const boundary = id === "dram" ? "DRAM" : id === "l2" ? "L2" : "L1/TEX"
      const counter = k?.counters?.memory[boundary]
      const rows: Field[] = id === "dram" ? [
        trace ? ["PyTorch peak", size(trace.trial.peakBytes)] : ["Used · device", fmt(g?.usedMemoryMiB, " MiB")],
        ["Capacity · device", trace ? size(trace.report.memoryBytes) : fmt(g?.totalMemoryMiB, " MiB")],
        ["DRAM active · device", pct(g?.dramActive)], ["Peak · catalog", fmt(spec?.bandwidthGBs, " GB/s")],
        ["DRAM throughput · kernel", pct(k?.dram)],
        ["Reads · kernel", size(k?.counters?.dramReadBytes)], ["Writes · kernel", size(k?.counters?.dramWriteBytes)],
      ] : [id === "l2" ? limits ? ["L2 capacity", size(limits.l2Bytes)] : ["L2 · catalog", fmt(spec?.l2MB, " MB")]
        : limits ? ["Shared / SM", size(limits.sharedBytesPerSM)] : ["Shared / SM · catalog", fmt(spec?.sharedKB, " KB")],
        ...(id === "l1" && limits ? [["Default limit / block", size(limits.sharedBytesPerBlock)] as Field] : []),
        ["Sector hit rate · kernel", pct(counter?.hit)]]
      return {
        title: id === "dram" ? "Device memory" : id === "l2" ? "L2 cache" : "L1/TEX & shared memory",
        body: id === "dram" ? "Weights, KV blocks and scratch buffers can share device memory. Capacity, active cycles and transferred bytes measure different limits."
          : id === "l2" ? "L2 serves traffic across SMs. Reuse can avoid a trip to device memory. Its hit rate alone cannot establish a bottleneck."
          : "L1/TEX can serve local and global loads. Some paths bypass L1. Shared memory is explicitly managed by thread blocks and can share on-chip capacity with L1.",
        rows: [...rows, ["Traffic · kernel", size(counter?.bytes)], ["Rate · derived", fmt(k ? bandwidth(k, boundary) : null, " GB/s")]],
        next: k && counter ? "Compare bytes at this boundary for the same launch shape. Traffic at different cache levels overlaps and should not be summed."
          : "Load a raw Nsight Compute CSV with memory workload counters. A device sample cannot recover per-kernel traffic.",
      }
    }
  }
}

export function FlowDetails({ id, s, kernel, simulated, sizing, pause, configure, back, selection }: {
  selection: LayerSelection
  id: NodeId; s: FlowSnapshot; kernel: Kernel | null; simulated: boolean; sizing: Sizing; pause: () => void; configure: () => void; back: () => void
}) {
  const d = (s.trace && traceDetails(id, s.trace, sizing.emitted)) ?? details(id, s, kernel)
  return <aside className="flow-details min-w-0 text-xs outline-none" aria-label="Stage details" tabIndex={-1}>
    <div className="grid content-start gap-3" key={id}>
      <div className="flex flex-wrap items-center justify-between gap-1">
        <h2 className="text-sm font-semibold">{d.title}</h2>
        <Button size="xs" variant="outline" className="flow-back" onClick={back}><ArrowUp />Back to flow</Button>
      </div>
      <p>{d.body}</p>
      <Fields rows={d.rows} />
      {["dram", "l2", "l1", "sm"].includes(id) && kernel && <div className="grid gap-1 border-t pt-2">
        <strong className="font-medium">{kernel.name}</strong>
        <Fields rows={kernel.instances != null ? [["Launches", fmt(kernel.instances)], ["Total time", fmt(kernel.durationNs, " ns")]]
          : [["Launch time", fmt(kernel.durationNs, " ns")]]} />
      </div>}
      {(id === "dram" || id === "l2" || id === "l1" || id === "sm") &&
        <GpuDrilldown id={id} s={s} kernel={kernel} simulated={simulated} />}
      {!s.trace && (id === "input" || id === "queue" || id === "prefill" || id === "decode" || id === "stream" && s.config.Streaming !== false) &&
        <StageDrilldown id={id} s={s} />}
      <LayerDrilldown id={id} trace={s.trace} emitted={sizing.emitted} pause={pause} selection={selection} />
      {id === "kv" && !s.trace && <Estimate {...sizing} />}
      {d.next && <div className="grid gap-1 border-t pt-3"><strong className="font-semibold">
        {s.trace && (id === "prefill" || id === "decode") ? "Timing method" : "What to check"}</strong><p>{d.next}</p></div>}
      {id !== "engine" && <Button size="sm" variant="outline" className="justify-self-start" onClick={configure}>
        <SlidersHorizontal />View configuration</Button>}
    </div>
  </aside>
}
