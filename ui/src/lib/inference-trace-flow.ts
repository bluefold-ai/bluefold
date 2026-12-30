import type { FlowSnapshot } from "./inference-flow-types"
import type { TraceTrial } from "./inference-trace"

export type TraceSelection = NonNullable<FlowSnapshot["trace"]>

export function medianDuration(trials: TraceTrial[]) {
  const ms = trials.map(t => t.elapsedMs).sort((a, b) => a - b)
  return (ms[Math.floor((ms.length - 1) / 2)] + ms[Math.floor(ms.length / 2)]) / 2
}

// Token one is the result of prefill. Decode times start with token two.
// Host timing includes tokenization, synchronization and detokenization.
export function traceSnapshot(trace: Omit<TraceSelection, "recorded">, recorded: boolean): FlowSnapshot {
  const { report: r, trial: t } = trace
  const count = t.arrivalsMs.length
  return {
    source: "trace", trace: { ...trace, recorded },
    label: recorded ? "Modal · " + r.gpu : "Imported · " + r.gpu,
    scope: "Trial " + t.trial + " · KV " + (t.cache ? "on" : "off") + " · Batch 1",
    framework: "Transformers " + r.framework, model: r.model,
    config: {
      "Revision": r.revision, "PyTorch": r.torch, "CUDA": r.cuda, "Device": r.gpu,
      dtype: "FP16", attentionBackend: r.attention, "Layers": r.layers, "Query heads": r.heads,
      "KV heads": r.kvHeads, "Head size": r.headDim, "KV cache": t.cache,
      "Batch size": 1, "Sampling": "Greedy", "Output length": count,
    },
    inputTokens: t.inputTokens, outputTokens: count,
    ttftMs: t.arrivalsMs[0], elapsedMs: t.elapsedMs,
    tpotMs: (t.arrivalsMs[count - 1] - t.arrivalsMs[0]) / (count - 1),
    prefillMs: t.forwardMs[0], decodeMs: t.forwardMs.slice(1).reduce((a, b) => a + b, 0),
  }
}

export function traceStep(t: TraceTrial, tokenIndex: number) {
  const positions = t.inputTokens + tokenIndex
  const reuse = t.cache && tokenIndex > 0 ? positions - 1 : 0
  const kv = t.kvBytes[tokenIndex]
  return {
    positions, reuse, processed: positions - reuse, kv,
    written: kv - (t.kvBytes[tokenIndex - 1] ?? 0),
    forward: t.forwardMs[tokenIndex], arrival: t.arrivalsMs[tokenIndex],
    gap: tokenIndex > 0 ? t.arrivalsMs[tokenIndex] - t.arrivalsMs[tokenIndex - 1] : null,
  }
}
