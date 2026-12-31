import { lazy, Suspense, type KeyboardEvent } from "react"
import { ChevronLeft, ChevronRight, CircuitBoard } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { fmt, size, type NodeId } from "@/lib/inference-flow"
import { traceStep, type TraceSelection } from "@/lib/inference-trace-flow"

const KernelExplorer = lazy(() => import("@/parts/inference-kernel-explorer"))

const ms = (n?: number) => fmt(n, " ms")
const us = (n: number) => fmt(n, " µs")

// One tab stop per chart. A user can still step through every recorded value.
function navigate(event: KeyboardEvent<HTMLButtonElement>, index: number, count: number, select: (i: number) => void) {
  const next = event.key === "Home" ? 0 : event.key === "End" ? count - 1 :
    event.key === "ArrowRight" ? Math.min(count - 1, index + 1) : event.key === "ArrowLeft" ? Math.max(0, index - 1) : null
  if (next == null) return
  event.preventDefault()
  select(next)
  event.currentTarget.parentElement?.querySelectorAll("button")[next]?.focus()
}

export function PassBars({ trace, emitted, seek }: {
  trace: TraceSelection; emitted: number; seek: (n: number) => void
}) {
  const times = trace.trial.forwardMs
  const comparison = trace.paired.forwardMs
  const max = Math.max(...times, ...comparison)
  const other = trace.paired.cache ? "KV on" : "KV off"
  const select = (i: number) => seek(i + 3)
  return <section className="grid min-w-0 gap-1 text-xs">
    <div className="flex flex-wrap items-baseline justify-between gap-x-2">
      <div className="flex flex-wrap items-center gap-x-3">
        <strong>Forward pass by token</strong>
        <span className="inline-flex items-center gap-1.5 text-muted-foreground">
          <span className="size-2 rounded-xs bg-muted-foreground opacity-40" />{other} · same trial</span>
      </div>
      <span className="text-muted-foreground">{emitted ? "Token " + emitted + " · " +
        (emitted === 1 ? "Prefill" : "Decode") + " · " + ms(times[emitted - 1]) : "Select an output token"}</span>
    </div>
    <div role="group" aria-label="Forward pass by token" className="flow-bars flow-passes h-12">
      {times.map((value, i) => <button key={i} className="focus-ring" tabIndex={Math.max(1, emitted) === i + 1 ? 0 : -1}
        aria-label={"Inspect token " + (i + 1)} aria-pressed={emitted === i + 1}
        title={"Token " + (i + 1) + " · " + ms(value) + " · " + other + " " + ms(comparison[i])}
        onClick={() => select(i)} onKeyDown={event => navigate(event, i, times.length, select)}>
        <span className="flow-reference" style={{ height: comparison[i] * 100 / max + "%" }} />
        <span style={{ height: value * 100 / max + "%", background: i ? "var(--flow-tail)" : "var(--flow-fill)" }} />
      </button>)}
    </div>
  </section>
}

export type LayerSelection = { choice?: number; choose: (index?: number) => void }

function LayerBars({ trace, index, pause, choice, choose }: LayerSelection & { trace: TraceSelection; index: number; pause: () => void }) {
  const { profile } = trace
  const rows = profile.layerUs![index]
  const max = Math.max(...rows.map(([total]) => total))
  const slowest = rows.findIndex(([total]) => total === max)
  const layer = choice != null && rows[choice] ? choice : slowest
  const [total, attention, mlp] = rows[layer]
  const rest = Math.max(0, total - attention - mlp)
  const segments = [
    ["Attention", attention, "var(--flow-fill)"], ["MLP", mlp, "var(--flow-tail)"], ["Other", rest, "var(--muted-foreground)"],
  ] as const
  return <section className="grid min-w-0 gap-2 border-t pt-3">
    <div className="flex flex-wrap items-center justify-between gap-1">
      <strong>{rows.length} decoder layers</strong>
      <button className="text-action-ink focus-ring hover:underline" onClick={() => choose(undefined)}>Slowest · {slowest + 1}</button>
    </div>
    <div role="group" aria-label="Layer durations" className="flow-bars h-16">
      {rows.map(([time, attn, ff], i) => <button className="focus-ring" key={i}
        title={"Layer " + (i + 1) + " · " + us(time)} aria-label={"Inspect layer " + (i + 1)}
        tabIndex={i === layer ? 0 : -1} aria-pressed={i === layer} onClick={() => choose(i)}
        onKeyDown={event => navigate(event, i, rows.length, choose)}>
        <span style={{ height: time * 100 / max + "%", background: "var(--muted-foreground)" }}>
          <span style={{ height: attn * 100 / time + "%", background: "var(--flow-fill)" }} />
          <span style={{ height: ff * 100 / time + "%", background: "var(--flow-tail)" }} />
        </span>
      </button>)}
    </div>
    <div className="flex items-center gap-1">
      <Button size="icon-xs" variant="ghost" aria-label="Previous layer" disabled={!layer} onClick={() => choose(layer - 1)}><ChevronLeft /></Button>
      <strong className="flex-1 text-center">Layer {layer + 1} · {us(total)}</strong>
      <Button size="icon-xs" variant="ghost" aria-label="Next layer" disabled={layer >= rows.length - 1} onClick={() => choose(layer + 1)}><ChevronRight /></Button>
    </div>
    <div className="grid grid-cols-[1fr_auto_auto] items-center gap-x-3 gap-y-1">
      {segments.map(([name, time, color]) => <div key={name} className="contents">
        <span className="flex items-center gap-1.5"><span className="size-2 rounded-xs" style={{ background: color }} />{name}</span>
        <span className="text-right">{us(time)}</span><span className="text-right text-muted-foreground">{fmt(time * 100 / total, "%")}</span>
      </div>)}
    </div>
    <p className="text-muted-foreground">Separate profiled run · Token {index + 1}. Other includes normalization, residuals and hook overhead.</p>
    {!profile.sameTokens && <p className="text-destructive">Profiled output differs from the reference.</p>}
    <TraceKernels trace={trace} index={index} layer={layer} pause={pause}/>
  </section>
}

export function TraceKernels({ trace, index, layer, pause }: {
  trace: TraceSelection; index: number; layer: number; pause?: () => void
}) {
  return trace.recorded && trace.trial.inputTokens === 1492 && trace.trial.cache ?
    <Dialog onOpenChange={open => { if (open) pause?.() }}>
      <DialogTrigger asChild>
        <Button size="sm" variant="outline"><CircuitBoard />Inspect CUDA kernels</Button>
      </DialogTrigger>
      <DialogContent className="flow-page grid-cols-1 gap-3 p-4 sm:max-w-[min(1320px,calc(100%-2rem))] sm:p-6 text-xm [overflow-wrap:anywhere]">
        <DialogHeader>
          <DialogTitle>CUDA kernels</DialogTitle>
          <DialogDescription>
            Starting at token {index + 1}, layer {layer + 1} in a separate Kineto recording of the same workload. Timings can differ.
          </DialogDescription>
        </DialogHeader>
        <Suspense fallback={<p role="status" className="text-muted-foreground">Loading CUDA kernels…</p>}>
          <KernelExplorer initialToken={index + 1} initialLayer={layer + 1} />
        </Suspense>
      </DialogContent>
    </Dialog> : null
}

export function traceDetails(id: NodeId, trace: TraceSelection, emitted: number) {
  const { report: r, trial: t, paired } = trace
  const i = Math.max(0, emitted - 1)
  const pass = traceStep(t, i)
  const first = t.arrivalsMs[0]
  const last = t.arrivalsMs.at(-1)!
  const label = "Token " + (i + 1)
  const pairedLabel = paired.cache ? "KV on" : "KV off"
  const scope = "CUDA events include the forward pass and greedy sampling. Host dispatch gaps can contribute."
  const summary = (title: string, body: string, rows: [string, string][], next?: string) => ({ title, body, rows, next })
  switch (id) {
    case "input": return summary("Request & tokenization", "The host applies the model’s chat template and tokenizes one synthetic prompt.", [
      ["Input positions", fmt(t.inputTokens)], ["Tokenization", ms(t.tokenizeMs)], ["Host TTFT", ms(first)],
    ], "Switch prompt lengths above to compare the cost of prefill.")
    case "queue": return summary("Host to GPU", "One sequence moves directly to the GPU. This run has no serving queue or dynamic batch scheduler.", [
      ["Device", r.gpu], ["Batch size", "1"], ["Input copy · host", ms(t.transferMs)],
    ], "Open a saved server run to investigate scheduling delays.")
    case "stream": return summary("Sampling & output", "The host reads each greedy token ID, then decodes the full sequence. Timing excludes model loading and network transfer.", [
      ["First token", ms(first)], ["Last token", ms(last)], ["After last token", ms(t.elapsedMs - last)],
      ["Of which detokenization", ms(t.detokenizeMs)],
      ["Total", ms(t.elapsedMs)], ["vs. reference", t.sameTokens ? "Identical IDs" : "IDs differ"],
    ], "The reference is the first run with KV off at this prompt length. Matching token IDs do not establish answer quality.")
    case "kv": return summary("KV cache", t.cache
      ? "Keys and values stay in device memory for the next pass. The newest sampled token enters the cache on the following step."
      : "Caching is off. Each pass processes the prompt and every previously generated token again.", [
      ["KV mode", t.cache ? "On" : "Off"], ["Output tokens so far", fmt(emitted)],
      ["Cached positions", fmt(emitted && t.cache ? pass.positions : 0)], ["K + V tensors", size(emitted ? pass.kv : 0)],
      ["Growth this step", size(emitted ? pass.written : 0)], ["Per position · FP16", size(2 * r.layers * r.kvHeads * r.headDim * 2)],
    ], "Payload counts the actual K and V tensors across " + r.layers + " layers. It excludes allocator overhead. Change token or toggle KV to compare.")
    case "layers": return summary("Decoder execution", "Each attention module projects Q, K and V and mixes the context. The MLP transforms each position independently.", [
      ["Output step", label], ["Positions processed", fmt(pass.processed)], ["Query / KV heads", r.heads + " / " + r.kvHeads],
      ["Head size", fmt(r.headDim)], ["Attention", r.attention], ["Precision", "FP16"],
    ])
    case "prefill":
    case "decode": return summary(i === 0 ? "Prefill & first token" : "Autoregressive decode",
      !i ? "Processing the prompt produces the first token. Host TTFT also includes tokenization, transfer and synchronization."
        : t.cache ? "Only the previous token enters this pass. Earlier keys and values are reused."
          : "KV is off. The entire context goes through the decoder again.", [
        ["Output step", label], ["Positions processed", fmt(pass.processed)], ["Reused positions", fmt(pass.reuse)],
        ["Forward · CUDA", ms(pass.forward)], ["Same step · " + pairedLabel, ms(paired.forwardMs[i])],
        ["Host arrival", ms(pass.arrival)], ...(pass.gap == null ? [] : [["Host gap", ms(pass.gap)] as [string, string]]),
      ], scope)
  }
}

export function LayerDrilldown({ id, trace, emitted, pause, selection }: {
  selection: LayerSelection
  id: NodeId; trace?: TraceSelection; emitted: number; pause: () => void
}) {
  if (trace) return id === "layers" || id === "prefill" || id === "decode"
    ? <LayerBars trace={trace} index={Math.max(0, emitted - 1)} pause={pause} {...selection} /> : null
  if (id !== "layers") return null
  return <div className="grid gap-2 border-t pt-3">
    {[
      ["QKV projection", "Per-position hidden states become queries, keys and values. KV head count and precision determine how much new data the cache stores."],
      ["Attention", "Queries attend to the visible keys. Prefill can process many queries together. A typical decode pass reads earlier KV for one new position per sequence."],
      ["MLP & residual", "Feed-forward projections transform each position. Residual connections add the result to the running hidden state before the next block."],
      ["Output head", "The final hidden state produces vocabulary logits. Sampling chooses the token that feeds the next decode pass."],
    ].map(([name, note]) => <details key={name}><summary className="cursor-pointer text-action-ink focus-ring">{name}</summary><p className="mt-1">{note}</p></details>)}
  </div>
}
