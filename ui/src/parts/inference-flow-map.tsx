import { useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import {
  ArrowDown, ArrowLeftRight, ArrowRight, ArrowUpDown, ChevronRight, CircuitBoard, Cpu, Gauge, Layers,
  ListOrdered, Pause, Play, Repeat2, RotateCcw, SlidersHorizontal, StepForward, TextCursorInput, Waves,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { flowEvidence } from "@/lib/inference-agent-evidence"
import { chunkPeaks, clientTime, fmt, inspectFlow, size, type NodeId } from "@/lib/inference-flow"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { type Kernel, parseNsight } from "@/lib/nsight"
import { exampleCsv } from "@/lib/nsight-example"
import { FlowDetails, useKvSizing } from "./inference-flow-details"
import { FlowAgent } from "./inference-flow-agent"
import { PassBars } from "./inference-trace-detail"
import { PlanWithTeam } from "./team-launch"
import "@/styles/inference-flow.css"

const [decode, prefill] = parseNsight(exampleCsv).kernels
const stages = ["input", "queue", "prefill", "decode", "stream"] as const
const hardware = ["dram", "l2", "l1", "sm"] as const
const percent = (n?: number | null) => fmt(n, "%")

function Timing({ s, select }: { s: FlowSnapshot; select: (id: NodeId) => void }) {
  const t = clientTime(s)
  const peaks = useMemo(() => chunkPeaks(s.gapsMs ?? []), [s.gapsMs])
  const max = peaks.reduce((n, bin) => Math.max(n, bin.ms), 0)
  const m = s.metrics
  if (s.source === "live") return <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
    {m?.requestMeanMs != null ? <span>Mean request · {fmt(m.requestMeanMs, " ms")}</span> :
      m && [m.ttftP95Ms, m.tpotP95Ms, m.e2eP95Ms].some(n => n != null) && <><span>TTFT · P95 {fmt(m.ttftP95Ms, " ms")}</span><span>TPOT · P95 {fmt(m.tpotP95Ms, " ms")}</span>
        <span>End to end · P95 {fmt(m.e2eP95Ms, " ms")}</span></>}
    <span className="text-muted-foreground">Sampled metrics · No per-request timeline</span>
  </div>
  if (!t && (s.serverTtftMs != null || s.prefillMs != null || s.decodeMs != null))
    return <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
      <button className="flow-key focus-ring" onClick={() => select("prefill")}>Server TTFT <strong>{fmt(s.serverTtftMs, " ms")}</strong></button>
      <button className="flow-key flow-tail focus-ring" onClick={() => select("decode")}>Server mean ITL <strong>{fmt(s.serverMeanItlMs, " ms")}</strong></button>
      <span className="text-muted-foreground">Client TTFT unavailable{s.config.Streaming === false && " · Streaming off"}</span>
      <span className="ml-auto">Client total <strong>{fmt(s.elapsedMs, " ms")}</strong></span>
    </div>
  return <div className="grid gap-2 text-xs">
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <button className="flow-key focus-ring" onClick={() => select("prefill")}>First token <strong>{fmt(s.ttftMs, " ms")}</strong></button>
        {t && <button className="flow-key flow-tail focus-ring" onClick={() => select("decode")}>After first <strong>{fmt(t.after, " ms")}</strong></button>}
        <span className="text-muted-foreground">TPOT · {fmt(s.tpotMs, " ms")}</span>
      </div>
      <span>{s.trace ? "Host total" : "Client total"} <strong>{fmt(s.elapsedMs, " ms")}</strong></span>
    </div>
    {t ? <div className="flex h-2 overflow-hidden rounded-xs bg-muted" aria-hidden>
      <div style={{ width: t.fraction * 100 + "%", background: "var(--flow-fill)" }} />
      <div className="flex-1" style={{ background: "var(--flow-tail)" }} />
    </div> : <p className="text-muted-foreground">First-token timing unavailable. This request has no measured latency split.</p>}
    {peaks.length > 0 && <button className="flex flex-wrap items-center gap-x-3 gap-y-1 focus-ring" onClick={() => select("stream")}>
      <span>Stream gaps · {fmt(s.gapsMs?.length)}</span>
      <span className="flex h-7 min-w-20 flex-1 items-end gap-px" aria-hidden>
        {peaks.map(bin => <span key={bin.index} className="min-h-px flex-1 bg-action-ink" title={"Gap " + bin.index + " · " + fmt(bin.ms, " ms")}
          style={{ height: (max ? bin.ms / max : 0) * 100 + "%" }} />)}
      </span>
      <span>Max {fmt(max, " ms")}{peaks.length < s.gapsMs!.length && " · peaks per bin"}</span>
    </button>}
  </div>
}

function Blocks({ fill }: { fill?: number | null }) {
  return <svg className="flow-blocks" viewBox="0 0 208 13" preserveAspectRatio="none" aria-hidden>
    {Array.from({ length: 26 }, (_, i) => <rect x={i * 8} y={1} width="6" height="11" rx="1" key={i}
      fill="currentColor" opacity={fill != null && i < Math.round(fill * .26) ? .85 : .16} />)}
  </svg>
}

function Chip({ id, value }: { id: typeof hardware[number]; value?: number | null }) {
  // A schematic per boundary, with a separate quantitative track where a counter exists.
  return <svg className="flow-chip" viewBox="0 0 108 35" aria-hidden>
    {id === "dram" ? [0, 1, 2, 3].map(i => <g key={i} transform={"translate(" + (i * 25 + 5) + ",3)"}>
      {[18, 12, 6, 0].map(y => <path key={y} d={"M0 " + y + " h21 v5 h-21z"} fill="currentColor" opacity={.82 - y / 34} />)}
    </g>) : id === "sm" ? Array.from({ length: 4 }, (_, i) => <g key={i} transform={"translate(" + (i * 26 + 3) + ",1)"}>
      <rect width="23" height="27" fill="none" stroke="currentColor" rx="2" opacity=".5"/>
      {Array.from({ length: 9 }, (_, j) => <rect key={j} x={3 + j % 3 * 6} y={3 + Math.floor(j / 3) * 6}
        width="5" height="5" fill="currentColor" opacity=".8" />)}
      <path d="M3 23h17" stroke="currentColor" strokeWidth="2" />
    </g>) : id === "l2" ? [2, 16].map(y => <g key={y}>
      {Array.from({ length: 12 }, (_, i) => <rect key={i} x={i * 8.6 + 3} y={y} width="7" height="12"
        rx="1" opacity={y === 2 ? .8 : .45} fill="currentColor" />)}
    </g>) : [0, 1, 2, 3].map(i => <g key={i} transform={"translate(" + (i * 26 + 3) + ",2)"}>
      <rect width="23" height="12" fill="currentColor" rx="1" opacity=".8" />
      {[0, 1, 2, 3].map(j => <rect key={j} x={j * 6} y="14" width="5" height="12" fill="currentColor" rx="1" opacity=".45" />)}
    </g>)}
    {value != null && <>
      <path d="M3 33h102" stroke="currentColor" opacity=".16" strokeWidth="2" />
      <path d={"M3 33h" + Math.min(102, value * 1.02)} stroke="currentColor" strokeWidth="2" />
    </>}
  </svg>
}

function Replay({ step, s, playing, play, seek }: {
  step: number; s: FlowSnapshot; playing: boolean; play: () => void; seek: (step: number) => void
}) {
  const count = s.outputTokens!
  const last = count + 3
  const emitted = Math.min(count, Math.max(0, step - 2))
  const label = step === 0 ? "Tokenize" : step === 1 ? s.trace ? "Transfer" : "Queue" : step === 2 ? "Prefill" : step === 3 ? "First token" :
    step === last ? "Complete" : "Decode"
  const prompt = s.inputTokens
  const inputBars = Math.min(40, prompt ?? 0)
  const outputBars = Math.min(64, count)
  const reuse = prompt && s.cachedTokens != null ? s.cachedTokens / prompt : 0
  return <div className="grid gap-2">
    <div className="flow-tokens text-xs">
      <div>
        <span>Prompt · {fmt(prompt)}{s.cachedTokens != null && " · " + fmt(s.cachedTokens) + " reused"}</span>
        <svg viewBox="0 0 400 12" preserveAspectRatio="none" aria-hidden>
          {Array.from({ length: inputBars }, (_, i) => <rect key={i} x={10 * i} width="8" height="12" rx="1.5"
            fill="var(--flow-fill)" opacity={i < inputBars * reuse ? .35 : step >= 2 && prompt ? .85 : .16} />)}
        </svg>
      </div>
      <ArrowRight className="size-4 self-end text-muted-foreground" />
      <div>
        <span>Output · {fmt(emitted)} / {fmt(count)}{step === 3 && " · from prefill"}</span>
        <svg viewBox={"0 0 " + Math.max(20, outputBars) * 10 + " 12"} preserveAspectRatio="none" aria-hidden>
          {Array.from({ length: outputBars }, (_, i) => <rect key={i} x={10 * i} width="8" height="12" rx="1.5"
            fill="var(--flow-tail)" opacity={i < Math.ceil(emitted * outputBars / count) ? .9 : .16} />)}
        </svg>
      </div>
    </div>
    <div className="flow-replay">
      <Button variant="ghost" size="icon-xs" aria-label="Reset playback" title="Reset playback" onClick={() => seek(0)}><RotateCcw /></Button>
      <Button variant="secondary" size="icon-sm" aria-label={playing ? "Pause flow" : "Play flow"} title={playing ? "Pause flow" : "Play flow"}
        onClick={play}>{playing ? <Pause /> : <Play />}</Button>
      <Button variant="ghost" size="icon-xs" aria-label="Next step" title="Next step" disabled={step >= last} onClick={() => seek(step + 1)}><StepForward /></Button>
      <input aria-label="Flow step" type="range" min="0" max={last} value={step} aria-valuetext={label + " · " + fmt(emitted) + " emitted"} className="focus-ring"
        onChange={e => seek(Number(e.target.value))} />
      <span className="text-xs font-medium">{label}</span>
      <span className="text-xs text-muted-foreground">{s.trace ? "Recorded steps · playback scaled" : "Illustrative steps · scaled tokens"}</span>
    </div>
  </div>
}

function phase(step: number, count: number) {
  return step < 2 ? stages[step] : step <= 3 ? "prefill" : step > count + 2 ? "stream" : "decode"
}

export function FlowMap({ s, profile, monitor }: {
  s: FlowSnapshot; profile: Kernel | null; monitor?: { sample: string; pin: () => void }
}) {
  const shell = useRef<HTMLDivElement>(null)
  // Polls rebuild the dashboard object, even when the sample is pinned.
  const source = monitor?.sample ?? s
  const origin = useMemo(() => ({ source, profile }), [source, profile])
  const finding = inspectFlow(s)
  const [id, choose] = useState<NodeId>(finding.id)
  const [layerIndex, selectLayer] = useState<number>()
  const count = s.outputTokens ?? 0
  const startSteps = { queue: 1, prefill: 2, stream: count + 3 }
  const [step, setStep] = useState(count && (finding.id === "queue" || finding.id === "prefill" || finding.id === "stream"
    ? startSteps[finding.id] : count + 2))
  const [playing, setPlaying] = useState(false)
  const emitted = Math.min(count, Math.max(0, step - 2))
  const current = count ? phase(step, count) : null
  const live = s.source === "live"
  const m = s.metrics ?? {}
  const sample = s.source === "example"
  const trace = s.trace
  const kvBytes = trace?.trial.kvBytes[emitted - 1] ?? 0
  const kernel = profile ?? (sample ? (current === "prefill" ? prefill : current === "decode" ? decode : null) : null)
  const sizing = useKvSizing(s, emitted)
  const { estimate } = sizing
  const adjusted = Object.keys(sizing.draft).length > 0

  function seek(n: number) {
    setPlaying(false)
    setStep(n)
    if (!(trace && (id === "layers" || id === "kv") && n >= 3 && n <= count + 2)) choose(phase(n, count))
  }
  function select(next: NodeId) {
    setPlaying(false)
    choose(next)
    if (count) {
      if (next === "input") setStep(0)
      if (next === "queue") setStep(1)
      if (next === "prefill") setStep(trace ? 3 : 2)
      if (next === "layers" && trace && step < 3) setStep(3)
      if (next === "decode") setStep(Math.min(count + 2, Math.max(4, step)))
      if (next === "stream") setStep(count + 3)
    }
    // When the inspector is stacked below the diagram, expose the result of a
    // deliberate selection. Playback never moves focus or scroll position.
    const details = shell.current?.querySelector<HTMLElement>(".flow-details")
    if (details && getComputedStyle(details).borderInlineStartWidth === "0px") {
      details.focus({ preventScroll: true })
      details.scrollIntoView({ block: "start" })
    }
  }
  useEffect(() => {
    if (!playing) return
    const next = Math.min(count + 3, step + (step < 4 ? 1 : Math.max(1, Math.ceil(count / 80))))
    const timer = window.setTimeout(() => {
      setStep(next)
      choose(phase(next, count))
      if (next >= count + 3) setPlaying(false)
    }, step <= 3 ? 780 : 145)
    return () => clearTimeout(timer)
  }, [count, playing, step])

  const props = (key: NodeId) => ({
    "aria-pressed": key === id, "data-node": key, onClick: () => select(key),
  })
  const nodes: Record<typeof stages[number], [string, ReactNode, string]> = {
    input: ["Tokenize", <TextCursorInput />, live ? fmt(m.inputTokensPerSecond, " tok/s") : fmt(s.inputTokens, " tok")],
    queue: trace ? ["Transfer", <ListOrdered />, fmt(trace.trial.transferMs, " ms")] : ["Schedule", <ListOrdered />, live ? m.queueP95Ms != null ? fmt(m.queueP95Ms, " ms P95") :
      m.queueMeanMs != null ? fmt(m.queueMeanMs, " ms avg") : fmt(m.waiting, " waiting") : fmt(s.queueMs, " ms")],
    prefill: ["Prefill", <Layers />, live ? fmt(m.prefillP95Ms, " ms P95") : fmt(s.prefillMs, " ms")],
    decode: ["Decode", <Repeat2 />, live ? fmt(m.decodeP95Ms, " ms P95") : fmt(s.decodeMs, " ms")],
    stream: [trace || s.config.Streaming === false ? "Output" : "Stream", <Waves />, live ? fmt(m.outputTokensPerSecond, " tok/s") : fmt(s.outputTokens, " tok")],
  }
  const counters = kernel?.counters
  const gpu = s.gpu
  const values: Record<typeof hardware[number], [string, number | null | undefined, string]> = {
    dram: ["Device memory", kernel ? kernel.dram : gpu?.dramActive, kernel ? "of peak" : "active"],
    l2: ["L2 cache", counters?.memory.L2.hit, "hit"],
    l1: ["L1 / TEX", counters?.memory["L1/TEX"].hit, "hit"],
    sm: ["SM & Tensor", kernel ? kernel.sm : gpu?.smActive, kernel ? "SM peak" : "active"],
  }
  const spec = gpu?.architecture?.profile
  const limits = trace?.report.device
  const fallback = {
    dram: trace ? size(trace.trial.peakBytes) + " peak" : fmt(gpu?.usedMemoryMiB != null ? gpu.usedMemoryMiB / 1024 : null, " GiB used"),
    l2: limits ? size(limits.l2Bytes) + " capacity" : fmt(spec?.l2MB, " MB capacity"),
    l1: limits ? size(limits.sharedBytesPerSM) + " shared / SM" : fmt(spec?.sharedKB, " KB shared / SM"),
    sm: trace ? fmt(trace.report.sms, " SMs") : fmt(gpu?.utilization, "% GPU busy"),
  }
  return <div ref={shell} className="flow-shell tabular-nums">
    <div className="flow-board min-w-0">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2">
          <strong className="font-semibold">{s.label}</strong>
          <span className="text-xs text-muted-foreground">{s.scope}</span>
        </div>
        <button title="View configuration" className="flow-config focus-ring" {...props("engine")}><SlidersHorizontal className="size-3.5" />
          {[s.framework, s.model].filter(Boolean).join(" · ") || "Configuration"}<ChevronRight className="size-3.5" />
        </button>
        <FlowAgent origin={origin} sourceId={s.benchmarkId} pause={() => { setPlaying(false); monitor?.pin() }}
          snapshot={() => flowEvidence(s, id, emitted, profile, layerIndex)} locate={row => {
            if (row.node) select(row.node)
            if (row.token && trace) {
              if (row.node === "layers" && typeof row.metrics.layer === "number") selectLayer(row.metrics.layer - 1)
              setStep(row.token + 2)
              choose(row.node ?? (row.token === 1 ? "prefill" : "decode"))
            }
          }} />
      </div>
      <Timing s={s} select={select} />
      {trace && <PassBars trace={trace} emitted={emitted} seek={seek} />}
      <div className="flow-system" role="group" aria-label="Inference pipeline">
        <div className="flow-stages">
          {stages.map(key => {
            const [title, icon, reading] = nodes[key]
            return <div className="flow-part" key={key}>
              <button className="flow-node focus-ring" {...props(key)} data-current={current === key}>
                {icon}<strong>{title}</strong><span>{reading}</span>
              </button>
              {key !== "stream" && <ArrowRight className="flow-edge" aria-hidden />}
            </div>
          })}
        </div>
        <div className="flow-bridges" aria-hidden>
          <svg viewBox="0 0 1000 32" preserveAspectRatio="none">
            <path d="M500 0V7Q500 16 491 16H259Q250 16 250 25V32 M700 0V7Q700 16 709 16H741Q750 16 750 25V32 M500 0V7Q500 16 509 16H700" />
          </svg>
        </div>
        <div className="flow-runtime">
          <button className="flow-node focus-ring" {...props("kv")}>
            <strong>KV cache <span>{m.kvCachePct != null && percent(m.kvCachePct) + " used"}</span></strong>
            <Blocks fill={trace ? trace.trial.cache ? kvBytes * 100 / trace.trial.kvBytes[count - 1] : 0 : m.kvCachePct} />
            <span>{trace ? trace.trial.cache ? size(kvBytes) + " / " + size(trace.trial.kvBytes[count - 1]) + " final" : "Off · recompute context"
              : estimate ? (adjusted ? "What if · " : "Est. ") + fmt(estimate.blocks) + " blocks · " + size(estimate.payload)
              : m.prefixCacheHitPct != null ? percent(m.prefixCacheHitPct) + " prefix hit" : "Block allocation"}</span>
          </button>
          <button className="flow-node focus-ring" {...props("layers")}>
            <strong>Decoder layers <span>{trace ? "× " + trace.report.layers : s.layout && "× " + s.layout.layers}</span></strong>
            <span className="flow-ops">QKV <ArrowRight /> Attention <ArrowRight /> MLP</span>
            <span>{[s.config.dtype, s.config.tensorParallel && "TP " + s.config.tensorParallel, s.config.pipelineParallel && "PP " + s.config.pipelineParallel].filter(Boolean).join(" · ") || "Projection & residuals"}</span>
          </button>
        </div>
        <div className="flow-links" aria-hidden>{!profile && <><ArrowUpDown /><ArrowDown /></>}</div>
        <div className="flow-gpu">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-x-2 gap-y-0.5">
            <strong className="flex min-w-0 items-center gap-1.5"><Cpu className="size-4 shrink-0" />
              {profile ? "Independent GPU profile" : trace ? trace.report.gpu + " · CUDA " + trace.report.cuda : gpu?.name || (sample ? "CUDA · simulated" : "CUDA reference path")}</strong>
            <span className="min-w-0 truncate text-xs text-muted-foreground" title={kernel?.name}>
              {kernel ? kernel.name : trace ? "CUDA events · No kernel counters" : gpu ? "Device sample" : "No kernel counters"}
            </span>
          </div>
          <div className="flow-hardware">
            {hardware.map((key, i) => {
              const [title, value, unit] = values[key]
              return <div key={key} className="flow-part">
                <button className="flow-node focus-ring" {...props(key)}>
                  <strong>{title}</strong>
                  <Chip id={key} value={value} />
                  <span>{value != null ? percent(value) + " " + unit : kernel ? "—" : fallback[key]}</span>
                </button>
                {i !== 3 && <ArrowLeftRight className="flow-edge" aria-hidden />}
              </div>
            })}
          </div>
        </div>
      </div>
      {count > 0 && <Replay step={step} s={s} playing={playing} seek={seek}
        play={() => {
          if (!playing) {
            const start = step >= count + 2 ? 0 : step
            setStep(start)
            choose(phase(start, count))
          }
          setPlaying(!playing)
        }} />}
      <div className="flex flex-wrap items-center gap-2 border-t pt-3">
        <button className="flow-observation min-w-0 flex-1 basis-72 focus-ring" onClick={() => select(finding.id)}>
          <Gauge className="size-4 shrink-0" /><span><strong>{finding.title}</strong> {finding.test}</span><ChevronRight className="ml-auto size-4 shrink-0" />
        </button>
        {s.benchmarkId && <PlanWithTeam intent={{ area: "inference", sourceId: s.benchmarkId,
          goal: s.label + " · " + s.scope + ". " + finding.title + ". " + finding.test +
            " Verify on the same cases and report changes in latency, throughput and answer quality." }} />}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-1 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1.5"><CircuitBoard className="size-3.5" />Select a stage to inspect it. Paths are schematic.</span>
        <span>— Unreported</span>
      </div>
    </div>
    <FlowDetails s={s} id={id} kernel={kernel} simulated={sample && !profile} sizing={sizing} pause={() => setPlaying(false)} configure={() => select("engine")}
      selection={{ choice: layerIndex, choose: selectLayer }}
      back={() => {
        const node = shell.current?.querySelector<HTMLButtonElement>('[data-node][aria-pressed="true"]')
        node?.focus({ preventScroll: true })
        node?.scrollIntoView({ block: "center" })
      }} />
  </div>
}
