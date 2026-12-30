import { useEffect, useMemo, useReducer, useState, type KeyboardEvent } from "react"
import { ChevronLeft, ChevronRight, RotateCcw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { fmt } from "@/lib/inference-flow"
import { kernelEvidence } from "@/lib/inference-agent-evidence"
import {
  indexKernels, kernelByteLimit, parseKernelCapture, type KernelCapture, type KernelLaunch, type KernelStats,
} from "@/lib/inference-kernels"
import recording from "@/lib/modal-t4-kernels.json.gz?url&inline"
import { LocalReport } from "./inference-flow-import"
import { FlowAgent } from "./inference-flow-agent"
import { Launches, time } from "./inference-kernel-launches"
import { Operations } from "./inference-kernel-operations"
import "@/styles/inference-kernels.css"

// Ship the recording only in the lazy explorer chunk. Decode once, offline.
let sample: Promise<KernelCapture> | undefined
async function unpack() {
  const bytes = Uint8Array.from(atob(recording.slice(recording.indexOf(",") + 1)), c => c.charCodeAt(0))
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
  return parseKernelCapture(await new Response(stream).json())
}

function read(text: string) {
  let data
  try { data = JSON.parse(text) }
  catch { throw new Error("Choose a kernel JSON file from modal_kernels.py.") }
  const capture = parseKernelCapture(data)
  return { size: 1, note: "Imported · Local only", option: () => "", pick: () => capture }
}

type Focus = { initialToken?: number; initialLayer?: number }
export default function KernelExplorer(focus: Focus) {
  const [attempt, reset] = useState(0)
  return <Source key={attempt} focus={focus} restore={() => reset(attempt + 1)} />
}

function Source({ focus, restore }: { focus: Focus; restore: () => void }) {
  // A replacement file needs fresh selections even if React batches both updates.
  const [{ local, generation }, setLocal] = useReducer(
    (state: { generation: number; local?: KernelCapture | null }, local: KernelCapture | null) =>
      ({ local, generation: state.generation + 1 }), { generation: 0 })
  const [example, setExample] = useState<KernelCapture | null>()
  useEffect(() => {
    let current = true
    sample ??= unpack()
    sample.then(data => { if (current) setExample(data) }, () => { if (current) setExample(null) })
    return () => { current = false }
  }, [])
  const capture = local === undefined ? example : local
  return <>
    {focus.initialToken == null && <div className="flex min-w-0 flex-wrap items-center gap-2">
      <LocalReport name="kernel JSON" label="" accept=".json" limit={kernelByteLimit}
        hint="Kineto · modal_kernels.py · Local only · 16 MiB max" parse={read} onChange={setLocal} />
      {local === null && <Button variant="outline" size="xs" onClick={restore}>
        <RotateCcw />Show T4 recording</Button>}
    </div>}
    {capture ? <Explorer key={generation} capture={capture} recorded={!local} {...focus} />
      : local === undefined && (example === null
        ? <p role="alert">Couldn’t unpack the recording. Open a local kernel JSON in CUDA kernels.</p>
        : <p role="status">Reading kernel events…</p>)}
  </>
}

const keys = (map: Map<number, KernelStats>) => Array.from(map.keys()).sort((a, b) => a - b)
function Breakdown({ title, data, selected, select }: {
  title: "Token" | "Layer"; data: Map<number, KernelStats>; selected: number; select: (n: number) => void
}) {
  const ids = useMemo(() => keys(data), [data])
  const peak = Math.max(1, ...ids.map(i => data.get(i)!.totalNs))
  const index = ids.indexOf(selected)
  const start = Math.max(0, Math.min(ids.length - 40, index - 20))
  const label = (n: number) => n ? title + " " + n : "Outside blocks"
  const stats = data.get(selected)!
  function navigate(event: KeyboardEvent<HTMLButtonElement>) {
    const next = event.key === "ArrowLeft" ? index - 1 : event.key === "ArrowRight" ? index + 1 :
      event.key === "Home" ? 0 : event.key === "End" ? ids.length - 1 : -1
    if (next < 0 || next >= ids.length) return
    event.preventDefault()
    const chart = event.currentTarget.parentElement
    select(ids[next])
    requestAnimationFrame(() => chart?.querySelector<HTMLButtonElement>('[aria-pressed="true"]')?.focus())
  }
  return <div className="grid min-w-0 gap-1.5">
    <div className="flex flex-wrap items-center gap-x-1">
      <strong>{label(selected)}{title === "Token" && (selected === 1 ? " · Prefill" : " · Decode")}</strong>
      <Button variant="ghost" size="icon-xs" aria-label={"Previous kernel " + title.toLowerCase()} disabled={!index}
        onClick={() => select(ids[index - 1])}><ChevronLeft /></Button>
      <Button variant="ghost" size="icon-xs" aria-label={"Next kernel " + title.toLowerCase()} disabled={index === ids.length - 1}
        onClick={() => select(ids[index + 1])}><ChevronRight /></Button>
      <span className="ml-auto text-muted-foreground">{fmt(stats.launches.length)} launches · {time(stats.totalNs)}</span>
    </div>
    <div className="flow-bars h-12" role="group" aria-label={title + " kernel durations"}>
      {ids.slice(start, start + 40).map(n => {
        const ns = data.get(n)!.totalNs
        return <button className="focus-ring" key={n} aria-label={label(n)} aria-pressed={selected === n}
          title={label(n) + " · " + time(ns)} tabIndex={selected === n ? 0 : -1} onKeyDown={navigate} onClick={() => select(n)}>
          <span style={{ height: ns * 100 / peak + "%", background: title === "Layer" ? n ? "var(--flow-fill)" : "var(--muted-foreground)" :
            n === 1 ? "var(--flow-fill)" : "var(--flow-tail)" }} />
        </button>
      })}
    </div>
    <div className="flex justify-between text-muted-foreground">
      <span>{label(ids[start])}</span>
      {ids.length > 1 && <span>{label(ids[Math.min(ids.length - 1, start + 39)])}</span>}
    </div>
  </div>
}

function Explorer({ capture: c, recorded, initialToken, initialLayer }: Focus & { capture: KernelCapture; recorded: boolean }) {
  const { steps } = useMemo(() => indexKernels(c), [c])
  const [token, setToken] = useState(() => initialToken ?? (recorded ? 12 : keys(steps)[0]))
  const step = steps.get(token)!
  const [choice, setChoice] = useState(() => initialLayer ?? (recorded ? 9 : undefined))
  const [target, aim] = useState<{ id: number; row?: KernelLaunch }>({ id: 0 })
  const layer = choice != null && step.layers.has(choice) ? choice : keys(step.layers).find(n => n > 0) ?? 0
  const stats = step.layers.get(layer)!
  const selected = target.row ?? stats.launches.reduce((a, b) => a[7] >= b[7] ? a : b)
  function inspect(row: KernelLaunch) {
    setToken(row[0])
    setChoice(row[1])
    aim({ id: target.id + 1, row })
  }
  return <section className="kernel-explorer grid min-w-0 grid-cols-1 gap-3 text-xs tabular-nums" aria-label="Kernel explorer">
    <header className="flex flex-wrap items-center justify-between gap-2 border-y py-3">
      <div className="grid min-w-0 gap-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <strong className="text-sm">{c.model}</strong>
          <span>{recorded && "Modal · "}{c.gpu} · {fmt(c.inputTokens)} in → {fmt(c.outputTokens)} out · KV {c.cache ? "on" : "off"}</span>
        </div>
        <details className="text-muted-foreground">
          <summary className="cursor-pointer focus-ring">{c.project} {c.framework} · PyTorch {c.torch} · CUDA {c.cuda}</summary>
          <p className="pt-1">{c.attention} · {c.layers} layers · Revision {c.revision}</p>
        </details>
      </div>
      <div className="grid gap-1">
        <strong>{fmt(c.launches.length)} mapped launches · {fmt(c.unmapped)} unmapped</strong>
        {c.sameTokens ? <span className="text-success">All {fmt(c.outputTokens)} output IDs matched the reference</span>
          : <span role="status" className="text-destructive">Output differs from the reference</span>}
      </div>
      <FlowAgent origin={c} snapshot={() => kernelEvidence(c, selected, recorded)}
        locate={row => { if (row.launch) inspect(row.launch) }} />
    </header>
    <div className="kernel-breakdowns">
      <Breakdown title="Token" data={steps} selected={token} select={n => { setToken(n); aim({ id: 0 }) }} />
      <Breakdown title="Layer" data={step.layers} selected={layer} select={n => { setChoice(n); aim({ id: 0 }) }} />
    </div>
    <Operations capture={c} inspect={inspect} />
    <Launches key={token + "/" + layer + "/" + target.id} capture={c} stats={stats} selected={selected}
      focusOnMount={target.id > 0} choose={row => aim({ ...target, row })} />
    <p className="border-t pt-2 text-muted-foreground">Bars sum GPU kernel durations, including overlaps. Profiling adds overhead.
      Use GPU trace for request latency. Kineto estimates occupancy. Cache hit rates and achieved bandwidth require hardware counters.</p>
  </section>
}
