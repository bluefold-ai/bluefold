import { useEffect, useState } from "react"
import { Activity, ArrowLeftRight, Check, FlaskConical, Gauge, Pause, Play, RotateCcw, Timer } from "lucide-react"
import { call, type Problem } from "@/api"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import type { SweepExample } from "./optimization-results"
import { ProblemNote } from "./state"
import "./inference-walkthrough.css"

type Reply = { elapsedMs: number; ttftMs: number; response: string; status: string }
type Pair = { name: string; prompt: string; expected: string; before: Reply; after: Reply }
type Level = SweepExample["optimization"]["levels"][number]
const steps = [
  { title: "Compare serving speeds", icon: Gauge, duration: 4000 },
  { title: "Check answer changes", icon: ArrowLeftRight, duration: 4600 },
  { title: "Trace slow requests", icon: Timer, duration: 4700 },
  { title: "Test an intermediate load", icon: FlaskConical, duration: 3600 },
  { title: "Verify the result", icon: Check, duration: 5500 },
]
const rate = (n?: number | null) => n == null ? "—" : n.toFixed(2)

function Speed({ levels }: { levels: Level[] }) {
  const peak = Math.max(...levels.flatMap(({ summary }) => [summary.before.requestsPerSecond!, summary.after.requestsPerSecond!]))
  const x = (level: number) => 100 * (level - 1) / 3
  const y = (n: number) => 100 - 100 * n / (Math.ceil(peak / 5) * 5)
  return <div className="walk-plot" aria-label="Simulated requests per second by concurrency">
    {[0, 1, 2, 3, 4, 5].map(i => <div key={i} className="walk-grid" style={{ bottom: i * 20 + "%" }}>
      <span>{Math.ceil(peak / 5) * i}</span>
    </div>)}
    {(["before", "after"] as const).map(side => {
      const points = levels.map(row => [x(row.level), y(row.summary[side].requestsPerSecond!)])
      const d = points.map(([a, b], i) => (i ? "L" : "M") + a + " " + b).join(" ")
      return <div key={side} className={side === "before" ? "text-success" : "text-chart-4"}>
        <svg aria-hidden viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible">
          <defs><linearGradient id={"walk-" + side} x2="0" y2="1">
            <stop stopColor="currentColor" stopOpacity=".17" /><stop offset="1" stopColor="currentColor" stopOpacity="0" />
          </linearGradient></defs>
          <path d={d + " L100 100 L0 100 Z"} fill={"url(#walk-" + side + ")"} />
          <path d={d} stroke="currentColor" fill="none" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        </svg>
        {points.map(([a, b], i) => <div className="walk-mark" key={i} style={{ left: a + "%", top: b + "%" }}>
          <b>{rate(levels[i].summary[side].requestsPerSecond)}</b>
        </div>)}
      </div>
    })}
    {levels.map(row => <span key={row.level} className="absolute top-full mt-2 -translate-x-1/2 text-muted-foreground"
      style={{ left: x(row.level) + "%" }}>{row.level}</span>)}
  </div>
}

function Requests({ pairs, limit }: { pairs: Pair[]; limit: number }) {
  const scale = Math.max(limit, ...pairs.map(p => p.before.elapsedMs)) * 1.08
  return <div className="mt-5 grid gap-3 font-mono text-xs tabular-nums">
    {pairs.map(({ name, before: { elapsedMs, ttftMs } }, i) => <div key={name} className="flex items-center gap-3">
      <span>{name}</span>
      <div className="relative h-3 flex-1 rounded-sm bg-muted">
        <div className={cn("walk-bar flex h-full overflow-hidden rounded-sm", elapsedMs > limit ? "bg-warning" : "bg-chart-4")}
          style={{ animationDelay: i * 100 + "ms", width: elapsedMs / scale * 100 + "%" }}>
          <div className="ml-auto bg-background/45" style={{ width: (1 - ttftMs / elapsedMs) * 100 + "%" }} />
        </div>
        <div className="absolute -inset-y-2 border-l border-dashed border-foreground" style={{ left: limit / scale * 100 + "%" }} />
      </div>
      <span className={elapsedMs > limit ? "text-warning" : undefined}>{elapsedMs} ms</span>
    </div>)}
  </div>
}

function Comparison({ levels, highlight }: { levels: Level[]; highlight: number }) {
  return <table className="mt-5 w-full text-right text-sm tabular-nums">
    <thead><tr className="text-muted-foreground [&>th]:pb-2 [&>th]:font-normal">
      <th className="text-left">Load</th><th>P95</th><th>On time</th><th>Goodput/s</th>
    </tr></thead>
    <tbody>{levels.map(({ level, summary: { before: r } }, i) => <tr key={level} style={{ animationDelay: i * 180 + "ms" }}
      className={cn("h-11 border-t", highlight === level && "font-medium text-success")}>
      <th className="text-left font-medium">{level}{highlight === level && <Check className="ml-1 inline size-3.5" aria-label="Selected" />}</th>
      <td>{r.p95Ms} ms</td><td>{r.inBudgetPasses}/{r.count}</td><td>{rate(r.goodputPerSecond)}</td>
    </tr>)}</tbody>
  </table>
}

// Only the built-in, offline refund workload. This uses the desktop ranker and
// paired replies. The playback timer controls reading time, never measured time.
export function InferenceWalkthrough({ sample, close }: { sample: SweepExample; close: () => void }) {
  const [stage, setStage] = useState(0)
  const [paused, setPaused] = useState(false)
  const [pairs, setPairs] = useState<Pair[]>()
  const [refined, setRefined] = useState<SweepExample>()
  const [problem, setProblem] = useState<Problem>()
  const { levels, refinement: probe, settings } = sample.optimization
  const high = levels.at(-1)!
  const limit = settings.maxP95Ms!
  const ready = stage === 0 || (stage < 3 ? !!pairs : !!refined)
  const last = stage === steps.length - 1

  useEffect(() => {
    let active = true
    const fail = (error: Problem) => { if (active) setProblem(error) }
    if (stage === 1 && !pairs) {
      Promise.all(sample.names.map((_, i) => call<Pair>("benchmark_example", { level: high.level, case: i })))
        .then(rows => { if (active) setPairs(rows) }, fail)
    }
    if (stage === 3 && !refined) {
      call<SweepExample>("benchmark_example", { limits: { goal: "goodput" }, refine: true })
        .then(result => { if (active) setRefined(result) }, fail)
    }
    return () => { active = false }
  }, [stage, high.level, sample.names, pairs, refined])

  useEffect(() => {
    if (paused || last || !ready || problem) return
    const t = setTimeout(() => setStage(stage + 1), steps[stage].duration)
    return () => clearTimeout(t)
  }, [stage, paused, ready, last, problem])

  const lost = pairs?.find(pair => pair.before.status === "passed" && pair.after.status === "failed")
  const late = pairs?.filter(pair => pair.before.elapsedMs > limit) ?? []
  const previous = levels.find(r => r.level === probe?.lower)?.summary.before
  const winner = refined?.optimization.recommendation
  const selected = winner && refined?.optimization.levels.find(r => r.level === winner.level)?.summary[winner.side]
  const gain = selected?.goodputPerSecond && previous?.goodputPerSecond ?
    (100 * (selected.goodputPerSecond / previous.goodputPerSecond - 1)).toFixed(1) : null
  const baseline = high.summary.before, candidate = high.summary.after
  const outcomes = [
    "INT4 · " + rate(candidate.requestsPerSecond) + " requests/s",
    lost && lost.name + " · " + lost.before.response + " → " + lost.after.response,
    late.length + " over " + limit + " ms",
    probe && "Concurrency " + probe.level,
  ]
  const captions = [
    "INT4 serves " + rate(candidate.requestsPerSecond) + " requests/s at load " + high.level + ". Check every answer before switching.",
    lost && "INT4 changes " + lost.name + " from “" + lost.before.response + "” to “" + lost.after.response + "”. Keep BF16.",
    late.map(pair => pair.name).join(" and ") + " finish late. Almost all of the delay comes before the first token.",
    probe && "Test " + probe.level + " concurrent requests between the last passing load and the first one over budget.",
    selected && gain && "Goodput rose " + gain + "% over load " + probe?.lower + ". Validate on representative traffic before deploying.",
  ]
  return <section className="walkthrough" aria-label="Inference investigation">
    <div className="walk-trace">
      <p className="walk-question">Can we handle more requests under {limit} ms without losing a correct answer?</p>
      <h2 className="flex items-center gap-2 text-sm font-medium"><Activity aria-hidden className="size-4 text-action-ink" />Loopomi</h2>
      <ol aria-label="Investigation progress">
        {steps.map(({ title, icon: Icon }, i) => <li key={title} aria-current={i === stage ? "step" : undefined}
          className={cn("flex items-center gap-2.5", i > stage && "text-muted-foreground", i === stage && "font-medium")}>
          {i < stage ? <Check aria-hidden className="size-4 text-success" /> : <Icon aria-hidden className={cn("size-4", i === stage && "text-action-ink")} />}
          {title}
          {i < stage && <span className="ml-auto text-right text-xs text-muted-foreground">{outcomes[i]}</span>}
        </li>)}
      </ol>
      <p key={stage} className="walk-message" role="status">{ready ? captions[stage] : "Reading the simulated run…"}</p>
      <div className="mt-auto flex flex-wrap items-center gap-2">
        {!last && <Button size="sm" variant="ghost" onClick={() => setPaused(!paused)}>
          {paused ? <><Play />Resume</> : <><Pause />Pause</>}</Button>}
        {last && <Button size="sm" variant="ghost" onClick={() => { setStage(0); setPaused(false) }}><RotateCcw />Replay</Button>}
        <Button size="sm" variant="outline" onClick={close}>Back to results</Button>
      </div>
    </div>
    <div className="walk-evidence">
      <ProblemNote problem={problem ?? null} />
      {ready && <div key={stage} className="walk-scene">
        {stage === 0 && <>
          <h3>Throughput by concurrency</h3>
          <p>Requests per second · {sample.names.length} cases per load</p>
          <div className="mt-6 flex gap-5 font-medium"><span className="text-success">● BF16</span><span className="text-chart-4">● INT4</span></div>
          <Speed levels={levels} />
          <div className="walk-finding">{candidate.passed}/{candidate.count} correct on INT4 vs. {baseline.passed}/{baseline.count} on BF16</div>
        </>}
        {stage === 1 && lost && <>
          <h3>{lost.name} · Answer regression</h3>
          <p>Concurrency {high.level} · Same input and grading rule</p>
          <blockquote className="my-5 border-l-2 pl-3 text-muted-foreground">{lost.prompt}</blockquote>
          {([["Expected", lost.expected], ["BF16", lost.before.response], ["INT4", lost.after.response]] as const).map(([key, answer], i) =>
            <div key={key} style={{ animationDelay: i * 380 + "ms" }} className="walk-check flex items-center justify-between border-t py-3">
              {key}<code className={answer !== lost.expected ? "text-destructive" : "text-success"}>{answer}</code>
            </div>)}
          <div className="walk-finding">A completed refund became a pending refund.</div>
        </>}
        {stage === 2 && pairs && <>
          <h3>BF16 · Request timing</h3>
          <p>Concurrency {high.level} · Dashed line at {limit} ms</p>
          <Requests pairs={pairs} limit={limit} />
          <div className="walk-finding">First token · {late.map(pair => pair.before.ttftMs + " ms").join(" and ")}</div>
        </>}
        {stage === 3 && probe && <>
          <h3>Test concurrency {probe.level}</h3>
          <p>Keep the model, prompts and latency limit fixed.</p>
          <Comparison levels={levels} highlight={probe.lower} />
          <div className="walk-finding">BF16 · {probe.lower} → {probe.level} concurrent requests<br/>Replay {sample.names.length} cases on each endpoint.</div>
        </>}
        {last && refined && winner && selected && <>
          <h3>{winner.side === "before" ? "BF16" : "INT4"} · Concurrency {winner.level}</h3>
          <p>{rate(selected.goodputPerSecond)} correct answers/s within {limit} ms</p>
          <Comparison levels={refined.optimization.levels} highlight={winner.level} />
          <div className="walk-finding">{selected.passed}/{selected.count} correct · P95 {selected.p95Ms} ms · {selected.lost.length} regressions</div>
        </>}
      </div>}
    </div>
  </section>
}
