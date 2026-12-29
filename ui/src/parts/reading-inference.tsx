import { useState } from "react"
import { ArrowRight } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { count } from "@/lib/words"
import type { Plan } from "@/parts/optimization-setup"
import { readingActions, type ReadingLaneProps } from "@/parts/reading-source"
import { MissingBaseline, ReadingAnalysis } from "@/parts/reading-analysis"
import { ReadingSuggestion, useReadingPlan } from "@/parts/reading-advisor"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Baseline = {
  id: string; model: string; endpoint: string; createdAt: string; version: string | null
  cases: number; original: number; levels: number[]
}
type Preview = {
  stamp: string; requests: number; maxOutputTokens: number; outputLimit: number; temperature: number
  repeats: number; timeout: number; warmup: number; optimization: Plan
}
type Draft = { id: string; result?: string | null }
const small = "text-xs leading-5 text-muted-foreground"
const select = "h-control-md min-w-0 w-full truncate rounded-md border border-input bg-field-surface px-2 font-normal focus-ring"

function suggestedLoad(base: Baseline) {
  const higher = base.levels.filter(n => n > base.original)
  return higher.find(n => n >= base.original * 2) ?? higher.at(-1) ?? Math.floor(base.original / 2)
}

export function ReadingInference({ project, excerpt, preset, initialBaseline, close, setBusy, onSaved }: ReadingLaneProps) {
  const windows = useNativeWindows()
  const options = useCall<Baseline[]>(windows ? null : "reading_inference_options", { project })
  const [selected, choose] = useState(initialBaseline)
  const [level, change] = useState<number>()
  const [draft, saved] = useState<Draft>()
  const action = useAction()
  const base = selected ? options.data?.find(row => row.id === selected) : options.data?.find(row => preset == null || row.levels.includes(preset)) ?? options.data?.[0]
  const local = useReadingPlan(project, "inference", base?.id, excerpt)
  const concurrency = preset ?? (base && (level && base.levels.includes(level) ? level : local.data?.value ?? suggestedLoad(base)))
  const conflict = preset != null && base && !base.levels.includes(preset)
  const args = { project, baseline: base?.id, concurrency, excerpt }
  const preview = useCall<Preview>(base && !conflict && !draft && !local.loading ? "preview_reading_inference" : null, args)
  const plan = preview.data
  const problem = options.problem ?? preview.problem ?? action.problem
  function save() {
    if (!plan || problem || action.going) return
    setBusy(true)
    void action.run(async () => {
      saved(await call<Draft>("save_reading_inference", { ...args, stamp: plan.stamp, approved: true }))
      onSaved()
    }).finally(() => setBusy(false))
  }

  if (draft) return <div role="status" className="grid gap-2">
    <p>{draft.result ? "This test already has a benchmark." : "Draft saved. Review the prompts before sending any requests."}</p>
    <Button asChild className="justify-self-start">
      <a href={at("benchmark", draft.result ?? draft.id)} onClick={close}>{draft.result ? "View benchmark" : "Review requests"}<ArrowRight /></a>
    </Button>
  </div>
  if (windows) return <p className={small}>Use WSL 2 to run a benchmark on Windows.</p>
  if (options.problem) return <ProblemNote problem={options.problem}><Button variant="outline" size="sm" onClick={options.reload}>Refresh</Button></ProblemNote>
  if (!options.data) return <p role="status" className={small}>Checking benchmark workloads…</p>
  if (!base && options.data.length) return <MissingBaseline
    rows={options.data.map(t => ({ key: t.id, label: t.model + " · " + new Date(t.createdAt).toLocaleString("en") }))} choose={key => { choose(key); change(undefined); action.clear() }} />
  if (!base) return <div className="grid gap-2">
    <p>Finish a benchmark with at least two cases in this project. Its baseline endpoint and workload must still be available.</p>
    <Button asChild variant="outline" className="justify-self-start">
      <a href={at("benchmark")} onClick={close}>Set up benchmark<ArrowRight /></a>
    </Button>
  </div>
  return <section aria-label="Concurrency experiment" className="grid min-w-0 gap-3">
    <fieldset disabled={action.going} className="grid min-w-0 gap-3 font-medium sm:grid-cols-[minmax(0,1fr)_9rem]">
      <label className="grid min-w-0 gap-1.5">Baseline benchmark
        <select className={select} value={base.id} onChange={e => { choose(e.target.value); change(undefined); action.clear() }}>
          {options.data.map(row => <option key={row.id} value={row.id}>
            {row.version ?? "Refund example"} · {row.model} · {new Date(row.createdAt).toLocaleString("en")}
          </option>)}
        </select>
      </label>
      <label className="grid min-w-0 gap-1.5">New concurrency
        <select aria-label="New concurrency" disabled={preset != null} className={select} value={concurrency} onChange={e => { change(Number(e.target.value)); action.clear() }}>
          {conflict && <option value={preset}>{preset}</option>}
          {base.levels.map(n => <option key={n} value={n}>{n}</option>)}
        </select>
      </label>
    </fieldset>
    <ReadingSuggestion project={project} lane="inference" baseline={base.id} excerpt={excerpt} local={local}
      current={concurrency} apply={n => { change(n); action.clear() }} />
    {local.data?.reviewBaseline && <div className="flex flex-wrap gap-2">
      <Button asChild size="xs" variant="outline"><a href={at("benchmark", base.id)} onClick={close}>Inspect answers</a></Button>
      <Button asChild size="xs" variant="link"><a href={at("benchmark", "copy", base.id)} onClick={close}>Edit baseline settings</a></Button>
    </div>}
    <div aria-live="polite" className="grid min-w-0 gap-1 border-y py-3 text-xm">
      <h3 className="font-medium tabular-nums">Concurrent requests · {base.original} → {concurrency}</h3>
      {plan && <>
        <p className={small + " [overflow-wrap:anywhere]"}>Fixed · {base.endpoint} · {base.model} · {count(base.cases, "case")} · {plan.repeats}× per case · {count(plan.warmup, "warmup")} · {plan.timeout} s timeout · {plan.outputLimit} tokens · Temperature {plan.temperature}</p>
        <p>Replay the same prompts at both loads. Compare throughput, p95 latency and passes.</p>
        <p className={small}>{count(plan.requests, "request")} · Up to {count(plan.maxOutputTokens, "output token")}
          {plan.optimization.stream && " · Streaming"}{plan.optimization.gpu && " · GPU sampling"}</p>
      </>}
      {conflict && <p className="text-xs text-warning">Choose a benchmark with at least {preset} cases and a different baseline concurrency.</p>}
      {!conflict && !plan && !problem && <p className={small}>Checking the baseline and passage…</p>}
    </div>
    <ReadingAnalysis project={project} lane="inference" baseline={base.id} value={concurrency} enabled={!!plan} busy={action.going} close={close} />
    <ProblemNote problem={problem} />
    <div className={readingActions}>
      <p className={small + " mr-auto"}>Saves a local draft. Requests require separate approval.</p>
      {problem && <Button variant="ghost" size="sm" onClick={() => {
        options.reload(); preview.reload(); action.clear()
      }}>Refresh</Button>}
      <Button disabled={!plan || !!problem} loading={action.going} onClick={save}>Save benchmark draft</Button>
    </div>
  </section>
}
