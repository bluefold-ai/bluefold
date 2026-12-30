import { PlanWithTeam } from "@/parts/team-launch"
import { useEffect, useRef, useState, type ReactNode, type Ref } from "react"
import { ArrowLeftRight, ChevronRight, RefreshCw } from "lucide-react"
import { call, useAction, useCall, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { count, loss, number, settingNames, shortModel } from "@/lib/words"
import { ProblemNote } from "@/parts/state"
import { TrainingMethod } from "@/parts/reading-training"
import { FlowAgent } from "@/parts/inference-flow-agent"
import { EditExperiment } from "@/parts/code-launch"
import { practiceEvidence, practiceFilter, type ResponseCounts } from "@/lib/training-practice-evidence"
import type { Evidence } from "@/lib/inference-agent-evidence"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

const outcomes = {
  regressed: "Regressed", fixed: "Fixed", failing: "Still failing", retained: "Stayed correct",
  capped: "Capped", unverified: "Unverified"
}
const order = Object.keys(outcomes) as (keyof typeof outcomes)[]
const decisions = { advance: "Advance to held-out", revise: "Revise", keep_baseline: "Keep baseline" }
const recommendations = {
  incomplete: "More evidence needed", keep: "Keep the baseline",
  revise: "Keep the baseline for now", verify: "Ready for independent checks"
}
const heldOut = "The built-in held-out check compares the candidate with its own base model."
type Outcome = keyof typeof outcomes
type Setting = string | number | boolean | null
type Comparison = {
  example?: boolean; candidate: string; baseline: string | null; stamp: string; reviewId?: string; comparable: boolean
  reasons: string[]; notes: string[]; nextStep: string
  recommendation?: { action: keyof typeof recommendations; detail: string; change?: { maxSteps?: number; learningRate?: number } }
  followUp?: { setting: string; before: number; after: number; stamp: string } | null
  changes: { key: string; label: string; before: Setting; after: Setting }[]
  loss: { before: number; after: number; delta: number } | null
  responseCounts?: ResponseCounts
  practice: Record<Outcome, number> & { total: number; paired: number; before: number | null; after: number | null }
  cases: { id: string; outcome: Outcome }[]
}
type Review = { id: string; decision: keyof typeof decisions; note: string; created: string; comparison: Comparison; stale: boolean }
type Case = { question: string; right: string; before: string; after: string }
type Props = { project: string | null; runs: Run[]; candidate?: string; baseline?: string; reviewId?: string }

const route = (candidate: string, baseline?: string | null) => baseline ? ["training-compare", candidate, baseline] : ["training-compare", candidate]
const pair = ({ candidate, baseline, stamp }: Comparison) => ({ candidate, baseline, stamp })

function PracticeCase({ project, data, id }: { project: string | null; data: Comparison; id: string }) {
  const { data: row, problem } = useCall<Case>(data.example ? "training_comparison_example" : "training_comparison_case", data.example ? { id, steps: data.changes[0].after } : { project, ...pair(data), id })
  if (problem) return <ProblemNote problem={problem} />
  if (!row) return <p role="status">Checking saved answers…</p>
  return <dl className="grid min-w-0 gap-3 py-2 pl-5 sm:grid-cols-2 [&_dd]:mt-1 [&_dd]:max-h-40 [&_dd]:overflow-auto [&_dd]:whitespace-pre-wrap [&_dt]:text-xs [&_dt]:text-muted-foreground">
    <div className="sm:col-span-2"><dt>Question</dt><dd>{row.question}</dd></div>
    <div className="sm:col-span-2"><dt>Expected answer</dt><dd>{row.right}</dd></div>
    <div><dt>Baseline answer</dt><dd>{row.before || "Empty answer"}</dd></div>
    <div><dt>Candidate answer</dt><dd>{row.after || "Empty answer"}</dd></div>
  </dl>
}

function Cases({ project, data, initial }: { project: string | null; data: Comparison; initial?: Outcome | "all" }) {
  const [filter, choose] = useState<Outcome | "all">(initial ?? "all")
  const cases = useRef<HTMLElement>(null)
  useEffect(() => {
    if (initial) cases.current?.scrollIntoView({ block: "center" })
  }, [initial])
  const [open, expand] = useState<string>()
  const [shown, show] = useState(6)
  const rows = filter === "all" ? order.flatMap(key => data.cases.filter(c => c.outcome === key))
    : data.cases.filter(c => c.outcome === filter)
  function select(value: typeof filter) {
    choose(value)
    expand(undefined)
    show(6)
  }
  return <section ref={cases} aria-label="Practice cases" className="grid min-w-0 gap-2">
    <div role="group" aria-label="Filter cases" className="flex flex-wrap gap-1 tabular-nums">
      <Button variant="ghost" size="sm" aria-pressed={filter === "all"} onClick={() => select("all")}>All cases</Button>
      {order.map(key => data.practice[key] > 0 &&
        <Button key={key} variant="ghost" size="sm" aria-pressed={filter === key} onClick={() => select(key)}
          className={key === "regressed" ? "text-destructive" : undefined}>{outcomes[key]}</Button>)}
    </div>
    <ul className="min-w-0 divide-y divide-border border-y border-border">
      {rows.slice(0, shown).map(({ id, outcome }) => <li key={id}>
        <button type="button" aria-label={"Case " + id + " · " + outcomes[outcome]} aria-expanded={id === open}
          onClick={() => expand(id === open ? undefined : id)}
          className="flex w-full items-center gap-2 rounded-sm py-1.5 text-left focus-ring hover:bg-muted">
          <ChevronRight aria-hidden className={cn("size-3.5 shrink-0 text-muted-foreground", id === open && "rotate-90")} />
          <span className="min-w-0 flex-1 truncate" title={id}>{id}</span>
          <span className={cn("text-muted-foreground", outcome === "regressed" && "text-destructive", outcome === "fixed" && "text-success")}>
            {outcomes[outcome]}
          </span>
        </button>
        {id === open && <PracticeCase project={project} data={data} id={id} />}
      </li>)}
    </ul>
    {rows.length > shown && <Button variant="ghost" size="sm" className="justify-self-start" onClick={() => show(shown + 30)}>Show more cases</Button>}
  </section>
}

function setting(value: Setting) {
  if (value === null) return "—"
  if (typeof value === "boolean") return value ? "On" : "Off"
  if (typeof value === "string" && /^[a-f0-9]{40,64}$/.test(value)) {
    return <span className="font-mono text-xs" title={value}>{value.slice(0, 10)}…</span>
  }
  return value
}

function Repetition({ counts, paired, ref }: { counts: ResponseCounts; paired: number; ref: Ref<HTMLDetailsElement> }) {
  const labels = { reference: "Reference", baseline: "Baseline", candidate: "Candidate" }
  return <details ref={ref} className="text-xs tabular-nums">
    <summary className="w-fit cursor-pointer rounded-sm focus-ring">
      Most frequent answer · Candidate {counts.candidate.mostFrequent}/{paired} · Reference {counts.reference.mostFrequent}/{paired}
    </summary>
    <div className="mt-2 grid max-w-xl gap-1.5">
      {(["reference", "baseline", "candidate"] as const).map(key => {
        const { distinct, mostFrequent, blank } = counts[key]
        return <div key={key} className="grid grid-cols-[5rem_1fr_auto] items-center gap-2">
          <span>{labels[key]}</span>
          <div aria-hidden className="h-1.5 overflow-hidden rounded-sm bg-muted">
            <div className={cn("h-full", key === "candidate" ? "bg-chart-4" : "bg-muted-foreground/60")}
              style={{ width: mostFrequent / paired * 100 + "%" }} />
          </div>
          <span>{mostFrequent}/{paired} · {distinct} distinct{blank > 0 && " · " + blank + " blank"}</span>
        </div>
      })}
      <p className="text-muted-foreground">Each bar counts the most common nonempty answer in that set. The answer may differ between sets.</p>
    </div>
  </details>
}

function Results({ data, project, review, children }: { data: Comparison; project: string | null; review?: Review; children?: ReactNode }) {
  const windows = useNativeWindows()
  const p = data.practice
  const delta = data.loss?.delta
  const summary = useRef<HTMLElement>(null)
  const differences = useRef<HTMLDetailsElement>(null)
  const repetition = useRef<HTMLDetailsElement>(null)
  const [target, select] = useState<{ filter: Outcome | "all"; sequence: number }>()
  function locate(row: Evidence) {
    const detail = row.stage === "recipe" ? differences.current : "mostFrequentNonempty" in row.metrics ? repetition.current : null
    if (detail) {
      detail.open = true
      detail.scrollIntoView({ block: "center" })
      return
    }
    const filter = practiceFilter(row)
    if (filter === "all" || !data.cases.length) summary.current?.scrollIntoView({ block: "center" })
    else select(previous => ({ filter, sequence: (previous?.sequence ?? 0) + 1 }))
  }
  const results = <section ref={summary} aria-label="Practice results" className="grid min-w-0 gap-2 border-t border-border pt-4">
    <SectionHeader title="Practice results" actions={!review?.stale && <>
      {!data.example && data.baseline && <Button asChild variant="ghost" size="sm"><a href={at("runs", data.baseline)}>Open baseline</a></Button>}
      {!data.example && <Button asChild variant="outline" size="sm"><a href={at("runs", data.candidate)}>Open candidate</a></Button>}
      <FlowAgent origin={data.stamp} snapshot={() => practiceEvidence(data)} locate={locate}
        sourceId={review ? "training-review:" + review.id : data.example ? undefined : "run:" + data.candidate}
        handoff={(_, goal) => <EditExperiment label="Draft code change"
          experiment={{ workspace: "training", name: "Practice review", instruction: goal }} />} />
    </>} />
    {!review?.stale && p.regressed > 0 && p.before != null && p.after != null && p.after > p.before &&
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-l-2 border-destructive pl-3">
        <span>Higher score, but the candidate missed {p.regressed} of {p.before} cases the baseline got right.</span>
        <Button size="sm" variant="link" onClick={() => select(previous => ({
          filter: "regressed", sequence: (previous?.sequence ?? 0) + 1,
        }))}>Inspect regressions</Button>
      </div>}
    <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 tabular-nums">
      {p.paired > 0 && <span className="font-medium">Exact matches {p.before} → {p.after} of {p.paired}</span>}
      <span>{p.paired} of {p.total} paired</span>
      {data.loss && <span>Practice loss {loss(data.loss.before)} → {loss(data.loss.after)}
        {delta != null && delta !== 0 && " (" + (delta > 0 ? "+" : "−") + loss(Math.abs(delta)) + ")"}
      </span>}
    </div>
    {p.paired > 0 && <div role="img" aria-label={`Paired answers · ${p.regressed} regressed, ${p.fixed} fixed, ${p.failing} still failing, ${p.retained} stayed correct`}
      className="flex h-2 overflow-hidden rounded-sm">
      {(["regressed", "fixed", "failing", "retained"] as const).map(key =>
        p[key] > 0 && <div key={key} title={outcomes[key] + " · " + p[key]} style={{ width: p[key] / p.paired * 100 + "%" }}
          className={cn(key === "regressed" && "bg-destructive", key === "fixed" && "bg-success", key === "failing" && "bg-warning", key === "retained" && "bg-chart-4/60")} />)}
    </div>}
    {p.paired > 0 && <p className="tabular-nums">
      <span className={p.regressed ? "text-destructive" : undefined}>{count(p.regressed, "regression")}</span> · <span className={p.fixed ? "text-success" : undefined}>{p.fixed} fixed</span> · <span className={p.failing ? "text-warning" : undefined}>{p.failing} still failing</span> · {p.retained} stayed correct
    </p>}
    {(p.capped > 0 || p.unverified > 0) && <p className="text-warning">
      {[p.capped > 0 && p.capped + " capped", p.unverified > 0 && p.unverified + " unverified"].filter(Boolean).join(" · ")}
    </p>}
    {p.paired > 0 && data.responseCounts && <Repetition counts={data.responseCounts} paired={p.paired} ref={repetition} />}
    {data.changes.length > 0 && <details ref={differences}>
      <summary className="w-fit cursor-pointer rounded-sm font-medium focus-ring">{count(data.changes.length, "difference")} between runs</summary>
      <table className="mt-2 w-full table-fixed text-left tabular-nums">
        <thead className="text-xs text-muted-foreground"><tr><th>Setting</th><th>Baseline</th><th>Candidate</th></tr></thead>
        <tbody>{data.changes.map(c => <tr key={c.key} className="border-t border-border align-top [&>*]:py-1.5 [&>*]:pr-2">
          <th scope="row" className="font-normal">{c.label}</th><td>{setting(c.before)}</td><td>{setting(c.after)}</td>
        </tr>)}</tbody>
      </table>
    </details>}
    {data.reasons.map(reason => <p key={reason} className="text-warning">{reason}</p>)}
    {data.notes.map(note => <p key={note} className="text-xs text-muted-foreground">{note}</p>)}
    {!review && !data.recommendation && !data.reasons.includes(data.nextStep) && <p>{data.nextStep}</p>}
    {review && !review.stale && review.decision === "advance" && <p>{heldOut} Use fresh test questions.</p>}
    {review && !review.stale && review.decision === "revise" && !data.followUp && <p>{windows
      ? "Use WSL 2 to plan a new trial."
      : "Open the candidate and choose Plan a trial or Review trial on supported local runs. Change one setting and repeat."}</p>}
  </section>
  return <>
    {results}
    {children}
    {!review?.stale && data.cases.length > 0 && <Cases key={target?.sequence} data={data} project={project} initial={target?.filter} />}
  </>
}

function FollowUp({ project, data }: { project: string; data: Comparison }) {
  const [open, setOpen] = useState(false)
  const action = useAction()
  const trial = data.followUp
  if (!trial || !data.baseline) return null
  function draft() {
    const from = location.hash
    void action.run(async () => {
      const made = await call<{ run: string }>("draft_training_trial", {
        project, run: data.baseline, candidate: data.candidate, stamp: trial!.stamp, approved: true
      })
      if (from === location.hash) go("runs", made.run)
    })
  }
  return <>
    <Button size="sm" variant="outline" onClick={() => { action.clear(); setOpen(true) }}>Review follow-up</Button>
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Draft a follow-up from {data.baseline}</DialogTitle>
          <DialogDescription>Keep the original model, data splits, seed and all other settings. Start training separately.</DialogDescription>
        </DialogHeader>
        <p className="text-sm font-medium tabular-nums">{settingNames[trial.setting]} {number(trial.before)} → {number(trial.after)}</p>
        <p className="text-xm text-muted-foreground">Compare against {data.baseline} on all {data.practice.total} practice cases. Check the {count(data.practice.regressed, "regression")} from {data.candidate} first.</p>
        <ProblemNote problem={action.problem} />
        <Button className="justify-self-end" loading={action.going} onClick={draft}>Create draft</Button>
      </DialogContent>
    </Dialog>
  </>
}

function Recommendation({ data, project, simulate }: { data: Comparison; project?: string; simulate?: (steps: number) => void }) {
  const advice = data.recommendation
  if (!advice) return null
  const steps = advice.change?.maxSteps
  return <section aria-label="Recommendation" className="flex min-w-0 flex-wrap items-center gap-3 border-l-2 border-chart-4 pl-3">
    <div className="grid min-w-0 flex-1 basis-72 gap-1">
      <h3 className="font-medium">{recommendations[advice.action]}</h3>
      <p className="text-muted-foreground">{advice.detail}</p>
    </div>
    {simulate && <Button size="sm" variant={steps ? "default" : "outline"} onClick={() => simulate(steps ?? 60)}>
      {steps ? "Try " + steps + " steps" : "Review 60 steps"}
    </Button>}
    {project && data.followUp && <FollowUp key={data.followUp.stamp} project={project} data={data} />}
    {project && advice.change && !data.followUp && <CopyButton label="Copy follow-up plan"
      value={advice.detail + " Keep the original model, data, seed and all other settings fixed."} />}
  </section>
}

function Decision({ project, data, refresh }: { project: string; data: Comparison; refresh: () => void }) {
  const [decision, choose] = useState("")
  const [note, write] = useState("")
  const action = useAction()
  const canAdvance = data.comparable && data.practice.fixed > 0 && !data.practice.regressed
  function save() {
    const from = location.hash
    void action.run(async () => {
      const { id } = await call<{ id: string }>("record_training_review", { project, ...pair(data), decision, note })
      if (from === location.hash) go("training-review", id)
    })
  }
  if (data.reviewId) return <Button variant="outline" className="justify-self-start" asChild>
    <a href={at("training-review", data.reviewId)}>View saved review</a>
  </Button>
  if (!data.practice.paired) return null
  return <section className="grid min-w-0 gap-3">
    <SectionHeader title="Decision" description={canAdvance ? data.baseline && heldOut :
      "Advancing requires a complete comparison with at least one fix and no regressions."} />
    <RadioGroup aria-label="Decision" className="flex flex-wrap gap-x-5 gap-y-2" value={decision} onValueChange={choose} disabled={action.going}>
      {Object.entries(decisions).map(([value, label]) => {
        const blocked = value === "advance" && !canAdvance
        return <label key={value} className={cn("flex items-center gap-2", blocked ? "text-muted-foreground" : "cursor-pointer")}>
          <RadioGroupItem value={value} aria-label={label} disabled={blocked || action.going} />{label}
        </label>
      })}
    </RadioGroup>
    <Textarea aria-label="Note (optional)" maxLength={2000} placeholder="Note (optional)" className="min-h-12"
      value={note} onChange={e => write(e.target.value)} disabled={action.going} />
    <ProblemNote problem={action.problem}>
      <Button variant="outline" size="sm" onClick={() => { action.clear(); refresh() }}>Reload results</Button>
    </ProblemNote>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="text-xs text-muted-foreground">Saves this decision locally. The held-out test stays untouched.</p>
      <Button size="sm" loading={action.going} disabled={!decision} onClick={save}>Save review</Button>
    </div>
  </section>
}

function RunChoice({ label, runs, selected, choose }: { label: string; runs: Run[]; selected?: string; choose: (run: string) => void }) {
  return <div className="grid min-w-0 gap-1.5">
    <span className="text-xs text-muted-foreground">{label}</span>
    <Select value={selected || "base"} onValueChange={choose}>
      <SelectTrigger aria-label={label} className="w-full min-w-0"><SelectValue /></SelectTrigger>
      <SelectContent position="popper" className="max-w-[min(26rem,85vw)]">
        {label === "Baseline" && <SelectItem value="base">Base model</SelectItem>}
        {runs.map(run => <SelectItem key={run.run} value={run.run}>
          <span className="truncate">{run.run} · {shortModel(run.model)} · {run.method?.toUpperCase()}</span>
        </SelectItem>)}
      </SelectContent>
    </Select>
  </div>
}

function Live({ project, runs, candidate, baseline }: { project: string; runs: Run[]; candidate: string; baseline?: string }) {
  const { data, problem, reload } = useCall<Comparison>("training_comparison", { project, candidate, baseline })
  const other = runs.filter(r => r.run !== candidate)
  return <>
    <div className="grid min-w-0 items-end gap-2 sm:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]">
      <RunChoice label="Baseline" runs={other} selected={baseline} choose={run => go(...route(candidate, run === "base" ? null : run))} />
      <Button variant="ghost" size="icon-sm" className="hidden sm:inline-flex" disabled={!baseline} aria-label="Swap runs"
        onClick={() => { if (baseline) go("training-compare", baseline, candidate) }}><ArrowLeftRight /></Button>
      <RunChoice label="Candidate" runs={runs} selected={candidate} choose={run => go(...route(run, run === baseline ? candidate : baseline))} />
    </div>
    <ProblemNote problem={problem} />
    {!data && !problem && <p role="status">Checking practice answers…</p>}
    {data && <>
      {data.baseline && <TrainingMethod project={project} run={data.candidate} baseline={data.baseline} />}
      <Results key={data.stamp} data={data} project={project}>
        <Recommendation data={data} project={project} />
      </Results>
      <Decision key={data.stamp} data={data} project={project} refresh={reload} />
    </>}
    <Button size="sm" variant="ghost" className="justify-self-start" onClick={reload}>
      <RefreshCw aria-hidden />Refresh comparison
    </Button>
  </>
}

function Saved({ project, id }: { project: string; id: string }) {
  const { data, problem } = useCall<Review>("training_review", { project, id })
  if (problem) return <ProblemNote problem={problem} />
  if (!data) return <p role="status">Checking saved review…</p>
  const { comparison, stale } = data
  return <>
    <section className="grid min-w-0 gap-2">
      <SectionHeader title={decisions[data.decision]}
        description={(comparison.baseline ?? "Base model") + " → " + comparison.candidate + " · " + new Date(data.created).toLocaleString("en")}
        actions={<>
          {!stale && <PlanWithTeam intent={{ area: "training", sourceId: "training-review:" + id,
            goal: (comparison.practice.regressed ? "Recover the practice cases that regressed while retaining the fixes."
              : "Use this review to identify the next training setting to test.") +
              " Compare against the same practice examples and protect the held-out test set." }} />}
          <Button variant="outline" size="sm" asChild><a href={at(...route(comparison.candidate, comparison.baseline))}>Compare again</a></Button>
        </>} />
      {data.note && <p className="whitespace-pre-wrap">{data.note}</p>}
      {stale ? <p className="text-warning">The original evidence changed or is unavailable. These figures describe the saved review. Compare again to inspect current answers.</p>
        : <p className="text-muted-foreground">This review records a practice decision only. Held-out results are separate.</p>}
    </section>
    {comparison.baseline && <TrainingMethod project={project} run={comparison.candidate} baseline={comparison.baseline} />}
    <Results key={id} data={comparison} project={project} review={data}>
      {!stale && comparison.followUp && <Recommendation data={comparison} project={project} />}
    </Results>
  </>
}

function Walkthrough() {
  const [steps, simulate] = useState(60)
  const { data, problem } = useCall<Comparison>("training_comparison_example", { steps })
  return <>
    <PageHeader title="Receipt assistant" description={"Simulated SFT · 120 steps compared with " + steps + " steps. This example stays out of your experiments."}
      actions={<Button variant="outline" size="sm" asChild><a href={at("watch", "example", "sft")}>View training log</a></Button>} />
    <ProblemNote problem={problem} />
    {data && <>
      <Results key={data.stamp} data={data} project={null}>
        <Recommendation data={data} simulate={simulate} />
      </Results>
      <div className="grid justify-items-start gap-2 border-t border-border pt-4">
        <p>{steps === 60 ? "Open RF-030 to see why the higher score hides a payment error." :
          "RF-030 stays correct at 90 steps. Three more receipts now match the reference than at 120 steps. Use fresh examples to check whether the improvement holds."}</p>
        <Button asChild size="sm"><a href={at("runs")}>Open your runs</a></Button>
      </div>
    </>}
  </>
}

export default function TrainingComparisonPage({ project, runs, candidate, baseline, reviewId }: Props) {
  const windows = useNativeWindows()
  const options = runs.filter(r => r.origin === "made here" && r.state === "finished").reverse()
  // Keep an open review on its original candidate when a newer run finishes.
  const latest = options[0]?.run
  const [initial, remember] = useState<string | undefined>(latest)
  useEffect(() => { if (!initial && latest) remember(latest) }, [initial, latest])
  const selected = candidate ?? initial ?? latest
  const available = options.some(r => r.run === selected) && (!baseline || baseline !== selected && options.some(r => r.run === baseline))
  return <div className="mx-auto grid w-full min-w-0 max-w-workspace grid-cols-1 gap-5 pb-6 text-xm [overflow-wrap:anywhere]">
    {candidate === "example" && !reviewId ? <Walkthrough /> : <>
    <PageHeader title={reviewId ? "Training review" : "Compare runs"}
      description={reviewId ? undefined : "Compare saved practice answers against the base model or another finished run."}
      actions={<Button variant="ghost" size="sm" asChild><a href={at("experiments", "training")}>All experiments</a></Button>} />
    {!project ? <p>Open a project in <Button variant="link" asChild><a href={at("home", "training")}>Post-training</a></Button> to review runs.</p>
      : reviewId ? <Saved project={project} id={reviewId} />
      : selected && available ? <Live key={project} project={project} runs={options} candidate={selected} baseline={baseline} />
      : <section className="grid gap-3 border-t border-border pt-4">
        <SectionHeader title={options.length ? "Choose a different comparison" : "Start with a finished run"}
          description={options.length ? "This pair is unavailable. Select a finished run and a different baseline." :
            "Finish a run in Yoomi and ask the practice questions before and after training."} />
        <div className="flex flex-wrap items-center gap-2">
          {options.length > 0 && <Button variant="outline" asChild><a href={at("training-compare", options[0].run)}>Choose runs</a></Button>}
          <Button variant="outline" asChild><a href={at("runs")}>View runs</a></Button>
          <Button variant="ghost" asChild><a href={at("compare")}>Compare eval files</a></Button>
        </div>
        {windows && <p className="text-muted-foreground">Use WSL 2 to train or score models on Windows.</p>}
      </section>}
    </>}
  </div>
}
