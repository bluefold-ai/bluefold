import { Fragment, useState } from "react"
import { ExternalLink } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Field, FieldContent, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Switch } from "@/components/ui/switch"
import { at } from "@/route"
import { ProblemNote } from "@/parts/state"

type Group = { title: string; cases: string[]; nextCheck: string; source?: string; target?: string; support?: number; controls?: number }
type Trial = { correct: number; lost: string[]; accepted: boolean; rule: { source: string; target: string; kind: string; term: string; support: number } }
type Score = { total: number; correct: number; fixed: string[]; regressed: string[]; failed: string[] }
type Report = { decision: "keep_baseline" | "blocked" | "validate" | "live_check"; before: number; development: Score; validation: Score | null; history: Trial[]; stop: string }
type Result = Report | { decision: "unsupported"; reason: string }

const decisions = {
  keep_baseline: "Keep the baseline",
  blocked: "Candidate blocked",
  validate: "Test on separate inputs",
  live_check: "Ready for a live check",
}

type Timing = { meanMs: number; p95Ms: number }
type Evaluation = Score & Timing & { before: number }
type Research = {
  question: string
  methods: { id: string; title: string; url: string; hypothesis: string }[]
  stop: string
}
type ExperimentMemory = {
  saved: number; skipped: string[]; prior: number; remaining: number
  scope: "project" | "shared"; recommended: string[]; reason: string
  previous?: (Timing & {
    name: string; correct: number; total: number; fixed: number; lost: number
    validation: { after: number; total: number; regressed: number } | null
  })[]
}
type Bottleneck = {
  focus: "coverage" | "representation" | "ambiguity" | "inconclusive"
  title: string; next: string; total: number; ambiguous: number
  probes: { halfA: number; halfB: number; reference: number; alternative: number; dataWins: number; featureWins: number }
  cases: { id: string; expected: string; observed: string; signal: string; support: number; nearest: string | null }[]
}
type PairExample = { prompt: string; label: string; source?: string }
type PairStudy = {
  accepted: number; rejected: Record<string, number>; confusions: number
  examples: { left: PairExample; right: PairExample }[]
  selectedPairs: number; control: string | null; controlCorrect: number | null
  comparisons: { name: string; plain: number; paired: number }[]
  validation?: { plain: number; paired: number; total: number; regressed: string[] }
}
type ArchitectureStudy = {
  control: string
  comparisons: { name: string; correct: number; routed: number | null }[]
  review: { changed: string[]; fixed: string[]; regressed: string[] }
  validation?: {
    plain: number; candidate: number; total: number; regressed: string[]
    review?: { primaryMisses: string[]; correctable: string[] }
  }
}
type ReviewChanges = { changed?: number; unchanged?: number; abstained?: number }
type ExpertStudy = {
  control: string
  comparisons: (ReviewChanges & { name: string; correct: number; routed: number | null; fixed: number; lost: number; experts: number })[]
  pairs: {
    labels: string[]; mistakes: number; support: number[]; generated?: number; directions?: number[]
    gapPct?: number; remembered?: boolean; evidence?: { fixes: number; losses: number; reviews: number }
  }[]
  generated?: number
  matchedPairs?: number
  rememberedPairs?: number
  selected: string | null
  validation?: ReviewChanges & { plain: number; candidate: number; total: number; regressed: string[]; routed: number; fixed: number }
}
type Training = {
  decision: "review" | "blocked" | "keep_baseline"; chosen: string | null; reasons: string[]; grouped: boolean
  development: Evaluation | null; validation: Evaluation | null
  cv: { rounds: { name: string; correct: number }[]; sizes: number[] }
  history: (Timing & { name: string; correct: number; lost: number; extra: number })[]
  research?: Research
  memory?: ExperimentMemory
  bottleneck?: Bottleneck
  pairStudy?: PairStudy
  architectureStudy?: ArchitectureStudy
  expertStudy?: ExpertStudy
}

function paperLink(url: string) {
  try {
    const link = new URL(url)
    if (link.protocol === "https:" && !link.username && !link.password) return link.href
  } catch { /* Keep the title available when the source has no public link. */ }
}

function ResearchEvidence({ research }: { research: Research }) {
  return <div className="grid min-w-0 gap-2">
    <p className="font-medium">{research.question}</p>
    {research.stop && <p>{research.stop}</p>}
    {!research.stop && research.methods.length > 0 && <>
      <p className="text-xs text-warning">Exploratory results only. Check any selected model on unseen inputs before adopting it.</p>
      <details>
        <summary className="w-fit cursor-pointer rounded-sm focus-ring">Methods and sources · {research.methods.length}</summary>
        <ul className="max-h-56 divide-y divide-border overflow-auto">
          {research.methods.map(method => {
            const href = paperLink(method.url)
            return <li key={method.id} className="grid gap-1 py-2">
              <strong className="font-medium">{method.id}</strong>
              <p>{method.hypothesis}</p>
              <div className="text-xs text-muted-foreground">
                {href ? <a href={href} target="_blank" rel="noreferrer" className="underline underline-offset-2 focus-ring">
                  {method.title} <ExternalLink aria-hidden="true" className="inline size-3" />
                </a> : method.title}
              </div>
            </li>
          })}
        </ul>
      </details>
    </>}
  </div>
}

function MemorySummary({ memory }: { memory: ExperimentMemory }) {
  const { scope, prior, saved, skipped, previous, remaining, reason } = memory
  return <div className="grid gap-1 rounded-md bg-muted p-2 text-xs">
    <p className="font-medium">Experiment memory · {scope === "shared" ? "Across local projects" : "This project"}</p>
    <p>{saved} saved · {skipped.length} skipped · {remaining} remaining</p>
    {prior > 0 && <p>Used {prior} {prior === 1 ? "result" : "results"} from similar workloads to plan this round.</p>}
    {saved > 0 && reason && <p>{reason}</p>}
    {previous && previous.length > 0 && <details>
      <summary className="w-fit cursor-pointer rounded-sm focus-ring">Strategy history</summary>
      <ul className="mt-1 max-h-40 divide-y divide-border overflow-auto">
        {previous.map(t => <li className="grid gap-0.5 py-2" key={t.name}>
          <p className="font-medium">{t.name.replaceAll("_", " ")}</p>
          <p>{t.correct}/{t.total} cross-validation · P95 {t.p95Ms.toFixed(4)} ms</p>
          <p>Development · {t.fixed} fixed · {t.lost} lost</p>
          <p>{t.validation ? `Validation · ${t.validation.after}/${t.validation.total} correct · ${t.validation.regressed} lost` : "Validation not run"}</p>
        </li>)}
      </ul>
    </details>}
  </div>
}

function BottleneckSummary({ finding }: { finding: Bottleneck }) {
  const { title, next, total, probes, ambiguous, cases } = finding
  return <div className="grid min-w-0 gap-1">
    <h4 className="font-medium">Bottleneck analysis · {title}</h4>
    <p>{next}</p>
    {ambiguous > 0 && <p className="text-xs text-warning">{ambiguous} {ambiguous === 1 ? "case needs" : "cases need"} review for possible ambiguity.</p>}
    <details className="text-xs">
      <summary className="w-fit cursor-pointer rounded-sm focus-ring">Compare training data and features</summary>
      <div className="mt-2 grid gap-1">
        <p className="text-muted-foreground">Correct predictions on the same {total} development cases across four folds. Each training fold was split by label into two halves.</p>
        <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 rounded-md bg-muted p-2">
          <dt>First half</dt><dd className="text-right">{probes.halfA}</dd>
          <dt>Second half</dt><dd className="text-right">{probes.halfB}</dd>
          <dt>Full training fold</dt><dd className="text-right">{probes.reference}</dd>
          <dt>Full training fold with different features</dt><dd className="text-right">{probes.alternative}</dd>
        </dl>
        <p>Using all the data beat the average of the halves in {probes.dataWins}/4 folds. Changing features improved the full result in {probes.featureWins}/4 folds.</p>
        {cases.length > 0 && <>
          <h5 className="mt-1 font-medium">Baseline errors · {cases.length} shown</h5>
          <ul className="max-h-44 divide-y divide-border overflow-auto">
            {cases.map(c => <li key={c.id} className="grid gap-0.5 py-2">
              <p className="font-medium">{c.id} · Got <code>{c.observed}</code>, expected <code>{c.expected}</code></p>
              <p>{c.signal}</p>
              <p className="text-muted-foreground">{c.support} training {c.support === 1 ? "example" : "examples"} for the expected label{c.nearest && <> · Compare with {c.nearest}</>}</p>
            </li>)}
          </ul>
        </>}
      </div>
    </details>
  </div>
}

function PairSummary({ study, total }: { study: PairStudy; total: number }) {
  const { accepted, rejected, confusions, examples, selectedPairs, comparisons, validation } = study
  const skipped = Object.entries(rejected).filter(([, count]) => count > 0)
  return <div className="grid min-w-0 gap-1 rounded-md bg-muted p-2 text-xs">
    <h4 className="font-medium">Contrast pairs · {accepted} generated · {selectedPairs} selected</h4>
    <p>{confusions} label {confusions === 1 ? "combination" : "combinations"} confused in development. Each fold generates its own training pairs.</p>
    {comparisons.length > 0 && <table className="mt-1 w-full tabular-nums">
      <caption className="sr-only">Cross-validation scores with and without pairs</caption>
      <thead><tr><th className="text-left font-medium">Correct of {total}</th><th className="text-right font-medium">Plain</th><th className="text-right font-medium">With pairs</th></tr></thead>
      <tbody>{comparisons.map(row => <tr key={row.name}>
        <th scope="row" className="text-left font-normal">{row.name}</th>
        <td className="text-right">{row.plain}</td><td className="text-right">{row.paired}</td>
      </tr>)}</tbody>
    </table>}
    {validation && <p>Validation · {validation.plain} → {validation.paired} of {validation.total} with pairs · {validation.regressed.length} lost</p>}
    {skipped.length > 0 && <p className="text-muted-foreground">Rejected during generation · {skipped.map(([reason, count]) => `${count} ${reason.replaceAll("_", " ")}`).join(" · ")}</p>}
    {examples.length > 0 && <details>
      <summary className="w-fit cursor-pointer rounded-sm focus-ring">Preview generated pairs</summary>
      <ol className="mt-1 max-h-44 divide-y divide-border overflow-auto">
        {examples.map(({ left, right }, i) => <li key={i} className="grid gap-1 py-2">
          {[left, right].map(item => <p key={item.label}>
            <code>{item.label}</code> · {item.prompt}{item.source && <span className="text-muted-foreground"> · {item.source}</span>}
          </p>)}
        </li>)}
      </ol>
    </details>}
    {examples.length > 0 && <p className="text-muted-foreground">Saved reports include text from local examples. Review before sharing.</p>}
  </div>
}

function ArchitectureSummary({ study, total }: { study: ArchitectureStudy; total: number }) {
  const { control, comparisons, review, validation } = study
  return <div className="grid min-w-0 gap-1 rounded-md bg-muted p-2 text-xs">
    <h4 className="font-medium">Architecture comparison</h4>
    <table className="w-full tabular-nums">
      <caption className="sr-only">Cross-validation scores by architecture</caption>
      <thead><tr>
        <th scope="col" className="text-left font-medium">Classifier</th>
        <th scope="col" className="pl-2 text-right font-medium">Correct</th>
        <th scope="col" className="pl-2 text-right font-medium">Reviewed</th>
      </tr></thead>
      <tbody>{comparisons.map(row => <tr key={row.name}>
        <th scope="row" className="text-left font-normal">{row.name}{row.name === control && <span className="text-muted-foreground"> (control)</span>}</th>
        <td className="pl-2 text-right whitespace-nowrap">{row.correct}/{total}</td>
        <td className="pl-2 text-right whitespace-nowrap">{row.routed ?? "—"}</td>
      </tr>)}</tbody>
    </table>
    <p className="text-muted-foreground">Across four folds, stage 2 changed {review.changed.length} answers, fixed {review.fixed.length} and lost {review.regressed.length} passes.</p>
    {validation && <>
      <p>Validation · <span className="whitespace-nowrap">Control {validation.plain}/{validation.total}</span> · <span className="whitespace-nowrap">Candidate {validation.candidate}/{validation.total}</span></p>
      {validation.review && validation.review.primaryMisses.length > 0 && <p className="text-muted-foreground">
        Even if every case went to stage 2, its vote could fix at most {validation.review.correctable.length} of {validation.review.primaryMisses.length} control errors.
      </p>}
      {validation.regressed.length > 0 && <p className="text-warning">Lost control passes · {validation.regressed.join(", ")}</p>}
    </>}
  </div>
}

function ExpertSummary({ study, total }: { study: ExpertStudy; total: number }) {
  const { control, comparisons, pairs, selected, validation, generated, matchedPairs, rememberedPairs } = study
  return <div className="grid min-w-0 gap-1 rounded-md bg-muted p-2 text-xs tabular-nums">
    <h4 className="font-medium">Pair experts</h4>
    {matchedPairs !== undefined
      ? <p>Focus on current request · {matchedPairs} matched {matchedPairs === 1 ? "pair" : "pairs"} in the final fit</p>
      : generated !== undefined && <p>Fill expert gaps · {generated} generated examples in the final fit</p>}
    {rememberedPairs !== undefined && <p>Learn routing limits · {rememberedPairs} {rememberedPairs === 1 ? "pair" : "pairs"} restored from earlier wins</p>}
    <p className="text-muted-foreground">{total} held-out cases across four folds. Fixes and lost passes are relative to the text refit.</p>
    <table className="w-full">
      <caption className="sr-only">Cross-validation scores with pair experts</caption>
      <thead><tr>
        <th scope="col" className="text-left font-medium">Classifier</th>
        {["Correct", "Reviewed", "Fixed", "Lost"].map(title =>
          <th scope="col" key={title} className="pl-1 text-right font-medium whitespace-nowrap sm:pl-2">{title}</th>)}
      </tr></thead>
      <tbody>{comparisons.map(row => <Fragment key={row.name}>
        <tr className="align-top">
          <th scope="row" className="pt-1 text-left font-normal">
            <span className={row.name === selected ? "font-medium" : undefined}>{row.name}</span>
            {row.name === control && <span className="block text-muted-foreground">Control</span>}
          </th>
          <td className="pt-1 text-right">{row.correct}</td>
          <td className="pt-1 text-right">{row.routed ?? "—"}</td>
          <td className="pt-1 text-right">{row.name === control ? "—" : row.fixed}</td>
          <td className="pt-1 text-right">{row.name === control ? "—" : row.lost}</td>
        </tr>
        {row.changed !== undefined && row.abstained !== undefined && <tr>
          <td className="pb-1 text-muted-foreground" colSpan={5}>
            {row.changed} changed · {(row.unchanged ?? 0) - row.abstained} agreed · {row.abstained} abstained
          </td>
        </tr>}
      </Fragment>)}</tbody>
    </table>
    {validation && <>
      <p>Validation · <span className="whitespace-nowrap">Text refit {validation.plain}/{validation.total}</span> · <span className="whitespace-nowrap">Candidate {validation.candidate}/{validation.total}</span></p>
      <p>{validation.routed} reviewed · {validation.fixed} fixed · {validation.regressed.length} lost</p>
      {validation.changed !== undefined && validation.abstained !== undefined && <p>{validation.changed} changed · {(validation.unchanged ?? 0) - validation.abstained} agreed · {validation.abstained} abstained</p>}
      {validation.regressed.length > 0 && <p className="text-warning">Lost control passes · {validation.regressed.join(", ")}</p>}
    </>}
    {matchedPairs !== undefined && <p className="text-muted-foreground">Experts kept the first answer when they agreed or abstained. They abstained when the request or evidence was unclear.</p>}
    {pairs.length > 0 ? <details>
      <summary className="w-fit cursor-pointer rounded-sm focus-ring">Training label pairs · {pairs.length} in final fit</summary>
      <ul className="mt-1 max-h-44 divide-y divide-border overflow-auto">
        {pairs.map(({ labels, support, mistakes, generated, directions, gapPct, remembered, evidence }) => <li key={JSON.stringify(labels)} className="flex flex-wrap items-baseline justify-between gap-x-2 py-1.5">
          <span>{labels.map((label, i) => <span key={label}>{i > 0 && " ↔ "}<code>{label}</code> ({support[i]})</span>)}</span>
          <span className="text-muted-foreground">
            {mistakes} {mistakes === 1 ? "mistake" : "mistakes"}{directions?.every(n => n > 0) && " in both directions"}
            {generated !== undefined && <> · {generated} generated {generated === 1 ? "example" : "examples"}</>}
          </span>
          {evidence && <p className="w-full">
            Up to {gapPct}% score gap{remembered && " · Restored from earlier wins"} · {evidence.reviews} earlier {evidence.reviews === 1 ? "review" : "reviews"} · {evidence.fixes} fixed · {evidence.losses} lost
          </p>}
        </li>)}
      </ul>
      <p className="text-muted-foreground">Counts in parentheses show recorded examples per label. Each fold discovers its own pairs.</p>
    </details> : <p className="text-muted-foreground">No label pair qualified for an expert.</p>}
  </div>
}

function TrainingReport({ report }: { report: Training }) {
  const reviewed = report.research ? "New validation needed" : "Ready for review"
  const total = report.cv.sizes.reduce((sum, n) => sum + n, 0)
  return <section role="status" className="grid gap-2 rounded-md border border-border p-3 text-sm tabular-nums [overflow-wrap:anywhere]">
    <h3 className="font-medium">{report.decision === "review" ? reviewed : decisions[report.decision]}{report.chosen && " · " + report.chosen}</h3>
    {report.pairStudy && <PairSummary study={report.pairStudy} total={total} />}
    {report.architectureStudy && <ArchitectureSummary study={report.architectureStudy} total={total} />}
    {report.expertStudy && <ExpertSummary study={report.expertStudy} total={total} />}
    {report.bottleneck && <BottleneckSummary finding={report.bottleneck} />}
    {report.memory && <MemorySummary memory={report.memory} />}
    {report.research && <ResearchEvidence research={report.research} />}
    {report.expertStudy && report.development && <h4 className="font-medium">Compared with recorded answers</h4>}
    {[report.development, report.validation].map((s, i) => s && <div key={i}>
      <p>{i ? "Validation" : "Development"} · {s.before} → {s.correct} of {s.total} correct · {s.fixed.length} fixed · {s.regressed.length} regressed</p>
      <p className="text-xs text-muted-foreground">Mean {s.meanMs.toFixed(4)} ms · P95 {s.p95Ms.toFixed(4)} ms</p>
      {s.regressed.length > 0 && <p className="text-warning">Lost cases · {s.regressed.join(", ")}</p>}
    </div>)}
    {report.reasons.map(text => <p key={text}>{text}</p>)}
    {report.history.length > 0 && <details open={!report.chosen}>
      <summary className="cursor-pointer">{report.history.length} strategies · 4 folds {report.grouped ? "by ID prefix" : "by case"}</summary>
      <div className="max-h-52 divide-y divide-border overflow-auto">
        {report.history.map(t => <div className="py-2" key={t.name}>
          <p className="font-medium">{t.name} · {report.cv.rounds.find(r => r.name === t.name)?.correct}/{total} cross-validation</p>
          <p className="text-xs text-muted-foreground">{t.correct}/{total} on development · {t.lost} lost · {t.extra} extra examples · P95 {t.p95Ms.toFixed(4)} ms</p>
        </div>)}
      </div>
    </details>}
    <p className="text-xs text-muted-foreground">No changes applied. The report includes case IDs, labels and {report.chosen ? "model weights with input terms" : "trial results"}.</p>
  </section>
}

function save(result: Result | Training) {
  const a = document.createElement("a")
  a.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }))
  a.download = "research" in result && result.research ? "yoomi-research-improvement.json" : "yoomi-improvement.json"
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 30000)
}

const trainingVariants = [
  { id: "paired", title: "Generate contrast pairs", hint: "Compare each strategy with and without pairs generated from its training fold." },
  { id: "architectures", title: "Compare architectures", hint: "Compare a text classifier, local semantic vectors and a two-stage classifier on the same folds." },
  { id: "experts", title: "Train pair experts", hint: "Train small binary classifiers for easily confused labels. Consult at most one expert when the top two scores are close." },
] as const

export function LabelImprovement({ project, initial, versions, close }: {
  project: string; initial: string; versions: string[]; close: () => void
}) {
  const [baseline, setBaseline] = useState(initial)
  const [validation, setValidation] = useState("")
  const [goal, setGoal] = useState("100")
  const [trials, setTrials] = useState("8")
  const [result, setResult] = useState<Result>()
  const [training, setTraining] = useState<Training>()
  const [variant, setVariant] = useState<"plain" | "gaps" | "intent" | "routing" | typeof trainingVariants[number]["id"]>("plain")
  const paired = variant === "paired"
  const routing = variant === "routing"
  const intent = variant === "intent" || routing
  const gaps = variant === "gaps" || intent
  const experts = variant === "experts" || gaps
  const fixedBudget = variant === "architectures" || experts
  const [shareMemory, setShareMemory] = useState(false)
  const [mode, setMode] = useState("train")
  const [speed, setSpeed] = useState("1")
  const [progress, setProgress] = useState("")
  const train = mode === "train"
  const act = useAction()
  const diagnosis = useCall<{ cases: number; groups: Group[]; stamp: string }>("agent_failure_analysis", { project, version: baseline })
  const data = diagnosis.data
  const failed = data?.groups.reduce((n, g) => n + g.cases.length, 0)
  const invalidPairBudget = train && paired && ![2, 4, 6, 8].includes(+trials)
  const validBudget = Number.isInteger(+trials) && +trials >= 1 && +trials <= (train ? 8 : 32)
  const valid = !invalidPairBudget && validBudget && (!train || (!!validation && +speed > 0 && +speed <= 60000)) && +goal > 0 && +goal <= 100
  const reset = () => { act.clear(); setResult(undefined); setTraining(undefined); setProgress(""); setShareMemory(false) }
  async function trainClassifier(prior?: Training) {
    const args = {
      project, baseline, validation, goal: +goal, trials: fixedBudget ? 3 : +trials, max_ms: +speed, stamp: data?.stamp,
      ...(!prior && paired && { paired: true }),
      ...(!prior && variant === "architectures" && { architectures: true }),
      ...(!prior && experts && { experts: true }),
      ...(!prior && gaps && { gaps: true }),
      ...(!prior && intent && { intent: true }),
      ...(!prior && routing && { routing: true }),
    }
    let previous
    if (prior) {
      const { decision, chosen, reasons, history, development, validation } = prior
      previous = { decision, chosen, reasons, history, development, validation, ...(prior.bottleneck && { bottleneck: { focus: prior.bottleneck.focus } }) }
      setProgress("Checking past experiments and local sources…")
    }
    const report = await call<Training>("train_agent_classifier", previous ? { ...args, research: true, previous, ...(shareMemory && { share_memory: true }) } : args, frame => {
      if (frame.type === "delta") setProgress(frame.text)
    })
    setTraining(prior?.bottleneck && !report.bottleneck ? { ...report, bottleneck: prior.bottleneck } : report)
  }
  return <Dialog open onOpenChange={open => { if (!open && !act.going) close() }}>
    <DialogContent className="sm:max-w-2xl" showCloseButton={!act.going}>
      <DialogHeader>
        <DialogTitle>Auto improve</DialogTitle>
        <DialogDescription>{train ? "Train a local classifier for short labels. Compare strategies on four folds, then check the selected model on separate cases. Your agent stays unchanged." : "Test rules on saved answers without running your agent. Use the Python runner to verify live responses and speed."}</DialogDescription>
      </DialogHeader>
      <SegmentedControl aria-label="Improvement method" disabled={act.going} value={mode} onValueChange={v => { reset(); setMode(v); setVariant("plain"); if (v === "train" && +trials > 8) setTrials("8") }}>
        <SegmentedControlItem value="train">Train classifier</SegmentedControlItem>
        <SegmentedControlItem value="rules">Replay rules</SegmentedControlItem>
      </SegmentedControl>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field><FieldLabel htmlFor="auto-source">Saved version</FieldLabel>
          <Select disabled={act.going} value={baseline} onValueChange={v => { reset(); setBaseline(v); setValidation("") }}>
            <SelectTrigger id="auto-source"><SelectValue /></SelectTrigger>
            <SelectContent>{versions.map(v => <SelectItem key={v} value={v}>{v}</SelectItem>)}</SelectContent>
          </Select>
        </Field>
        <Field><FieldLabel htmlFor="auto-validation">Independent version</FieldLabel>
          <Select disabled={act.going} value={validation ? "v" + validation : "none"} onValueChange={v => { reset(); setValidation(v === "none" ? "" : v.slice(1)) }}>
            <SelectTrigger id="auto-validation"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="none">{train ? "Choose a version" : "Skip validation"}</SelectItem>
              {versions.filter(v => v !== baseline).map(v => <SelectItem key={v} value={"v" + v}>{v}</SelectItem>)}
            </SelectContent>
          </Select>
        </Field>
        <Field><FieldLabel htmlFor="auto-goal">Target accuracy (%)</FieldLabel><Input disabled={act.going} id="auto-goal" type="number" step="any" min="0" max="100" value={goal} onChange={e => { reset(); setGoal(e.target.value) }} /></Field>
        <Field>
          <FieldLabel htmlFor="auto-trials">{!train ? "Trial budget (1–32)" : fixedBudget ? "Strategies (fixed)" : paired ? "Strategies (2, 4, 6 or 8)" : "Strategies (1–8)"}</FieldLabel>
          <Input disabled={act.going || fixedBudget} id="auto-trials" type="number" min={paired ? 2 : 1} step={paired ? 2 : 1} max={train ? 8 : 32} value={fixedBudget ? "3" : trials} aria-invalid={invalidPairBudget} aria-describedby={invalidPairBudget ? "auto-budget-error" : undefined} onChange={e => { reset(); setTrials(e.target.value) }} />
          {invalidPairBudget && <FieldError id="auto-budget-error">Choose 2, 4, 6 or 8 strategies to compare matched runs.</FieldError>}
        </Field>
      </div>
      {train && <div className="grid gap-2 sm:grid-cols-2 sm:items-end">
        <Field><FieldLabel htmlFor="auto-speed">Latency limit (ms)</FieldLabel><Input id="auto-speed" type="number" disabled={act.going} value={speed} step="any" min="0" max="60000" onChange={e => { reset(); setSpeed(e.target.value) }} /></Field>
        <p className="text-xs text-muted-foreground">Applies to local classifier mean and P95 over three warm passes. Original agent latency is unknown.</p>
      </div>}
      {train && <div className="grid gap-2" role="group" aria-label="Optional training comparisons">
        {trainingVariants.map(({ id, title, hint }) => <Field key={id} orientation="horizontal">
          <Switch id={`auto-${id}`} size="sm" aria-describedby={`auto-${id}-hint`} checked={id === "experts" ? experts : variant === id} disabled={act.going} onCheckedChange={enabled => {
            reset()
            setVariant(enabled ? id : "plain")
            if (enabled && id !== "paired" && (!validBudget || invalidPairBudget)) setTrials("8")
          }} />
          <FieldContent>
            <FieldLabel htmlFor={`auto-${id}`}>{title}</FieldLabel>
            <FieldDescription id={`auto-${id}-hint`}>{hint}</FieldDescription>
          </FieldContent>
        </Field>)}
        {experts && <Field orientation="horizontal" className="pl-6">
          <Switch id="auto-gaps" size="sm" aria-describedby="auto-gaps-hint" checked={gaps} disabled={act.going} onCheckedChange={enabled => {
            reset()
            setVariant(enabled ? "gaps" : "experts")
          }} />
          <FieldContent>
            <FieldLabel htmlFor="auto-gaps">Fill expert gaps</FieldLabel>
            <FieldDescription id="auto-gaps-hint">Focus on repeated mistakes. Generate balanced examples from each training fold for the affected experts only.</FieldDescription>
          </FieldContent>
        </Field>}
        {gaps && <Field orientation="horizontal" className="pl-12">
          <Switch id="auto-intent" size="sm" aria-describedby="auto-intent-hint" checked={intent} disabled={act.going} onCheckedChange={enabled => {
            reset()
            setVariant(enabled ? "intent" : "gaps")
          }} />
          <FieldContent>
            <FieldLabel htmlFor="auto-intent">Focus on current request</FieldLabel>
            <FieldDescription id="auto-intent-hint">Train on pairs that share a background but ask for different actions. Keep the original answer when evidence is weak.</FieldDescription>
          </FieldContent>
        </Field>}
        {intent && <Field orientation="horizontal" className="pl-16 sm:pl-18">
          <Switch id="auto-routing" size="sm" aria-describedby="auto-routing-hint" checked={routing} disabled={act.going} onCheckedChange={enabled => {
            reset()
            setVariant(enabled ? "routing" : "intent")
          }} />
          <FieldContent>
            <FieldLabel htmlFor="auto-routing">Learn routing limits</FieldLabel>
            <FieldDescription id="auto-routing-hint">Use earlier training groups to learn how close the top scores must be for each expert. Save review outcomes in this project.</FieldDescription>
          </FieldContent>
        </Field>}
      </div>}
      {train && !validation && !act.going && <p className="text-sm">Use distinct IDs and prompts for validation. <a className="underline" href={at("baseline", "improve")}>Import another version</a></p>}
      <ProblemNote problem={diagnosis.problem} />
      {data && <section className="grid gap-2 text-sm [overflow-wrap:anywhere]">
        <h3 className="font-medium">Failure analysis · {failed} of {data.cases} cases need attention</h3>
        <div className="max-h-44 overflow-y-auto divide-y divide-border">
          {data.groups.map((group, i) => <details key={i} className="py-2">
            <summary className="cursor-pointer">{group.source ? <><code>{group.source}</code> → <code>{group.target}</code></> : group.title} · {group.cases.length} affected</summary>
            <p className="mt-1 text-muted-foreground">{group.nextCheck}</p>
            {group.support !== undefined && <p>{group.support} passing examples for the expected label · {group.controls} controls for the original answer</p>}
            <p className="text-xs text-muted-foreground">{group.cases.join(", ")}</p>
          </details>)}
        </div>
      </section>}
      {training && <TrainingReport report={training} />}
      {training && training.decision !== "review" && (!training.research || (training.memory?.remaining ?? 0) > 0) && <div className="grid gap-3">
        <div className="grid gap-2 sm:grid-cols-[1fr_auto] sm:items-center">
          <p className="text-xs leading-5 text-muted-foreground">{training.research
            ? "Test the next untried strategies under the same limits."
            : "Try methods from saved sources and built-in paper summaries under the same limits. Reusing validation cases makes this an exploratory run."}</p>
          <Button variant="secondary" loading={act.going} disabled={!data || !valid || act.going} onClick={() => void act.run(() => trainClassifier(training))}>{training.research ? "Continue research" : "Research alternatives"}</Button>
        </div>
        <Field orientation="horizontal">
          <Switch id="auto-share" size="sm" aria-describedby="auto-share-hint" checked={shareMemory} disabled={act.going} onCheckedChange={setShareMemory} />
          <FieldContent>
            <FieldLabel htmlFor="auto-share">Share method scores locally</FieldLabel>
            <FieldDescription id="auto-share-hint">Use and share aggregate scores and timings across projects on this computer. Prompts stay private.</FieldDescription>
          </FieldContent>
        </Field>
      </div>}
      {act.going && train && <p role="status" className="text-sm">{progress || "Preparing local training…"}</p>}
      <ProblemNote problem={act.problem} />
      {result && (result.decision === "unsupported" ? <p role="status">{result.reason}</p> :
        <section role="status" className="grid gap-2 rounded-md border border-border p-3 text-sm [overflow-wrap:anywhere]">
          <h3 className="font-medium">{decisions[result.decision]}</h3>
          <p>Replay · {result.before} → {result.development.correct} of {result.development.total} correct · {result.history.length} trials</p>
          {result.validation && <p>Validation · {result.validation.correct} of {result.validation.total} correct · {result.validation.fixed.length} fixed · {result.validation.regressed.length} regressed</p>}
          {result.history.map(({ rule, accepted, correct, lost }, i) => <p key={i}>
            <strong>{accepted ? "Kept" : "Rejected"}</strong> · {rule.kind} “{rule.term}” · {rule.source} → {rule.target} · {correct} correct{lost.length > 0 && " · " + lost.length + " lost"}
          </p>)}
          <p className="text-xs text-muted-foreground">{result.stop === "goal" ? "Target reached on development cases." : result.stop === "budget" ? "Trial budget reached." : "No further supported changes."} The report contains case IDs, labels and input terms.</p>
        </section>)}
      <DialogFooter>
        {training && <Button variant="outline" disabled={act.going} onClick={() => save(training)}>Save report</Button>}
        {result && <Button variant="outline" onClick={() => save(result)}>Save report</Button>}
        <Button variant="outline" disabled={act.going} onClick={close}>Done</Button>
        <Button loading={act.going && !training} disabled={!data || !valid || act.going} onClick={() => void act.run(async () => {
          reset()
          if (train) {
            await trainClassifier()
            return
          }
          setResult(await call<Result>("auto_improve_agent", { project, baseline, goal: +goal, trials: +trials, validation: validation || null, stamp: data?.stamp }))
        })}>Start improving</Button>
      </DialogFooter>
    </DialogContent>
  </Dialog>
}
