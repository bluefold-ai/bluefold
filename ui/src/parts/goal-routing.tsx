import { useMemo, useRef, useState } from "react"
import { Download, Play, Undo2, Upload } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { count, number } from "@/lib/words"
import { download } from "@/parts/goal-results"
import { decisionTitle, ReportEvidence, SaveReport, type Decision, type Evidence as ReportInfo } from "@/parts/report-evidence"
import { ProblemNote } from "@/parts/state"

type Setup = { data: string; maxCallPct: number }
type Point = { calls: number; correct: number; cost: number }
type JointSearch = {
  maxP95Ms: number; maxExtraCostPct: number; selected: string | null
  trials: (Point & { name: string; p95Ms: number; eligible: boolean })[]
}
type RecallEffects = { expanded: string[]; fixed: string[]; regressed: string[]; extraCost: number; net: number }
type Stage = Point & {
  total: number; fastCorrect: number; rerankCorrect: number; fullCost: number
  fixed: string[]; regressed: string[]; requiredFailed: string[]
  diagnosis?: { absent: string[]; skipped: string[]; rejected: string[]; ranking: string[] }
  gain?: { expectedFixes: number; expectedLosses: number; net: number; observedNet: number; skippedFixes: number; avoidedLosses: number }
  reliability?: { adjusted: string[]; extraCalls: string[]; fixed: string[]; regressed: string[] }
  recall?: RecallEffects & {
    fixedCorrect: number; fixedCost: number; wideCorrect: number; wideCost: number
    fixedHits: number; hits: number; recovered: string[]
  }
  joint?: {
    p95Ms: number; replayP95Ms: number; measured: boolean
    fixedCost: number
    fixedHits: number; hits: number; recovered: string[]; lost: string[]
  }
  verification?: { beforeCorrect: number; accepted: string[]; rejected: string[]; protected: string[]; missed: string[]; missing: string[] }
}
export type RoutingReport = ReportInfo & {
  example: boolean; decision: Decision; reasons: string[]; maxCallPct: number
  policy: object | null; development: Stage; validation: Stage | null; regression?: Stage | null
  vetoed?: { rules: string[]; reasons: string[]; regression: Stage; reliability?: { cutoff: number | null } }
  frontier: Point[]; patterns: number; rules: string[]
  gain?: { lossWeight: number; costWeight: number; threshold: number | null }
  reliability?: { minSupport: number; cutoff: number | null }
  recall?: { cutoff: number | null; maxExtraCostPct: number; evidence: RecallEffects | null }
  joint?: JointSearch
  verification?: { threshold: number | null }
}

function JointTrials({ search, total }: { search: JointSearch; total: number }) {
  const { maxP95Ms, selected, trials } = search
  return <section className="min-w-0 space-y-2">
    <SectionHeader title="Candidate and routing trials" description={<>Each split allows a P95 of {number(maxP95Ms)} ms and up to {search.maxExtraCostPct}% more cost than fixed lists on the same calls. The trials below use development cases.</>} />
    {selected == null && <p>No candidate strategy qualified.</p>}
    <ul className="divide-y border-y text-xs tabular-nums">
      {trials.map(trial => <li key={trial.name} className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 py-2">
        <span className="min-w-0 [overflow-wrap:anywhere]">
          <strong className="font-medium">{trial.name}</strong> · {selected === trial.name ? "Selected" : trial.eligible ? "Eligible" : "Ruled out"}
        </span>
        <span className="flex flex-wrap gap-x-3">
          <span>{trial.correct}/{total} correct</span>
          <span>{count(trial.calls, "call")}</span>
          <span>{number(trial.cost)} extra cost</span>
          <span className={trial.p95Ms > maxP95Ms ? "text-warning" : undefined}>P95 {number(trial.p95Ms)} ms</span>
        </span>
      </li>)}
    </ul>
  </section>
}

function Comparison({ title, stage, maxP95Ms }: { title: string; stage: Stage; maxP95Ms?: number }) {
  const { total, calls, fastCorrect, rerankCorrect, correct, cost, fullCost, fixed, regressed, requiredFailed, diagnosis, gain, reliability, verification, recall, joint } = stage
  const groups: [string, string[]][] = [["Fixed", fixed], ["Regressed", regressed], ["Required failures", requiredFailed]]
  if (diagnosis) groups.push(
    ["Answer absent from shortlist", diagnosis.absent], ["Skipped fixes", diagnosis.skipped],
    ["Rejected fixes", diagnosis.rejected], ["Ranking errors", diagnosis.ranking],
  )
  if (reliability) groups.push(
    ["Adjusted estimates", reliability.adjusted], ["Extra calls", reliability.extraCalls],
    ["Fixed by extra calls", reliability.fixed], ["Regressed on extra calls", reliability.regressed],
  )
  if (recall) groups.push(
    ["Expanded shortlists", recall.expanded], ["Expected label recovered", recall.recovered],
    ["Fixed by expansion", recall.fixed], ["Regressed after expansion", recall.regressed],
  )
  if (joint) groups.push(["Expected label recovered", joint.recovered], ["Expected label lost", joint.lost])
  if (verification) groups.push(
    ["Accepted changes", verification.accepted], ["Rejected changes", verification.rejected],
    ["Protected answers", verification.protected], ["Missed fixes", verification.missed], ["Missing advantage", verification.missing],
  )
  return <section className="min-w-0 space-y-2">
    <SectionHeader title={title} />
    <p className="tabular-nums"><strong className="text-lg font-semibold">{correct}/{total} correct</strong> · {count(total - calls, "call")} saved vs. reranking all</p>
    {joint && maxP95Ms != null && <div className="space-y-1 text-xs tabular-nums">
      <p className={joint.p95Ms > maxP95Ms ? "text-warning" : undefined}>
        <strong className="font-medium">{joint.measured ? "Measured" : "Replay"} P95 {number(joint.p95Ms)} ms</strong> · {number(maxP95Ms)} ms limit
        {joint.p95Ms > maxP95Ms && " · Over limit"}
      </p>
      <p className={joint.replayP95Ms > maxP95Ms ? "text-warning" : "text-muted-foreground"}>{joint.measured
        ? <>Replay estimated {number(joint.replayP95Ms)} ms from the saved timings.</>
        : "Estimated from saved timings. No separate measurement supplied."}</p>
      <p>Lists containing the expected answer · {joint.fixedHits}/{total} → {joint.hits}/{total} · {joint.recovered.length} recovered · {joint.lost.length} lost</p>
      <p>Cost on the same calls · {number(joint.fixedCost)} fixed → {number(cost)} selected</p>
    </div>}
    <table aria-label={title + " routing comparison"} className="w-full table-fixed text-right text-xs tabular-nums">
      <thead className="border-b text-muted-foreground [&_th]:pb-1.5 [&_th]:font-medium"><tr>
        <th scope="col" className="w-1/3 text-left">Strategy</th><th scope="col">Correct</th><th scope="col">Calls</th><th scope="col">Extra cost</th>
      </tr></thead>
      <tbody className="divide-y border-b [&_th]:py-2 [&_th]:text-left [&_th]:font-normal">
        <tr><th scope="row">Fast only</th><td>{fastCorrect}</td><td>0</td><td>0</td></tr>
        {recall && <>
          <tr><th scope="row">Fixed lists</th><td>{recall.fixedCorrect}</td><td>{calls}</td><td>{number(recall.fixedCost)}</td></tr>
          <tr><th scope="row">All lists wider</th><td>{recall.wideCorrect}</td><td>{calls}</td><td>{number(recall.wideCost)}</td></tr>
        </>}
        {verification && <tr><th scope="row">Before check</th><td>{verification.beforeCorrect}</td><td>{calls}</td><td>{number(cost)}</td></tr>}
        <tr className="bg-muted/40 font-medium"><th scope="row">{recall ? "Dynamic" : verification ? "After check" : "Routed"}</th><td>{correct}</td><td>{calls}</td><td>{number(cost)}</td></tr>
        <tr><th scope="row">Rerank all</th><td>{rerankCorrect}</td><td>{total}</td><td>{number(fullCost)}</td></tr>
      </tbody>
    </table>
    <p className="text-xs">{fixed.length} fixed · <span className={regressed.length ? "text-warning" : undefined}>{regressed.length} regressed</span> ·
      {" "}<span className={requiredFailed.length ? "text-warning" : undefined}>{count(requiredFailed.length, "required failure")}</span></p>
    {recall && <div className="space-y-1 text-xs tabular-nums">
      <p><strong className="font-medium">Candidate recall</strong> · {recall.fixedHits}/{total} → {recall.hits}/{total} lists contain the expected answer.</p>
      <p>Expanded {recall.expanded.length} of {calls} calls · {recall.fixed.length} fixed · <span className={recall.regressed.length ? "text-warning" : undefined}>{recall.regressed.length} regressed</span></p>
      <p>Compared with fixed lists, expansion cost {number(recall.extraCost)} extra units and earned {number(recall.net)} net points.</p>
    </div>}
    {diagnosis && <p className="text-xs tabular-nums">
      <strong className="font-medium">Remaining errors</strong> · {diagnosis.absent.length} missing from shortlist · {count(diagnosis.skipped.length, "skipped fix", "skipped fixes")} · {count(diagnosis.rejected.length, "rejected fix", "rejected fixes")} · {count(diagnosis.ranking.length, "ranking error")}
    </p>}
    {verification && <div className="space-y-1 text-xs tabular-nums">
      <p><strong className="font-medium">Proposed changes</strong> · {verification.accepted.length} accepted · {verification.rejected.length} rejected</p>
      <p className="text-muted-foreground">Keeping the fast answer protected {count(verification.protected.length, "answer")} and missed {count(verification.missed.length, "fix", "fixes")}.</p>
      {verification.missing.length > 0 && <p className="text-warning">{count(verification.missing.length, "change")} rejected for missing evidence.</p>}
    </div>}
    {gain && <div className="space-y-1 text-xs tabular-nums">
      <p><strong className="font-medium">Estimated for {count(calls, "call")}{recall && " before expansion"}</strong> · {number(gain.expectedFixes)} fixes · {number(gain.expectedLosses)} losses · {number(gain.net)} net points</p>
      <p className="text-muted-foreground">Recorded net gain {number(gain.observedNet)} points. Skipping reranks in replay avoided {count(gain.avoidedLosses, "loss", "losses")} and missed {count(gain.skippedFixes, "fix", "fixes")}.</p>
    </div>}
    {reliability && <div className="space-y-1 text-xs tabular-nums">
      <p><strong className="font-medium">Confidence check</strong> · {count(reliability.adjusted.length, "adjusted estimate")}</p>
      <p>{count(reliability.extraCalls.length, "extra call")} · {reliability.fixed.length} fixed · <span className={reliability.regressed.length ? "text-warning" : undefined}>{reliability.regressed.length} regressed</span></p>
    </div>}
    {groups.some(([, ids]) => ids.length) && <details className="text-xs">
      <summary className="cursor-pointer rounded-sm focus-ring">{title} case IDs</summary>
      <div className="mt-1 max-h-40 space-y-1 overflow-auto">
        {groups.map(([label, ids]) => ids.length > 0 && <p key={label}><span className="font-medium">{label}</span> · {ids.join(", ")}</p>)}
      </div>
    </details>}
  </section>
}

export function RoutingResults({ report, edit }: { report: RoutingReport; edit?: () => void }) {
  const { decision, example, reasons, validation, development, regression, rules, frontier, gain, reliability, verification, recall, joint } = report
  const policy = decision === "review" ? report.policy : null
  const prefix = example ? "yoomi-example-routing-" : "yoomi-routing-"
  return <>
    <PageHeader title={decisionTitle(report)} description={<>{example && "Example · "}Rerank limit {report.maxCallPct}% per split. No changes applied.</>}
      actions={<>
        {edit && <Button variant="ghost" onClick={edit}><Undo2 />Edit routing</Button>}
        {policy && <Button variant="secondary" onClick={() => download(prefix + "policy.json", JSON.stringify(policy, null, 2))}>
          <Download />{example ? "Export example policy" : "Export policy"}
        </Button>}
        <Button onClick={() => download(prefix + "report.json", JSON.stringify({ ...report, policy }, null, 2))}><Download />Export report</Button>
      </>} />
    <ReportEvidence report={report} mode="routing" example={example} />
    {reasons.length > 0 && <p className="text-warning">{reasons.join(" · ")}</p>}
    {joint && <JointTrials search={joint} total={development.total} />}
    {gain && gain.threshold != null && <section className="space-y-1">
      <SectionHeader title="Expected gain per request" />
      <p className="tabular-nums">Estimated fixes − {number(gain.lossWeight)} × estimated losses − {number(gain.costWeight)} × extra cost</p>
      <p className="text-xs text-muted-foreground">Rerank only when the score is positive and exceeds {number(gain.threshold)}. Each split shows the estimated totals for calls alongside the recorded outcomes.</p>
    </section>}
    {reliability && <section className="space-y-1">
      <SectionHeader title="Confidence reliability" />
      <p>{reliability.cutoff == null ? "No confidence cutoff selected." :
        <>At or below <strong title={String(reliability.cutoff)}>{Number(reliability.cutoff.toPrecision(5))}</strong> confidence, groups with fewer than {count(reliability.minSupport, "evidence case")} and no observed losses can use rates from at least {reliability.minSupport} low-confidence cases in other groups.</>}</p>
      <p className="text-xs text-muted-foreground">Extra calls are requests the same policy would skip without this adjustment. Their fixes and regressions count toward the totals. Each call costs the full amount.</p>
    </section>}
    {recall && <section className="space-y-1">
      <SectionHeader title="Dynamic candidate recall" />
      {recall.cutoff == null ? <p>Keep the fixed shortlists.</p> : <>
        <p>Expand a planned rerank at or below <strong title={String(recall.cutoff)}>{Number(recall.cutoff.toPrecision(5))}</strong> confidence. Allow up to {recall.maxExtraCostPct}% extra cost per split.</p>
        <p className="text-xs text-muted-foreground">Fixed, wider and dynamic lists use the same calls. Rerank all uses the original lists on every request. Validation must preserve fixed-list answers and earn a positive net gain over fixed lists.</p>
      </>}
    </section>}
    {verification && <section className="space-y-1">
      <SectionHeader title="Answer verification" />
      <p>{verification.threshold == null ? "No acceptance threshold qualified." :
        <>Accept a different answer only when its score advantage is positive and at least <strong>{verification.threshold}</strong>.</>}</p>
      <p className="text-xs text-muted-foreground">Missing evidence keeps the fast answer. The before and after counts cover the same calls, including rejected changes.</p>
    </section>}
    <div className="grid min-w-0 gap-5 border-y py-4 @2xl:grid-cols-2 @4xl:gap-10">
      <Comparison title="Development" stage={development} maxP95Ms={joint?.maxP95Ms} />
      {validation ? <Comparison title="Validation" stage={validation} maxP95Ms={joint?.maxP95Ms} /> :
        <SectionHeader title="Validation skipped" description={decision === "needs_validation"
          ? "Add independent validation cases before exporting a policy." : decision === "blocked" && joint
          ? "The selected route failed a check before validation." : decision === "blocked" && regression
          ? "The policy failed the check on known regressions." : "No change qualified for validation."} />}
      {regression && <Comparison title="Known regressions" stage={regression} maxP95Ms={joint?.maxP95Ms} />}
    </div>
    <p className="text-xs text-muted-foreground">Calls and extra cost count only reranking. Fixes and regressions compare routed answers with the fast answers.</p>
    <div className="grid min-w-0 items-start gap-5 @2xl:grid-cols-2 @4xl:gap-10">
      <section className="min-w-0 space-y-2">
        <SectionHeader title="Learned rules" />
        {rules.length ? <ul className="divide-y border-y text-xm">{rules.map((rule, index) => <li className="py-2" key={index}>{rule}</li>)}</ul>
          : <p>Keep the fast answer for every request.</p>}
        {report.vetoed && <details className="text-xs">
          <summary className="cursor-pointer font-medium focus-ring">Why the first rule was rejected</summary>
          <p className="mt-2">{report.vetoed.rules.join(" ")}</p>
          {report.vetoed.reliability && <p>{report.vetoed.reliability.cutoff == null
            ? "The first rule used no confidence adjustment."
            : "The first rule used a confidence cutoff of " + Number(report.vetoed.reliability.cutoff.toPrecision(5)) + "."}</p>}
          <p>{report.vetoed.reasons.join(" · ")}</p>
          {report.vetoed.regression.requiredFailed.length > 0 && <p>Required failures · {report.vetoed.regression.requiredFailed.join(", ")}</p>}
          {report.vetoed.regression.regressed.length > 0 && <p>Regressed · {report.vetoed.regression.regressed.join(", ")}</p>}
        </details>}
        <p className="text-xs text-muted-foreground">Development cases set the thresholds. Known regressions can rule out a policy. Future traffic can exceed the replay limit. Use fresh validation cases after tuning.</p>
      </section>
      {frontier.length > 0 && <section className="min-w-0 space-y-2">
        <SectionHeader title="Development trade-offs" description={count(report.patterns, "routing pattern") + " tested" + (recall ? " with fixed lists" : "")} />
        <ol aria-label="Development trade-offs" className="max-h-56 divide-y overflow-auto border-y text-xs tabular-nums">
          {frontier.map(({ calls, correct, cost }) => <li key={calls} className="flex flex-wrap justify-between gap-x-2 py-2">
            <span>{count(calls, "call")}</span><span>{correct}/{development.total} correct</span><span>{number(cost)} extra cost</span>
            {100 * calls > report.maxCallPct * development.total && <span className="text-warning">Over budget</span>}
          </li>)}
        </ol>
      </section>}
    </div>
    <p className="text-xs text-muted-foreground">{!report.record && "Export before leaving. "}The report includes case IDs and measurements.</p>
  </>
}

// Preview only split sizes. The server validates the original JSON and selects the policy.
function splitSizes(data: string) {
  try {
    const { development, regression = [], validation = [], example } = JSON.parse(data)
    if (Array.isArray(development) && Array.isArray(regression) && Array.isArray(validation)) {
      return { development: development.length, regression: regression.length, validation: validation.length, example: example === true }
    }
  } catch { /* Allow incomplete JSON while editing. */ }
}

function Editor({ example, project }: { example: Setup; project: string | null }) {
  const [save, setSave] = useState(true)
  const [data, setData] = useState(example.data)
  const [limit, setLimit] = useState(String(example.maxCallPct))
  const [gain, setGain] = useState(false)
  const [reliability, setReliability] = useState(false)
  const [recall, setRecall] = useState(false)
  const [extraLimit, setExtraLimit] = useState("25")
  const [joint, setJoint] = useState(false)
  const [maxP95, setMaxP95] = useState("120")
  const [verify, setVerify] = useState(false)
  const [lossWeight, setLossWeight] = useState("2")
  const [costWeight, setCostWeight] = useState("0")
  const [report, setReport] = useState<RoutingReport>()
  const upload = useRef<HTMLInputElement>(null)
  const action = useAction()
  const sizes = useMemo(() => splitSizes(data), [data])
  const maxCallPct = Number(limit)
  const invalidP95 = joint && !(Number(maxP95) > 0)
  const allowance = (total: number) => Math.floor(total * maxCallPct / 100) + " of " + total
  function select(file?: File) {
    if (!file) return
    void action.run(async () => {
      if (file.size > 4 * 1024 * 1024) throw new Error("Choose a JSON file up to 4 MiB.")
      setData(await file.text())
    })
  }
  if (report) return <RoutingResults report={report} edit={() => { setReport(undefined); window.scrollTo(0, 0) }} />
  return <>
    <PageHeader title="Route requests" description="Learn when to rerank a fast answer. Yoomi replays saved responses locally without calling either model." />
    <form onSubmit={event => {
      event.preventDefault()
      if (!action.going && !invalidP95) void action.run(async () => {
        const options = gain ? {
          strategy: joint ? "joint" : "gain", lossWeight: Number(lossWeight), costWeight: Number(costWeight),
          ...(joint && { maxP95Ms: Number(maxP95), maxExtraCostPct: Number(extraLimit) }),
          ...(reliability && { reliability: true }),
          ...(recall && { recall: true, maxExtraCostPct: Number(extraLimit) }),
        } : {}
        setReport(await call<RoutingReport>("run_routing", { data, maxCallPct, verify, ...options,
          ...(project && save && sizes && !sizes.example && { project, save }) }))
        window.scrollTo(0, 0)
      })
    }}>
      <fieldset disabled={action.going} className="grid min-w-0 grid-cols-1 items-start gap-5 @3xl:grid-cols-[1.25fr_1fr] @4xl:gap-10">
        <section className="grid min-w-0 gap-2">
          <SectionHeader title={sizes?.example ? "Example replay" : "Replay data"} actions={<>
            <input type="file" hidden ref={upload} aria-label="Routing JSON file" accept=".json,application/json"
              onChange={event => { select(event.target.files?.[0]); event.target.value = "" }} />
            <Button type="button" variant="secondary" onClick={() => upload.current?.click()}><Upload />Open JSON</Button>
            <Button type="button" variant="ghost" onClick={() => {
              action.clear(); setData(example.data); setLimit(String(example.maxCallPct))
              setGain(false); setReliability(false); setRecall(false); setExtraLimit("25"); setJoint(false); setMaxP95("120")
              setVerify(false); setLossWeight("2"); setCostWeight("0")
            }}>Load example</Button>
          </>} />
          <Textarea aria-label="Routing JSON" required spellCheck={false} value={data} onChange={event => { action.clear(); setData(event.target.value) }}
            className="h-56 min-w-0 field-sizing-fixed font-mono text-xs @3xl:h-80 md:text-xs" />
          <p className="text-xs text-muted-foreground">Supply a <code>development</code> array. Optionally add <code>regression</code> for known cases and <code>validation</code> for fresh cases. Use unique inputs and IDs across all arrays. Up to 5,000 cases and 4 MiB.</p>
          <p className="text-xs text-muted-foreground">Include the same numeric signals on every case, using only values available before reranking.</p>
          <p className="text-xs text-muted-foreground">To diagnose remaining errors, add <code>candidates</code> to every case in a split. List each shortlisted label once, including the fast and reranked answers.</p>
          <p className="text-xs text-muted-foreground">For your own data, remove <code>"example": true</code>. Set <code>cost</code> to the extra cost of one rerank in a consistent unit. It defaults to 1.</p>
        </section>
        <section className="grid min-w-0 gap-4 rounded-lg border bg-muted/20 p-4">
          <SectionHeader title="Reranking budget" />
          <label className="grid gap-1.5">Maximum requests to rerank (%)
            <Input type="number" min={0} max={100} required value={limit} onChange={event => { action.clear(); setLimit(event.target.value) }} />
          </label>
          <div className="space-y-1">
            {sizes && limit && Number.isInteger(maxCallPct) && maxCallPct >= 0 && maxCallPct <= 100 &&
              <p aria-live="polite" className="font-medium tabular-nums">Up to {allowance(sizes.development)} development
                {sizes.regression > 0 && " · " + allowance(sizes.regression) + " known regressions"}
                {sizes.validation > 0 ? " · " + allowance(sizes.validation) + " validation" : " · No validation cases"}</p>}
            <p className="text-xs text-muted-foreground">The limit applies separately to each replay split. Future traffic can exceed it.</p>
          </div>
          <div className="grid min-w-0 gap-2 border-t pt-3">
            <label className="flex items-center justify-between gap-2 font-medium">
              Estimate reranking gain
              <Switch checked={gain} onCheckedChange={checked => {
                action.clear(); setGain(checked)
                if (!checked) { setReliability(false); setRecall(false); setJoint(false) }
              }} />
            </label>
            <p className="text-xs text-muted-foreground">For each request, weigh the chance of a fix against the risk of losing a correct answer and the extra cost.</p>
            {gain && <>
              <div className="grid min-w-0 gap-3 @sm:grid-cols-2">
                <label className="grid min-w-0 gap-1.5">Loss weight
                  <Input type="number" min={1} max={100} step="any" required value={lossWeight} onChange={event => { action.clear(); setLossWeight(event.target.value) }} />
                </label>
                <label className="grid min-w-0 gap-1.5">Cost weight
                  <Input type="number" min={0} max={100} step="any" required value={costWeight} onChange={event => { action.clear(); setCostWeight(event.target.value) }} />
                </label>
              </div>
              <p className="text-xs text-muted-foreground">One fix earns one point. Set the points to subtract for each lost answer (1–100) and each unit of extra cost (0–100). Only positive scores above the learned threshold qualify.</p>
              <label className="flex items-center justify-between gap-2 font-medium">
                Check confidence reliability
                <Switch checked={reliability} onCheckedChange={checked => { action.clear(); setReliability(checked) }} />
              </label>
              <p className="text-xs text-muted-foreground">When a group has little evidence and the fast answer has low confidence, Yoomi also uses fix and loss rates from other low-confidence cases.</p>
              <label className="flex items-center justify-between gap-2 font-medium">
                Optimize candidates and P95
                <Switch checked={joint} onCheckedChange={checked => {
                  action.clear(); setJoint(checked)
                  if (checked) setRecall(false)
                }} />
              </label>
              <p className="text-xs text-muted-foreground">Compare shortlist strategies and learn when to rerank. At least 95% of requests in each split must finish within your time limit.</p>
              {joint && <>
                <label className="grid gap-1.5">Maximum P95 (ms)
                  <Input type="number" min={0} step="any" required value={maxP95} aria-invalid={invalidP95}
                    onChange={event => { action.clear(); setMaxP95(event.target.value) }} />
                </label>
                {invalidP95 && <p role="alert" className="text-xs text-warning">Enter a P95 limit above zero.</p>}
                <p className="text-xs text-muted-foreground">On every case, record <code>fastMs</code> for the fast answer and <code>elapsedMs</code> for the full request with reranking. Include the original <code>candidates</code> and <code>cost</code>.</p>
                <p className="text-xs text-muted-foreground">Add a <code>variants</code> object keyed by strategy name. Each variant needs <code>candidates</code>, <code>cost</code>, <code>reranked</code>, total <code>elapsedMs</code> and an optional <code>advantage</code>.</p>
              </>}
              <label className="flex items-center justify-between gap-2 font-medium has-disabled:text-muted-foreground">
                Expand uncertain shortlists
                <Switch disabled={joint} checked={recall} onCheckedChange={checked => { action.clear(); setRecall(checked) }} />
              </label>
              {(recall || joint) && <>
                <label className="grid gap-1.5">Maximum extra candidate cost (%)
                  <Input type="number" min={0} max={100} required value={extraLimit} onChange={event => { action.clear(); setExtraLimit(event.target.value) }} />
                </label>
                {joint ? <p className="text-xs text-muted-foreground">Limit extra cost compared with the original lists on the same calls.</p> :
                  <p className="text-xs text-muted-foreground">For each request, provide <code>candidates</code> and <code>cost</code>. Add an <code>expanded</code> object with a larger candidate list, total cost, reranked label and optional advantage. Each rerank uses just one list.</p>}
              </>}
              <p className="text-xs text-muted-foreground">{reliability || recall
                ? <>Supply a separate <code>evidence</code> array. Add <code>confidence</code> beside <code>signals</code> on every case, including evidence. Use a score from 0 to 1 available before reranking. Higher values favor the fast answer.</>
                : joint ? <>Supply a separate <code>evidence</code> array with the same strategies and timings.</>
                : <>Use optional <code>evidence</code> records to estimate rates separately from development.</>}</p>
            </>}
          </div>
          <div className="grid min-w-0 gap-2 border-t pt-3">
            <label className="flex items-center justify-between gap-2 font-medium">
              Verify reranked answers
              <Switch checked={verify} onCheckedChange={checked => { action.clear(); setVerify(checked) }} />
            </label>
            <p className="text-xs text-muted-foreground">Keep the fast answer unless the new answer scores high enough to replace it.</p>
            {verify && <p className="text-xs text-muted-foreground">Add <code>advantage</code> to each case outside <code>signals</code>. Subtract the reranker’s score for the fast answer from its score for the proposed answer. Missing scores keep the fast answer. Rejected changes still count toward cost.</p>}
          </div>
          <div className="space-y-2 border-t pt-3">
            <p>Development cases set the thresholds. Routing must improve accuracy there and on separate validation cases.</p>
            {!!sizes?.regression && <p>Yoomi rules out policies that fail known cases before checking one policy on validation.</p>}
            <p>Every correct fast answer must stay correct. Mark a case <code>"required": true</code> if it must pass even when the fast answer is wrong.</p>
          </div>
          {project && sizes && !sizes.example && <SaveReport checked={save} onChange={setSave} />}
          <ProblemNote problem={action.problem} />
          <Button type="submit" loading={action.going} disabled={!data.trim() || invalidP95}><Play />Run routing</Button>
        </section>
      </fieldset>
    </form>
  </>
}

export function GoalRouting({ project }: { project: string | null }) {
  const { data, problem, reload } = useCall<Setup>("route_example")
  return data ? <Editor example={data} project={project} /> : problem ?
    <ProblemNote problem={problem}><Button size="sm" onClick={reload}>Retry</Button></ProblemNote> :
    <p role="status">Loading routing example…</p>
}
