import { useState } from "react"
import { Button } from "@/components/ui/button"
import { SectionHeader } from "@/components/ui/page-header"
import { count } from "@/lib/words"
import { ChangePlan } from "@/parts/change-plan"
import { cycleLink } from "@/parts/cycle"
import { HarnessOptimization } from "@/parts/harness-patch"
import { type HarnessFinding, type Trace } from "@/parts/trace"
import { at, go } from "@/route"

export function HarnessDiagnostics({ project, trace }: { project: string; trace: Trace }) {
  const [proposal, setProposal] = useState<HarnessFinding["proposal"]>(null)
  const [optimize, setOptimize] = useState("")
  const report = trace.harnessDiagnostics
  if (!report) return null
  const { metrics: m, findings } = report
  const coverage = [
    m.toolCalls ? m.comparable + " / " + count(m.toolCalls, "tool call") + " comparable" : null,
    m.peakInput != null ? "Peak input " + count(m.peakInput, "token") : null,
    m.cachedTokens != null ? "Cache reads " + count(m.cachedTokens, "token") : null,
  ].filter(Boolean)
  const canPlan = trace.use === "regression" && !trace.changeKind && !trace.trialEdited && !trace.promptTrial
  return <section aria-label="Harness diagnostics" className="grid min-w-0 gap-2 border-t border-border pt-4 text-xm [overflow-wrap:anywhere]">
    <SectionHeader title="Harness diagnostics" description={coverage.join(" · ") || undefined} />
    {findings.length ? <div className="divide-y divide-border">
      {findings.map(f => <div key={f.code} className="grid min-w-0 gap-1.5 py-3 first:pt-1 last:pb-1">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="mr-auto font-medium">{f.title}</h3>
          {canPlan && f.proposal && <div className="flex flex-wrap items-center gap-1.5">
            <Button variant="ghost" size="xs" className="text-muted-foreground" onClick={() => setProposal(f.proposal)}>Review experiment</Button>
            {!trace.workflowId && <Button variant="outline" size="xs" onClick={() => setOptimize(f.code)}>Optimize</Button>}
          </div>}
        </div>
        <p className="text-muted-foreground">{f.detail}</p>
        {!!f.steps.length && <div className="flex flex-wrap items-center gap-3">
          {f.steps.map(i => <Button key={i} asChild size="xs" variant="link">
            <a href={at("eval", trace.id, "harness", String(i + 1))} title={trace.events[i]?.label}>Step {i + 1}</a>
          </Button>)}
        </div>}
      </div>)}
    </div> : <p className="text-muted-foreground">
      {m.comparable >= 2 || m.measuredInputs >= 2 ? "No repeat or input growth signal in the measured steps." :
        "Too little detail to check for repeated work. Import tool calls with arguments or per-request token counts."}
    </p>}
    {findings.length > 0 && trace.changeKind &&
      <a className="w-fit underline underline-offset-2 focus-ring" href={cycleLink("improve", trace.id)}>Open existing plan</a>}
    {findings.length > 0 && trace.use === "none" && !trace.changeKind && !trace.workflowId &&
      <a className="w-fit underline underline-offset-2 focus-ring" href={at("eval", trace.id)}>Label a regression case to plan an experiment</a>}
    <details className="text-xs leading-relaxed text-muted-foreground">
      <summary className="w-fit cursor-pointer rounded-sm focus-ring hover:text-foreground">Evidence and limits</summary>
      <div className="mt-1 grid gap-1">
        <p>Loopomi compares tool names and arguments locally within the same scope. Repeats can be intentional. Missing arguments and unknown order limit what can be inferred.</p>
        <p>Recorded request inputs · {m.measuredInputs} of {m.requests}. Input growth requires at least twice the first measured input and 1,024 additional tokens in the same branch. Longer inputs may be necessary.</p>
        {m.cachedTokens == null && <p>Cache reads unavailable. Run totals alone cannot show cache use.</p>}
        <p>{m.agents ? <>Token counts on linked child requests · {m.childMeasured} of {m.childRequests}. Child usage can already be included in the run total.</>
          : "No explicit child agent steps recorded. Parent totals cannot establish delegation costs."} No savings are assumed.</p>
      </div>
    </details>
    {canPlan && optimize && <HarnessOptimization project={project} trace={trace} finding={optimize}
      close={() => setOptimize("")} reload={() => go("cycle", "improve", trace.id)} />}
    {canPlan && proposal && <ChangePlan project={project} trace={trace}
      suggestion={{ ...proposal, requestGoal: proposal.metric !== "correctness" }}
      close={() => setProposal(null)} reload={() => go("cycle", "improve", trace.id)} />}
  </section>
}
