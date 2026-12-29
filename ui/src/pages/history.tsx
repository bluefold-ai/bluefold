import { useWorkspaceField } from "@/parts/workspace-memory"
import { matching, NoMatches, RecordSearch } from "@/parts/model-review"
import { ReportLink } from "@/parts/report-link"
import { ReadingMethod } from "@/parts/reading-source"
import { useState } from "react"
import { ArrowUpRight } from "lucide-react"
import { call, useAction, useCall, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { SectionHeader } from "@/components/ui/page-header"
import { ago } from "@/lib/words"
import { repeatedWorkflow } from "@/parts/agent-scorecard"
import { cycleLink } from "@/parts/cycle"
import { decisionLabels, formatIterationValue, type Iteration } from "@/parts/iteration"
import { ProblemNote } from "@/parts/state"
import { EvidenceSummary, SuiteSummary } from "@/parts/suite-result"
import { changeKinds, changeMetrics, type TraceSummary } from "@/parts/trace"
import type { ResearchAction } from "@/parts/assistance"
import { at } from "@/route"
import { PatchDetails } from "@/parts/harness-patch"

export function History({ project, research, traces, decisionId }: { decisionId?: string; project: string; research: ResearchAction; traces: TraceSummary[] }) {
  const { data, problem, reload } = useCall<Iteration[]>("iterations", { project })
  const [remove, setRemove] = useState<Iteration>()
  const action = useAction()
  const [query, setQuery] = useWorkspaceField("decisions.query", "")
  const fields = (r: Iteration) => [r.source.name, r.source.version, r.candidate.version, decisionLabels[r.decision],
    r.proposal, r.target, r.note, r.paper?.title,
    ...(r.reading && "quote" in r.reading.excerpt ? [r.reading.excerpt.title, r.reading.excerpt.quote] : [])]
  const matches = matching(query)
  const visible = data?.filter(r => decisionId ? r.id === decisionId : matches(fields(r)))
  return <section aria-label="Decision history" className="grid min-w-0 gap-3 text-xm">
    <SectionHeader title="Decision history" description="A decision records your assessment. It leaves the running agent unchanged." />
    <ProblemNote problem={problem} />
    {data?.length === 0 && <div className="border-t border-border py-5">
      <p className="mb-3 text-muted-foreground">No decisions yet. Verify a planned change and record whether to keep, revise, or revert it.</p>
      <Button variant="outline" asChild><a href={cycleLink("verify")}>Review changes</a></Button>
    </div>}
    {decisionId && <div className="flex flex-wrap items-center gap-2">
      {data && !data.some(row => row.id === decisionId) && <span>This decision is no longer available.</span>}
      <Button asChild variant="link" size="sm"><a href={cycleLink("repeat")}>All decisions</a></Button>
    </div>}
    {!decisionId && data && (data.length > 1 || query) && <RecordSearch label="Search decisions, versions and notes" query={query}
      suggestions={() => visible?.flatMap(fields) ?? []} change={setQuery} total={data.length} found={visible?.length ?? 0} />}
    {!decisionId && !!data?.length && !visible?.length && <NoMatches reset={() => setQuery("")} />}
    {visible?.map(row => {
      const { source, candidate, decision, metric, paper } = row
      const next = decision === "revert" ? source : candidate
      const compare = [source, candidate].map(s => formatIterationValue(metric, s.value))
      // Saving clears the original plan, advancing its revision once.
      const changed = [source, candidate].some(s => traces.find(t => t.id === s.id)?.revision !== s.revision + Number(s === source))
      const regressions = row.suite?.regressions?.flatMap(ref =>
        traces.find(t => t.id === ref.id && t.revision === ref.revision) ?? []) ?? []
      return <article className="grid min-w-0 gap-3 border-t border-border py-4 [overflow-wrap:anywhere]" key={row.id}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">{source.name} · {decisionLabels[decision]}</h3>
          <time className="text-xs text-muted-foreground" title={new Date(row.createdAt).toLocaleString("en")}>{ago(row.createdAt)}</time>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-muted-foreground">
          <span>{source.version} → {candidate.version}</span>
          <span>{row.suite && repeatedWorkflow(row.suite) && "This case · Selected attempt · "}{changeMetrics[metric]} · {metric === "reliability" ? compare[0] : compare.join(" → ")}</span>
          {metric !== "correctness" && <span>Task · {source.outcome} → {candidate.outcome}</span>}
          {source.example && <span>Sample</span>}{candidate.promptTrial && <span>{candidate.trialEdited ? "Edited trial" : "Text-only trial"}</span>}
        </div>
        {row.suite ? <SuiteSummary result={row.suite} regressions={regressions} saved /> : <EvidenceSummary evidence={undefined} saved />}
        <dl className="grid gap-x-4 gap-y-2 sm:grid-cols-[8rem_minmax(0,1fr)]">
          <dt className="text-muted-foreground">{changeKinds[row.kind]}</dt><dd className="whitespace-pre-wrap">{row.proposal}</dd>
          {row.harness && <><dt className="text-muted-foreground">Harness</dt><dd className="min-w-0"><PatchDetails patch={row.harness.patch} /></dd></>}
          {row.target && <><dt className="text-muted-foreground">Target</dt><dd>{row.target}</dd></>}
          <dt className="text-muted-foreground">Decision notes</dt><dd className="whitespace-pre-wrap">{row.note}</dd>
          {row.reportId && <><dt className="text-muted-foreground">Research</dt><dd><ReportLink id={row.reportId} /></dd></>}
          {paper && <><dt className="text-muted-foreground">Reference</dt><dd><button className="text-left underline underline-offset-2 focus-ring"
            onClick={() => research({ back: at("cycle", "repeat"), keywords: paper.id, question: "", paperId: paper.id })}>{paper.title} · arXiv {paper.id}</button></dd></>}
        </dl>
        {row.reading && <ReadingMethod source={row.reading} />}
        {changed && <p className="text-xs text-muted-foreground">A trace changed since this decision. The figures above reflect the saved comparison.</p>}
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" asChild><a href={cycleLink("improve", next.id)}>Plan next change<ArrowUpRight /></a></Button>
          <Button variant="ghost" size="sm" asChild><a href={at("eval", next.id)}>Inspect {next.version}</a></Button>
          <Button variant="ghost" size="sm" className="ml-auto" onClick={() => { action.clear(); setRemove(row) }}>Delete decision…</Button>
        </div>
      </article>
    })}
    <Dialog open={!!remove} onOpenChange={v => { if (!v && !action.going) setRemove(undefined) }}>
      <DialogContent><DialogHeader><DialogTitle>Delete decision?</DialogTitle>
        <DialogDescription>Remove the decision and notes for {remove?.source.name} from this project. Both traces will remain. This cannot be undone.</DialogDescription></DialogHeader>
        <ProblemNote problem={action.problem} />
        <DialogFooter><Button variant="outline" onClick={() => setRemove(undefined)}>Cancel</Button>
          <Button variant="destructive" disabled={action.going} onClick={() => void action.run(async () => {
            if (remove) await call("delete_iteration", { project, id: remove.id })
            setRemove(undefined); reload()
          })}>Delete decision</Button></DialogFooter>
      </DialogContent>
    </Dialog>
  </section>
}

export function ModelHistory({ runs }: { runs: Run[] }) {
  const [query, setQuery] = useWorkspaceField("model-history.query", "")
  const runFields = (r: Run) => [r.run, r.origin, r.method, r.state, r.model]
  const matches = matching(query)
  const visible = runs.filter(r => matches([...runFields(r), r.userNote]))
  return <section className="grid min-w-0 gap-3 text-xm">
    <SectionHeader title="Training history" description="Compare practice results on the same data split before choosing the next run." />
    {(runs.length > 1 || query) && <RecordSearch label="Find a training run" query={query} change={setQuery} total={runs.length}
      suggestions={() => [...visible.flatMap(runFields), ...visible.map(r => r.userNote)]} found={visible.length} />}
    {runs.length > 0 && !visible.length && <NoMatches reset={() => setQuery("")} />}
    {visible.map(run => <a href={at("runs", run.run)} key={run.run} className="flex min-w-0 flex-wrap justify-between gap-2 border-t border-border py-3 focus-ring hover:underline">
      <span className="truncate">{run.run} · {run.method?.toUpperCase() ?? run.origin}</span>
      <span className="text-muted-foreground">{run.state}{run.practiceLossAfter != null && " · loss " + run.practiceLossAfter.toPrecision(4)}</span>
    </a>)}
  </section>
}
