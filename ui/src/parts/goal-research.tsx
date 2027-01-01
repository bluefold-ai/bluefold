import { ExternalLink } from "lucide-react"
import { SectionHeader } from "@/components/ui/page-header"
import { count } from "@/lib/words"

type Source = { title: string; url: string; origin: string; note?: string }
type Proposal = {
  method: string; layer: string; trial?: string
  hypothesis: string; test: string; risk: string; evidence: Source[]
}
export type Research = {
  enabled: boolean; proposals: Proposal[]; warnings: string[]
  librarySearch?: { status: string; count: number }[]
  diagnosis: {
    status: "research" | "continue" | "stop"; reason: string; layers: string[]
    staleTrials: number; unresolved: number; recoverable: number; uncovered: number
    limitsMissed?: string[]; rejections?: Record<string, number>
  }
}

const methods: Record<string, string> = {
  tfidf: "Word and character TF-IDF", ridge: "Ridge classification", selective: "Selective routing",
  rerank: "Cross-encoder reranking", catalog: "Hybrid retrieval", encoder: "Sentence encoder", profile: "Kernel profiling",
}

export const explainLimit = (reason: string) => reason.replace("requiredFailures above maximum", "One or more required cases failed")

function sourceUrl(raw: string) {
  try {
    const url = new URL(raw)
    if (["https:", "http:"].includes(url.protocol) && !url.username && !url.password) return url.href
  } catch { /* Keep the citation readable without an external link. */ }
}

function Alternative({ proposal, outcome }: { proposal: Proposal; outcome?: string }) {
  const { method, layer, trial, hypothesis, test, risk, evidence } = proposal
  return <li>
    <details>
      <summary className="cursor-pointer rounded-sm py-2 focus-ring">
        <span className="font-medium">{methods[method] ?? method}</span>
        <span className="text-xs text-muted-foreground"> · {layer} · {trial ?? "Proposed only"}</span>
        {outcome && <span className="text-xs font-medium"> · {outcome}</span>}
      </summary>
      <dl className="mb-3 grid min-w-0 gap-x-4 gap-y-1 border-l-2 border-action pl-3 text-xs leading-5 @lg:grid-cols-[auto_1fr]">
        <dt className="font-medium">Hypothesis</dt><dd>{hypothesis}</dd>
        <dt className="font-medium">Test</dt><dd>{test}</dd>
        <dt className="font-medium">Risk</dt><dd>{risk}</dd>
        <dt className="font-medium">Sources</dt>
        <dd>
          <ul className="space-y-1">
            {evidence.map(source => {
              const href = sourceUrl(source.url)
              return <li key={source.url}>
                {href ? <a className="rounded-sm text-action-ink underline underline-offset-2 focus-ring"
                  href={href} target="_blank" rel="noreferrer">
                  {source.title} <ExternalLink aria-hidden="true" className="inline size-3" />
                </a> : source.title}
                <span className="text-muted-foreground"> · {source.origin}</span>
                {source.note && <p className="text-muted-foreground">{source.note}</p>}
              </li>
            })}
          </ul>
        </dd>
      </dl>
    </details>
  </li>
}

export function ResearchSummary({ research, builtin, history, selected }: {
  research: Research; builtin: boolean; history: { name: string; accepted: boolean }[]; selected: string | null
}) {
  const { diagnosis, enabled, proposals, warnings, librarySearch = [] } = research
  const { reason, layers, staleTrials, unresolved, recoverable, uncovered, limitsMissed = [], rejections = {} } = diagnosis
  const beforeResearch = proposals.some(proposal => proposal.trial)
  const baselineOnly = history.length === 0
  const description = baselineOnly ? "No candidate completed the development check. The scores above describe the baseline." : reason
  const queries = librarySearch.filter(search => search.status === "ok")
  return <section aria-label="Development diagnosis" className="grid min-w-0 gap-2 rounded-lg bg-muted/40 p-4">
    <SectionHeader title={beforeResearch ? "Development diagnosis before research" : "Development diagnosis"} description={description}
      actions={builtin && <span className="text-xs text-muted-foreground">Auto research {enabled ? "on" : "off"}</span>} />
    {!baselineOnly && (unresolved > 0 || staleTrials > 0) && <p className="text-xs tabular-nums">
      {count(staleTrials, "consecutive rejection")} · {unresolved} unresolved
      {unresolved > 0 && <span className="text-muted-foreground"> · {recoverable} passed by another model · {uncovered} never solved</span>}
    </p>}
    {limitsMissed.length > 0 && <p className="text-xs text-warning">{limitsMissed.map(explainLimit).join(" · ")}</p>}
    {!baselineOnly && Object.keys(rejections).length > 0 && <details className="text-xs">
      <summary className="cursor-pointer rounded-sm focus-ring">Why trials were rejected</summary>
      <ul className="mt-1 text-muted-foreground">{Object.entries(rejections).map(([reason, n]) =>
        <li key={reason}>{explainLimit(reason)} · {count(n, "trial")}</li>)}</ul>
    </details>}
    {!baselineOnly && layers.length > 0 && <p className="text-xs">Areas to explore · {layers.join(", ")}</p>}
    {!baselineOnly && builtin && !enabled && diagnosis.status === "research" && <p className="text-xs text-muted-foreground">
      Enable Generate candidates and Auto research in setup to try alternatives on the next run.
    </p>}
    {warnings.map((warning, index) => <p key={index} className="text-xs text-warning">{warning}</p>)}
    {proposals.length > 0 && <>
      <h3 className="mt-1 font-medium">Research alternatives</h3>
      {queries.length > 0 && <p className="text-xs text-muted-foreground">Local library · {queries.filter(query => query.count > 0).length} of {count(queries.length, "search", "searches")} found matches</p>}
      <ol className="divide-y border-y" aria-label="Research alternatives">
        {proposals.map(proposal => {
          const row = history.find(row => row.name === proposal.trial)
          const outcome = row && (row.name === selected ? "Selected" : row.accepted ? "Accepted" : "Rejected")
          return <Alternative key={proposal.method} proposal={proposal} outcome={outcome} />
        })}
      </ol>
    </>}
  </section>
}
