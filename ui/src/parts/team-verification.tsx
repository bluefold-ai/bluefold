import { ArrowRight, CircleAlert, GitCompareArrows } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { EvidencePair, Worker } from "@/lib/team"
import { cn } from "@/lib/utils"

const metrics: Record<string, string> = {
  p95_ms: "P95 (ms)", ttft_ms: "TTFT (ms)", throughput: "Throughput", accuracy: "Accuracy",
  memory_mb: "Memory (MB)", cost: "Cost", score: "Score", loss: "Loss",
}

export function PairEvidence({ pair }: { pair: EvidencePair }) {
  return <section aria-label="Matched evidence" className="grid min-w-0 gap-2 border-l-2 border-border pl-3 text-xs">
    {pair.total != null && <p className="flex flex-wrap items-center gap-1 tabular-nums">
      Passed <strong>{pair.passed} → {pair.candidatePassed}</strong> of {pair.total} matched cases
      <span className="text-muted-foreground">· {pair.workloadMatched ? "Matching workload ID" : "Workload ID unreported"}</span>
    </p>}
    {pair.metrics?.map(m => {
      const hi = Math.max(Math.abs(m.before), Math.abs(m.after)) || 1
      const better = m.lower ? m.before > m.after : m.before < m.after
      const delta = m.before > 0 ? (m.after - m.before) / m.before : null
      return <div key={m.name} className="grid gap-1 tabular-nums">
        <div className="flex flex-wrap items-baseline justify-between gap-x-2">
          <span>{metrics[m.name] ?? m.name}</span>
          <span>{m.before} → {m.after}{delta != null && Number.isFinite(delta) &&
            <span className={cn("ml-2", better ? "text-action-ink" : m.after !== m.before && "text-warning")}>
              {delta.toLocaleString("en-US", { style: "percent", signDisplay: "exceptZero", maximumFractionDigits: 1 })}
            </span>}</span>
        </div>
        {m.before >= 0 && m.after >= 0 && <div aria-hidden className="grid gap-0.5">
          <div className="h-1 rounded bg-muted-foreground/50" style={{ width: m.before / hi * 100 + "%" }}/>
          <div className={cn("h-1 rounded", better ? "bg-action" : "bg-muted-foreground")} style={{ width: m.after / hi * 100 + "%" }}/>
        </div>}
      </div>
    })}
    {pair.verdict === "regression" ? <p className="text-warning [overflow-wrap:anywhere]"><CircleAlert className="mr-1 inline size-3.5"/>
      {pair.lost ? <>{pair.lost} previously passing {pair.lost === 1 ? "case failed" : "cases failed"}. Keep the baseline and replay {pair.lostCases?.join(", ")}
      {pair.lost > 8 ? " and the other regressions." : "."}</> : "Accuracy fell. Keep the baseline and check the evaluation before applying."}</p>
      : pair.verdict === "inconclusive" ? <p className="text-warning">{pair.reason || "No candidate cases passed. Investigate before applying."}</p>
        : <p className="text-muted-foreground">No lost passes in this pair. Repeat under the same load to confirm any gain.</p>}
  </section>
}

export function Verification({ worker, head, verify }: { worker: Worker; head: string; verify: () => void }) {
  const last = worker.comparisons?.[0]
  const same = last && last.stamp === worker.patchStamp
  const pair = same ? last.evidence : undefined
  const warning = !same || last.candidate.code !== 0 || pair?.verdict !== "matched"
  const label = !same ? last ? "Patch changed since the last check" : "Current patch untested" :
    last.candidate.code ? "Candidate check failed" : last.baseline.code ? "Baseline failed · No measured comparison" : !pair ? "Command completed · No matched metrics" :
      pair.verdict === "matched" ? "Checked on matching cases" : pair.verdict === "regression" ? "Regression detected" : "Inconclusive check"
  return <section aria-label="Patch verification" className="grid gap-2 rounded-lg border p-3 text-xs">
    <div className="flex flex-wrap items-center gap-2">
      <GitCompareArrows className="size-4 shrink-0"/>
      <strong className={cn("mr-auto font-medium", warning && "text-warning")}>{label}</strong>
      <Button variant="outline" size="xs" onClick={verify}>{last ? "Review checks" : "Test both versions"}<ArrowRight/></Button>
    </div>
    <p className="text-muted-foreground">Baseline {head.slice(0,8)} · Patch {worker.patchStamp?.slice(0,8) ?? "unavailable"}
      {same && " · Exit " + last.baseline.code + " → " + last.candidate.code}</p>
    {pair && <PairEvidence pair={pair}/>}
    {same && last.memorySaved && <p className="text-muted-foreground">Recorded in project memory · Review before reusing</p>}
  </section>
}
