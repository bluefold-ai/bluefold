import type { Comparison, EvidencePair, Worker } from "./team"

function outcome({ baseline, candidate, evidence }: Comparison) {
  if (baseline.code !== 0 && candidate.code !== 0) return "Both checks failed"
  if (baseline.code !== 0) return "Baseline failed"
  if (candidate.code !== 0) return "Candidate failed"
  if (!evidence) return "Commands passed · No case data"
  if (evidence.verdict === "regression") {
    if (!evidence.lost) return "Regression detected"
    return evidence.lost + (evidence.lost === 1 ? " case regressed" : " cases regressed")
  }
  if (evidence.verdict !== "matched" || !evidence.total || evidence.passed == null || evidence.candidatePassed == null) return "Inconclusive"
  return evidence.passed + " → " + evidence.candidatePassed + " of " + evidence.total + " passed" +
    (evidence.workloadMatched ? "" : " · Workload ID missing")
}

// Use only the latest pair for this exact patch. A prior result stays in check history.
export function managerCheck(worker: Pick<Worker, "changed" | "applied" | "patchStamp" | "comparisons">) {
  if (!worker.changed.length) return
  const latest = worker.comparisons?.[0]
  if (!worker.patchStamp || worker.patchStamp !== latest?.stamp) {
    if (worker.applied) return { label: "Applied" }
    return { label: latest ? "Patch changed" : "Not checked" }
  }
  return {
    label: (worker.applied ? "Applied · " : "") + outcome(latest),
    warning: latest.baseline.code !== 0 || latest.candidate.code !== 0 || latest.evidence?.verdict !== "matched",
    saved: !!latest.memorySaved,
  }
}

// Compose an editable question locally. Never include commands, case IDs or raw logs.
export function checkQuestion(name: string, pair: EvidencePair) {
  const lines = ["What should we change next?", name + " · " + pair.verdict +
    (pair.workloadMatched ? " · matching workload" : " · workload match unconfirmed")]
  if (pair.total != null && pair.passed != null && pair.candidatePassed != null) {
    lines.push("Passes " + pair.passed + " → " + pair.candidatePassed + " of " + pair.total + " · lost " + (pair.lost ?? 0))
  }
  for (const metric of pair.metrics ?? []) {
    if (/^(p95_ms|ttft_ms|throughput|accuracy|memory_mb|cost|score|loss)$/.test(metric.name)) {
      lines.push(metric.name + " " + metric.before + " → " + metric.after)
    }
  }
  return lines.join("\n")
}
