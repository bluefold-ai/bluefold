import type { Measure } from "./investigation"

export const reasons = {
  improved: "Favorable direction", regressed: "Worse than baseline", flat: "No change", below: "Below minimum improvement",
  failed: "Failed requests or run failure", preemptions: "More preemptions", quality: "Validation loss rose",
  mismatch: "Inconclusive · configuration changed", load: "Inconclusive · inactive or changed request rate",
  unmatched: "Inconclusive · request rate unavailable", inputMix: "Input token mix shifted",
  outputMix: "Output token mix shifted", lostCounter: "Candidate lost a baseline counter", zero: "Zero baseline · relative gain unavailable",
}
type Outcome = keyof typeof reasons
export type Observation = {
  paired?: boolean; steps?: number[]; validation?: number[]
  id: string; action: string; metric: Measure; before: number; after: number; gain: number
  outcome: Outcome; at: string; load?: number[]; setting?: string; values?: number[]
  preemptions?: number[]; peakFailures?: number[]; inputSize?: number[]; outputSize?: number[]; flags?: Outcome[]
  goal?: number; samples?: [number[], number[]]; times?: number[]
}

// Group identical directions and targets. Keep paired evidence separate from
// trends within one job and never combine measurements with different units.
export function repeatedChanges(rows: Observation[], stage: string) {
  const groups = new Map<string, Observation[]>()
  for (const row of rows) {
    if (row.action !== stage || !row.setting || !row.values) continue
    const id = JSON.stringify([row.metric, !!row.paired, row.setting, row.values, row.goal ?? 0])
    const group = groups.get(id) ?? []
    group.push(row)
    groups.set(id, group)
  }
  return [...groups.values()].map(group => {
    const improved = group.filter(r => r.outcome === "improved").length
    const setbacks = group.filter(r => ["failed", "regressed", "quality", "preemptions"].includes(r.outcome))
    const other = group.length - improved - setbacks.length
    const suggestion = setbacks.length && improved ? "Mixed results. Reproduce the regression before repeating this change." :
      setbacks.length ? "Investigate the previous regression before retrying this setting." :
      improved > 1 ? "Repeat on held-out cases and check quality before adopting this setting." :
      !improved ? "Match the workload and controls before interpreting the result." : "Collect an independent repeat."
    return { row: group[0], count: group.length, improved, setbacks: setbacks.length, other, suggestion,
      warning: setbacks.length ? reasons[setbacks[0].outcome] : undefined }
  })
}
