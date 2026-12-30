import type { Evidence, Investigation } from "./inference-agent-evidence"

export type Outcome = "regressed" | "fixed" | "retained" | "failing" | "capped" | "unverified"
export type ResponseCounts = Record<"reference" | "baseline" | "candidate", {
  distinct: number; mostFrequent: number; blank: number
}>
export type PracticeReport = {
  example?: boolean; comparable: boolean; baseline: string | null
  practice: Record<Outcome, number> & { total: number; paired: number; before: number | null; after: number | null }
  loss: { before: number; after: number; delta: number } | null
  changes: { key: string; before: unknown; after: unknown }[]
  responseCounts?: ResponseCounts
}

const settings = ["maxSteps", "learningRate", "batch", "epochs", "maxLength", "loraR", "loraAlpha", "evalEvery", "seed", "maxNewTokens", "answersAtOnce", "timeLimitMinutes"]

// Aggregate only. Comparing two runs does not give the agent access to the
// prompts, completions, notes, run IDs or per-case identifiers on this page.
export function practiceEvidence(data: PracticeReport): Investigation {
  const p = data.practice
  const rows: Evidence[] = [
    { stage: "verify", label: "Paired practice comparison", metrics: {
      simulated: !!data.example, againstBaseModel: data.baseline == null, comparable: data.comparable,
      totalCases: p.total, pairedCases: p.paired, settingsChanged: data.changes.length,
      ...(p.paired && p.before != null && p.after != null ? { baselineMatches: p.before, candidateMatches: p.after } : {}),
    } },
    { stage: "verify", label: "Practice review requirements", metrics: {
      ...(p.paired > 0 && { hasRegression: p.regressed > 0, hasFix: p.fixed > 0 }),
      incompletePairs: p.paired !== p.total,
      passesPracticeGate: data.comparable && p.paired === p.total && p.fixed > 0 && p.regressed === 0,
    } },
  ]
  if (data.loss) rows.push({ stage: "verify", label: "Practice loss", metrics: {
    baseline: data.loss.before, candidate: data.loss.after, delta: data.loss.delta,
  } })
  const checks: Investigation["checks"] = []
  if (p.paired > 0) checks.push({ id: "paired_outcomes", label: "Count lost passes, fixes and unchanged answers", rows: [
    { stage: "verify", label: "Previously correct", metrics: { regressed: p.regressed, retained: p.retained } },
    { stage: "verify", label: "Previously incorrect", metrics: { fixed: p.fixed, stillFailing: p.failing } },
  ] })
  if (p.capped || p.unverified) checks.push({ id: "missing_pairs", label: "Check capped and unverified practice answers", rows: [
    { stage: "verify", label: "Excluded cases", metrics: { capped: p.capped, unverified: p.unverified } },
  ] })
  const counts = data.responseCounts
  if (p.paired && counts) checks.push({
    id: "answer_repetition", label: "Compare repeated answers with the reference distribution",
    rows: (["reference", "baseline", "candidate"] as const).map(key => {
      const { distinct, mostFrequent, blank } = counts[key]
      return { stage: "verify", label: "Answer counts - " + key,
        metrics: { paired: p.paired, distinctNonempty: distinct, mostFrequentNonempty: mostFrequent, blank } }
    }),
  })
  const changes = data.changes.flatMap(({ key, before, after }): Evidence[] =>
    settings.includes(key) && typeof before === "number" && typeof after === "number" &&
    Number.isFinite(before) && Number.isFinite(after)
      ? [{ stage: "recipe", label: "Setting changed - " + key, metrics: { before, after } }] : [])
  if (data.changes.length) {
    const changed = (...keys: string[]) => data.changes.some(c => keys.includes(c.key))
    checks.push({ id: "trial_controls", label: "Check evaluation conditions and changed settings", rows: [
      { stage: "recipe", label: "Recorded differences between runs", metrics: {
        answerEngineChanged: changed("engine"), modelChanged: changed("model", "revision"),
        promptFormatChanged: changed("template", "system", "thinking"), decodingChanged: changed("answersAtOnce", "maxNewTokens"),
        practiceDataChanged: changed("practice"), trainingDataChanged: changed("train"),
        trainingEnvironmentChanged: changed("method", "tool", "toolVersion", "device", "dtype", "dependencies"),
        numericChanges: changes.length,
      } },
      ...changes.slice(0, 7),
    ] })
  }
  return { source: data.example ? "training_example" : "training", rows, checks }
}

// A linked trial may improve the total while losing most baseline passes.
// Replace the two independent counts with verified pairs, even if pairing failed.
export function withPracticeEvidence(data: Investigation, report: PracticeReport): Investigation {
  const pair = practiceEvidence(report)
  const change = report.changes.length === 1 && report.changes[0]
  if (change && settings.includes(change.key) && typeof change.before === "number" && typeof change.after === "number"
    && Number.isFinite(change.before) && Number.isFinite(change.after)) {
    const key = change.key[0].toUpperCase() + change.key.slice(1)
    pair.rows[0].metrics["baseline" + key] = change.before
    pair.rows[0].metrics["candidate" + key] = change.after
  }
  const checks = data.checks.filter(c => c.id !== "practice_scores")
  return {
    source: data.source,
    rows: [...data.rows, ...pair.rows],
    checks: [...pair.checks.filter(c => c.id !== "trial_controls" || !report.comparable), ...checks].slice(0, 4),
  }
}

// Open the most actionable group in the cited row. Never forward case contents.
export function practiceFilter(row: Evidence): Outcome | "all" {
  const m = row.metrics
  if (m.regressed || m.hasRegression) return "regressed"
  if (m.capped) return "capped"
  if (m.unverified) return "unverified"
  if (m.fixed || m.hasFix) return "fixed"
  if (m.stillFailing) return "failing"
  if (m.retained) return "retained"
  return "all"
}
