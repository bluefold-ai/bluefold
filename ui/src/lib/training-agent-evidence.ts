import type { TrainingReport } from "../parts/training-workflow"
import type { Check, Evidence, Investigation } from "./inference-agent-evidence"

const stages = { data: "Data", recipe: "Recipe", train: "Training", validate: "Validation", verify: "Verification" }
type Stage = keyof typeof stages
type Summary = TrainingReport["metrics"][number]
type Series = NonNullable<TrainingReport["metricSeries"]>[number]
type Values = Record<string, number | boolean>
const methods = ["SFT", "DPO", "GRPO", "PPO", "ORPO", "IPO", "KTO", "RLOO", "CPO", "RM", "RLHF", "RL"]
const tunings = ["LoRA", "QLoRA", "Full", "Freeze"]
const settings = ["learningRate", "batch", "maxSteps", "epochs", "seed", "maxLength", "loraR", "loraAlpha", "evalEvery"]
// Per-step tags in bluefold/logs.py, plus normalized native MLX names.
const trainingLoss = ["train/loss", "loss", "training/loss", "train/gpt_loss", "train/loss_mean"]
const validationLoss = ["eval/loss", "eval_loss", "val/loss", "val_loss", "validation/loss", "validation/val_loss",
  "eval/eval gpt_loss", "eval/gpt_loss", "eval_metrics/eval_loss", "evalloss"]

// Only fixed labels and named numeric fields leave this module. Never copy
// arbitrary tags, recipe strings, findings, identifiers or answer objects.
function row(stage: Stage, label: string, fields: Record<string, unknown>, step?: number): Evidence {
  const metrics: Values = {}
  for (const [k, v] of Object.entries(fields)) {
    if (typeof v === "boolean" || typeof v === "number" && Number.isFinite(v)) metrics[k] = v
  }
  return { stage, label, metrics, ...(step != null && Number.isSafeInteger(step) && step >= 0 && { step }) }
}
const measured = (r: Evidence) => Object.keys(r.metrics).length > 0

function trend(stage: Stage, label: string, m: Summary) {
  return row(stage, label, {
    readings: m.count, firstStep: m.firstStep, first: m.first, lastStep: m.lastStep, last: m.last,
    bestStep: m.bestStep, best: m.best,
  }, m.lastStep)
}

function practice(report: TrainingReport) {
  const { comparison: pair, practice: scores } = report
  const [before, after] = pair?.scores ?? [scores["practice-before"], scores.practice]
  const score = (label: string, s?: typeof before) => row("verify", label, {
    rows: s?.rows, matches: s?.matches, practiceLoss: s?.practiceLossAfter,
  })
  const rows = [score(pair ? "Parent run practice totals" : "Base model practice totals", before),
    score("Candidate practice totals", after)]
  if (pair && ["maxSteps", "learningRate", "batch"].includes(pair.setting)) {
    rows.unshift(row("verify", "Matched inputs, one setting changed - " + pair.setting, {
      before: pair.before, after: pair.after,
    }))
  }
  return rows.filter(measured)
}

// The chart contains sampled points. A value is included only at its actual
// step. Never join by array index, interpolate a missing point or fold a
// whole-run mean (train_loss) into the per-step objective.
type Samples = Map<number, Values>
function insert(data: Samples, name: string, points: [number, number][]) {
  for (const [step, value] of points) {
    if (!Number.isSafeInteger(step) || step < 0 || !Number.isFinite(value)) continue
    if (name.endsWith("Ratio") && (value < 0 || value > 1)) continue
    const point = data.get(step) ?? {}
    point[name] = value
    data.set(step, point)
  }
}

function seriesReader(series: Series[]) {
  return (into: Samples, name: string, phase: Series["phase"], tags: string[]) => {
    const matches = series.filter(s => s.phase === phase && tags.includes(s.key))
    if (matches.length === 1) insert(into, name, matches[0].points)
  }
}

function samples(stage: Stage, label: string, data: Samples, preferred?: number, steps = [...data.keys()]) {
  steps.sort((a, b) => a - b)
  // Reserve room for the lowest validation loss even in a long log.
  const selected = steps.length <= 6 ? steps : [...new Set([
    steps[0], steps[Math.floor(steps.length / 2)], steps.at(-3)!, steps.at(-2)!, steps.at(-1)!,
    ...(preferred != null && steps.includes(preferred) ? [preferred] : []),
  ])].sort((a, b) => a - b)
  return selected.map(step => row(stage, label, { step, ...data.get(step) }, step))
}

function localCurves(report: TrainingReport, low?: number) {
  const add = seriesReader(report.metricSeries ?? [])
  const validation: Samples = new Map()
  add(validation, "validationLoss", "validate", validationLoss)
  add(validation, "validationTokenAccuracyRatio", "validate",
    ["eval_mean_token_accuracy", "eval/mean_token_accuracy", "validation/mean_token_accuracy", "val/mean_token_accuracy", "val_mean_token_accuracy"])
  const validationSteps = [...validation.keys()]
  const objective = (data: Samples) => {
    add(data, "trainingLoss", "train", trainingLoss)
    add(data, "trainTokenAccuracyRatio", "train", ["train/mean_token_accuracy", "mean_token_accuracy", "training/mean_token_accuracy"])
  }
  objective(validation)
  const optimization: Samples = new Map()
  add(optimization, "loggedLearningRate", "train", ["learning_rate", "learningrate", "lr", "train/lr", "train/learning_rate"])
  add(optimization, "gradientNorm", "train", ["grad_norm", "gradnorm", "train/grad_norm"])
  add(optimization, "entropy", "train", ["entropy", "train/entropy"])
  add(optimization, "processedTokens", "train", ["num_tokens", "train/num_tokens"])
  add(optimization, "globalBatchSize", "train", ["global_batch_size", "train/global_batch_size"])
  const optimizerSteps = [...optimization.keys()]
  objective(optimization)
  return {
    validation: samples("validate", "Validation step with available same-step training readings", validation, low, validationSteps),
    optimizer: samples("train", "Sampled training step and logged optimizer readings", optimization, low, optimizerSteps),
    objective: !optimizerSteps.length && !validationSteps.length && optimization.size >= 3
      ? samples("train", "Sampled training objective without validation", optimization) : [],
  }
}

const counters = [
  "gpuUtilizationPct", "memoryPct", "memoryUsedGiB", "memoryTotalGiB", "powerWatts", "stepSeconds",
  "tokensPerSecond", "tokensPerGpuSecond", "samplesPerSecond", "dataSeconds", "communicationSeconds",
  "batchTokens", "peakAllocatedGiB", "peakReservedGiB", "sampleAgeSeconds",
]

function hardware(report: TrainingReport) {
  const points: Samples = new Map()
  const readings = report.hardware?.metrics ?? []
  for (const name of counters) {
    const matching = readings.filter(m => m.key === name)
    if (matching.length === 1) insert(points, name, matching[0].points)
  }
  const peak = readings.find(m => m.key === "memoryPct")
  const peakStep = peak?.points.find(([, value]) => value === peak.max)?.[0]
  const totals = report.metrics.flatMap(m => {
    if (m.key !== "seconds" && m.key !== "tokens" || report.metrics.filter(t => t.key === m.key).length !== 1) return []
    return [trend("train", m.key === "seconds" ? "Elapsed seconds, may include validation" : "Recorded tokens seen", m)]
  }).filter(measured)
  return [...totals, ...samples("train", "Sampled step, device readings may include other jobs", points, peakStep)]
}

const policy = new Map([
  ["rewardAccuracy", "Preference accuracy (fraction)"], ["rewardMargin", "Preference margin"], ["reward", "Reward"],
  ["zeroRewardSpread", "Zero reward spread (fraction)"], ["completionTruncation", "Truncated completions (fraction)"],
  ["responseAtLimit", "Responses at length cap (fraction)"], ["kl", "Reported KL"], ["entropy", "Entropy"],
])

export function trainingEvidence(report: TrainingReport, stage: Stage, example: boolean): Investigation {
  const { recipe, metrics, data, step } = report
  const training = metrics.find(m => m.key === "loss")
  const validation = metrics.find(m => m.key === "evalLoss")
  const practiceRows = practice(report)
  const has = (code: string) => report.findings.some(f => f.code === code)
  const method = methods.find(m => m === recipe.method)
  const tuning = tunings.find(m => m === recipe.tuning)
  const rows = [
    row(stage, "Selected stage - " + stages[stage], {
      simulated: example, remoteMirror: report.remote, snapshotStep: step,
      hasValidationLoss: !!validation, hasPracticeTotals: practiceRows.some(r => "rows" in r.metrics && "matches" in r.metrics),
      linkedTrial: !!report.comparison, validationBehind: has("validation_behind"),
      nonFiniteMetric: has("not_a_number"), outOfMemory: has("out_of_memory"), timeLimit: has("time_limit"),
    }),
    row("recipe", ["Recorded settings", method, tuning].filter(Boolean).join(" · "), {
      ...Object.fromEntries(settings.map(k => [k, recipe.settings[k]])),
      ...(method && { methodIdentified: true }), ...(tuning && { tuningIdentified: true }),
    }),
    row("data", "Recorded split sizes", { trainingRows: data.train, practiceRows: data.practice }),
  ].filter(measured)
  if (training) {
    const series = report.metricSeries ?? []
    const aggregate = series.some(m => m.key === "train_loss") && !series.some(m => trainingLoss.includes(m.key))
    rows.push(trend("train", aggregate ? "Whole-run training loss" : "Training loss", training))
  }
  if (validation) rows.push(trend("validate", "Validation loss", validation))
  const policyRows = metrics.flatMap(m => {
    const label = policy.get(m.key)
    if (!label || metrics.filter(item => item.key === m.key).length !== 1) return []
    if (label.endsWith("(fraction)") && [m.first, m.last, m.best].some(v => v != null && (v < 0 || v > 1))) return []
    return [trend("train", label, m)]
  }).filter(measured)
  const curves = localCurves(report, validation?.bestStep ?? undefined)
  const checks: Check[] = [
    { id: "validation_curve", label: "Compare training and validation at recorded validation steps", rows: curves.validation },
    { id: "practice_scores", label: "Inspect practice totals and controls, without inferring individual regressions", rows: practiceRows },
    { id: "policy_signals", label: "Check preference, reward and policy trends against logged steps", rows: policyRows },
    { id: "optimizer_path", label: "Inspect the optimizer schedule and gradient readings by step", rows: curves.optimizer },
    { id: "training_curve", label: "Inspect intermediate training steps for changes in the objective", rows: curves.objective },
    { id: "hardware_window", label: "Check recorded time, token counts and available device metrics", rows: hardware(report) },
  ]
  const policyRun = !!method && method !== "SFT" || policyRows.some(r => r.label !== "Entropy")
  const hardwareSignal = report.hardware?.diagnosis || has("out_of_memory")
  const first = {
    data: "practice_scores", recipe: "optimizer_path", validate: "validation_curve", verify: "practice_scores",
    train: hardwareSignal ? "hardware_window" : policyRun ? "policy_signals" : "optimizer_path",
  }[stage]
  return {
    source: example ? "training_example" : "training", rows,
    checks: checks.filter(c => c.rows.length && (c.id !== "policy_signals" || policyRun))
      .sort((a, b) => Number(b.id === first) - Number(a.id === first)).slice(0, 4),
  }
}
