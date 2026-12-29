import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { servingIssues, servingMetrics, type ServingRun } from "@/lib/serving-results"

type Metric = { identity: string; phase: string; unit: string; count: number; lastStep: number; last: number }
type Tracker = { format: string; axis: string; metric?: Metric }
type Props = { kind: "serving"; baseline: ServingRun; candidate?: ServingRun } |
  { kind: "training"; baseline: Tracker; candidate?: Tracker }

// Neither a tracker tag nor its displayed label is public. A named reward can embed project data.
const publicMetrics = new Set(`
loss train_loss loss_mean gpt_loss mean_token_accuracy aux_loss rewards/accuracies rewards/margins rewards/chosen
rewards/rejected logps/chosen logps/rejected logits/chosen logits/rejected reward reward/mean reward_std frac_reward_zero_std
critic/score/mean critic/rewards/mean critic/advantages/mean critic/returns/mean critic/values/mean critic/vf_explained_var
objective/rlhf_reward completions/mean_length completions/min_length completions/max_length completions/mean_terminated_length
completions/clipped_ratio response_length/mean response_length/clip_ratio response/aborted_ratio prompt_length/mean
prompt_length/clip_ratio tools/call_frequency tools/failure_frequency kl actor/kl objective/kl entropy actor/entropy
objective/entropy policy_loss actor/pg_loss actor/pg_clipfrac clip_ratio/region_mean clip_ratio/low_mean clip_ratio/high_mean
sampling/sampling_logp_difference/mean sampling/importance_sampling_ratio/mean learning_rate grad_norm actor/grad_norm actor/lr
epoch global_batch_size loss_scale skipped_steps skipped_iterations nan_iterations num_tokens num_input_tokens_seen tokens
tokens_per_second train_tokens_per_second samples_per_second running_samples_per_second tflops_per_gpu consumed_samples
train_samples_per_second step_time step_time_ms timing_s/communication communication_time_ms timing_s/data data_time_ms
elapsed_seconds perf/total_num_tokens perf/time_per_step perf/throughput timing_s/step timing_s/gen timing_s/update_actor
timing_s/update_critic memory allocated_gib watts_per_gpu joules_per_iteration_per_gpu gpu/memory_gib gpu/memory_total_gib
gpu/memory_used_mib gpu/memory_total_mib gpu/memory_used_pct gpu/memory_usage gpu/utilization_pct gpu/memory_busy_pct
gpu/power_w gpu/temperature_c gpu/sm_clock_mhz gpu/sample_age_s system/memory_gib perf/max_memory_allocated_gb
perf/max_memory_reserved_gb perf/cpu_memory_used_gb`.trim().split(/\s+/))
const units = "calls GiB samples/s MiB MHz ratio W/GPU tokens tok/s/GPU W steps s °C J/iter/GPU tok/s ms % TFLOP/s/GPU samples".split(" ")
const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : null

function training({ format, axis, metric }: Tracker) {
  const source = ["MLflow SQLite", "MLflow API", "W&B history"].includes(format) ? format : "Tracker"
  const stepAxis = axis === "_step" ? "event" : "step"
  if (!metric) return { source, stepAxis, measurement: null }
  const name = metric.identity.replace(/^(train|validate)\//, "")
  const measure = publicMetrics.has(name) ? name : /^rewards\/[^/]+\/std$/.test(name) ? "custom_reward_std" :
    /^rewards\/[^/]+\/mean$/.test(name) ? "custom_reward_mean" : "unnamed"
  return { source, stepAxis, measurement: {
    measure, phase: metric.phase === "train" ? "train" : "validation", unit: units.includes(metric.unit) ? metric.unit : null,
    count: finite(metric.count), lastStep: finite(metric.lastStep), lastValue: finite(metric.last),
  } }
}

function serving(run: ServingRun) {
  return {
    source: ["AIPerf", "vLLM", "SGLang"].includes(run.format) ? run.format : "Serving",
    requestsPerSecond: run.rate === "Unlimited" || run.rate === "Trace" ? run.rate : finite(run.rate),
    concurrencyLimit: run.concurrency === "Unlimited" ? run.concurrency : finite(run.concurrency),
    measurements: servingMetrics.flatMap(([key, label]) => {
      const value = finite(run.metrics[key])
      return value != null || key === "failed" ? [{ key, label, value }] : []
    }),
  }
}

export function evidenceSummary(props: Props) {
  if (props.kind === "serving") {
    const { baseline, candidate } = props
    const issues = candidate ? servingIssues(baseline, candidate) : baseline.issues
    return { baseline: serving(baseline), candidate: candidate ? serving(candidate) : null,
      workloadWarnings: issues.length, failureCountsMissing: [baseline, candidate].some(r => r && r.metrics.failed == null) }
  }
  const baseline = training(props.baseline)
  const candidate = props.candidate ? training(props.candidate) : null
  return { baseline, candidate, alignment: !candidate ? "baseline_only" : !candidate.measurement ? "no_matching_metric" :
    candidate.stepAxis !== baseline.stepAxis ? "different_axes" :
    candidate.measurement.lastStep !== baseline.measurement?.lastStep ? "different_steps" : "same_final_step" }
}

const changes = ["Batch size", "Precision", "Kernel", "Scheduling", "Parallelism", "Learning rate", "Adapter", "Reward function"]
const controls = ["Hardware", "Model", "Workload", "Seed"]

function Preview(props: Props) {
  const [before, setBefore] = useState("")
  const [after, setAfter] = useState("")
  const [change, setChange] = useState("")
  const [fixed, setFixed] = useState<string[]>([])
  const valid = (s: string) => /^[a-f0-9]{7,40}$/i.test(s)
  const invalid = [before, after].some(s => s && !valid(s))
  const text = JSON.stringify({
    schema: "bluefold.evidence.v1", kind: props.kind, verification: "unverified",
    userReported: { baselineCommit: valid(before) ? before : null, candidateCommit: valid(after) ? after : null,
      intendedChange: changes.includes(change) ? change : null, heldConstant: controls.filter(key => fixed.includes(key)) },
    ...evidenceSummary(props),
  }, null, 2) + "\n"
  function download() {
    const url = URL.createObjectURL(new Blob([text], { type: "application/json;charset=utf-8" }))
    const a = document.createElement("a")
    a.href = url
    a.download = "loopomi-" + props.kind + "-evidence.json"
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 30000)
  }
  return <>
    <DialogHeader>
      <DialogTitle>Preview evidence note</DialogTitle>
      <DialogDescription>Only the JSON below is downloaded. Optional controls are self-reported. These measurements do not verify quality or causality.</DialogDescription>
    </DialogHeader>
    <div className="grid min-w-0 gap-2 text-xs">
      <div className="grid min-w-0 gap-2 sm:grid-cols-2">
        <label>Baseline commit<Input size="sm" value={before} onChange={e => setBefore(e.target.value)} maxLength={40} autoComplete="off" placeholder="7–40 hex digits" /></label>
        {props.candidate && <label>Candidate commit<Input size="sm" value={after} onChange={e => setAfter(e.target.value)} maxLength={40} autoComplete="off" placeholder="7–40 hex digits" /></label>}
      </div>
      {invalid && <p role="alert" className="text-destructive">Use 7–40 hexadecimal digits or leave the commit blank.</p>}
      <label className="flex flex-wrap items-center gap-2">Intended change
        <select className="rounded-md border bg-background px-2 py-1.5 focus-ring" value={change} onChange={e => setChange(e.target.value)}>
          <option value="">Unspecified</option>{changes.map(item => <option key={item}>{item}</option>)}
        </select>
      </label>
      <fieldset className="flex min-w-0 flex-wrap gap-x-4 gap-y-1">
        <legend className="mb-1">Held constant</legend>
        {controls.map(key => <label key={key} className="flex items-center gap-1"><input type="checkbox" checked={fixed.includes(key)}
          onChange={e => setFixed(e.target.checked ? [...fixed, key] : fixed.filter(k => k !== key))} />{key}</label>)}
      </fieldset>
    </div>
    <pre aria-label="Evidence JSON" tabIndex={0} className="max-h-64 min-w-0 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</pre>
    <Button type="button" disabled={!!invalid} onClick={download} className="justify-self-end">Download JSON</Button>
  </>
}

export function EvidenceNote(props: Props) {
  return <Dialog>
    <DialogTrigger asChild><Button type="button" size="sm" variant="outline" className="justify-self-start">Export evidence</Button></DialogTrigger>
    <DialogContent className="sm:max-w-xl"><Preview {...props} /></DialogContent>
  </Dialog>
}
