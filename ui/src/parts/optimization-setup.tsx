import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"

const goals = { throughput: "Highest throughput", goodput: "Highest goodput", latency: "Lowest P95 latency", cost: "Lowest cost per pass" }

export type Plan = {
  levels: number[]; goal: keyof typeof goals; minPassRate: number; maxP95Ms: number | null
  minRequestsPerSecond: number | null; maxTtftMs: number | null; maxTpotMs?: number | null; stream: boolean; gpu: boolean
}
export const defaultPlan: Plan = {
  levels: [1, 2, 4], goal: "throughput", minPassRate: 90, maxP95Ms: null,
  minRequestsPerSecond: null, maxTtftMs: null, stream: false, gpu: false,
}

export function sampleHosts(targets: Array<{ host?: string | null; address?: string } | undefined>) {
  const hosts = new Set<string>()
  for (const target of targets) {
    if (target?.host) hosts.add(target.host)
    else if (/^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:\/|$)/i.test(target?.address ?? "")) hosts.add("this computer")
  }
  return [...hosts]
}

export function invalidLimit(plan: Plan) {
  return [plan.maxP95Ms, plan.minRequestsPerSecond, plan.maxTtftMs, plan.maxTpotMs].some(n => n != null && n <= 0)
}

const field = "grid min-w-0 gap-1.5 text-xs text-muted-foreground"

export function Numeric({ label, compact, prefix, value, set, min = 0, max, step = 1, optional = false, disabled, placeholder }: {
  label: string; compact?: boolean; prefix?: string; value?: number | null; set: (n: number) => void
  min?: number; max: number; step?: number | "any"; optional?: boolean; disabled?: boolean; placeholder?: string
}) {
  return <label className={field}><span title={compact ? label : undefined}>{compact ? label.replace("Maximum ", "Max ").replace("Minimum ", "Min ").replace("requests / s", "req/s") : label}</span>
    <Input type="number" size="sm" inputMode={step === 1 ? "numeric" : "decimal"} aria-label={prefix ? prefix + " " + label.toLowerCase() : label}
      className="text-foreground tabular-nums disabled:opacity-40" min={min} max={max} step={step} required={!optional}
      disabled={disabled} placeholder={placeholder ?? (optional ? "Unknown" : undefined)}
      value={value != null && Number.isFinite(value) ? value : ""} onChange={e => set(e.target.valueAsNumber)} />
  </label>
}

export function LevelButtons({ plan, samples, update }: { plan: Plan; samples?: number; update: (plan: Plan) => void }) {
  const { levels } = plan
  return <div className={field}>
    Concurrency levels
    <div role="group" aria-label="Concurrency levels" className="grid min-h-control-md grid-cols-8 gap-0.5 rounded-(--radius-button) bg-segment-track p-0.5">
      {[1, 2, 3, 4, 5, 6, 7, 8].map(n => {
        const active = levels.includes(n)
        return <button key={n} type="button" aria-label={"Concurrency " + n} aria-pressed={active}
          disabled={!active && n > (samples ?? 0)}
          className="min-h-6 min-w-0 rounded-sm text-xm tabular-nums focus-ring enabled:hover:bg-control-hover aria-pressed:bg-background aria-pressed:font-semibold aria-pressed:text-action-ink aria-pressed:ring-1 aria-pressed:ring-inset aria-pressed:ring-action-ink/35 disabled:opacity-40"
          onClick={() => update({ ...plan, levels: active ? levels.filter(k => k !== n) : [...levels, n].sort((a, b) => a - b) })}>{n}</button>
      })}
    </div>
  </div>
}

export function OptimizationSetup({ plan, hosts = [], update, reviewOnly = false }: {
  plan: Plan; hosts?: string[]; update: (plan: Plan) => void; reviewOnly?: boolean
}) {
  function change(patch: Partial<Plan>) { update({ ...plan, ...patch }) }
  function limit(label: string, key: "maxP95Ms" | "minRequestsPerSecond" | "maxTtftMs" | "maxTpotMs") {
    return <Numeric label={label} compact={plan.stream} optional placeholder="No limit" step="any" max={1000000} value={plan[key] ?? null}
      set={value => change({ [key]: Number.isFinite(value) ? value : null })} />
  }
  return <>
    <div className={"grid min-w-0 grid-cols-2 items-end gap-3 @3xl:gap-4 " +
      (plan.stream ? "@3xl:grid-cols-[1.55fr_1fr_1fr_0.9fr_1.2fr_1.2fr] @3xl:gap-x-2" : "@3xl:grid-cols-[1.5fr_1.15fr_1fr_1fr]")}>
      <div className={field + " col-span-full @3xl:col-span-1"}>Optimization goal
        <Select value={plan.goal} onValueChange={goal => change({ goal: goal as Plan["goal"] })}>
          <SelectTrigger aria-label="Optimization goal" className="min-w-0 text-foreground"><SelectValue /></SelectTrigger>
          <SelectContent>
            {Object.entries(goals).map(([id, label]) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
          </SelectContent>
        </Select>
      </div>
      <Numeric label="Minimum pass rate (%)" compact={plan.stream} max={100} step="any" value={plan.minPassRate} set={minPassRate => change({ minPassRate })} />
      {limit("Maximum P95 (ms)", "maxP95Ms")}
      {limit("Minimum requests / s", "minRequestsPerSecond")}
      {plan.stream && limit("Maximum P95 TTFT (ms)", "maxTtftMs")}
      {plan.stream && limit("Maximum P95 TPOT (ms)", "maxTpotMs")}
    </div>
    <p className="text-xs text-muted-foreground">{plan.goal === "goodput" ? "Count correct answers per second within each selected timing limit. Keep every baseline pass." : "Each configuration must keep every pass from the lowest baseline load."}{plan.stream && " TPOT requires at least two reported output tokens per request."}</p>
    {invalidLimit(plan) && <p className="text-warning">Enter positive limits or leave them blank.</p>}
    {!reviewOnly && <div className="grid min-w-0 gap-x-7 gap-y-3 sm:grid-cols-2">
      <label className="flex min-w-0 items-start gap-2">
        <input type="checkbox" className="mt-1 shrink-0" aria-label="Stream replies" checked={plan.stream}
          onChange={e => change({ stream: e.target.checked, maxTtftMs: null, maxTpotMs: null })} />
        <span>Stream replies<span className="block text-xs text-muted-foreground">Both endpoints must stream for time to first token (TTFT) and time per output token (TPOT).</span></span>
      </label>
      <label className="flex min-w-0 items-start gap-2">
        <input type="checkbox" className="mt-1 shrink-0" aria-label="Sample NVIDIA GPUs" disabled={!hosts.length} checked={plan.gpu}
          onChange={e => change({ gpu: e.target.checked })} />
        <span>Sample NVIDIA GPUs<span className="block text-xs text-muted-foreground">
          {hosts.length ? "Run nvidia-smi on " + hosts.join(" and ") + " for utilization, memory, power and temperature. Samples include other workloads." :
            "Requires an SSH computer or a loopback server."}
        </span></span>
      </label>
    </div>}
  </>
}

export function PlanSummary({ plan, hosts, baseline }: { plan: Plan; hosts: string[]; baseline?: number }) {
  return <div className="grid gap-1 text-xs text-muted-foreground">
    <p className="font-medium text-foreground">{goals[plan.goal]} · Pass rate ≥ {plan.minPassRate}%
      {plan.maxP95Ms != null && " · P95 ≤ " + plan.maxP95Ms + " ms"}
      {plan.minRequestsPerSecond != null && " · ≥ " + plan.minRequestsPerSecond + " requests/s"}
      {plan.maxTpotMs != null && " · P95 TPOT ≤ " + plan.maxTpotMs + " ms"}
      {plan.maxTtftMs != null && " · P95 TTFT ≤ " + plan.maxTtftMs + " ms"}
    </p>
    {plan.goal === "goodput" && <p>Goodput counts correct answers per second within the selected time limits. These limits also apply to each request.</p>}
    <p>Each configuration must retain every baseline pass at concurrency {baseline ?? plan.levels[0]}.</p>
    <p>{plan.stream ? "Streaming on · Measure time to first token" : "Streaming off"} · {plan.gpu ?
      "Run nvidia-smi on " + hosts.join(" and ") + " for host-wide utilization, memory, power and temperature" : "GPU sampling off"}</p>
  </div>
}
