import { useState } from "react"
import { Button } from "@/components/ui/button"
import { count, number } from "@/lib/words"
import { LinesChart, short } from "@/parts/lines"
import { MetricExplorer } from "@/parts/metric-explorer"

export type MetricSeries = {
  key: string; label: string; source: string; phase: "train" | "validate"; group: string; unit: string
  recent?: [number, number][]; points: [number, number][]; count: number; first: number; firstStep: number; last: number; lastStep: number; min: number; max: number
}

function scaled(value: number, unit: string) {
  return unit === "ratio" ? value * 100 : value
}

function value(n: number, unit: string) {
  return short(scaled(n, unit)) + (unit === "ratio" ? "%" : unit ? " " + unit : "")
}

function Trend({ metric: m, series }: { metric: MetricSeries; series: MetricSeries[] }) {
  const [compare, setCompare] = useState(false)
  // Only pair unambiguous train/validation sources with matching semantics and units.
  const similar = series.filter(s => s.label === m.label && s.group === m.group && s.unit === m.unit)
  const partner = similar.length === 2 ? similar.find(s => s.phase !== m.phase) : undefined
  const phase = m.phase === "train" ? "Training" : "Validation"
  const unit = m.unit === "ratio" ? "%" : m.unit
  const sameStep = compare && partner && partner.lastStep === m.lastStep
  const charts = (partner && compare ? [m, partner] : [m]).map(s => ({
    name: s.phase === "train" ? "Training" : "Validation",
    colour: s.phase === "train" ? "var(--chart-4)" : "var(--run-2)",
    points: s.points.map(([step, n]): [number, number] => [step, scaled(n, s.unit)]),
  }))
  const stats = [
    ["First", m.first], ["Latest", m.last], ["Minimum", m.min], ["Maximum", m.max],
  ] as const
  return <>
    <div className="grid gap-1">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-medium">{phase} · {m.label}</h3>
        {partner && <Button size="xs" variant={compare ? "secondary" : "outline"} aria-pressed={compare}
          onClick={() => setCompare(!compare)}>Compare phases</Button>}
      </div>
      <code className="text-xs text-muted-foreground [overflow-wrap:anywhere]">{m.source}</code>
    </div>
    <dl className="grid grid-cols-2 gap-3 border-y py-3 text-xs sm:grid-cols-4">
      {stats.map(([label, n]) => <div key={label}>
        <dt className="text-muted-foreground">{label}</dt>
        <dd className="mt-1 font-medium tabular-nums [overflow-wrap:anywhere]">{value(n, m.unit)}</dd>
      </div>)}
    </dl>
    {m.count > 1 || charts.length > 1 ? <LinesChart name={m.label + (unit ? " (" + unit + ")" : "")}
      exactSteps runs={charts} /> :
      <p className="text-muted-foreground">One reading at step {number(m.lastStep)}. A trend needs at least two steps.</p>}
    <div className="grid gap-1 text-xs leading-5 text-muted-foreground">
      <p>{count(m.count, "recorded step")} · {number(m.firstStep)} → {number(m.lastStep)}
        {m.points.length < m.count && ". Chart and table show " + number(m.points.length) + " sampled points. Statistics use all recorded steps."}</p>
      {partner && sameStep && <p className="font-medium text-foreground">
        Step {number(m.lastStep)} · Training {value(m.phase === "train" ? m.last : partner.last, m.unit)}
        {" · "}Validation {value(m.phase === "validate" ? m.last : partner.last, m.unit)}
      </p>}
      {partner && compare && <p>Overlay from <code className="[overflow-wrap:anywhere]">{partner.source}</code> · {partner.points.length} of {partner.count} points shown.
        The summary above covers {phase.toLowerCase()} only.</p>}
      {m.unit === "ratio" && <p>The log reports fractions from 0 to 1. Values here are percentages.</p>}
      {m.phase === "train" && <p>Check validation metrics and matched practice answers before selecting a checkpoint.</p>}
    </div>
  </>
}

export function TrainingMetrics({ series }: { series: MetricSeries[] }) {
  const items = series.map(m => ({...m, value: value(m.last, m.unit)}))
  return <MetricExplorer title="Post-training metrics" items={items}
    description="Latest readings by group. Select a metric to inspect its source and recorded steps.">
    {m => <Trend key={m.key} metric={m} series={series} />}
  </MetricExplorer>
}
