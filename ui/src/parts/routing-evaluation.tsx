import { useEffect, useRef, useState } from "react"
import { call, useAction, useCall, type Agent, type AgentTarget } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Textarea } from "@/components/ui/textarea"
import { evaluationCases, matchesTarget, purposes } from "@/lib/agent-routing"
import { price, type Evaluation, type RoutingPreview, type RoutingRecord, type RoutingReport } from "@/lib/routing-evaluation"
import type { useAgentChoice } from "./agent-switcher"
import { download } from "./goal-results"
import { ProblemNote } from "./state"

type Selection = ReturnType<typeof useAgentChoice>
type Source = "live" | "file" | "example"
const hint = "text-xs leading-5 text-muted-foreground"
const sample = '{"id":"Q1","prompt":"Return the sum of 5 and 9 as digits.","expected":"14"}\n{"id":"Q2","task":"code","prompt":"What does len([3,4]) return in Python?","expected":"2"}'
const pct = (v: number) => (v * 100).toFixed(1) + "%"
const ms = (v: number) => v.toLocaleString("en", { maximumFractionDigits: 1 }) + " ms"

function name(target: AgentTarget, ready?: Agent[]) {
  const agent = ready?.find(a => matchesTarget(a, target))
  return [agent?.name ?? target.agent, agent?.profile?.name ?? target.account, target.model, target.effort].filter(Boolean).join(" · ")
}

function Results({ record, report, source }: Evaluation & { source: Source }) {
  const { routed, count, fixed, randomMix, rows, missed, unsolved } = report
  const models = record.agents.map(a => a.target.model)
  const distinct = models.every(Boolean) && new Set(models).size === models.length
  const labels = record.agents.map(a => distinct && a.target.model ? a.target.model : name(a.target))
  const [all, showAll] = useState(false)
  return <div className="grid min-w-0 gap-4">
    <div>
      <h3 className="font-medium">Smart routing passed {routed.passed} of {count} tasks</h3>
      <p className={hint}>Shuffling the tasks while keeping each model’s call count would average {randomMix.expectedPasses.toFixed(1)} passes.
        {randomMix.atLeastAsGood !== null && <> {pct(randomMix.atLeastAsGood)} of those assignments would do at least as well as routing.</>}</p>
    </div>
    <Table aria-label="Routing results" className="text-xm tabular-nums">
      <TableHeader><TableRow>
        {["Strategy", "Pass rate", "Mean", "P95", "Tokens", "Cost"].map((title, i) =>
          <TableHead key={title} className={i > 1 ? "hidden text-right sm:table-cell" : i ? "text-right" : ""}>{title}</TableHead>)}
      </TableRow></TableHeader>
      <TableBody>{[routed, ...fixed].map((row, i) => <TableRow key={i}>
        <TableCell className="min-w-32 max-w-56 font-medium whitespace-normal [overflow-wrap:anywhere]">{i ? labels[i - 1] : "Smart routing"}
          <div className="mt-1 text-xs font-normal text-muted-foreground sm:hidden">
            Mean {ms(row.meanMs)} · P95 {ms(row.p95Ms)}<br />{row.tokens === null ? "Tokens unknown" : row.tokens.toLocaleString("en") + " tokens"} · Cost {price(row.costUsd, row.estimatedCostUsd)}
          </div>
          {row.errors > 0 && <div className="text-xs text-warning">{row.errors} without an answer</div>}</TableCell>
        <TableCell className="text-right">{pct(row.passed / count)} <span className="text-muted-foreground">({row.passed}/{count})</span></TableCell>
        <TableCell className="hidden text-right sm:table-cell">{ms(row.meanMs)}</TableCell>
        <TableCell className="hidden text-right sm:table-cell">{ms(row.p95Ms)}</TableCell>
        <TableCell className="hidden text-right sm:table-cell">{row.tokens?.toLocaleString("en") ?? "Unknown"}</TableCell>
        <TableCell className="hidden text-right sm:table-cell">{price(row.costUsd, row.estimatedCostUsd)}</TableCell>
      </TableRow>)}</TableBody>
    </Table>
    <p className={hint}>Each strategy uses {count} answers. Routing reuses the selected answers and adds {ms(report.routeMs / count)} per task on average.
      {" "}The full test used {report.calls} requests. {report.experimentCostUsd === null && report.experimentEstimateUsd === null
        ? "No complete cost data." : <>Total cost {price(report.experimentCostUsd, report.experimentEstimateUsd)}. A ~ marks estimates.</>}</p>
    <div className="grid min-w-0 gap-2">
      <h3 className="font-medium">What changed against each fixed model</h3>
      {fixed.map((control, i) => <div key={i} className="grid gap-1 border-b border-border pb-2 sm:grid-cols-2">
        <span className="[overflow-wrap:anywhere]">{labels[i]} <span className={hint}>· chosen {control.selected} times</span></span>
        <span className="sm:text-right">{control.fixed.length} fixed · {control.regressed.length} regressed</span>
      </div>)}
      <p className={hint}>Another model answered {missed.length} missed tasks correctly. All models failed on {unsolved.length} tasks.</p>
    </div>
    <details className="min-w-0">
      <summary className="cursor-pointer font-medium">Results by task type</summary>
      <Table className="mt-2 text-xs tabular-nums">
        <TableHeader><TableRow>
          <TableHead>Task</TableHead><TableHead>Routing</TableHead>
          {labels.map((label, i) => <TableHead key={i} className="max-w-40 whitespace-normal [overflow-wrap:anywhere]">{label}</TableHead>)}
          <TableHead>Missed</TableHead>
        </TableRow></TableHeader>
        <TableBody>{report.byTask.map(group => <TableRow key={group.task}>
          <TableCell>{purposes[group.task]}</TableCell>
          {[group.routed, ...group.fixed].map((passed, i) => <TableCell key={i}>{passed}/{group.count}</TableCell>)}
          <TableCell>{group.missed}</TableCell>
        </TableRow>)}</TableBody>
      </Table>
    </details>
    <details className="min-w-0">
      <summary className="cursor-pointer font-medium">Inspect answers</summary>
      <label className="my-3 flex items-center gap-2"><input type="checkbox" checked={all} onChange={e => showAll(e.target.checked)} />Show all tasks</label>
      <div className="max-h-64 overflow-auto">
        {rows.every(row => row.passed.every(Boolean)) && !all && <p className={hint}>All answers passed.</p>}
        {rows.map((row, i) => !all && row.passed.every(Boolean) ? null : <div key={row.id} className="grid gap-1 border-b border-border py-2 text-xs [overflow-wrap:anywhere]">
          <div className="font-medium">{row.id} · {purposes[row.task]} · Expected {record.cases[i].expected}</div>
          {record.cases[i].results.map((result, j) => <div key={j} className={row.passed[j] ? hint : "text-warning"}>
            {j === row.selected && "Selected · "}{labels[j]} · {result.response || "No answer"} · {ms(result.durationMs)}
          </div>)}
        </div>)}
      </div>
    </details>
    <div className="flex flex-wrap items-center gap-3">
      <Button type="button" variant="outline" size="sm" onClick={() => download("routing-results.json", JSON.stringify(record, null, 2))}>Export results</Button>
      <p className={hint}>Includes model IDs, reference answers and replies.{source === "live" && " Prompts stay out of the export."}</p>
    </div>
  </div>
}

function Comparison({ selection, project, refresh, running, setRunning }: {
  selection: Selection; project: string | null; refresh: () => void; running: boolean; setRunning: (v: boolean) => void
}) {
  const { routing, preference, ready } = selection
  const available = (routing.data?.routes ?? []).map(r => r.target).filter(t => ready.some(a => matchesTarget(a, t)))
  const [picks, choose] = useState<string[]>(() => available.length <= 4 ? available.map(t => JSON.stringify(t)) : [])
  const recipients = available.filter(t => picks.includes(JSON.stringify(t)))
  const [text, edit] = useState("")
  const [preview, review] = useState<RoutingPreview>()
  const [approved, approve] = useState(false)
  const [result, display] = useState<Evaluation & { source: Source }>()
  const file = useRef<HTMLInputElement>(null)
  const work = useAction(), cancel = useAction()
  const status = useCall<{ done: number; total: number } | null>(running ? "routing_evaluation_status" : null, { id: preview?.id }, 600)
  const [stopping, stop] = useState(false)
  const id = preview?.id
  useEffect(() => () => {
    if (id) void call("stop_routing_evaluation", { id }).catch(() => {})
  }, [id])

  const replay = (input?: File) => void work.run(async () => {
    if (input && input.size > 8 * 1024 * 1024) throw new Error("Choose a record of at most 8 MiB.")
    let record: RoutingRecord
    if (input) {
      try { record = JSON.parse(await input.text()) } catch { throw new Error("Choose an exported routing results JSON file.") }
    } else record = await call<RoutingRecord>("agent_routing_example")
    const report = await call<RoutingReport>("evaluate_agent_routing", { record })
    display({ record, report, source: input ? "file" : "example" })
  })

  const start = () => {
    if (!approved || !preview || work.going) return
    void work.run(async () => {
      setRunning(true)
      approve(false)
      try {
        const complete = await call<Evaluation>("run_routing_evaluation", { id, approved: true })
        display({ ...complete, source: "live" })
      } finally {
        setRunning(false)
        review(undefined)
        stop(false)
        refresh()
      }
    })
  }

  return <>
    <DialogHeader>
      <DialogTitle>{result ? "Routing results" : preview ? "Review comparison" : "Evaluate routing"}</DialogTitle>
      <DialogDescription>
        {result ? result.source === "live" ? "Each reply was checked against the expected answer, ignoring surrounding whitespace."
          : result.source === "example" ? "CLI Assistant · 48 previously recorded questions on two local Qwen models. No new requests."
          : "Replaying the recorded choices and answers. No new requests."
          : preview ? "Every selected agent will receive every prompt. Reference answers stay on this device."
          : "Compare routing with always using the same agent. Each model answers each task once."}
      </DialogDescription>
    </DialogHeader>
    {result ? <>
      <Results {...result} />
      <Button variant="ghost" size="sm" className="justify-self-start" onClick={() => display(undefined)}>New comparison</Button>
    </> : preview ? <div className="grid min-w-0 gap-4">
      <div className="grid gap-1">
        <p className="font-medium">{preview.cases.length} tasks × {preview.agents.length} models · {preview.calls} requests</p>
        <p className={hint}>{preview.estimatedCostUsd === null ? "Total cost unknown." : "Estimated cost " + price(null, preview.estimatedCostUsd) + "."} Your providers may charge you.</p>
        {preview.agents.map((a, i) => <p key={i} className="[overflow-wrap:anywhere]">{name(a.target, ready)}</p>)}
      </div>
      <p className={hint}>{preview.instructions}</p>
      <div className="max-h-64 divide-y divide-border overflow-auto rounded-md border border-border px-3">
        {preview.cases.map(row => <div key={row.id} className="grid gap-1 py-2 [overflow-wrap:anywhere]">
          <p className="font-medium">{row.id} · {purposes[row.task]} · Routed to {name(preview.agents[row.selected].target, ready)}</p>
          <p className="whitespace-pre-wrap">{row.prompt}</p>
          <p className={hint}>Expected {row.expected}</p>
        </div>)}
      </div>
      {running ? <div className="flex flex-wrap items-center justify-between gap-3">
        <p role="status">{stopping ? "Stopping…" : `Completed ${status.data?.done ?? 0} of ${preview.calls} requests`}</p>
        <Button variant="outline" disabled={stopping} onClick={() => void cancel.run(async () => {
          stop(true)
          try { await call("stop_routing_evaluation", { id }) } catch (e) { stop(false); throw e }
        })}>Stop comparison</Button>
      </div> : <>
        <label className="flex items-start gap-2"><input type="checkbox" checked={approved} className="mt-1" onChange={e => approve(e.target.checked)} />
          Send all {preview.calls} requests to the listed agents for this comparison.</label>
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="ghost" onClick={() => { approve(false); review(undefined) }}>Back to tasks</Button>
          <Button disabled={!approved} onClick={start}>Run comparison</Button>
        </div>
      </>}
    </div> : <div className="grid min-w-0 gap-4">
      <div className="flex flex-wrap gap-2 border-b border-border pb-4">
        <Button size="sm" variant="outline" disabled={work.going} onClick={() => replay()}>View CLI Assistant results</Button>
        <Button size="sm" variant="ghost" disabled={work.going} onClick={() => file.current?.click()}>Open saved results</Button>
        <input hidden ref={file} type="file" accept=".json,application/json" onChange={e => {
          const input = e.target.files?.[0]
          e.target.value = ""
          if (input) replay(input)
        }} />
      </div>
      {available.length < 2 ? <p className={hint}>To run your own comparison, save at least two available models in Smart routing. Auto can stay off.</p> : <>
        <fieldset className="grid gap-2" disabled={work.going}>
          <legend className="mb-2 font-medium">Choose two to four saved models</legend>
          {available.map(t => {
            const key = JSON.stringify(t)
            return <label key={key} className="flex items-start gap-2 [overflow-wrap:anywhere]"><input type="checkbox" className="mt-1" checked={picks.includes(key)}
              onChange={e => choose(e.target.checked ? [...picks, key] : picks.filter(v => v !== key))} />{name(t, ready)}</label>
          })}
        </fieldset>
        <div className="grid gap-1.5">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="route-tasks" className="font-medium">Short-answer tasks</label>
            {!text && <Button type="button" size="xs" variant="link" onClick={() => edit(sample)}>Use sample tasks</Button>}
          </div>
          <Textarea id="route-tasks" value={text} placeholder={sample} spellCheck={false} disabled={work.going} onChange={e => edit(e.target.value)}
            className="max-h-52 min-h-28 font-mono text-xs md:text-xs" />
          <p className={hint}>One JSON object per line with prompt and expected text. Add id and task if needed. Home identifies the task type by default. Up to 50 tasks and 100 requests.</p>
        </div>
        <Button type="button" className="justify-self-end" disabled={!text.trim() || recipients.length < 2 || recipients.length > 4 || work.going}
          onClick={() => void work.run(async () => {
            const preferred = recipients.find(t => t.agent === preference?.agent && t.model === preference.model)
            const plan = await call<RoutingPreview>("agent_routing_preview", { cases: evaluationCases(text), available: recipients, preferred, project })
            review(plan)
          })}>Preview comparison</Button>
      </>}
    </div>}
    <ProblemNote problem={work.problem ?? cancel.problem} />
  </>
}

export function RoutingEvaluation({ selection, project, refresh }: { selection: Selection; project: string | null; refresh: () => void }) {
  const [open, toggle] = useState(false)
  const [running, setRunning] = useState(false)
  return <Dialog open={open} onOpenChange={value => { if (!running) toggle(value) }}>
    <DialogTrigger asChild><Button type="button" size="sm" variant="outline">Evaluate routing</Button></DialogTrigger>
    <DialogContent showCloseButton={!running} className="grid-cols-[minmax(0,1fr)] text-xm sm:max-w-3xl">
      {open && <Comparison selection={selection} project={project} refresh={refresh} running={running} setRunning={setRunning} />}
    </DialogContent>
  </Dialog>
}
