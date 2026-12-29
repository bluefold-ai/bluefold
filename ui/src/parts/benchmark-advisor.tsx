import { useState } from "react"
import { Bot } from "lucide-react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { useNativeWindows } from "@/platform"
import { Approval } from "./agent-approval"
import { useAgentChoice } from "./agent-switcher"
import { latency, number, usd } from "./benchmark-results"
import type { Plan } from "./optimization-setup"
import { ProblemNote } from "./state"

type Props = { project: string; id: string; settings: Plan; busy: boolean }
type Row = {
  row: number; endpoint: "baseline" | "candidate"; load: number; expected: number; passed: number
  latePasses: number | null; lost: number; p95Ms: number | null; requestsPerSecond: number | null
  goodputPerSecond: number | null; costPerPass: number | null; p95TtftMs: number | null
}
type Packet = { stamp: string; message: string; rows: Row[] }
const questions = {
  goodput: "Why does higher throughput stop helping?",
  latency: "Where does latency start to rise under load?",
  quality: "Which settings lose correct answers and how can I isolate the cause?",
  cost: "Can I lower cost per correct answer within these limits?",
}
type Question = keyof typeof questions
const labels = {
  observation: "What changed",
  hypothesis: "Possible cause",
  alternative: "Another explanation",
  experiment: "One change to test",
  verification: "How to verify it",
}
type Field = keyof typeof labels
type Review = Record<Field, string> & { evidence: number[] }

function Evidence({ rows, question, cited }: { rows: Row[]; question: Question; cited?: number[] }) {
  const value = (n: number | null, format = number) => n == null ? "—" : format(n)
  const firstToken = question === "latency" && rows.some(r => r.p95TtftMs != null)
  const metric = question === "cost" ? "Cost / pass" : firstToken ? "P95 TTFT" : "Goodput/s"
  return <div className="grid min-w-0 gap-2 text-xs">
    {cited && <h3 className="text-sm font-medium">Cited evidence</h3>}
    <div className="overflow-x-auto">
      <table aria-label="Sweep evidence" className="w-full text-right whitespace-nowrap tabular-nums">
        <thead><tr className="text-muted-foreground [&>th]:pb-1.5 [&>th]:font-medium">
          <th scope="col" className="text-left">#</th><th scope="col" className="pl-3 text-left">Endpoint · Load</th>
          {["Correct", "Late", "Lost", "P95", "Req/s", metric].map(title =>
            <th scope="col" key={title} className="pl-3">{title}</th>)}
        </tr></thead>
        <tbody>{rows.filter(r => !cited || cited.includes(r.row)).map(r => <tr key={r.row} className="border-t border-border [&>td]:py-1.5 [&>td]:pl-3">
          <th scope="row" className="text-left font-normal text-muted-foreground">{r.row}</th>
          <td className="text-left">{r.endpoint === "baseline" ? "Baseline" : "Candidate"} · {r.load}</td>
          <td>{r.passed} / {r.expected}</td>
          <td className={r.latePasses ? "text-warning" : ""}>{r.latePasses ?? "—"}</td>
          <td className={r.lost ? "text-destructive" : ""}>{r.lost}</td>
          <td>{value(r.p95Ms, latency)}</td><td>{value(r.requestsPerSecond)}</td>
          <td>{question === "cost" ? value(r.costPerPass, usd) : firstToken ? value(r.p95TtftMs, latency) : value(r.goodputPerSecond)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p className="text-muted-foreground">Late counts correct replies over budget. Lost counts answers that passed at the first baseline load and now fail.</p>
  </div>
}

function Investigation({ project, id, settings, busy }: Props) {
  const { ask } = useAgentChoice()
  const action = useAction()
  const [open, setOpen] = useState(false)
  const [question, choose] = useState<Question>("goodput")
  const [packet, setPacket] = useState<Packet>()
  const [review, setReview] = useState<Review>()
  function preview(next: Question) {
    choose(next)
    setReview(undefined)
    setPacket(undefined)
    void action.run(async () => {
      setPacket(await call<Packet>("benchmark_advisor_preview", { project, id, settings, question: next }))
    })
  }
  return <>
    <Button size="sm" variant="outline" disabled={busy || action.going} onClick={() => {
      setOpen(true)
      if (!review) preview(question)
    }}><Bot />{review ? "View agent review" : "Ask my agent"}</Button>
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{review ? "Agent review" : "Review this sweep"}</DialogTitle>
          <DialogDescription>{id === "example" && "Simulated measurements. "}{review
            ? "These explanations need a controlled test. No settings changed or experiments started."
            : "Only aggregate results and limits go to your agent. Prompts, replies, model names and server addresses stay private."}</DialogDescription>
        </DialogHeader>
        {review ? <p className="text-sm font-medium">{questions[question]}</p> :
          <Select value={question} disabled={action.going} onValueChange={v => preview(v as Question)}>
            <SelectTrigger aria-label="Investigation question" className="w-full min-w-0"><SelectValue /></SelectTrigger>
            <SelectContent>{Object.entries(questions).map(([k, text]) => <SelectItem key={k} value={k}>{text}</SelectItem>)}</SelectContent>
          </Select>}
        {packet && <>
          {review && <dl className="grid min-w-0 gap-3 text-sm">{(Object.keys(labels) as Field[]).map(field =>
            <div key={field}><dt className="font-medium">{labels[field]}</dt>
              <dd className="whitespace-pre-line text-muted-foreground [overflow-wrap:anywhere]">{review[field]}</dd></div>)}</dl>}
          <Evidence rows={packet.rows} question={question} cited={review?.evidence} />
          <details className="min-w-0 text-xs">
            <summary className="w-fit cursor-pointer">Exact message</summary>
            <pre className="mt-2 max-h-48 overflow-y-auto rounded-md bg-muted p-3 whitespace-pre-wrap [overflow-wrap:anywhere]">{packet.message}</pre>
          </details>
          {review ? <Button size="sm" className="w-fit" variant="outline" onClick={() => preview(question)}>Ask another question</Button> :
            <Approval key={packet.stamp} label="Sweep review" action="Analyze sweep" description="Send this question and sweep summary to"
              ready={!busy} busy={action.going} send={agent => void action.run(async () => {
                setReview(await ask<Review>("review_benchmark", {
                  project, id, settings, question, stamp: packet.stamp, preview: packet.message, approved: true,
                }, agent))
              })} />}
        </>}
        {!packet && action.going && <p role="status" className="text-xs text-muted-foreground">Preparing local preview…</p>}
        <ProblemNote problem={action.problem}>
          <Button size="sm" variant="outline" onClick={() => preview(question)}>Refresh preview</Button>
        </ProblemNote>
      </DialogContent>
    </Dialog>
  </>
}

export function BenchmarkAdvisor(props: Props) {
  const windows = useNativeWindows()
  if (windows) return null
  return <Investigation key={JSON.stringify([props.project, props.id, props.settings])} {...props} />
}
