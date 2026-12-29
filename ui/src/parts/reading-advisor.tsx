import { createContext, useContext, useLayoutEffect, useRef, useState } from "react"
import { Bot } from "lucide-react"
import { useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import type { ReadingLane } from "@/lib/reading-method"
import { AgentFields, profileName, useTaskAgent } from "@/parts/agent-switcher"
import type { MethodInput } from "@/parts/reading-source"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"

type Evidence = { stamp: string; facts: string[]; value: number }
type Plan = Evidence & { choices: number[]; rationale: string; target: string; reviewBaseline?: boolean }
type Outcome = Evidence & { status: "improved" | "review" | "inconclusive" | "regressed"; summary: string; nextStep: string }
type Context = { project: string; lane: ReadingLane }
type Draft = { baseline: string; excerpt: MethodInput; current: number | undefined; apply: (value: number) => void }
type Review = { recommend: boolean; value: number | null; reason: string; risk: string; check: string }
type Explanation = { interpretation: string; nextTest: string }
type Request = (Draft & { plan: Plan }) | { id: string; outcome: Outcome }
const setting = { agent: "Max retries", inference: "Concurrency", training: "Training steps" }
const verdict = { improved: "Improved", review: "Needs review", inconclusive: "Inconclusive", regressed: "Regression" }
const note = "text-xs leading-5 text-muted-foreground"

export const ReadingAgent = createContext<ReturnType<typeof useTaskAgent> | null>(null)

export function useReadingAgent(project: string) {
  const own = useTaskAgent(project)
  return useContext(ReadingAgent) ?? own
}

export function useReadingPlan(project: string, lane: ReadingLane, baseline: string | undefined, excerpt: MethodInput) {
  const enabled = !!baseline && "quote" in excerpt
  const result = useCall<Plan>(enabled ? "reading_plan" : null, { project, lane, baseline, excerpt })
  return { ...result, loading: enabled && !result.data && !result.problem }
}

export function ReadingSuggestion({ project, lane, local, ...draft }: Context & Draft & { local: ReturnType<typeof useReadingPlan> }) {
  if (local.problem) return <ProblemNote problem={local.problem}>
    <Button variant="link" size="xs" onClick={local.reload}>Refresh suggestion</Button>
  </ProblemNote>
  if (!local.data) return null
  return <Advisor key={local.data.stamp} project={project} lane={lane} request={{ ...draft, plan: local.data }} />
}

export function ReadingOutcome({ project, lane, id }: Context & { id: string }) {
  const { data, problem, reload } = useCall<Outcome | null>("reading_outcome", { project, lane, id })
  if (problem) return <ProblemNote problem={problem}><Button variant="link" size="xs" onClick={reload}>Refresh assessment</Button></ProblemNote>
  return data ? <Advisor key={data.stamp} project={project} lane={lane} request={{ id, outcome: data }} /> : null
}

function Advisor({ project, lane, request }: Context & { request: Request }) {
  const windows = useNativeWindows()
  const [open, toggle] = useState(false)
  const [goal, edit] = useState("")
  const [answer, show] = useState<{ by: string; reply: Review | Explanation }>()
  const task = useReadingAgent(project)
  const action = useAction()
  const panel = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    if (open || answer) panel.current?.scrollIntoView({ block: "nearest" })
  }, [open, answer])
  const plan = "plan" in request ? request.plan : null
  const outcome = "outcome" in request ? request.outcome : null
  const reply = answer?.reply
  const label = plan ? "Review with agent" : "Explain results"
  function send() {
    if (action.going || !task.active) return
    const by = [task.title, profileName(task.selected), task.names.model].filter(Boolean).join(" · ")
    void action.run(async () => {
      const args = { project, lane, approved: true }
      const reply = "plan" in request
        ? await task.ask<Review>("advise_reading_plan", { ...args, baseline: request.baseline, excerpt: request.excerpt,
          stamp: request.plan.stamp, goal: goal.trim() })
        : await task.ask<Explanation>("explain_reading_outcome", { ...args, id: request.id, stamp: request.outcome.stamp })
      show({ by, reply })
      toggle(false)
    })
  }
  return <section ref={panel} aria-label={plan ? "Bluefold suggestion" : "Bluefold assessment"} data-reviewing={open}
    className="peer/advisor grid min-w-0 gap-1.5 border-l-2 border-action pl-3 text-xm leading-relaxed [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <p className="mr-auto font-medium">Bluefold · {plan?.reviewBaseline ? "Check the baseline first"
        : plan ? setting[lane] + " " + plan.value : outcome && verdict[outcome.status]}</p>
      {!open && "plan" in request && request.current !== request.plan.value &&
        <Button type="button" size="xs" variant="link" onClick={() => request.apply(request.plan.value)}>Use {request.plan.value}</Button>}
      {!windows && !open && <Button type="button" variant="outline" size="xs" onClick={() => { toggle(true); action.clear() }}>
        <Bot />{answer ? "Ask again" : label}
      </Button>}
    </div>
    {plan && <p>{plan.rationale}</p>}
    {outcome && <>
      <p>{outcome.summary}</p>
      <ul className={note}>{outcome.facts.map(f => <li key={f}>{f}</li>)}</ul>
      <p>{outcome.nextStep}</p>
    </>}
    {plan && !open && <details className={note}>
      <summary className="w-fit cursor-pointer focus-ring">Baseline and success criteria</summary>
      {plan.facts.map(f => <p key={f}>{f}</p>)}
      <p>{plan.target}</p>
    </details>}
    {open && <div className="grid min-w-0 gap-2 border-t pt-2">
      {"plan" in request && "quote" in request.excerpt ? <>
        <p>Share this passage and the Bluefold suggestion, including the evidence below.</p>
        <blockquote dir="auto" className="max-h-24 overflow-auto whitespace-pre-wrap border-l-2 pl-2">{request.excerpt.quote}</blockquote>
        <div className={note}>
          {request.plan.facts.map(f => <p key={f}>{f}</p>)}
          <p>{request.plan.target}</p>
          {request.plan.reviewBaseline && <p>Proposed {setting[lane].toLowerCase()} · {request.plan.value}</p>}
          <p>Allowed values · {request.plan.choices.join(", ")}</p>
        </div>
        <label className="grid min-w-0 gap-1">Goal (optional)
          <Input value={goal} maxLength={500} disabled={action.going} onChange={event => edit(event.target.value)} />
        </label>
      </> : <p>Share only the assessment above and {setting[lane].toLowerCase()} {outcome?.value}. The source and individual examples stay here.</p>}
      <AgentFields task={task} label="Experiment" disabled={action.going} />
      <ProblemNote problem={action.problem} />
      <div className="flex flex-wrap items-center justify-end gap-2">
        <span className={note + " mr-auto"}>{task.active?.local ? "Local model" : "Usage charges may apply."}</span>
        <Button type="button" variant="ghost" size="sm" disabled={action.going} onClick={() => toggle(false)}>Cancel</Button>
        <Button type="button" size="sm" loading={action.going} disabled={!task.active || action.going} onClick={send}>Send for review</Button>
      </div>
    </div>}
    {answer && reply && !open && <div className="grid gap-1 border-t pt-2" role="status">
      <p className="font-medium">{answer.by} · {"reason" in reply
        ? reply.recommend ? setting[lane] + " " + reply.value : "Hold off" : "Interpretation"}</p>
      {"reason" in reply && "plan" in request ? <>
        <p dir="auto">{reply.reason}</p>
        <p dir="auto"><span className="font-medium">Risk · </span>{reply.risk}</p>
        <p dir="auto"><span className="font-medium">Check · </span>{reply.check}</p>
        {reply.value != null && request.current !== reply.value &&
          <Button type="button" variant="outline" size="xs" className="justify-self-start" onClick={() => request.apply(reply.value!)}>Apply {reply.value}</Button>}
      </> : "interpretation" in reply && <>
        <p dir="auto">{reply.interpretation}</p>
        <p dir="auto"><span className="font-medium">Next test · </span>{reply.nextTest}</p>
      </>}
    </div>}
  </section>
}
