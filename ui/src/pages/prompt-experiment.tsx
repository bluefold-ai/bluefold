import { useState } from "react"
import { ArrowRight, ChevronRight } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Textarea } from "@/components/ui/textarea"
import { count } from "@/lib/words"
import { named, type Choice } from "@/parts/agent-choice"
import { InstructionReview } from "@/parts/instruction-review"
import { Approval } from "@/parts/agent-approval"
import { useAgentChoice } from "@/parts/agent-switcher"
import { ProblemNote } from "@/parts/state"
import { changeMetrics, type Trace, type TraceSummary } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

type Packet = { message: string; stamp: string; count: number }
type Draft = { instruction: string; rationale: string; target: string; steps: number[] }
type Props = { project: string; trace: Trace; rows: TraceSummary[]; finding?: string }

const fieldClass = "grid min-w-0 content-start gap-1.5 text-xm font-medium"
const entry = "max-h-52 min-h-28 resize-y font-normal"
const select = "h-7 min-w-0 max-w-full rounded-md border border-border bg-background px-2 text-xm font-normal"

function Message({ title, body }: { title: string; body: string }) {
  return <div className="grid min-w-0 gap-1.5">
    <h3 className="font-medium">{title}</h3>
    <pre tabIndex={0} className="max-h-52 overflow-auto rounded-md bg-muted p-3 text-xs leading-5 whitespace-pre-wrap [overflow-wrap:anywhere]">{body}</pre>
  </div>
}

function DraftRequest({ project, trace, current, initial, useDraft, close }: {
  project: string; trace: Trace; current: string; initial: string
  useDraft: (draft: Draft) => void; close: () => void
}) {
  const [finding, setFinding] = useState(initial)
  const issue = trace.findings.find(f => f.code === finding)
  const [goal, setGoal] = useState("")
  const [packet, setPacket] = useState<Packet>()
  const [draft, setDraft] = useState<Draft>()
  const action = useAction()
  const { ask } = useAgentChoice()
  const args = { project, id: trace.id, revision: trace.revision, current, goal, finding }
  const reset = () => { action.clear(); setPacket(undefined); setDraft(undefined) }
  return <section aria-label="Draft with agent" className="grid min-w-0 gap-3 border-y border-border py-4">
    <SectionHeader title="Draft with agent" actions={<Button size="xs" variant="ghost" disabled={action.going} onClick={close}>Cancel draft</Button>} />
    <fieldset className="grid min-w-0 gap-3" disabled={action.going || !!packet}>
      {!!trace.findings.length && <label className={fieldClass}>Evidence
        <select className={select} value={finding} onChange={e => setFinding(e.target.value)}>
          <option value="">All local checks</option>
          {trace.findings.map(f => <option value={f.code} key={f.code}>{f.title}</option>)}
        </select>
      </label>}
      {issue && <p className="text-muted-foreground">{issue.detail} {issue.steps.map(i => "Step " + (i + 1)).join(" · ")}</p>}
      <label className={fieldClass}>Goal
        <Textarea className="max-h-36 font-normal" maxLength={500} value={goal} onChange={e => setGoal(e.target.value)}
          placeholder="What should the agent do differently?" />
      </label>
    </fieldset>
    <ProblemNote problem={action.problem} />
    {!packet ? <>
      <p className="text-muted-foreground">Preview your goal, current instruction and selected evidence. Task inputs, labels and previous answers stay local.</p>
      <Button variant="outline" className="justify-self-start" loading={action.going} disabled={!goal.trim() || action.going}
        onClick={() => void action.run(async () => setPacket(await call<Packet>("draft_preview", args)))}>Preview draft request</Button>
    </> : !draft ? <>
      <Message title="Draft request" body={packet.message} />
      <Button variant="link" size="sm" className="justify-self-start" onClick={reset} disabled={action.going}>Edit request</Button>
      <Approval label="Draft" action="Draft prompt" description="Send this request once to" ready busy={action.going}
        send={agent => void action.run(async () => setDraft(await ask<Draft>("draft_prompt", {
          ...args, stamp: packet.stamp, preview: packet.message
        }, agent)))} />
    </> : <div className="grid min-w-0 gap-2 [overflow-wrap:anywhere]">
      <h3 className="font-medium">Suggested instruction</h3>
      <p className="whitespace-pre-wrap">{draft.instruction}</p>
      <p className="text-muted-foreground">{draft.rationale}</p>
      <p>Target · {draft.target}</p>
      {draft.steps.map(i => <p key={i} className="text-xs text-muted-foreground">Step {i + 1} · {trace.events[i]?.label}</p>)}
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={() => useDraft(draft)}>Use draft</Button>
        <Button size="sm" variant="ghost" onClick={reset}>Revise request</Button>
      </div>
      <p className="text-xs text-muted-foreground">Use draft replaces the candidate and target in this editor. You can edit both before saving.</p>
    </div>}
  </section>
}

function Review({ project, trace, rows, current, back }: Props & { current: string; back: () => void }) {
  const cases = rows.filter(t => t.version === trace.version && t.use === "regression")
  const full = cases.length <= 12 && cases.every(t => t.example === trace.example)
  const [scope, setScope] = useState(full && cases.length > 1 ? "suite" : "case")
  const [version, setVersion] = useState("")
  const args = { project, id: trace.id, revision: trace.revision, current, scope }
  const { data, problem } = useCall<Packet & { before: string; after: string; inputs: string[] }>("experiment_preview", args)
  const act = useAction()
  const { ask } = useAgentChoice()
  const name = version.trim()
  const duplicate = rows.some(t => t.version === name || t.version === name + " (control)")
  const ready = !!name && !duplicate
  return <section className="grid min-w-0 gap-4" aria-label="Review requests">
    <SectionHeader title="Review requests" actions={<Button size="sm" variant="outline" disabled={act.going} onClick={back}>Edit instructions</Button>} />
    <p>The plan is saved locally. Review the instructions and shared inputs for sensitive text. Expected answers stay in this project.</p>
    <div className="grid min-w-0 gap-3 sm:grid-cols-2">
      <label className={fieldClass}>Test inputs
        <select className={select} value={scope} disabled={act.going} onChange={e => { setScope(e.target.value); act.clear() }}>
          <option value="case">This case only</option>
          {full && <option value="suite">Full baseline · {count(cases.length, "case")}</option>}
        </select>
      </label>
      <label className={fieldClass}>Candidate version
        <Input size="sm" className="font-normal" maxLength={30} placeholder="e.g. fallback-v2" disabled={act.going} value={version}
          onChange={e => { setVersion(e.target.value); act.clear() }} />
      </label>
    </div>
    {!full && <p className="text-muted-foreground">A full baseline requires up to 12 cases of the same origin. You can still test this case alone.</p>}
    {duplicate && <p role="alert">A control or candidate version already exists. Choose a new version.</p>}
    <ProblemNote problem={problem ?? act.problem} />
    {data && <>
      <InstructionReview current={current} candidate={trace.changeNote ?? ""} />
      <div className="grid min-w-0 gap-1.5">
        <h3 className="font-medium">Shared inputs · {data.count}</h3>
        <ol tabIndex={0} className="grid max-h-56 list-decimal gap-1.5 overflow-auto pl-6 text-muted-foreground marker:tabular-nums">
          {data.inputs.map((text, i) => <li key={i} className="whitespace-pre-wrap">{text}</li>)}
        </ol>
      </div>
      <details className="min-w-0">
        <summary className="w-fit cursor-pointer font-medium">View both messages</summary>
        <div className="mt-2 grid min-w-0 gap-4 sm:grid-cols-2">
          <Message title="Control" body={data.before} />
          <Message title="Candidate" body={data.after} />
        </div>
      </details>
      <p className="text-muted-foreground">Each instruction gets one text-only request. Loopomi saves both sets of answers and instructions locally. No tools are replayed.</p>
      <Approval key={JSON.stringify([data.stamp, name])} label="Experiment" action="Run experiment"
        description={`Send both requests for ${count(data.count, "case")} to`} busy={act.going} ready={ready}
        send={agent => void act.run(async () => {
          const here = location.hash
          const result = await ask<{ experimentId: string }>("run_experiment", {
            ...args, version: name, stamp: data.stamp, preview: data.message
          }, agent)
          if (here === location.hash) go("cycle", "results", trace.id, result.experimentId)
        })} />
    </>}
  </section>
}

function Editor({ project, trace, rows, finding }: Props) {
  const [saved, setSaved] = useState(trace)
  const [review, setReview] = useState(false)
  const [writing, setWriting] = useState(false)
  const [current, setCurrent] = useState("")
  const [candidate, setCandidate] = useState(trace.changeNote ?? "")
  const [target, setTarget] = useState(trace.changeTarget ?? "")
  const action = useAction()
  const valid = !!candidate.trim() && current.trim() !== candidate.trim()
  const evidence = trace.findings.find(f => f.code === finding)
  if (review) return <Review project={project} trace={saved} current={current.trim()} rows={rows} back={() => setReview(false)} />
  return <>
    <SectionHeader title="Compare instructions" description="Use the same agent and tasks for both versions. Change one instruction and check which answers improve." />
    {writing ? <p className="max-h-36 overflow-auto whitespace-pre-wrap text-muted-foreground"><span className="font-medium text-foreground">Current instruction · </span>{current.trim() || "Task only"}</p> : <>
      {evidence && <p className="text-muted-foreground">{evidence.title} · {evidence.detail}</p>}
      <div className="grid min-w-0 gap-4 sm:grid-cols-2">
        <label className={fieldClass}>Current instruction
          <Textarea className={entry} maxLength={2000} value={current} disabled={action.going} onChange={e => setCurrent(e.target.value)}
            placeholder="Optional. Leave empty to test the task alone." />
        </label>
        <label className={fieldClass}>Candidate instruction
          <Textarea className={entry} maxLength={2000} value={candidate} disabled={action.going} onChange={e => setCandidate(e.target.value)}
            placeholder="Write a replacement or ask your agent to draft one." />
        </label>
      </div>
    </>}
    {writing ? <DraftRequest project={project} trace={saved} current={current} initial={evidence?.code ?? ""} close={() => setWriting(false)}
      useDraft={draft => { setCandidate(draft.instruction); setTarget(draft.target); setWriting(false) }} />
      : <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setWriting(true)} disabled={action.going}>Draft with agent</Button>
          {current.trim() && !candidate.trim() && <Button variant="ghost" size="sm" disabled={action.going}
            onClick={() => setCandidate(current)}>Start from current instruction</Button>}
          {saved.changeNote && candidate !== saved.changeNote && <Button size="sm" variant="ghost" disabled={action.going}
            onClick={() => setCandidate(saved.changeNote ?? "")}>Restore saved instruction</Button>}
        </div>}
    {!writing && <>
      <label className={fieldClass}>Target
        <Textarea className="max-h-32 font-normal" maxLength={500} placeholder="Optional. What would count as an improvement?"
          value={target} onChange={e => setTarget(e.target.value)} disabled={action.going} />
      </label>
      {candidate.trim() && !valid && <p role="alert">The two instructions are identical. Change one before testing.</p>}
      <p className="text-muted-foreground">Save the candidate and target as this case’s prompt plan. {saved.changeKind && "This updates the existing plan. "}
        {saved.changeMetric && saved.changeMetric !== "correctness" && `Your ${changeMetrics[saved.changeMetric].toLowerCase()} goal requires separate runtime evidence. `}
        You’ll review both requests before sending.</p>
      <ProblemNote problem={action.problem} />
      <Button className="justify-self-start" disabled={!valid || action.going} loading={action.going} onClick={() => void action.run(async () => {
        if (candidate.trim() !== saved.changeNote || target.trim() !== (saved.changeTarget ?? "")) {
          const next = await call<Trace>("plan_trace_change", {
            project, id: saved.id, revision: saved.revision, kind: "prompt", note: candidate, target,
            metric: saved.changeMetric ?? "correctness", threshold: saved.changeThreshold, paper_id: saved.changePaper?.id ?? ""
          })
          setSaved(next)
        }
        setReview(true)
      })}>Save and review <ArrowRight /></Button>
    </>}
  </>
}

export function PromptExperiment({ project, trace, rows, finding }: Props) {
  const windows = useNativeWindows()
  return <div className="mx-auto grid w-full min-w-0 max-w-workspace gap-4 pb-6 text-xm [overflow-wrap:anywhere]">
    <PageHeader title="Prompt experiment" description={trace.name + " · " + trace.version + (trace.example ? " · Simulated" : "")}
      actions={<Button variant="ghost" size="sm" asChild><a href={at("cycle", "improve", trace.id)}>Back to Improve</a></Button>} />
    {windows ? <p>Open Loopomi in WSL 2 to run an agent experiment.</p> : trace.use !== "regression" || trace.changeHarness || trace.changeKind && trace.changeKind !== "prompt" ?
      <p>Choose a regression case with a prompt plan or no existing plan. <a href={at("eval", trace.id)} className="underline">Review case</a></p>
      : <Editor project={project} trace={trace} rows={rows} finding={finding} />}
  </div>
}

type Stored = { id: string; createdAt: string; scope: string; version: string; agent: string } & Choice

export function Experiments({ project, trace }: { project: string; trace: Trace }) {
  const { data, problem } = useCall<Stored[]>("prompt_experiments", { project, source: trace.id })
  if (problem) return <ProblemNote problem={problem} />
  if (!data?.length) return null
  return <section className="grid min-w-0 gap-2">
    <SectionHeader title="Saved experiments" />
    <div className="min-w-0 divide-y divide-border border-y border-border">
      {data.map(e => <a key={e.id} className="flex min-w-0 items-center gap-3 py-2 text-xm focus-ring hover:bg-muted" href={at("cycle", "results", trace.id, e.id)}>
        <span className="min-w-0 flex-1 truncate font-medium">{e.version}</span>
        <span className="min-w-0 truncate text-muted-foreground">{[e.agent, e.model, named(e).effort].filter(Boolean).join(" · ")} · {e.scope === "suite" ? "Full baseline" : "One case"}</span>
        <ChevronRight className="size-3.5 shrink-0" />
      </a>)}
    </div>
  </section>
}
