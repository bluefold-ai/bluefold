import { useEffect, useRef, useState } from "react"
import { ArrowRight, BookOpen, Search } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import { ChangePlan } from "@/parts/change-plan"
import { ProblemNote } from "@/parts/state"
import { changeKinds, changeMetrics, Overview, type Trace, type TraceSummary } from "@/parts/trace"
import { at, go } from "@/route"

export type ResearchLaunch = { question: string; keywords: string; back: string; guided?: boolean; caseId?: string; paperId?: string; linkCase?: boolean }
export type ResearchAction = (intent: ResearchLaunch) => void
type Packet = { message: string; stamp: string; count: number }
type Analysis = {
  finding: string; hypothesis: string; proposal: string; target: string
  metric: keyof typeof changeMetrics; kind: keyof typeof changeKinds
  evidence: { row: number; name: string; id: string; version: string; revision: number }[]
}

function CitedTrace({ project, citation }: { project: string; citation: Analysis["evidence"][number] }) {
  const { data, problem } = useCall<Trace>("trace", { project, id: citation.id })
  if (problem) return <ProblemNote problem={problem} />
  if (!data) return <p role="status">Loading trace…</p>
  if (data.revision !== citation.revision) return <p role="alert">This trace changed. Preview a new analysis.</p>
  return <section aria-label="Trace evidence" className="grid w-full gap-2 pb-2">
    <Overview trace={data} />
    <dl className="grid max-h-48 grid-cols-[auto_1fr] gap-x-3 gap-y-1 overflow-auto whitespace-pre-wrap">
      <dt className="text-muted-foreground">Input</dt><dd>{data.prompt || "—"}</dd>
      <dt className="text-muted-foreground">Expected</dt><dd>{data.expected || "—"}</dd>
      <dt className="text-muted-foreground">Answer</dt><dd>{data.actual || "—"}</dd>
    </dl>
    <ol className="max-h-40 list-inside list-decimal overflow-auto">
      {data.events.map((step, i) => <li key={i}>{step.label} · {step.status}</li>)}
    </ol>
  </section>
}

function Proposal({ project, report, traces }: { project: string; report: Analysis; traces: TraceSummary[] }) {
  const [open, setOpen] = useState("")
  const [caseId, setCaseId] = useState("")
  const { data, problem } = useCall<Trace>(caseId ? "trace" : null, { project, id: caseId })
  const selected = report.evidence.find(e => e.id === caseId)
  return <section className="grid min-w-0 gap-3 border-t border-border pt-4 text-xm [overflow-wrap:anywhere]" aria-label="Agent diagnosis">
    <div><h3 className="font-semibold">Observed pattern</h3><p className="mt-1">{report.finding}</p></div>
    <div><h3 className="font-semibold">Possible cause</h3><p className="mt-1">{report.hypothesis}</p></div>
    <div><h3 className="font-semibold">{changeKinds[report.kind]} change</h3><p className="mt-1 whitespace-pre-wrap">{report.proposal}</p>
      <p className="mt-1 text-muted-foreground">{changeMetrics[report.metric]} · {report.target}</p></div>
    <div><h3 className="font-semibold">Cited traces</h3>
      <p className="my-1 text-muted-foreground">Check the evidence before saving a proposal. Existing plans stay in place.</p>
      {report.evidence.map(e => <div key={e.id} className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-border py-2">
        <button className="min-w-0 flex-1 cursor-pointer text-left underline underline-offset-2"
          aria-expanded={open === e.id} onClick={() => setOpen(open === e.id ? "" : e.id)}>Row {e.row} · {e.name} · {e.version}</button>
        {traces.find(t => t.id === e.id)?.changeKind
          ? <Button asChild variant="outline" size="sm"><a href={at("eval", e.id)}>View plan</a></Button>
          : <Button size="sm" variant="outline" onClick={() => setCaseId(e.id)}>Review proposal</Button>}
        {open === e.id && <CitedTrace project={project} citation={e} />}
      </div>)}
    </div>
    <ProblemNote problem={problem} />
    {data && selected && (data.revision !== selected.revision || data.changeKind
      ? <p role="alert">This trace changed. Preview a new analysis.</p>
      : <ChangePlan project={project} trace={data} initialKind={report.kind}
        suggestion={{ kind: report.kind, note: report.proposal, target: report.target, metric: report.metric }}
        reload={() => go("eval", data.id)} close={() => setCaseId("")} />)}
  </section>
}

const examples = [
  "Analyze my agent’s last 100 runs. Find failure patterns and suggest a change.",
  "Find recent papers on agent efficiency and design an experiment to reduce token usage without sacrificing accuracy.",
]

export function Assistant({ project, traces, research, initialVersion = "", focused }: {
  project: string | null; traces: TraceSummary[]; research: ResearchAction; initialVersion?: string; focused?: string
}) {
  const [question, setQuestion] = useState(examples[0])
  const [limit, setLimit] = useState("100")
  const [version, setVersion] = useState(initialVersion)
  const [mode, setMode] = useState<"research" | "diagnose">("diagnose")
  const explicit = useRef(false)
  const proceed = useRef<HTMLButtonElement>(null)
  const [packet, setPacket] = useState<Packet & { passed: number; failed: number; unknown: number; toolErrors: number }>()
  const [report, setReport] = useState<Analysis & { by: string }>()
  const task = useTaskAgent(packet?.stamp)
  const { active, ask, title, names } = task
  const act = useAction()
  const versions = [...new Set(traces.filter(t => !t.answerOnly).map(t => t.version))]
  const args = { project, question, limit: Number(limit), version: version || null }
  const clear = () => { setPacket(undefined); setReport(undefined); act.clear() }
  function choose(next: typeof mode) {
    explicit.current = true
    if (next === mode) return
    clear()
    if (!question.trim() || examples.includes(question)) setQuestion(examples[next === "research" ? 1 : 0])
    setMode(next)
  }
  function fill(q: string) {
    clear()
    setQuestion(q)
    if (!explicit.current) setMode(/\b(papers?|research|arxiv|literature|studies)\b/i.test(q) ? "research" : "diagnose")
    const n = /\b(?:last|recent|latest)\s+(\d+)\b/i.exec(q)
    if (n) setLimit(String(Math.max(1, Math.min(100, +n[1]))))
  }
  return <section className="grid min-w-0 gap-3 text-xm" aria-label="Agent task">
    <div className="grid min-w-0 gap-2 rounded-xl border border-outline-border bg-field-surface p-3 shadow-sm focus-within:border-input-focus">
      <label htmlFor="question" className="font-medium">What would you like to improve?</label>
      <Textarea id="question" maxLength={500} disabled={act.going} value={question} onChange={e => fill(e.target.value)}
        className="max-h-44 min-h-16 resize-none border-0 bg-transparent px-0 py-0 leading-relaxed hover:bg-transparent focus-visible:ring-0"
        onKeyDown={e => {
          if (e.key === "Enter" && !e.nativeEvent.isComposing && (e.metaKey || e.ctrlKey) && proceed.current) {
            e.preventDefault()
            proceed.current.click()
          }
        }} />
      <div className="flex flex-wrap items-center gap-1">
        <Button variant="ghost" size="sm" aria-pressed={mode === "diagnose"} disabled={act.going} onClick={() => choose("diagnose")}><Search />Analyze traces</Button>
        <Button variant="ghost" size="sm" aria-pressed={mode === "research"} disabled={act.going} onClick={() => choose("research")}><BookOpen />Find research</Button>
        <span className="ml-auto min-w-0 truncate text-xs text-muted-foreground">{[title, names.model].filter(Boolean).join(" · ")}</span>
      </div>
    </div>
    {mode === "research" ? <>
      <p className="text-muted-foreground">Review the question in Research. Use Inbox for a quick search or Deep research to compare sources and plan a test.</p>
      <Button ref={proceed} title="Continue to Research (⌘/Ctrl + Enter)" className="justify-self-start" disabled={!question.trim()} onClick={() => research({
        question, keywords: "agent efficiency", guided: true, back: location.hash || at("home"), caseId: focused
      })}>Continue to Research<ArrowRight /></Button>
    </> : !project || !versions.length ? <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
      <span className="text-muted-foreground">Analysis needs a session or trace with recorded steps.</span>
      {focused && <Button asChild variant="link"><a href={at("import")}>Import a trace</a></Button>}
    </div> : <>
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2">Latest
          <Input size="sm" className="w-20" type="number" min={1} max={100} aria-label="Trace limit" value={limit} disabled={act.going}
            onChange={e => { setLimit(e.target.value); clear() }} /> traces
        </label>
        <select className="h-7 max-w-full rounded-md border border-border bg-background px-2" aria-label="Analysis version" disabled={act.going}
          value={version} onChange={e => { setVersion(e.target.value); clear() }}>
          <option value="">All versions</option>{versions.map(v => <option key={v}>{v}</option>)}
        </select>
        <Button ref={proceed} title="Preview analysis (⌘/Ctrl + Enter)" className="sm:ml-auto" disabled={!question.trim() || !Number.isInteger(+limit) || +limit < 1 || +limit > 100 || act.going}
          variant={packet ? "outline" : "default"} onClick={() => { clear(); void act.run(async () => setPacket(await call("diagnosis_preview", args))) }}>Preview analysis</Button>
      </div>
      <p className="text-xs leading-5 text-muted-foreground">Up to 100 execution traces, newest saved first. Excludes imported answers without logs. Your question and anonymous measurements are shared only after you approve.</p>
      {packet && !report && <>
        <div role="status" className="font-medium">{packet.count} traces · {packet.passed} passed · {packet.failed} failed · {packet.unknown} unverified · {packet.toolErrors} with tool errors</div>
        <Message text={packet.message} />
        <p className="text-xs leading-5 text-muted-foreground">Case names, raw prompts, answers, steps, and private notes are excluded. Remove any private details from your question. Your provider may charge for this request.</p>
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <AgentFields task={task} label="Analysis" disabled={act.going} />
          <Button disabled={!active || act.going} loading={act.going} onClick={() => void act.run(async () => {
            const result = await ask<Analysis>("diagnose_traces", { ...args, stamp: packet.stamp, preview: packet.message })
            setReport({ ...result, by: [title, names.model].filter(Boolean).join(" · ") })
          })}>Send for analysis</Button>
        </div>
      </>}
      {report && <><p className="text-muted-foreground">Reviewed by {report.by} · {packet?.count} traces</p>
        <Proposal project={project} report={report} traces={traces} /></>}
    </>}
    <ProblemNote problem={act.problem} />
  </section>
}

function Message({ text }: { text: string }) {
  return <details open className="grid min-w-0 gap-2">
    <summary className="w-fit cursor-pointer text-xm font-medium">Message preview</summary>
    <pre className="max-h-44 overflow-auto rounded-md bg-muted p-3 text-xs leading-5 whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</pre>
  </details>
}

export function PromptTrial({ project, trace, versions }: { project: string; trace: Trace; versions: string[] }) {
  const [scope, setScope] = useState("case")
  const [version, setVersion] = useState("")
  const args = { project, id: trace.id, revision: trace.revision, scope }
  const preview = useCall<Packet>("prompt_preview", args)
  const act = useAction()
  const task = useTaskAgent(trace.id)
  const { active, ask, title } = task
  const target = version.trim()
  const [consent, approve] = useState("")
  const token = JSON.stringify([active?.agent, active?.model, active?.effort, target, scope, preview.data?.stamp, preview.data?.message])
  useEffect(() => { approve("") }, [token])
  const ready = preview.data && target && !versions.includes(target) && active && token === consent
  return <section className="grid min-w-0 gap-4 text-xm" aria-label="Prompt simulation">
    <p>Try the saved instruction on recorded inputs. Loopomi submits one text request to the selected agent. It scores the returned answers locally, without replaying the original tools.</p>
    <label className="flex flex-wrap items-center gap-2">Inputs
      <select className="h-7 rounded-md border border-border bg-background px-2" disabled={act.going} value={scope}
        onChange={e => { setScope(e.target.value); approve(""); act.clear() }}>
        <option value="case">This case only</option><option value="suite">Full baseline (up to 12)</option>
      </select>
    </label>
    <ProblemNote problem={preview.problem ?? act.problem} />
    {preview.data && <>
      <Message text={preview.data.message} />
      <label className="grid gap-1.5">Candidate version
        <Input placeholder="e.g. prompt-v2" disabled={act.going} value={version} maxLength={40} onChange={e => { setVersion(e.target.value); approve("") }} />
      </label>
      {versions.includes(target) && <p role="alert">This version already has results. Choose a different name.</p>}
      <p className="text-muted-foreground">All selected inputs share one request. Expected answers stay local. This tests answer quality only. Use your full agent to measure tool behavior, cost, and latency.</p>
      <label className="flex items-start gap-2"><input type="checkbox" className="mt-1 shrink-0" disabled={!active || act.going || !target || versions.includes(target)}
        onChange={e => approve(e.target.checked ? token : "")} checked={consent === token} />
        <span>Send the instruction and {preview.data.count} {preview.data.count === 1 ? "input" : "inputs"} to {title} and save the answers in this project. My provider may charge for this request.</span>
      </label>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <AgentFields task={task} label="Trial" disabled={act.going} />
        <Button disabled={!ready || act.going} loading={act.going} onClick={() => void act.run(async () => {
          if (!preview.data || !ready) return
          await ask("run_prompt_trial", { ...args, version: target, stamp: preview.data.stamp, preview: preview.data.message })
          if (location.hash === at("cycle", "test", trace.id)) go("regression", "case-" + trace.id, target)
        })}>Run prompt trial</Button>
      </div>
    </>}
  </section>
}
