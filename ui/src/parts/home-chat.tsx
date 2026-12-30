import { useLayoutEffect, useRef, useState, type ComponentProps } from "react"
import { ArrowUp, ArrowUpRight, BookOpen, ChevronRight, ListRestart } from "lucide-react"
import { call, Problem, useAction, type Run } from "@/api"
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Textarea } from "@/components/ui/textarea"
import { planHomeSweep } from "@/lib/diagnosis-sweep"
import { at } from "@/route"
import { Approval } from "./agent-approval"
import { AgentFields, profileName, useTaskAgent } from "./agent-switcher"
import type { ResearchAction } from "./assistance"
import { cycleLink } from "./cycle"
import { AttachRun, inferenceExample, Measurements, TrainingHighlights, sourceLink, trainingExample, type Evidence, type Source, type Sweep } from "./home-evidence"
import { HomeTrainingActions } from "./home-training-actions"
import { ProblemNote } from "./state"
import { PlanWithTeam } from "./team-launch"
import type { Workspace } from "./workspaces"

const tools = {
  none: "Advice only", compare_practice: "Compare practice answers", rank_benchmark: "Rank benchmark",
  plan_benchmark: "Plan benchmark", training_recipe: "Build training recipe", training_trial: "Propose trial",
}
type Tool = keyof typeof tools
type Result = NonNullable<ComponentProps<typeof HomeTrainingActions>["result"]> & {
  summary: string; sweep?: Parameters<typeof planHomeSweep>[0]; report?: Sweep
}
type Advice = { answer: string; experiment: string; verification: string }
type Prior = Advice & { question: string; result: string }
type Packet = { message: string; stamp: string; data: Evidence | null }
type Reply = Advice & { tool: Tool; result: Result | null }
type Turn = Reply & { id: number; agent: string; workspace: Workspace; args: Request; stamp: string; data: Evidence | null }
type Request = { question: string; source?: Source["source"]; run?: string; project?: string; history: Prior[] }

const link = "inline-flex items-center gap-1 rounded-sm text-xs text-action-ink underline-offset-4 hover:underline focus-ring"
const summary = "cursor-pointer rounded-sm text-xs text-action-ink focus-ring"
const speed = { source: inferenceExample, text: "Can I speed up inference without losing accuracy?" }
const examples: Record<Workspace, { text: string; source?: Source }[]> = {
  training: [{ source: trainingExample, text: "Which LoRA run should I keep?" }, { text: "Draft a LoRA recipe for Qwen/Qwen3-4B with template qwen3." }],
  inference: [speed, { text: "Plan a latency test at concurrency 1, 2 and 4." }],
  agent: [{ text: "How do I catch a missed tool call?" }, { text: "How can I test a prompt fix for regressions?" }],
}
const placeholders = {
  training: "What would you like to fine-tune or compare?",
  inference: "What should run faster or cost less?",
  agent: "Describe an agent failure or a change you want to test…",
}

function EvidenceDetails({ data, source, preview }: { data: Evidence; source: Source; preview?: boolean }) {
  return <details className="min-w-0">
    <summary className={summary}>{data.simulated ? "Simulated" : "Saved"} {source.source === "training" ? "training metrics" : "benchmark results"} · {source.label}</summary>
    <div className="mt-2 grid min-w-0 gap-2">
      {preview && <TrainingHighlights data={data} />}
      <Measurements data={data} />
      <a className={link} href={sourceLink(source)}>Open original {source.source === "training" ? "run" : "benchmark"}<ChevronRight className="size-3" /></a>
    </div>
  </details>
}

function Response({ turn, source, project, follow }: {
  turn: Turn; source?: Source; project: string | null; follow?: () => void
}) {
  const { args, agent, answer, experiment, verification, data, tool, result } = turn
  const { question } = args
  async function recheck() {
    const latest = await call<Packet>("home_agent_preview", args)
    if (latest.stamp !== turn.stamp) {
      throw new Problem("The measurements changed. Ask Yoomi to review the latest run before drafting a trial.", "changed", null, null)
    }
  }
  const area = source?.source ?? (result?.sweep ? "inference" : result?.recipe ? "training" : undefined)
  const brief = [experiment, verification, result?.summary].filter(Boolean).join("\n")
  return <article className="grid min-w-0 grid-cols-1 gap-3">
    <p className="max-w-[90%] justify-self-end rounded-xl rounded-br-sm bg-muted px-3 py-2 whitespace-pre-wrap">{question}</p>
    <div className="grid min-w-0 grid-cols-1 gap-2.5">
      {data && <TrainingHighlights data={data} />}
      {result && <section aria-label="Local tool result" className="grid min-w-0 grid-cols-1 gap-1.5 rounded-lg bg-muted/55 px-3 py-2.5">
        <h3 className="text-xs font-medium text-muted-foreground">{tools[tool]} · Local result</h3>
        <p className="font-medium tabular-nums">{result.summary}</p>
        {result.report && <details><summary className={summary}>Compare loads</summary><Measurements data={result.report} /></details>}
        <div className="flex flex-wrap gap-1 empty:hidden">
          <HomeTrainingActions result={result} project={project} run={source?.run} recheck={recheck} />
          {result.sweep && <Button type="button" size="sm" variant="outline" onClick={() => result.sweep && planHomeSweep(result.sweep, experiment, verification)}>Review benchmark<ChevronRight /></Button>}
          {follow && <Button type="button" size="sm" variant="ghost" onClick={follow}>Ask about this result<ArrowUpRight /></Button>}
        </div>
      </section>}
      <div className="flex items-center gap-2 text-xs text-muted-foreground"><img className="size-5" src="/icon.svg" alt="" />{agent}{result && " · Before the local check"}</div>
      <p className="whitespace-pre-wrap">{answer}</p>
      {!source && tool === "none" && turn.workspace === "agent" && <a className={link + " justify-self-start"} href={cycleLink("diagnose")}>
        Inspect agent traces<ChevronRight className="size-3" />
      </a>}
      {data && source && <EvidenceDetails data={data} source={source} />}
      {(experiment || verification) && <>
        <div className="grid min-w-0 gap-1.5 border-l-2 border-border pl-3 whitespace-pre-line">
          {experiment && <p><strong className="block font-medium">Proposed change</strong>{experiment}</p>}
          {verification && <p><strong className="block font-medium">Verification</strong>{verification}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <CopyButton size="icon-xs" value={brief} label="Copy experiment brief" />
          {area && project && <PlanWithTeam intent={{ area, goal: brief }} />}
          <span className="text-xs text-muted-foreground">No job started.</span>
        </div>
      </>}
    </div>
  </article>
}

function prior({ args: { question }, answer, experiment, verification, result }: Turn): Prior {
  return { question, answer, experiment, verification, result: result?.summary ?? "" }
}

function DraftResearch({ visited, disabled, open }: { visited: boolean; disabled: boolean; open: () => void }) {
  const trigger = <button type="button" className={link + " disabled:text-muted-foreground"} disabled={disabled} onClick={visited ? undefined : open}>
    <BookOpen className="size-3.5" />Draft in Research
  </button>
  if (!visited) return trigger
  return <AlertDialog>
    <AlertDialogTrigger asChild>{trigger}</AlertDialogTrigger>
    <AlertDialogContent>
      <AlertDialogHeader>
        <AlertDialogTitle>Start a new research question?</AlertDialogTitle>
        <AlertDialogDescription>This replaces any unsaved search or study plan. Your saved questions and sources stay intact.</AlertDialogDescription>
      </AlertDialogHeader>
      <AlertDialogFooter>
        <AlertDialogCancel>Cancel</AlertDialogCancel>
        <AlertDialogAction onClick={open}>Start new draft</AlertDialogAction>
      </AlertDialogFooter>
    </AlertDialogContent>
  </AlertDialog>
}

export function HomeChat({ workspace, research, visitedResearch, project, runs, panel: activePanel }: {
  workspace: Workspace; research: ResearchAction; visitedResearch: boolean; project: string | null; runs?: Run[]; panel?: string
}) {
  const task = useTaskAgent()
  const action = useAction()
  const [question, edit] = useState("")
  const [source, attach] = useState<Source>()
  const [history, setHistory] = useState<Turn[]>([])
  const [review, setReview] = useState<{ args: Request; packet: Packet }>()
  const thread = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const panel = useRef<HTMLElement>(null)
  const last = history.at(-1)
  const text = question.trim()
  useLayoutEffect(() => {
    if (!last && !review && !action.problem) return
    if (thread.current && !review) {
      const end = thread.current.lastElementChild
      thread.current.scrollTop = end ? thread.current.scrollHeight - end.clientHeight : 0
    }
    const target = review ? panel.current?.querySelector("[data-review]") : panel.current
    target?.scrollIntoView({ block: "nearest" })
  }, [last, review, action.problem])

  function choose(next?: Source) {
    if (source?.source !== next?.source || source?.run !== next?.run) setHistory([])
    action.clear()
    attach(next)
  }
  function reset() {
    setReview(undefined)
    setHistory([])
    choose()
    edit("")
    requestAnimationFrame(() => input.current?.focus())
  }
  function askAboutResult() {
    edit("How does the latest local result change your recommendation? What should I check next?")
    input.current?.focus()
  }
  function draftResearch() {
    // The question goes into the private draft, never the public search terms or the URL.
    research({ question: text.replace(/[\r\n]+/g, " "), keywords: "", guided: true, back: at("home", workspace) })
  }
  function preview() {
    if (!text || action.going || review) return
    const args: Request = { question: text, history: history.slice(-3).map(prior),
      source: source?.source, run: source?.run, project: source && source.run !== "example" ? project ?? undefined : undefined }
    void action.run(async () => {
      const packet = await call<Packet>("home_agent_preview", args)
      setReview({ args, packet })
    })
  }
  function send() {
    if (!review || !task.active || action.going) return
    const { packet, args } = review
    const agent = [task.title, profileName(task.selected), task.names.model, task.names.effort].filter(Boolean).join(" · ")
    void action.run(async () => {
      const reply = await task.ask<Reply>("ask_home_agent", { ...args, stamp: packet.stamp, preview: packet.message, approved: true })
      setHistory(old => [...old.slice(-11), { ...reply, id: (old.at(-1)?.id ?? 0) + 1, args, stamp: packet.stamp, agent, workspace, data: packet.data }])
      setReview(undefined)
      edit("")
      requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
    })
  }

  return <section ref={panel} aria-label="Ask Yoomi" className="grid min-w-0 scroll-mt-16 grid-cols-1 gap-2.5 text-xm leading-5 [overflow-wrap:anywhere]">
    <div className="mb-3 flex flex-wrap items-center justify-center gap-3">
      <img alt="" src="/icon.svg" className="size-8" />
      <h1 className="text-2xl font-semibold tracking-tight">Ask Yoomi</h1>
      {(last || review) && <Button size="xs" className="ml-auto" variant="ghost" disabled={action.going} onClick={reset}><ListRestart />New chat</Button>}
    </div>
    {last && <div ref={thread} role="log" aria-label="Conversation" tabIndex={0}
      className="grid max-h-[clamp(16rem,calc(100dvh-18rem),38rem)] min-w-0 grid-cols-1 gap-6 overflow-auto overscroll-contain rounded-sm pr-2 pb-2 focus-ring">
      {history.map(turn => <Response key={turn.id} turn={turn} project={project} source={source}
        follow={turn === last && !review && !question && !action.going ? askAboutResult : undefined} />)}
    </div>}
    {review ? <div data-review className="grid min-w-0 scroll-mt-16 grid-cols-1 gap-3 rounded-xl border bg-card p-4">
      <h3 className="font-semibold">Review before sending</h3>
      <p className="max-h-32 overflow-auto whitespace-pre-wrap">{review.args.question}</p>
      {review.packet.data && source && <EvidenceDetails data={review.packet.data} source={source} preview />}
      <p className="text-xs text-muted-foreground">
        {review.args.history.length ? "Includes the last " + review.args.history.length + (review.args.history.length === 1 ? " turn. " : " turns. ") : ""}
        {!source && workspace === "agent" && "No project traces are attached. "}
        Yoomi can run one local tool after the reply. No files are changed or jobs started.
      </p>
      <details className="min-w-0">
        <summary className={summary}>Full request and available tools</summary>
        <pre className="mt-2 max-h-56 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{review.packet.message}</pre>
      </details>
      <AgentFields task={task} label="Home" disabled={action.going} />
      {!task.active && !task.looking && <p className="text-xs text-muted-foreground">Choose an agent above or <a className={link} href={at("agents")}>connect a model</a>.</p>}
      <Approval key={review.packet.stamp} selection={task} label="Home" description="Send this request to" action="Send to agent"
        ready busy={action.going} send={send} back={() => { setReview(undefined); action.clear(); requestAnimationFrame(() => input.current?.focus()) }} />
      {action.going && <p role="status" className="text-xs text-muted-foreground">Waiting for {task.title}… Keep Home open for the reply.</p>}
    </div> : <>
      <div className="grid min-w-0 grid-cols-1 gap-2 rounded-xl border border-outline-border bg-field-surface p-3 focus-within:border-input-focus">
        <Textarea ref={input} value={question} maxLength={1200} rows={2} aria-label="Message for Yoomi" disabled={action.going}
          className="max-h-36 min-h-14 resize-none rounded-none border-0 bg-transparent px-1 py-0.5 text-sm placeholder:text-muted-foreground hover:bg-transparent focus-visible:ring-0"
          placeholder={last ? "Ask a follow-up…" : activePanel === "research" ? "What would you like to investigate?" :
            activePanel === "shortcuts" ? placeholders[workspace] : "What would you like to improve?"}
          onChange={e => edit(e.target.value)}
          onKeyDown={e => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
              e.preventDefault()
              preview()
            }
          }} />
        <div className="flex min-w-0 items-end gap-1.5">
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1">
            <AttachRun workspace={workspace} project={project} runs={runs} source={source} choose={choose} disabled={action.going} />
            <AgentFields task={task} label="Home" disabled={action.going} defer />
          </div>
          <Button aria-label="Preview request" title="Preview request (Enter)" size="icon-sm"
            className="disabled:bg-card disabled:text-muted-foreground" disabled={!text} loading={action.going} onClick={preview}><ArrowUp /></Button>
        </div>
      </div>
      {last ? <p className="text-xs text-muted-foreground">Changing context starts a new chat. Only the last three turns go into the next preview.</p> :
        !source && (text || activePanel === "shortcuts") && <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
          {text ? <>
            <DraftResearch visited={visitedResearch} disabled={action.going || text.length > 500} open={draftResearch} />
            {text.length > 500 && <span className="text-xs text-muted-foreground">Research questions can have up to 500 characters.</span>}
          </> : <>
            <span className="text-xs text-muted-foreground">Try an example</span>
            {examples[workspace].map(({ source: example, text }) => <button key={text} className={link + " text-left"} disabled={action.going}
              title={example && "Try the simulated " + example.label} onClick={() => { choose(example); edit(text); input.current?.focus() }}>
              <ArrowUpRight className="size-3.5 shrink-0" />{text}
            </button>)}
          </>}
        </div>}
    </>}
    <ProblemNote problem={action.problem} />
  </section>
}
