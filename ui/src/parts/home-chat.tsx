import { memo, useCallback, useLayoutEffect, useRef, useState, type ComponentProps } from "react"
import { ArrowDown, ArrowUpRight, BookOpen, CheckCheck, ChevronRight, CornerUpLeft, ListRestart, RotateCcw, X } from "lucide-react"
import { call, Problem, useAction, type Run } from "@/api"
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { cn } from "@/lib/utils"
import { HomeReplyText } from "./home-reply-text"
import { HomeComposer, starters } from "./home-composer"
import { FollowUps, HomeProgress } from "./home-progress"
import { planHomeSweep } from "@/lib/diagnosis-sweep"
import { at } from "@/route"
import { Approval } from "./agent-approval"
import { AgentFields, profileName, useTaskAgent } from "./agent-switcher"
import type { ResearchAction } from "./assistance"
import { cycleLink } from "./cycle"
import { Measurements, TrainingHighlights, sourceLink, type Evidence, type Source, type Sweep } from "./home-evidence"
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
type Packet = { tools: Tool[]; message: string; stamp: string; data: Evidence | null }
type Reply = Advice & { tool: Tool; result: Result | null }
type Turn = Reply & { id: string; agent: string; workspace: Workspace; args: Request; stamp: string; data: Evidence | null }
type Request = { question: string; source?: Source["source"]; run?: string; project?: string; history: Prior[] }

const link = "inline-flex items-center gap-1 rounded-sm text-xs text-action-ink underline-offset-4 hover:underline focus-ring"
const summary = "cursor-pointer rounded-sm text-xs text-action-ink focus-ring"
const examples = { training: starters.slice(0, 2), inference: starters.slice(2, 4), agent: starters.slice(4) }
type Review = { args: Request; packet: Packet; from?: number | "retry" }
type Pending = { id: string; question: string; agent: string; since: number }
type Failure = { question: string; problem: Problem }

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

function Question({ text, reuse }: { text: string; reuse?: () => void }) {
  return <div className="group/question flex min-w-0 items-center justify-end gap-1.5">
    {reuse && <Button size="icon-sm" variant="ghost" aria-label="Reuse question" title="Use this question again"
      className="text-muted-foreground pointer-fine:opacity-0 group-hover/question:opacity-100 focus-visible:opacity-100" onClick={reuse}><CornerUpLeft /></Button>}
    <p dir="auto" className="max-w-[88%] rounded-2xl bg-muted px-4 py-2.5 text-[0.9375rem] leading-relaxed whitespace-pre-wrap">{text}</p>
  </div>
}

const Response = memo(function Response({ turn, source, project, follow, compose }: {
  turn: Turn; source?: Source; project: string | null; follow: boolean; compose?: (message: string) => void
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
  return <article className="grid min-w-0 grid-cols-1 gap-5">
    <Question text={question} reuse={compose && (() => compose(question))} />
    <div className="grid min-w-0 grid-cols-1 gap-3">
      <div className="flex items-center gap-2">
        <img className="size-5" src="/icon.svg" alt="" />
        <span className="font-semibold">Yoomi</span>
        <span className="truncate text-xs text-muted-foreground" title={agent}>{agent}</span>
      </div>
      <div dir="auto" className="min-w-0 text-[0.9375rem] leading-relaxed"><HomeReplyText text={answer} /></div>
      {!source && tool === "none" && turn.workspace === "agent" && <a className={link + " justify-self-start"} href={cycleLink("diagnose")}>
        Inspect agent traces<ChevronRight className="size-3" />
      </a>}
      {result && <section aria-label="Local tool result" className="grid min-w-0 grid-cols-1 gap-2 rounded-xl border bg-muted/30 p-3">
        <h3 className="flex flex-wrap items-center gap-x-2 font-medium">
          <CheckCheck aria-hidden className="size-4 text-action-ink" />{tools[tool]}
          <span className="text-xs font-normal text-muted-foreground">Checked locally after the reply</span>
        </h3>
        <p className="tabular-nums">{result.summary}</p>
        {result.report && <details><summary className={summary}>Compare loads</summary><Measurements data={result.report} /></details>}
        <div className="flex flex-wrap gap-1 empty:hidden">
          <HomeTrainingActions result={result} project={project} run={source?.run} recheck={recheck} />
          {result.sweep && <Button type="button" size="sm" variant="outline" onClick={() => result.sweep && planHomeSweep(result.sweep, experiment, verification)}>Review benchmark<ChevronRight /></Button>}
          {follow && compose && <Button type="button" size="sm" variant="ghost"
            onClick={() => compose("How does the latest local result change your recommendation? What should I check next?")}>Ask about this result<ArrowUpRight /></Button>}
        </div>
      </section>}
      {data && source && <EvidenceDetails data={data} source={source} preview />}
      {(experiment || verification) && <details className="min-w-0">
        <summary className="cursor-pointer rounded-sm font-medium focus-ring">Experiment &amp; verification</summary>
        <div className="mt-2 grid min-w-0 gap-2.5">
          {experiment && <div><strong className="font-medium">Proposed change</strong><HomeReplyText text={experiment} /></div>}
          {verification && <div><strong className="font-medium">Verification</strong><HomeReplyText text={verification} /></div>}
          <div className="flex flex-wrap items-center gap-2">
            <CopyButton size="icon-sm" value={brief} label="Copy experiment brief" />
            {area && project && <PlanWithTeam intent={{ area, goal: brief }} />}
            <span className="text-xs text-muted-foreground">No job started.</span>
          </div>
        </div>
      </details>}
      <div className="-mt-1 -ml-1 flex items-center gap-1 text-muted-foreground">
        <CopyButton size="icon-sm" value={[answer, brief].filter(Boolean).join("\n\n")} label="Copy response" className="text-muted-foreground" />
      </div>
    </div>
  </article>
})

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
  const [review, setReview] = useState<Review>()
  const [pending, setPending] = useState<Pending>()
  const [failure, setFailure] = useState<Failure>()
  const [queue, setQueue] = useState<string[]>([])
  const [discard, setDiscard] = useState<{ next?: Source; draft: string }>()
  const [away, setAway] = useState(false)
  const thread = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const approval = useRef<HTMLDivElement>(null)
  const sendButton = useRef<HTMLButtonElement>(null)
  const inFlight = useRef(false)
  const last = history.at(-1)
  const text = question.trim()
  const conversation = !!(last || pending || failure)
  const focused = conversation || !!review
  const locked = action.going || !!review || !!pending

  function jump() {
    const log = thread.current
    if (log) log.scrollTop = log.scrollHeight
    setAway(false)
  }
  const focus = useCallback(() => {
    requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
  }, [])
  useLayoutEffect(() => {
    const log = thread.current
    if (!log) return
    const measure = () => setAway(log.scrollHeight - log.scrollTop - log.clientHeight > 48)
    const observer = new ResizeObserver(measure)
    observer.observe(log)
    if (log.firstElementChild) observer.observe(log.firstElementChild)
    log.addEventListener("scroll", measure)
    return () => { observer.disconnect(); log.removeEventListener("scroll", measure) }
  }, [conversation])
  useLayoutEffect(() => {
    if (review) {
      approval.current?.focus({ preventScroll: true })
      return
    }
    const log = thread.current
    if (!log || (!pending && away)) return
    // Open long answers at the start of the exchange. Don't drag a reader away from older messages.
    const end = log.firstElementChild?.lastElementChild
    if (end) log.scrollTop = Math.max(0, log.scrollHeight - Math.max(end.clientHeight + 24, log.clientHeight))
  }, [pending, last, review, failure])

  function start(next?: Source, draft = "") {
    if (pending || action.going) return
    setReview(undefined)
    setFailure(undefined)
    setHistory([])
    setQueue([])
    setAway(false)
    attach(next)
    action.clear()
    edit(draft)
    focus()
  }
  function choose(next?: Source, draft = question) {
    if (locked) return false
    if (source?.source !== next?.source || source?.run !== next?.run) {
      if (queue.length) {
        setDiscard({ next, draft })
        return false
      }
      start(next, draft)
    } else {
      action.clear()
      edit(draft)
    }
    return true
  }
  const compose = useCallback((message: string) => {
    edit(message)
    focus()
  }, [focus])
  function draftResearch() {
    research({ question: text.replace(/[\r\n]+/g, " "), keywords: "", guided: true, back: at("home", workspace) })
  }
  function preview(value: string, from?: Review["from"]) {
    if (!value || locked || inFlight.current) return
    const args: Request = { question: value, history: history.slice(-3).map(prior),
      source: source?.source, run: source?.run, project: source && source.run !== "example" ? project ?? undefined : undefined }
    inFlight.current = true
    void action.run(async () => {
      const packet = await call<Packet>("home_agent_preview", args)
      setReview({ args, packet, from })
    }).finally(() => { inFlight.current = false })
  }
  function submit() {
    if (!text || text.length > 2400 || Array.from(text).length > 1200) return
    if (!pending) return preview(text)
    if (queue.length >= 5) return
    setQueue(items => [...items, text])
    compose("")
  }
  function remove(index: number) {
    setQueue(items => items.filter((_, i) => i !== index))
  }
  function editQueued(index: number) {
    // Swap with a nonempty draft so neither question disappears.
    if (text) setQueue(items => items.map((q, i) => i === index ? question : q))
    else remove(index)
    compose(queue[index])
  }
  function back() {
    if (!review) return
    setReview(undefined)
    if (typeof review.from === "number") editQueued(review.from)
    else if (review.from === "retry" && !text) compose(review.args.question)
    else focus()
  }
  async function send() {
    if (!review || !task.active || action.going || inFlight.current) return
    inFlight.current = true
    const { packet, args, from } = review
    const agent = [task.title, profileName(task.selected), task.names.model, task.names.effort].filter(Boolean).join(" · ")
    const id = crypto.randomUUID()
    setPending({ id, question: args.question, agent, since: Date.now() })
    setReview(undefined)
    setFailure(undefined)
    setAway(false)
    if (typeof from === "number") remove(from)
    else if (from !== "retry" || text === args.question) edit("")
    focus()
    try {
      const reply = await task.ask<Reply>("ask_home_agent", { ...args, stamp: packet.stamp, preview: packet.message, approved: true, request_id: id })
      setHistory(old => [...old.slice(-11), { ...reply, id, args, stamp: packet.stamp, agent, workspace, data: packet.data }])
    } catch (e) {
      setFailure({ question: args.question, problem: e instanceof Problem ? e : new Problem(String(e), "agent_failed", null, null) })
    } finally {
      inFlight.current = false
      setPending(undefined)
    }
  }

  return <section aria-label="Ask Yoomi" data-conversation={focused || undefined}
    className={cn("flex min-w-0 flex-col gap-3 text-xm leading-5 [overflow-wrap:anywhere]",
      conversation && "h-[calc(100dvh-var(--bar-height)-2.5rem)] min-h-80 sm:h-[calc(100dvh-var(--bar-height)-2.875rem)]")}>
    <div className={cn("flex items-center", focused ? "gap-2" : "mb-2 justify-center gap-3")}>
      <img alt="" src="/icon.svg" className={focused ? "size-5" : "size-8"} />
      <h1 className={cn("font-semibold tracking-tight", focused ? "text-base" : "text-2xl")}>Ask Yoomi</h1>
      {focused && <Button size="sm" className="ml-auto text-muted-foreground" variant="ghost" disabled={action.going || !!pending}
        onClick={() => queue.length || text ? setDiscard({ draft: "" }) : start()}><ListRestart />New chat</Button>}
    </div>
    {discard && <AlertDialog open onOpenChange={open => { if (!open) setDiscard(undefined) }}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Start a new chat?</AlertDialogTitle>
          <AlertDialogDescription>
            This clears the current conversation{queue.length > 0 && " and queued follow-ups"}.
            {discard.draft ? " The new question stays in the editor." : " Any unsent draft will be lost."}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep editing</AlertDialogCancel>
          <AlertDialogAction onClick={() => start(discard.next, discard.draft)}>Start new chat</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>}
    {conversation && <div className="relative min-h-20 flex-1">
      <div ref={thread} role="log" aria-label="Conversation" tabIndex={0}
        className="relative h-full min-w-0 overflow-y-auto overscroll-contain rounded-md focus-ring">
        <div className="grid min-w-0 grid-cols-1 gap-8 px-1 pt-3 pb-4">
          {history.map(turn => <Response key={turn.id} turn={turn} project={project} source={source}
            follow={turn === last} compose={!locked && !question ? compose : undefined} />)}
          {pending && <Question text={pending.question} />}
          {failure && <div className="grid min-w-0 grid-cols-1 gap-3">
            <Question text={failure.question} reuse={!locked && !question ? () => compose(failure.question) : undefined} />
            {failure.problem.code === "cancelled" ?
              <p role="status" className="text-muted-foreground">Response stopped. Your provider may still process or bill this request.</p> :
              <ProblemNote problem={failure.problem} />}
            <div className="flex items-center gap-2">
              <Button variant="outline" size="sm" disabled={locked} onClick={() => preview(failure.question, "retry")}><RotateCcw />Retry request</Button>
              <Button variant="ghost" size="sm" disabled={locked} onClick={() => setFailure(undefined)}><X />Dismiss</Button>
            </div>
          </div>}
        </div>
      </div>
      {away && <Button className="absolute bottom-1 left-1/2 -translate-x-1/2 rounded-full border bg-background shadow-sm"
        variant="secondary" size="icon" aria-label="Jump to latest" title="Jump to latest" onClick={jump}><ArrowDown /></Button>}
    </div>}
    {pending && <HomeProgress id={pending.id} since={pending.since} agent={pending.agent} />}
    <ProblemNote problem={action.problem} />
    {review ? <div data-review ref={approval} tabIndex={-1}
      className="grid max-h-[min(68dvh,40rem)] min-h-32 min-w-0 grid-cols-1 gap-3 overflow-y-auto overscroll-contain rounded-2xl border bg-field-surface p-4 outline-hidden"
      onKeyDown={e => {
        if (e.defaultPrevented || e.nativeEvent.isComposing || e.keyCode === 229) return
        if (e.key === "Escape") { e.preventDefault(); back() }
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
          e.preventDefault()
          sendButton.current?.click()
        }
      }}>
      <div className="flex flex-wrap items-center justify-between gap-1">
        <h2 className="text-sm font-semibold">Review before sending</h2>
        <AgentFields task={task} label="Home" disabled={false} />
      </div>
      <p dir="auto" className="max-h-28 overflow-auto whitespace-pre-wrap">{review.args.question}</p>
      {review.packet.data && source && <EvidenceDetails data={review.packet.data} source={source} preview />}
      <div className="grid min-w-0 gap-1.5 text-xs text-muted-foreground">
        <p>{review.args.history.length > 0 && "Includes the last " + review.args.history.length + (review.args.history.length === 1 ? " turn. " : " turns. ")}
          {!source && workspace === "agent" && "No project traces are attached. "}
          {review.packet.tools.some(t => t !== "none") ? "Yoomi can run one local check. No file changes or new jobs." : "Advice only. No tools will run."}
        </p>
        <details className="min-w-0">
          <summary className={summary}>Full request and available tools</summary>
          <pre className="mt-2 max-h-48 overflow-auto rounded-lg bg-muted p-3 text-xs whitespace-pre-wrap">{review.packet.message}</pre>
        </details>
      </div>
      {!task.active && !task.looking && <p className="text-xm">Choose an agent above or <a className={link} href={at("agents")}>connect a model</a>.</p>}
      <Approval key={review.packet.stamp} selection={task} label="Home" description="Send this request to" action="Send to agent"
        sendRef={sendButton} ready busy={false} send={send} back={back} />
    </div> : <>
      {!!queue.length && <FollowUps queue={queue} disabled={action.going}
        review={pending ? undefined : i => preview(queue[i], i)} edit={editQueued} remove={remove} />}
      <HomeComposer input={input} question={question} source={source} workspace={workspace} panel={activePanel}
        project={project} runs={runs} task={task} prompts={history.map(t => t.args.question)}
        pending={!!pending} full={!!pending && queue.length >= 5} disabled={action.going} submit={submit} edit={edit} choose={choose} />
      {!conversation && !source && !/^\/[a-z]*$/i.test(text) && (text || activePanel === "shortcuts") && <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        {text ? <>
          <DraftResearch visited={visitedResearch} disabled={action.going || text.length > 500} open={draftResearch} />
          {text.length > 500 && <span className="text-xs text-muted-foreground">Research questions can have up to 500 characters.</span>}
        </> : <>
          <span className="text-xs text-muted-foreground">Try an example</span>
          {examples[workspace].map(({ source: example, text }) => <button key={text} className={link + " text-left"} disabled={action.going}
            title={example && "Try the simulated " + example.label} onClick={() => { if (choose(example, text)) focus() }}>
            <ArrowUpRight className="size-3.5 shrink-0" />{text}
          </button>)}
        </>}
      </div>}
    </>}
  </section>
}
