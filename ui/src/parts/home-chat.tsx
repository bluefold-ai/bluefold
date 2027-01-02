import { ChatWindows, WindowMenu, type WindowControls } from "./home-windows"
import { FileList, type Attachment } from "./home-files"
import { Drafts, type SavedDraft } from "./home-drafts"
import { memo, useCallback, useContext, useLayoutEffect, useRef, useState, type ComponentProps, type ReactNode } from "react"
import { Ellipsis, ArrowDown, ArrowUpRight, BookOpen, Check, ChevronDown, ChevronRight, CornerUpLeft, EyeOff, FileText, FlaskConical, ListRestart, RotateCcw, Table2, TextQuote, X } from "lucide-react"
import { call, Problem, useAction, type Run } from "@/api"
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { cn } from "@/lib/utils"
import { HomeReplyText } from "./home-reply-text"
import { HomeComposer, starters } from "./home-composer"
import { HomeInvestigation } from "./home-investigation"
import { HomeProgress, StopResponse, type Pending } from "./home-progress"
import { ChatHistory, type ChatSummary } from "./home-chats"
import { Switch } from "@/components/ui/switch"
import { FollowUps, type QueueEdit } from "./home-follow-ups"
import { HomeQuote } from "./home-quote"
import { useHomeThread } from "./home-thread"
import { planHomeSweep } from "@/lib/diagnosis-sweep"
import { at } from "@/route"
import { Approval } from "./agent-approval"
import { homePurpose } from "@/lib/agent-routing"
import type { AgentTarget } from "@/api"
import { AgentFields, profileName, useTaskAgent } from "./agent-switcher"
import type { ResearchAction } from "./assistance"
import { cycleLink } from "./cycle"
import { Measurements, TrainingHighlights, sourceLink, type Evidence, type Source, type Sweep } from "./home-evidence"
import { HomeTrainingActions } from "./home-training-actions"
import { ProblemNote } from "./state"
import { PlanWithTeam, TeamMeasurement } from "./team-launch"
import { ProjectRunDialog, RunProject, startRemembered } from "./project-run"
import { wantsProjectRun, type LocalRun } from "@/lib/project-run"
import type { ProjectOverview } from "@/lib/project-overview"
import { suggestGoalArea } from "@/lib/team-inference"
import { useNativeWindows } from "@/platform"
import type { Workspace } from "./workspaces"

const tools = {
  none: "Advice only", compare_practice: "Practice answers", rank_benchmark: "Benchmark ranking",
  plan_benchmark: "Plan benchmark", training_recipe: "Build training recipe", training_trial: "Propose trial",
}
type Tool = keyof typeof tools
type Result = NonNullable<ComponentProps<typeof HomeTrainingActions>["result"]> & {
  summary: string; sweep?: Parameters<typeof planHomeSweep>[0]; report?: Sweep
}
type Advice = { answer: string; experiment: string; verification: string }
type Prior = Advice & { question: string; result: string }
type Packet = { contextStamp?: string; tools: Tool[]; message: string; stamp: string; data: Evidence | null }
type Execution = { agentMs: number; toolMs: number; arguments: Record<string, unknown>; files: string[] }
type Reply = Advice & { execution?: Execution; tool: Tool; result: Result | null }
type Turn = Reply & { helpful?: boolean; target?: AgentTarget; id: string; agent: string; workspace: Workspace; args: Request; stamp: string; data: Evidence | null }
type Request = { attachments?: Attachment[]; question: string; source?: Source["source"]; run?: string; project?: string; history: Prior[] }

const link = "inline-flex items-center gap-1 rounded-sm text-xs text-action-ink underline-offset-4 hover:underline focus-ring"
const summary = "flex w-fit cursor-pointer items-center gap-1.5 rounded-sm py-1 text-xs font-medium text-muted-foreground hover:text-foreground focus-ring [details[open]>&>svg:last-child]:rotate-180"
const caret = "size-3.5 shrink-0"
const examples = { training: starters.slice(0, 2), inference: starters.slice(2, 4), agent: starters.slice(4) }
type Review = { args: Request; packet: Packet; from?: number | "retry" }
type ChatDraft = { files: Attachment[]; question: string; queue: string[]; editing?: QueueEdit; streaming: boolean }
type StoredChat = ChatSummary & { source: Source | null; turns: (Omit<Turn, "args"> & { question: string })[] }
type Completed = Reply & { chat?: ChatSummary; saveError?: string }
type Failure = { attachments?: Attachment[]; question: string; problem: Problem }

function EvidenceDetails({ data, source }: { data: Evidence; source: Source }) {
  return <details className="min-w-0 open:basis-full">
    <summary className={summary}>
      <Table2 className="size-3.5 shrink-0" />
      <span>{data.simulated ? "Simulated" : "Saved"} {source.source === "training" ? "training metrics" : "benchmark results"}{source.run !== "example" && " · " + source.label}</span>
      <ChevronDown className={caret} />
    </summary>
    <div className="mt-1 mb-2 grid min-w-0 gap-2">
      <div data-quotable className="grid min-w-0 gap-2">
        <TrainingHighlights data={data} />
        <Measurements data={data} />
      </div>
      <a className={link} href={sourceLink(source)}>Open original {source.source === "training" ? "run" : "benchmark"}<ChevronRight className="size-3" /></a>
    </div>
  </details>
}

function ConversationMenu({ questions, go }: { questions: string[]; go: (i: number) => void }) {
  return <DropdownMenu>
    <DropdownMenuTrigger asChild>
      <button className="flex items-center gap-1 rounded-sm focus-ring" type="button"
        title="Jump to question" aria-label="Jump to question">Ask Yoomi<ChevronDown className="size-3.5 text-muted-foreground" /></button>
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" className="w-80 max-w-[calc(100vw-2rem)]">
      <DropdownMenuLabel>In this chat</DropdownMenuLabel>
      {questions.map((q, i) => <DropdownMenuItem key={i} onSelect={() => go(i)}>
        <span aria-hidden className="w-4 shrink-0 text-xs text-muted-foreground tabular-nums">{i + 1}</span>
        <span dir="auto" className="truncate">{q.split("\n").find(line => line.trim() && !line.startsWith("> ")) || q}</span>
      </DropdownMenuItem>)}
    </DropdownMenuContent>
  </DropdownMenu>
}

function Question({ text, reuse }: { text: string; reuse?: () => void }) {
  const parts = /^> /m.test(text) ? text.split(/\n{2,}/) : [text]
  return <div className="group/question flex min-w-0 items-center justify-end gap-1.5">
    {reuse && <Button size="icon-sm" variant="ghost" aria-label="Reuse question" title="Use this question again"
      className="text-muted-foreground pointer-fine:opacity-0 group-hover/question:opacity-100 focus-visible:opacity-100" onClick={reuse}><CornerUpLeft /></Button>}
    <div className="max-w-[88%] space-y-2 rounded-2xl bg-muted px-4 py-2.5 text-[0.9375rem] leading-relaxed whitespace-pre-wrap @md:max-w-[80%]">
      {parts.map((part, i) =>
        part.startsWith("> ") && part.split("\n").every(line => line.startsWith("> ")) ?
          <blockquote key={i} className="flex gap-2 text-sm text-muted-foreground">
            <TextQuote aria-hidden className="mt-0.5 size-4 shrink-0" /><span dir="auto">{part.replace(/^> /gm, "")}</span>
          </blockquote> : <p key={i} dir="auto">{part}</p>)}
    </div>
  </div>
}

type TurnAction = "branch" | "edit" | "regenerate"
const Response = memo(function Response({ turn, source, project, follow, compose, branch, rate }: {
  rate?: (value: boolean | null) => void
  branch?: (action: TurnAction) => void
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
  return <article className="grid min-w-0 grid-cols-1 content-start gap-5">
    <Question text={question} reuse={compose && (() => compose(question))} />
    <div className="grid min-w-0 grid-cols-1 gap-3">
      <div className="flex items-center gap-2">
        <img className="size-5" src="/icon.svg" alt="" />
        <span className="font-semibold">Yoomi</span>
        <span className="truncate text-xs text-muted-foreground" title={agent}>{agent}</span>
      </div>
      <div data-quotable dir="auto" className="min-w-0 text-[0.9375rem] leading-relaxed"><HomeReplyText text={answer} /></div>
      {!source && tool === "none" && turn.workspace === "agent" && <a className={link + " justify-self-start"} href={cycleLink("diagnose")}>
        Inspect agent traces<ChevronRight className="size-3" />
      </a>}
      {result && <section aria-label="Local tool result" className="mt-1 grid min-w-0 grid-cols-1 gap-1.5 rounded-lg bg-muted/70 px-3.5 py-3">
        <h3 className="flex flex-wrap items-center gap-1.5 font-medium">
          <Check aria-hidden className="size-4 text-action-ink" />{tools[tool]}
          <span className="ml-auto text-xs font-normal text-muted-foreground">Checked locally</span>
        </h3>
        <p data-quotable dir="auto" className="text-sm leading-relaxed tabular-nums">{result.summary}</p>
        {result.report && <details className="min-w-0"><summary className={summary}>Compare loads<ChevronDown className={caret} /></summary><div data-quotable><Measurements data={result.report} /></div></details>}
        <div className="-ml-1.5 flex flex-wrap gap-1 empty:hidden">
          <HomeTrainingActions result={result} project={project} run={source?.run} recheck={recheck} />
          {result.sweep && <Button type="button" size="sm" variant="outline" onClick={() => result.sweep && planHomeSweep(result.sweep, experiment, verification)}>Review benchmark<ChevronRight /></Button>}
          {follow && <Button type="button" size="sm" variant="ghost" className="px-1.5 text-action-ink" disabled={!compose}
            onClick={() => compose?.("How does the latest local result change your recommendation? What should I check next?")}>Ask about this result<ArrowUpRight /></Button>}
        </div>
      </section>}
      <div className="-mt-1 flex min-w-0 flex-wrap items-start gap-x-5 gap-y-1">
        {data && source && <EvidenceDetails data={data} source={source} />}
        {(experiment || verification) && <details className="min-w-0 open:basis-full">
          <summary className={summary}><FlaskConical className="size-3.5" />Experiment &amp; verification<ChevronDown className={caret} /></summary>
          <div className="mt-2 grid min-w-0 grid-cols-1 gap-3">
            {experiment && <div><h4 className="mb-1 font-semibold">Proposed change</h4><div data-quotable><HomeReplyText text={experiment} /></div></div>}
            {verification && <div><h4 className="mb-1 font-semibold">Verification</h4><div data-quotable><HomeReplyText text={verification} /></div></div>}
            <div className="flex flex-wrap items-center gap-2">
              <CopyButton size="icon-sm" value={brief} label="Copy experiment brief" />
              {area && project && <PlanWithTeam intent={{ area, goal: brief }} />}
              <span className="text-xs text-muted-foreground">No job started.</span>
            </div>
          </div>
        </details>}
        {turn.execution && <details className="min-w-0 open:basis-full">
          <summary className={summary}>Run details<ChevronDown className={caret} /></summary>
          <ol className="grid gap-1 py-2 text-xs text-muted-foreground">
            <li>{agent} · {turn.execution.agentMs.toLocaleString("en-US")} ms</li>
            {!!turn.execution.files.length && <li>Attached for this turn · {turn.execution.files.join(", ")}</li>}
            <li>{tool === "none" ? "No local tool ran" : tools[tool] + " · " + turn.execution.toolMs.toLocaleString("en-US") + " ms"}</li>
          </ol>
          {result && <div className="max-h-60 overflow-auto rounded-md bg-muted p-3 text-xs">
            <strong>Local tool · {tool}</strong>
            {source && <p className="mt-1">Context · {source.label}</p>}
            {Object.keys(turn.execution.arguments).length > 0
              ? <pre className="my-2 whitespace-pre-wrap">{JSON.stringify(turn.execution.arguments, null, 2)}</pre>
              : <p className="mt-1">No additional parameters</p>}
            {Object.keys(result).length > 1 && <>
              <strong>Result data</strong>
              <pre className="mt-2 whitespace-pre-wrap">{JSON.stringify({ ...result, summary: undefined }, null, 2)}</pre>
            </>}
          </div>}
        </details>}
        {branch && <DropdownMenu>
          <DropdownMenuTrigger asChild><Button size="icon-sm" variant="ghost" aria-label="Message actions" title="Message actions" className="ml-auto text-muted-foreground"><Ellipsis /></Button></DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {rate && <>
              <DropdownMenuItem onSelect={() => rate(turn.helpful === true ? null : true)}>{turn.helpful === true ? "Clear helpful rating" : "Mark helpful"}</DropdownMenuItem>
              <DropdownMenuItem onSelect={() => rate(turn.helpful === false ? null : false)}>{turn.helpful === false ? "Clear unhelpful rating" : "Mark unhelpful"}</DropdownMenuItem>
            </>}
            <DropdownMenuItem onSelect={() => branch("edit")}>Edit in new chat</DropdownMenuItem>
            <DropdownMenuItem onSelect={() => branch("regenerate")}>Regenerate in new chat</DropdownMenuItem>
            <DropdownMenuItem onSelect={() => branch("branch")}>Branch from here</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>}
        <CopyButton size="icon-sm" value={[answer, brief].filter(Boolean).join("\n\n")} label="Copy response" className={cn(!branch && "ml-auto", "text-muted-foreground")} />
      </div>
    </div>
  </article>
})

function prior({ args: { question }, answer, experiment, verification, result }: Turn): Prior {
  return { question, answer, experiment, verification, result: result?.summary ?? "" }
}

function restore(chat: StoredChat, project: string | null) {
  const source = chat.source
  const turns: Turn[] = []
  for (const { question, ...turn } of chat.turns) {
    const args = { question, history: turns.slice(-3).map(prior), source: source?.source, run: source?.run,
      project: source && source.run !== "example" ? project ?? undefined : undefined }
    turns.push({ ...turn, args })
  }
  return turns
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

type HomeProps = {
  projectActions: ReactNode
  workspace: Workspace; research: ResearchAction; visitedResearch: boolean; project: string | null; runs?: Run[]; panel?: string
}

export function HomeChat(props: HomeProps) {
  const drafts = useRef(new Map<string, ChatDraft>())
  return <ChatWindows>{controls => <ChatPane {...props} controls={controls} drafts={drafts} />}</ChatWindows>
}

function ChatPane({ workspace, research, visitedResearch, project, projectActions, runs, panel: activePanel, controls, drafts }: HomeProps & {
  controls: WindowControls; drafts: { current: Map<string, ChatDraft> }
}) {
  const [localRun, showRun] = useState<{ root: string; project: string; runId?: string }>()
  const [notice, setNotice] = useState("")
  const [files, setFiles] = useState<Attachment[]>([])
  const [chatId, setChatId] = useState<string>()
  const [temporary, setTemporary] = useState(false)
  const [streaming, setStreaming] = useState(true)
  const [restored, setRestored] = useState(0)
  const [saveError, setSaveError] = useState<string>()
  const action = useAction()
  const [question, edit] = useState("")
  const [source, attach] = useState<Source>()
  const [history, setHistory] = useState<Turn[]>([])
  const [review, setReview] = useState<Review>()
  const [pending, setPending] = useState<Pending>()
  const [failure, setFailure] = useState<Failure>()
  const [queue, setQueue] = useState<string[]>([])
  const [discard, setDiscard] = useState<{ next?: Source; draft: string; resume?: ChatSummary }>()
  const [queueEdit, setQueueEdit] = useState<QueueEdit>()
  const input = useRef<HTMLTextAreaElement>(null)
  const approval = useRef<HTMLDivElement>(null)
  const sendButton = useRef<HTMLButtonElement>(null)
  const inFlight = useRef(false)
  const generation = useRef(0)
  const lastScope = useRef<{ destination: string; context: string } | undefined>(undefined)
  // A hidden Activity keeps the draft and running request. A review never
  // survives navigation and a late preview cannot re-authorize a hidden view.
  useLayoutEffect(() => () => {
    generation.current++
    lastScope.current = undefined
    setReview(undefined)
    setDiscard(undefined)
    showRun(undefined)
  }, [])
  const last = history.at(-1)
  const text = question.trim()
  const conversation = !!(last || pending || failure)
  const focused = conversation || !!review
  const { measure } = useContext(TeamMeasurement)
  const windows = useNativeWindows()
  const goal = review?.args.question ?? text
  const task = useTaskAgent(undefined, {
    project, task: homePurpose(goal),
    images: !!(review ? review.args.attachments : files)?.some(file => file.kind !== "text"),
  })
  const area = !windows && !temporary && !conversation && !source && !files.length && goal.length <= 2400 &&
    /slow|throughput|latency|ttft|p95|gpu|cuda|utilization|bottleneck|profil|memory|loss|logs?|\u6162|\u5ef6\u8fdf|\u541e\u5410|\u74f6\u9888|\u663e\u5b58|\u663e\u5361|\u5229\u7528\u7387|\u65e5\u5fd7|\u635f\u5931/i.test(goal)
    ? suggestGoalArea(goal) : undefined
  const measurement = area && <Button type="button" size="sm" variant="outline" disabled={action.going}
    onClick={() => measure({ area, goal })}>
    {area === "inference" ? "Measure on GPU" : "Analyze training logs"}<ArrowUpRight/>
  </Button>
  const locked = action.going || !!review || !!pending
  const { thread, away, unread, jump, goToTurn } = useHomeThread(conversation, restored, pending?.id, last?.id)

  const title = (temporary ? "Temporary chat" : history[0]?.args.question || pending?.question || failure?.question || "New chat").slice(0, 90)
  const dirty = !!(question || files.length || queue.length || temporary && history.length || failure)
  const working = !!pending
  useLayoutEffect(() => {
    controls.update({ title, chatId, running: working, dirty, failed: !!failure })
  }, [title, chatId, working, dirty, failure])
  const prompts = history.map(t => t.args.question)
  const extra = pending ?? failure
  const questions = extra ? [...prompts, extra.question] : prompts

  const focus = useCallback(() => {
    requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
  }, [])
  useLayoutEffect(() => {
    if (review) {
      const box = approval.current
      const consent = box?.querySelector<HTMLInputElement>('input[type="checkbox"]:enabled')
      const target = consent ?? box
      target?.focus({ preventScroll: true })
    }
  }, [review])

  function start({ next, draft = "", saved, deleted, snapshot }: {
    next?: Source; draft?: string; saved?: StoredChat; deleted?: boolean; snapshot?: SavedDraft
  } = {}) {
    if (pending || action.going) return
    if (!deleted && chatId && (question || files.length || queue.length || !streaming)) {
      drafts.current.set(chatId, { question, files, queue, editing: queueEdit, streaming })
    }
    const previous = saved && drafts.current.get(saved.id)
    if (saved) drafts.current.delete(saved.id)
    setReview(undefined)
    setFailure(undefined)
    lastScope.current = undefined
    setHistory(saved ? restore(saved, project) : [])
    setChatId(saved?.id)
    setRestored(n => n + 1)
    setTemporary(false)
    setStreaming(previous?.streaming ?? true)
    setNotice("")
    setSaveError(undefined)
    task.restoreTarget(saved?.turns.at(-1)?.target)
    setFiles(previous?.files ?? [])
    setQueue(snapshot?.queue ?? previous?.queue ?? [])
    setQueueEdit(previous?.editing)
    attach(saved?.source ?? next)
    action.clear()
    edit(snapshot?.question ?? previous?.question ?? draft)
    if (!previous?.editing) focus()
  }
  function other(id: string) {
    return controls.windows.find(w => w.key !== controls.current && w.chatId === id)
  }
  async function restoreDraft(snapshot: SavedDraft) {
    const held = snapshot.chatId ? drafts.current.get(snapshot.chatId) : undefined
    if ((snapshot.chatId && other(snapshot.chatId)) || held?.question || held?.queue.length || held?.files.length) {
      throw new Error("Open this chat and finish its current draft first.")
    }
    const at = generation.current
    const saved = snapshot.chatId ? await call<StoredChat>("home_chat", { project, chat_id: snapshot.chatId }) : undefined
    if (generation.current === at) start({ saved, snapshot, next: snapshot.source ?? undefined })
  }
  function resume(chat: ChatSummary) {
    const open = other(chat.id)
    if (open) return controls.switchTo(open.key)
    const at = generation.current
    void action.run(async () => {
      const saved = await call<StoredChat>("home_chat", { project, chat_id: chat.id })
      if (generation.current === at) start({ saved })
    })
  }
  const unsaved = !chatId && !!(text || files.length || queue.length || temporary && history.length)
  function choose(next?: Source, draft = question) {
    if (locked) return false
    if (source?.source !== next?.source || source?.run !== next?.run) {
      if (queue.length || history.length || failure) {
        setDiscard({ next, draft })
        return false
      }
      attach(next)
    }
    action.clear()
    edit(draft)
    return true
  }
  const compose = useCallback((message: string) => {
    edit(message)
    focus()
  }, [focus])
  function draftResearch() {
    research({ question: text.replace(/[\r\n]+/g, " "), keywords: "", guided: true, back: at("home", workspace) })
  }
  function rate(turn: Turn, helpful: boolean | null) {
    if (!chatId || locked) return
    void action.run(async () => {
      await call("rate_home_turn", { project, chat_id: chatId, turn_id: turn.id, helpful })
      setHistory(old => old.map(item => item === turn ? { ...item, helpful: helpful ?? undefined } : item))
      task.route.refresh()
    })
  }
  function branch(turn: Turn, index: number, mode: TurnAction) {
    if (!chatId || locked) return
    const through = history[mode === "branch" ? index : index - 1]?.id
    const at = generation.current
    void action.run(async () => {
      const saved = through ? await call<StoredChat>("copy_home_chat", { project, chat_id: chatId, through }) : undefined
      if (at !== generation.current) return
      start({ saved, next: source, draft: mode === "branch" ? "" : turn.args.question })
      if (mode !== "branch") task.restoreTarget(turn.target)
      if (mode !== "branch" && turn.execution?.files.length) {
        setNotice("Reattach the original files before reviewing this question. Only file names were saved.")
      } else if (mode === "regenerate") {
        const args = { ...turn.args, history: history.slice(0, index).slice(-3).map(prior) }
        const packet = await call<Packet>("home_agent_preview", args)
        if (at === generation.current) setReview({ args, packet })
      }
    })
  }
  const destination = JSON.stringify([project, workspace, task.active, task.selected?.profile?.id, source, temporary, streaming])
  const launch = !!project && !windows && !pending && !source && !files.length && !queueEdit && wantsProjectRun(text)
  const questionOnly = !last && !chatId && !source && !files.length && !queue.length
  const direct = !task.route.automatic && !launch && !!task.active && !pending && !failure && !queueEdit &&
    (questionOnly || (!!last && !files.length && lastScope.current?.destination === destination))
  const saveControl = <label className="flex cursor-pointer items-center gap-2 text-xs">
    <Switch size="sm" checked={!temporary} disabled={action.going} aria-label="Save chat on this device" onCheckedChange={value => setTemporary(!value)} />
    {temporary ? "Temporary chat" : questionOnly ? "Save locally" : "Save chat and attached results on this device"}
  </label>
  function contextOf(packet: Packet) {
    return JSON.stringify([packet.tools, packet.data])
  }
  function preview(value: string, from?: Review["from"], allowDirect = false) {
    if (!value || locked || queueEdit || inFlight.current) return
    const attachments = from === "retry" ? failure?.attachments : from === undefined ? files : undefined
    const args: Request = { question: value, ...(attachments?.length ? { attachments } : {}), history: history.slice(-3).map(prior),
      source: source?.source, run: source?.run, project: source && source.run !== "example" ? project ?? undefined : undefined }
    inFlight.current = true
    const at = generation.current
    let sending = false
    void action.run(async () => {
      const packet = await call<Packet>("home_agent_preview", args)
      if (generation.current !== at) return
      // Only advice and local drafts are expected for a fresh question.
      const canSend = questionOnly
        ? packet.data === null && !packet.contextStamp && packet.tools.every(t => t === "none" || t === "plan_benchmark" || t === "training_recipe")
        : lastScope.current?.context === contextOf(packet)
      if (allowDirect && direct && canSend) {
        sending = true
        void transmit({ args, packet })
      } else setReview({ args, packet, from })
    }).finally(() => { if (!sending) inFlight.current = false })
  }
  function runStarted(job: LocalRun) {
    compose("")
    showRun({ project: job.project, root: job.root, runId: job.id })
  }
  function submit() {
    if (!text || text.length > 2400 || Array.from(text).length > 1200) return
    if (project && launch) {
      const at = generation.current
      void action.run(async () => {
        const report = await call<ProjectOverview | null>("project_overview", { project })
        if (at !== generation.current) return
        if (report?.source.kind === "local") {
          const origin = { project, root: report.source.path }
          const job = await startRemembered(origin)
          if (at !== generation.current) return
          if (job) runStarted(job)
          else showRun(origin)
        } else setNotice("Import a local folder in Project overview to run it.")
      })
      return
    }
    if (!pending) return preview(text, undefined, true)
    if (queue.length >= 5) return
    setQueue(items => [...items, text])
    compose("")
  }
  function remove(index: number) {
    setQueue(items => items.filter((_, i) => i !== index))
  }
  function back() {
    if (!review) return
    setReview(undefined)
    if (typeof review.from === "number") setQueueEdit({ index: review.from, draft: queue[review.from] })
    else if (review.from === "retry" && !text && !files.length) { setFiles(review.args.attachments ?? []); compose(review.args.question) }
    else focus()
  }
  async function send() {
    if (!review || !task.active || action.going || inFlight.current) return
    inFlight.current = true
    await transmit(review)
  }
  async function transmit({ packet, args, from }: Review) {
    const at = generation.current
    if (!task.route.automatic) task.pin()
    const agent = [task.title, profileName(task.selected), task.names.model, task.names.effort].filter(Boolean).join(" · ")
    const id = crypto.randomUUID()
    setNotice("")
    setPending({ id, question: args.question, agent, since: Date.now(), text: "" })
    setReview(undefined)
    setFailure(undefined)
    if (typeof from === "number") remove(from)
    else if (from !== "retry") { edit(""); setFiles([]) }
    focus()
    try {
      const chat = temporary ? undefined : { id: chatId ?? crypto.randomUUID(), project, previous: last?.id ?? null,
        agentLabel: agent, workspace, sourceLabel: source?.label ?? null }
      const { chat: saved, saveError, ...reply } = await task.ask<Completed>("ask_home_agent", {
        ...args, stamp: packet.stamp, preview: packet.message, approved: true, request_id: id, chat, routing_task: homePurpose(args.question),
      }, streaming ? frame => {
        setPending(p => {
          if (!p || p.id !== id || p.stopping) return p
          if (frame.type === "phase") return { ...p, phase: frame.state }
          return { ...p, text: frame.type === "reset" ? "" : p.text + frame.text }
        })
      } : undefined)
      if (task.route.automatic) task.pin()
      controls.update({ title: temporary ? "Temporary chat" : args.question.slice(0, 90), chatId: saved?.id, running: false, failed: false, dirty: true })
      setHistory(old => [...old.slice(-99), { ...reply, id, target: task.target, args: { ...args, attachments: undefined }, stamp: packet.contextStamp ?? packet.stamp, agent, workspace, data: packet.data }])
      if (generation.current === at) {
        lastScope.current = args.attachments?.length ? undefined : { destination, context: contextOf(packet) }
      }
      if (saved) setChatId(saved.id)
      if (saveError) { setSaveError(saveError); setTemporary(true); setChatId(undefined) }
    } catch (e) {
      controls.update({ title: temporary ? "Temporary chat" : args.question.slice(0, 90), chatId, running: false, failed: true, dirty: true })
      setFailure({ attachments: args.attachments, question: args.question, problem: e instanceof Problem ? e : new Problem(String(e), "agent_failed", null, null) })
    } finally {
      inFlight.current = false
      setPending(undefined)
    }
  }

  return <section aria-label="Ask Yoomi" data-conversation={controls.visible && focused || undefined}
    className={cn("flex min-w-0 flex-col gap-3 text-xm leading-5 [overflow-wrap:anywhere]",
      conversation && "h-[calc(100dvh-var(--bar-height)-2.5rem)] min-h-80 sm:h-[calc(100dvh-var(--bar-height)-2.875rem)]")}>
    {localRun && project === localRun.project && (localRun.runId ?
      <div className="flex flex-wrap items-center gap-1.5">
        <RunProject key={localRun.runId} project={project} root={localRun.root} diagnose={!question ? compose : undefined}/>
      </div> :
      <ProjectRunDialog {...localRun} close={() => showRun(undefined)} started={runStarted} diagnose={!question ? compose : undefined}/>)}
    <div className={cn("flex items-center", focused ? "gap-2" : "mb-1 flex-wrap gap-2.5 @2xl:flex-nowrap")}>
      {temporary ? <span title="Temporary chat · History off" role="img" aria-label="Temporary chat">
        <EyeOff className="size-5 text-muted-foreground" />
      </span> : <img alt="" src="/icon.svg" className={focused ? "size-5" : "size-7"} />}
      <h1 aria-label="Ask Yoomi" className={cn("font-semibold tracking-tight whitespace-nowrap", focused ? "text-base" : "text-2xl")}>
        {questions.length > 1 ? <ConversationMenu questions={questions} go={goToTurn} /> : "Ask Yoomi"}
      </h1>
      {!focused && projectActions}
      <div className={cn("ml-auto flex items-center gap-1", !focused && "@2xl:border-l @2xl:pl-1.5")}>
        {away && <Button size="sm" variant="ghost" aria-label="Jump to latest" title="Jump to latest"
          className="px-1.5 text-action-ink" onClick={jump}><ArrowDown /><span className="hidden @xs:inline">{unread ? "New reply" : "Latest"}</span></Button>}
        {!review && !action.going && <WindowMenu controls={controls} busy={!!pending} />}
        {!pending && !review && <ChatHistory other={id => !!other(id)} project={project} current={chatId} disabled={action.going}
          hasDraft={id => {
            const held = id === chatId ? { question, queue } : drafts.current.get(id)
            return !!(held?.question || held?.queue.length)
          }}
          resume={chat => unsaved ? setDiscard({ draft: "", resume: chat }) : resume(chat)}
          deleted={id => {
            drafts.current.delete(id)
            if (chatId === id) start({ deleted: true })
          }} />}
        {pending ? <StopResponse id={pending.id} stopping={pending.stopping}
          stopped={() => setPending(p => p?.id === pending.id ? { ...p, stopping: true } : p)} />
          : focused && <Button size="sm" aria-label="New chat" title="New chat" className="px-1.5 text-muted-foreground" variant="ghost" disabled={action.going}
          onClick={() => unsaved ? setDiscard({ draft: "" }) : start()}><ListRestart /><span className="hidden @xs:inline">New chat</span></Button>}
      </div>
    </div>
    {discard && <AlertDialog open onOpenChange={open => { if (!open) setDiscard(undefined) }}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{discard.resume ? "Open another chat?" : "Start a new chat?"}</AlertDialogTitle>
          <AlertDialogDescription>
            {temporary && history.length > 0 ? "This temporary conversation will be lost." : chatId ? "Your conversation stays in History. Drafts and queued questions stay in this window." : "This closes the current conversation."}
            {!chatId && queue.length > 0 && " Queued follow-ups will be lost."}
            {discard.draft ? " The new question stays in the editor." : !chatId && text && " Any unsent draft will be lost."}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep editing</AlertDialogCancel>
          <AlertDialogAction onClick={() => discard.resume ? resume(discard.resume) : start(discard)}>
            {discard.resume ? "Open chat" : "Start new chat"}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>}
    {conversation && <div className="relative min-h-20 flex-1">
      <div ref={thread} role="log" aria-label="Conversation" tabIndex={0}
        className="relative h-full min-w-0 overflow-y-auto overscroll-contain rounded-md focus-ring [container-type:size]">
        <div className="flex min-w-0 flex-col gap-10 px-1 pt-2 pb-4 [&>*]:shrink-0 [&>:last-child]:min-h-[calc(100cqh-1.5rem)]">
          {history.map((turn, index) => <Response key={turn.id} turn={turn} project={project} source={source}
            rate={turn.target && !temporary && !saveError ? value => rate(turn, value) : undefined}
            branch={chatId && !locked ? mode => branch(turn, index, mode) : undefined}
            follow={turn === last && !extra} compose={!locked && !question ? compose : undefined} />)}
          {pending && <article className="grid min-w-0 grid-cols-1 content-start gap-5">
            <Question text={pending.question} />
            <HomeProgress {...pending} />
          </article>}
          {failure && <div className="grid min-w-0 grid-cols-1 content-start gap-3">
            <Question text={failure.question} reuse={!locked && !question ? () => compose(failure.question) : undefined} />
            {failure.problem.code === "cancelled" ?
              <p role="status" className="text-muted-foreground">Response stopped. Your provider may still process or bill this request.</p> :
              <ProblemNote problem={failure.problem} />}
            <div className="flex items-center gap-2">
              <Button variant="outline" size="sm" disabled={locked || !!queueEdit} onClick={() => preview(failure.question, "retry")}><RotateCcw />Retry request</Button>
              <Button variant="ghost" size="sm" disabled={locked} onClick={() => setFailure(undefined)}><X />Dismiss</Button>
            </div>
          </div>}
        </div>
      </div>
      <HomeQuote thread={thread} input={input} question={question} edit={edit} disabled={!!review || action.going} />
    </div>}
    {notice && !review && <p role="status" className="text-xs text-muted-foreground">{notice}</p>}
    {saveError && <p role="alert" className="text-xs text-warning">{saveError}</p>}
    <ProblemNote problem={action.problem} />
    {review ? <div data-review ref={approval} tabIndex={-1}
      className="grid max-h-[min(65dvh,40rem)] min-h-32 min-w-0 grid-cols-1 gap-2 overflow-y-auto overscroll-contain rounded-2xl border border-input bg-card p-3.5 shadow-xs outline-hidden"
      onKeyDown={e => {
        // The agent picker has its own Escape handling in a portal. A copy tooltip
        // elsewhere in the transcript may consume Escape before it reaches us.
        if (!e.currentTarget.contains(e.target as Node) || e.nativeEvent.isComposing || e.keyCode === 229) return
        if (e.key === "Escape") { e.preventDefault(); back() }
        if (!e.defaultPrevented && e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
          e.preventDefault()
          sendButton.current?.click()
        }
      }}>
      <div className="flex flex-wrap items-center justify-between gap-1">
        <h2 className="text-sm font-semibold">Review before sending</h2>
        <AgentFields task={task} label="Home" disabled={false} />
      </div>
      <p dir="auto" className="max-h-28 overflow-auto text-[0.9375rem] leading-relaxed whitespace-pre-wrap">{review.args.question}</p>
      {measurement && <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        {measurement} Collect evidence before sharing this question.
      </div>}
      <div className="flex min-w-0 flex-wrap gap-x-5 gap-y-0.5 text-xs text-muted-foreground">
        <p className="w-full">{review.args.history.length > 0 && "Includes the last " + review.args.history.length + (review.args.history.length === 1 ? " turn. " : " turns. ")}
          {!source && workspace === "agent" && "No project traces are attached. "}
          {review.packet.tools.some(t => t !== "none") ? "Yoomi can run one local check. No file changes or new jobs." : "Advice only. No tools will run."}
        </p>
        {review.packet.data && source && <EvidenceDetails data={review.packet.data} source={source} />}
        <details className="min-w-0 open:basis-full">
          <summary className={summary}><FileText className="size-3.5" />Full request and available tools<ChevronDown className={caret} /></summary>
          <pre className="mt-2 max-h-48 overflow-auto rounded-lg bg-muted p-3 text-xs whitespace-pre-wrap">{review.packet.message}</pre>
        </details>
      </div>
      <FileList files={review.args.attachments ?? []} />
      {review.args.attachments?.some(f => f.kind !== "text") && task.selected?.kind !== "server" &&
        <p role="alert" className="text-xs text-warning">Choose a vision model on an OpenAI-compatible or Ollama server for images.</p>}
      {!task.active && !task.looking && <p className="text-xm">Choose an agent above or <a className={link} href={at("agents")}>connect a model</a>.</p>}
      {!last ? saveControl : temporary && <p className="text-xs text-muted-foreground">Temporary chat · History off</p>}
      {(!streaming || (failure && ["agent_reply", "agent_failed", "interrupted", "not_supported"].includes(failure.problem.code))) &&
        <label className="flex cursor-pointer items-center gap-2 text-xs">
          <Switch size="sm" checked={streaming} aria-label="Stream replies" onCheckedChange={setStreaming} />
          {streaming ? "Stream replies · Turn off if your provider rejects streaming" : "Wait for complete replies in this chat"}
        </label>}
      <Approval key={review.packet.stamp + temporary + streaming} selection={task} label="Home" description="Send this request to" action="Send to agent"
        sendRef={sendButton} ready={!review.args.attachments?.some(f => f.kind !== "text") || task.selected?.kind === "server"} busy={false} send={send} back={back} />
    </div> : <>
      {!!queue.length && <FollowUps queue={queue} disabled={action.going}
        review={pending ? undefined : i => preview(queue[i], i)} edit={queueEdit} setEdit={setQueueEdit}
        move={(index, step) => setQueue(items => {
          const next = items.slice()
          const [moved] = next.splice(index, 1)
          next.splice(index + step, 0, moved)
          return next
        })}
        update={(index, value) => setQueue(items => items.map((q, i) => i === index ? value : q))} remove={remove} />}
      <HomeComposer files={files} setFiles={setFiles} launch={launch} inspect={direct ? () => preview(text) : undefined}
        saveControl={direct && questionOnly && saveControl}
        drafts={!temporary && !queueEdit && <Drafts current={chatId} project={project} payload={{ question, queue, source: source ?? null }}
          canRestore={!dirty && (!source || !!chatId)} restore={restoreDraft} />}
        key={restored} input={input} question={question} source={source} workspace={workspace} panel={activePanel}
        project={project} runs={runs} task={task} prompts={prompts}
        pending={!!pending} editingQueue={!!queueEdit} full={!!pending && queue.length >= 5} disabled={action.going} submit={submit} edit={edit} choose={choose} />
      {source && !pending && !queueEdit && !windows && !temporary && controls.visible &&
        <HomeInvestigation key={JSON.stringify([project, source.source, source.run, restored])} project={project} source={source}
          task={task} question={text} disabled={action.going} />}
      {!conversation && !source && !/^\/[a-z]*$/i.test(text) && (text || activePanel === "shortcuts") && <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        {text ? <>
          {measurement}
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
