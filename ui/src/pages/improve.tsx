import { useWorkspaceField } from "@/parts/workspace-memory"
import { matching, NoMatches, RecordSearch } from "@/parts/model-review"
import { useEffect, useRef, useState } from "react"
import { Check, CircleDot, Eye, Flag, Play, Route, X } from "lucide-react"
import { call, ended, over, useAction, useCall, type Run, type Session, type Task } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { NumberField } from "@/components/ui/number-field"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { AgentFields, useAgentChoice, useTaskAgent } from "@/parts/agent-switcher"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { Timeline, TimelineItem } from "@/components/ui/timeline"
import { ago, count, loss, number, settingNames, tokens } from "@/lib/words"
import { Share } from "@/pages/runs"
import { named, PlanUsage, unread } from "@/parts/agent-choice"
import { ProblemNote, RunBadge, TaskLine } from "@/parts/state"
import { at, go, useRoute } from "@/route"
import { AutoTraining, LoopProgress, RoundEvidence } from "@/parts/training-loop"
import type { TrainingReport } from "@/parts/training-workflow"

const live = (sessions?: Session[]) => sessions?.find(s => !ended(s.state))

export default function ImprovePage({ project, runs, open, from, onChange }: { project: string | null; runs: Run[]; open?: string; from?: string; onChange: () => void }) {
  const route = useRoute()
  const [query, setQuery] = useWorkspaceField("plans.query", "")
  const { data: sessions, reload, problem } = useCall<Session[]>(project ? "improvements" : null, { project }, all => live(all) ? 1500 : 5000)
  if (!project) return <PageHeader title="Plan runs" description="Start with a training run, then compare settings on its practice questions."
    actions={<Button asChild><a href={at("runs")}>Train a model</a></Button>} />
  const current = open ? sessions?.find(s => s.id === open) : undefined
  if (!sessions) return problem ? <ProblemNote problem={problem} /> : <p role="status">Loading plans…</p>
  if (open) return current ? <SessionView project={project} session={current} runs={runs} onChange={() => { reload(); onChange() }} /> : <ProblemNote problem={{ message: "This improvement is not in this project", detail: null, link: null }} />
  const going = live(sessions)
  const earlier = sessions.filter(s => s !== going)
  const fields = (s: Session) => [s.agentName, s.goal, s.startingRun, s.model, s.best, s.reason, s.sentence]
  const matches = matching(query)
  const visible = earlier.filter(s => matches(fields(s)))
  return (
    <div className="grid gap-6">
      <PageHeader title="Plan runs" description="Compare settings on practice questions before testing the best run." />
      {going ? (
        <section className="grid gap-3 rounded-(--radius-panel) border border-border p-panel">
          <p className="text-sm">{going.loop ? "Auto training · " + going.loop.phase : going.agentName + " is planning runs from " + going.startingRun + "."}</p>
          <Button asChild size="sm" className="w-fit"><a href={at("improve", going.id)}>Follow it</a></Button>
        </section>
      ) : <PlanChooser key={route.join("/")} auto={route[3] === "auto"} initial={from} project={project} runs={runs} onStart={id => { reload(); go("improve", id) }} />}
      {!!earlier.length && (
        <section className="grid gap-3">
          <SectionHeader title="Earlier" />
          {(earlier.length > 1 || query) && <RecordSearch label="Search plans by run, agent or goal" query={query} change={setQuery} total={earlier.length}
            suggestions={() => visible.flatMap(fields)} found={visible.length} />}
          {!visible.length && <NoMatches reset={() => setQuery("")} />}
          <ul className="divide-y divide-border border-y border-border">
            {visible.map(s => (
              <li key={s.id}><a href={at("improve", s.id)} className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 rounded-sm py-3 text-sm focus-ring hover:bg-gray-alpha-50">
                <span className="min-w-0 flex-1 basis-80"><span className="font-medium">{s.loop && "Auto training · "}{s.agentName}, from {s.startingRun}</span><span className="block text-pretty text-muted-foreground">{s.sentence ?? (s.code === "interrupted" ? "Interrupted. You can carry on" : s.reason)}</span></span>
                <span className="text-xs whitespace-nowrap text-muted-foreground">{count(s.rounds.filter(r => r.run).length, "run")}, {ago(s.createdAt)}</span>
              </a></li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}

type Setup = { initial?: string; project: string; runs: Run[]; onStart: (id: string) => void }

function PlanChooser({ auto, ...setup }: Setup & { auto: boolean }) {
  const [automatic, choose] = useState(auto)
  return <>
    <div role="group" aria-label="Training mode" className="flex gap-5 border-b">
      {["Standard plan", "Auto training"].map((name, i) => <button type="button" key={name} aria-pressed={automatic === !!i}
        className="border-b-2 border-transparent pb-2 text-sm text-muted-foreground focus-ring aria-pressed:border-foreground aria-pressed:font-medium aria-pressed:text-foreground"
        onClick={() => choose(!!i)}>{name}</button>)}
    </div>
    {automatic ? <AutoTraining {...setup} /> : <NewSession {...setup} />}
  </>
}

function NewSession({ project, runs, onStart, initial }: Setup) {
  const able = runs.filter(r => r.origin === "made here" && over(r.state) && !r.exported)
  const [from, setFrom] = useState<string | undefined>(initial)
  const start = from ? able.find(r => r.run === from) : [...able].reverse().find(r => r.state === "finished") ?? able.at(-1)
  const task = useTaskAgent(start?.run)
  const { active, selected: agent } = task
  const [guided, setGuided] = useState(false)
  const [many, setMany] = useState<number | null>(3)
  const [minutes, setMinutes] = useState<number | null>(60)
  const [goal, setGoal] = useState("")
  const [examples, setExamples] = useState<number | null>(0)
  const [reading, setReading] = useState(false)
  const [text, setText] = useState<string | null>(null)
  const act = useAction()
  // Changing the source or the destination never carries over permission to share examples.
  useEffect(() => { setExamples(0) }, [guided, active?.agent, agent?.profile?.id, active?.model, active?.effort, start?.run])
  if (!start && from) return <SectionHeader title="This run is unavailable for planning" actions={<Button variant="outline" onClick={() => setFrom(undefined)}>Choose another run</Button>} />
  if (!start) return <SectionHeader className="border-t border-border pt-4" title="Start with a training run" description="Use its results to plan the next runs, with a fixed plan or your agent." actions={<Button asChild><a href={at("new")}>New run</a></Button>} />

  return (
    <form noValidate className="grid gap-6" onSubmit={e => {
      e.preventDefault()
      if (act.going || guided && !active) return
      const options = guided && active
        ? { agent: active.agent, _account: agent?.profile?.id, _route: active.routingTask, model: active.model, effort: active.effort, goal, examples: examples ?? 0 }
        : { agent: "fixed" }
      void act.run(async () => onStart((await call<Task>("improve", { project, run: start.run, on: start.computer ?? null, runs: many ?? 3, minutes: minutes ?? 60, ...options })).id))
    }}>
      <div className="grid gap-3">
        <div role="group" aria-label="Who plans" className="flex w-fit rounded-lg bg-muted p-0.5">
          {["Fixed plan", "Use agent"].map((name, i) =>
            <button type="button" key={name} aria-pressed={guided === !!i} disabled={act.going}
              className="rounded-md px-3 py-1 text-xm text-muted-foreground focus-ring aria-pressed:bg-background aria-pressed:text-foreground aria-pressed:shadow-sm"
              onClick={() => setGuided(!!i)}>{name}</button>)}
        </div>
        {!guided &&
          <p className="text-xm text-muted-foreground">Try one change at a time from the best run so far. Works offline.</p>}
      </div>
      <div className="grid gap-5 sm:grid-cols-3">
        <Field><FieldLabel htmlFor="from">Start from</FieldLabel><Select value={start.run} onValueChange={setFrom}><SelectTrigger id="from" className="w-full"><SelectValue /></SelectTrigger><SelectContent>{[...able].reverse().map(r => <SelectItem key={r.run} value={r.run}>{r.run}</SelectItem>)}</SelectContent></Select></Field>
        <Field><FieldLabel htmlFor="many">Runs at most</FieldLabel><NumberField id="many" min={1} max={20} value={many} onValueChange={setMany} /></Field>
        <Field><FieldLabel htmlFor="minutes">Minutes at most</FieldLabel><NumberField id="minutes" min={5} max={100000} step={5} value={minutes} onValueChange={setMinutes} /></Field>
      </div>

      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2 border-y py-2.5 text-xm text-muted-foreground">
        <a className="min-w-0 truncate font-medium text-foreground underline underline-offset-2 focus-ring" href={at("runs", start.run)}>Inspect {start.run}</a>
        <RunBadge state={start.state} />
        {start.answers?.practice && <span className="inline-flex items-center gap-2">Practice <Share count={start.answers.practice} /></span>}
        {start.practiceLossAfter != null && <span>Loss {loss(start.practiceLossAfter)}</span>}
        <span className="ml-auto truncate">{start.computer || "This computer"}</span>
      </div>
      {start.computer && <p className="text-xm text-muted-foreground [overflow-wrap:anywhere]">Plan and train uses {start.computer} over SSH. Each job sends training data and practice examples to that computer. Final test questions stay here.</p>}
      {guided && agent && (
        <div className="grid gap-5">
          <Field><FieldLabel htmlFor="goal">What matters to you</FieldLabel><Textarea id="goal" rows={2} value={goal} onChange={e => setGoal(e.target.value)} placeholder="It mixes up billing and account questions" /><FieldDescription>Optional. Sent as you write it.</FieldDescription></Field>
          <Field><FieldLabel htmlFor="examples">Practice questions to share</FieldLabel><NumberField id="examples" className="w-40" min={0} max={30} value={examples} onValueChange={setExamples} /><FieldDescription className="max-w-[72ch] text-pretty" aria-live="polite">{agent.offline ? agent.name : agent.maker} receives settings, metrics and your goal.{examples ? ` This also shares ${count(examples, "practice question")}, expected and actual answers, and your system prompt.` : " Set a number above zero to include questions, expected and actual answers, and your system prompt."} Test questions stay private.</FieldDescription></Field>
          <div><Button type="button" variant="outline" size="sm" onClick={() => { setReading(true); setText(null); void act.run(async () => setText(await call<string>("message_to_agent", { project, run: start.run, runs: many ?? 3, minutes: minutes ?? 60, goal, examples: examples ?? 0 }))) }}><Eye aria-hidden="true" />Read what it will be sent</Button></div>
        </div>
      )}
      <ProblemNote problem={act.problem} />
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        {guided && <AgentFields task={task} label="Training" disabled={act.going} />}
        <Button type="submit" className="w-fit" disabled={act.going || guided && !active} loading={act.going && !reading}><Route aria-hidden="true" />Plan and train</Button>
      </div>
      <Dialog open={reading} onOpenChange={setReading}>
        <DialogContent className="sm:max-w-3xl"><DialogHeader><DialogTitle>The first message to {agent?.name}</DialogTitle><DialogDescription>Word for word{start.answers?.practice && start.answers["practice-before"] ? "" : `, except that ${start.run} answers the practice questions first and what comes out is added`}. Later messages add the runs in between, and every one of them is kept in your project.</DialogDescription></DialogHeader>{text && <CodeBlock title="Message" label="Message" wrap code={text} className="[--code-height:55vh]" />}</DialogContent>
      </Dialog>
    </form>
  )
}

function SessionView({ project, session, runs, onChange }: { project: string; session: Session; runs: Run[]; onChange: () => void }) {
  const going = !ended(session.state)
  const { data: task } = useCall<Task>(going ? "task" : null, { id: session.id }, 1000)
  const [shown, setShown] = useState<number | null>(null)
  const act = useAction()
  const { data: sent, problem } = useCall<{ sent: string; answer: unknown }>(shown === null ? null : "sent_to_agent", { project, id: session.id, round: shown })
  const loop = session.loop
  const { data: reference } = useCall<TrainingReport>(loop?.baseline && session.rounds.length ? "training_workflow" : null, { project, run: loop?.baseline })
  useEffect(onChange, [session.rounds.length, session.state, loop?.phase]) // eslint-disable-line react-hooks/exhaustive-deps
  const find = (name: string | null) => runs.find(r => r.run === name)
  const { readings, peek, read } = useAgentChoice()
  const who = session.agent === "fixed" ? null : session.agent, reading = who ? readings[who] ?? unread : unread
  // How much of the plan is used is asked when a session is opened that goes on, and after each round. An ended one only shows what it cost.
  const round = useRef(session.rounds.length)
  useEffect(() => {
    if (who && going) void read(who, session.rounds.length === round.current ? "old" : "usage")
    else if (who) void peek(who)
    round.current = session.rounds.length
  }, [who, going, session.rounds.length, read, peek])
  const using = named({ model: session.model ?? [...session.rounds].reverse().find(r => r.model)?.model ?? null, effort: session.effort ?? null }, reading.data?.models)
  const first = find(session.startingRun)
  const next = session.best ?? loop?.candidate ?? session.startingRun
  const result = (r?: Run) => r && <span className="mt-1.5 flex flex-wrap items-center gap-x-5 gap-y-1 text-foreground"><RunBadge state={r.state} />{r.answers?.practice && <Share count={r.answers.practice} />}{r.practiceLossAfter !== null && <span className="tabular-nums">Practice loss {loss(r.practiceLossAfter)}</span>}</span>

  return (
    <div className="grid gap-8">
      {loop ? <>
        <PageHeader title={"Auto training · " + session.startingRun} description={session.agentName + " · Up to " + count(session.runs, "trial") + " in " + count(session.minutes, "minute") + "."} />
        <LoopProgress loop={loop} live={going} />
      </> : <PageHeader title={`${session.agentName}, from ${session.startingRun}`} description={`Up to ${count(session.runs, "run")} and ${count(session.minutes, "minute")}. ${session.agent === "fixed" ? session.on ? "Training data and practice examples go to " + session.on + " over SSH." : "No AI, nothing is sent anywhere." : session.examples ? `It gets settings, numbers, your system prompt and up to ${count(session.examples, "practice question")} with answers.` : `It gets settings${session.goal ? ", numbers and your goal" : " and numbers"}, and nothing from your files.`}`} />}
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-y py-2 text-xm">
        <Button asChild variant="ghost" size="sm"><a href={at("improve")}>All plans</a></Button>
        <span className="text-muted-foreground tabular-nums">{session.rounds.filter(r => r.run).length} of {session.runs} {loop ? "trials" : "runs"}</span>
        {session.best && <Button asChild size="sm" variant="outline"><a href={at("runs", session.best)}>Review best run</a></Button>}
      </div>
      {session.agent !== "fixed" && (
        <section aria-label="Model and plan" className="grid gap-4 rounded-(--radius-panel) border border-border p-panel">
          <p className="flex flex-wrap gap-x-6 gap-y-1 text-sm"><span className="font-medium">{[using.model ?? "Default model", using.effort].filter(Boolean).join(", ")}</span>{session.spent && session.spent.questions > 0 && <span className="text-muted-foreground tabular-nums">{count(session.spent.questions, "request")}, {tokens(session.spent)}</span>}</p>
          {going && who && <PlanUsage agent={session.agentName} reading={reading} model={session.model ?? null} onAgain={() => void read(who, "all")} columns />}
        </section>
      )}
      {going && task && <TaskLine task={task} onCancel={onChange} className="rounded-(--radius-panel) border border-border p-panel" />}
      {(session.state === "failed" || session.state === "cancelled") && !session.sentence && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-(--radius-panel) border border-border p-panel text-sm">
          <span className="min-w-0 flex-1 basis-72 text-pretty">{session.code === "interrupted" ? "It was interrupted, for example by a restart." : session.state === "cancelled" ? "You stopped it." : `${session.reason}.`} The runs so far are kept.</span>
          {loop && (loop.asking || (loop.deadline && Date.now() >= loop.deadline * 1000)) ?
            <Button asChild size="sm"><a href={at("improve", "from", session.startingRun, "auto")}>Preview a new loop</a></Button> :
            <Button size="sm" loading={act.going} onClick={() => act.run(async () => { await call("carry_on", { project, id: session.id }); onChange() })}><Play aria-hidden="true" />Carry on</Button>}
        </div>
      )}
      <ProblemNote problem={act.problem} />
      {session.goal && !loop && <p className="max-w-[72ch] border-l-2 border-gray-alpha-300 pl-3 text-sm text-pretty">{session.goal}</p>}
      <Timeline aria-label="Rounds">
        <TimelineItem title={<>Started from <a href={at("runs", session.startingRun)} className="underline underline-offset-2">{session.startingRun}</a></>} time={ago(session.createdAt)} icon={<Flag />}>{result(first)}</TimelineItem>
        {loop?.needsReference && loop.baseline && <TimelineItem title={<a href={at("runs", loop.baseline)} className="underline underline-offset-2">GPU reference · {loop.baseline}</a>} icon={<CircleDot />}>
          {result(find(loop.baseline))}
        </TimelineItem>}
        {session.rounds.map(r => {
          const run = find(r.run)
          return (
            <TimelineItem key={r.n} time={ago(r.at)} tone={r.run && r.run === session.best ? "success" : run?.state === "failed" ? "danger" : "default"} icon={r.run && r.run === session.best ? <Check /> : run?.state === "failed" ? <X /> : <CircleDot />}
              title={r.run ? <span className="inline-flex flex-wrap items-center gap-2"><a href={at("runs", r.run)} className="underline underline-offset-2">{r.run}</a>{r.run === session.best && <Badge variant="success">Best</Badge>}</span> : r.stopped ? "Stopped here" : "Planning"}>
              <p className="max-w-[72ch] text-pretty">{r.reason}</p>
              {r.changed && Object.keys(r.changed).length > 0 && <ul className="mt-2 flex flex-wrap gap-1.5">{Object.entries(r.changed).map(([k, v]) => <li key={k}><Badge variant="outline" size="lg">{settingNames[k] ?? k} {number(v)}</Badge></li>)}</ul>}
              {result(run)}
              {loop && <RoundEvidence round={r} loop={loop} report={reference} />}
              {session.agent !== "fixed" && <p className="mt-2 flex flex-wrap items-baseline gap-x-4 gap-y-1 text-xs"><button type="button" className="rounded-sm underline underline-offset-2 focus-ring" onClick={() => setShown(r.n)}>What was sent, and the answer</button>{r.inputTokens != null && <span className="text-muted-foreground tabular-nums">{r.questions && r.questions > 1 ? `${count(r.questions, "request")}, ` : ""}{r.inputTokens.toLocaleString("en")} tokens in, {(r.outputTokens ?? 0).toLocaleString("en")} out</span>}</p>}
            </TimelineItem>
          )
        })}
      </Timeline>
      {session.outcome && (
        <section className="grid gap-3 rounded-(--radius-panel) border border-border p-panel">
          <p className="max-w-[72ch] text-sm text-pretty">{session.outcome}</p>
          <Button asChild size="sm" className="w-fit"><a href={at("runs", next)}>Open {next}</a></Button>
        </section>
      )}
      <Dialog open={shown !== null} onOpenChange={open => { if (!open) setShown(null) }}>
        <DialogContent className="sm:max-w-3xl"><DialogHeader><DialogTitle>Round {shown}</DialogTitle><DialogDescription>Everything {session.agentName} was sent, word for word, and what came back.</DialogDescription></DialogHeader><ProblemNote problem={problem} />{sent && <div className="grid gap-4"><CodeBlock title="Sent" label="Sent" wrap code={sent.sent} className="[--code-height:40vh]" /><CodeBlock title="Answer" label="Answer" wrap code={JSON.stringify(sent.answer, null, 2)} className="[--code-height:14rem]" /></div>}</DialogContent>
      </Dialog>
    </div>
  )
}
