import { PlanWithTeam } from "@/parts/team-launch"
import { ProjectResearch } from "@/parts/project-research"
import { useNativeWindows } from "@/platform"
import { useEffect, useRef, useState } from "react"
import { matching, NoMatches, RecordSearch } from "@/parts/model-review"
import { ArrowLeft, ChevronLeft, ChevronRight, Check, CornerDownLeft, Play, Repeat2, Route, Scale, Square, X } from "lucide-react"
import { call, ended, going, over, Problem, useAction, useCall, useTask, useWhenEnded, type Answer, type Metric, type Run, type Session, type Task, type Verdict } from "@/api"
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from "@/components/ui/alert-dialog"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { CopyButton } from "@/components/ui/copy-button"
import { DescriptionItem, DescriptionList } from "@/components/ui/description-list"
import { Input } from "@/components/ui/input"
import { PageHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Spinner } from "@/components/ui/spinner"
import { Stat, StatLabel, StatUnit, StatValue } from "@/components/ui/stat"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { compareRuns } from "@/lib/training"
import { cn } from "@/lib/utils"
import { count, loss, number, settingNames, shortTool, time } from "@/lib/words"
import { RunWorkflow } from "@/parts/training-workflow"
import { TrainingMethod } from "@/parts/reading-training"
import { LossChart } from "@/parts/chart"
import { Elsewhere } from "@/parts/elsewhere"
import { asText, QuestionGrid } from "@/parts/questions"
import { Panel, ProblemNote, RunBadge, TaskLine } from "@/parts/state"
import { at } from "@/route"

const words = { better: "Better", worse: "Worse", uncertain: "Still uncertain" }

export default function RunPage({ project, name, runs, onChange }: { project: string; name: string; runs: Run[]; onChange: () => void }) {
  const windows = useNativeWindows()
  const { data: run, problem, reload } = useCall<Run>("run", { project, run: name }, r => r && going(r.state) ? 1000 : 5000)
  const { data: metrics, reload: reloadMetrics } = useCall<{ rows: Metric[] }>("metrics", { project, run: name }, () => run && going(run.state) ? 1000 : undefined)
  const { data: sessions } = useCall<Session[]>(windows ? null : "improvements", { project })
  const { data: tasks, reload: reloadTasks } = useCall<Task[]>(windows ? null : "tasks", {}, 2000)
  const act = useAction()
  const state = run?.state
  useEffect(() => { reloadMetrics(); onChange() }, [state, reloadMetrics, onChange])

  if (!run) return problem ? <ProblemNote problem={problem} /> : null
  const position = runs.findIndex(r => r.run === name)
  const older = runs[position - 1], newer = position >= 0 && runs[position + 1]
  const round = sessions?.flatMap(s => s.rounds.map(r => ({ ...r, session: s }))).find(r => r.run === name)
  const mine = tasks?.find(t => !ended(t.state) && t.about.run === name && (t.kind === "answer" || t.kind === "away" || t.kind === "verdict"))
  const practice = run.answers?.practice, before = run.answers?.["practice-before"]
  const passed = run.startedAt ? (Date.parse(run.endedAt ?? new Date().toISOString()) - Date.parse(run.startedAt)) / 1000 : null
  const again = () => { reload(); reloadTasks(); onChange() }

  return (
    <div className="grid min-w-0 grid-cols-1 gap-5">
      <div className="grid gap-3">
        <div className="flex flex-wrap items-center gap-1 border-b pb-2 text-xs text-muted-foreground">
          <Button asChild variant="ghost" size="xs"><a href={at("runs")}><ArrowLeft />All runs</a></Button>
          <span className="min-w-0 flex-1 truncate" title={run.model ?? undefined}>{run.model}</span>
          {position >= 0 && runs.length > 1 && <>
            {older && <Button asChild variant="ghost" size="icon-xs"><a href={at("runs", older.run)} title={older.run} aria-label="Older run"><ChevronLeft /></a></Button>}
            <span className="tabular-nums">{position + 1} / {runs.length}</span>
            {newer && <Button asChild variant="ghost" size="icon-xs"><a href={at("runs", newer.run)} title={newer.run} aria-label="Newer run"><ChevronRight /></a></Button>}
          </>}
        </div>
        <PageHeader
          title={name}
          actions={<>
            {over(run.state) && <PlanWithTeam intent={{ area: "training", sourceId: "run:" + name,
              goal: (state === "failed" || state === "stopped" ? "Find why the training run stopped. Propose the smallest change that allows it to finish."
                : practice?.matches != null ? "Improve practice accuracy without losing existing correct answers."
                : "Check whether a single training change reduces validation loss.") +
                " Keep the seed and practice split fixed. Reserve held-out data for final evaluation." }} />}
            {state === "finished" && run.origin === "made here" && !run.exported && <ProjectResearch project={project} lane="training" baseline={run.run} />}
            {state === "finished" && run.origin === "made here" && <Button asChild variant="outline"><a href={compareRuns(run, runs)}>Compare runs</a></Button>}
            {!windows && state === "ready" && run.origin === "made here" && !run.exported && <Button loading={act.going} onClick={() => act.run(async () => { await call("start", { project, run: name }); again() })}><Play aria-hidden="true" />Start training</Button>}
            {!windows && going(run.state) && <Button variant="outline" loading={act.going} onClick={() => act.run(async () => { await call("stop", { project, run: name }); again() })}><Square aria-hidden="true" />Stop</Button>}
            {!windows && state === "finished" && run.origin === "made here" && <Button asChild variant="outline"><a href={at("improve", "from", run.run, "auto")}><Repeat2 aria-hidden="true" />Auto training</a></Button>}
            {!windows && over(run.state) && run.origin === "made here" && !run.exported && <Button asChild variant="outline"><a href={at("improve", "from", run.run)}><Route aria-hidden="true" />Plan better runs</a></Button>}
          </>}
        />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
          <RunBadge state={run.state} kept={run.tool === null} />
          <span className="min-w-0 [overflow-wrap:anywhere]">{run.tool === null && run.state === "unknown" ? "Kept from a log" : run.reason ?? run.note ?? "Made, and waiting for you to start it"}{run.secondsLeft ? `, about ${time(run.secondsLeft)} left` : ""}</span>
        </div>
        {run.reason && run.note && <p className="max-w-[72ch] text-sm text-pretty text-muted-foreground">{run.note}</p>}
        {round ? <p className="max-w-[72ch] border-l-2 border-gray-alpha-300 pl-3 text-sm text-pretty">{round.reason} <a className="whitespace-nowrap text-muted-foreground underline underline-offset-2" href={at("improve", round.session.id)}>Planned by {round.session.agentName}</a></p>
          : run.userNote && <p className="max-w-[72ch] text-sm text-pretty">{run.userNote}</p>}
        {(run.tag?.startsWith("trial/") || run.tag?.startsWith("improve-")) && <TrainingMethod project={project} run={run.run}
          ready={run.state === "ready"} finished={state === "finished"} />}
      </div>
      <ProblemNote problem={act.problem} />
      {run.warnings?.map(w => <Alert key={w} variant="warning"><AlertDescription>{w}</AlertDescription></Alert>)}
      {mine && <TaskLine task={mine} onCancel={again} className="rounded-(--radius-panel) border border-border p-panel" />}

      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-(--radius-panel) border border-border bg-border lg:grid-cols-4">
        {[
          <Stat key="a"><StatLabel>Practice answers right</StatLabel><StatValue>{practice?.matches ?? "–"}{practice?.matches != null && <StatUnit> of {practice.rows}</StatUnit>}</StatValue><span className="text-xs text-muted-foreground">{practice && practice.matches == null ? "Small practice set" : before?.matches != null ? `${before.matches} before training` : practice ? "before training: not asked" : run.tool === null ? "only for runs made here" : "not asked yet"}</span></Stat>,
          <Stat key="b"><StatLabel>Practice loss</StatLabel><StatValue>{run.practiceLossAfter !== null ? loss(run.practiceLossAfter) : "–"}</StatValue><span className="text-xs text-muted-foreground">{run.practiceLossBefore !== null ? `${loss(run.practiceLossBefore)} before training` : "lower is better"}</span></Stat>,
          <Stat key="c"><StatLabel>Steps</StatLabel><StatValue>{run.step ?? 0}{run.totalSteps && <StatUnit> of {run.totalSteps}</StatUnit>}</StatValue><span className="text-xs text-muted-foreground">{run.settings ? `${count(run.settings.batch, "row")} each` : ""}</span></Stat>,
          <Stat key="d"><StatLabel>Time</StatLabel><StatValue>{passed === null ? "–" : time(passed)}</StatValue><span className="text-xs text-muted-foreground">{run.tool === null ? "not in the log" : run.computer ? `on ${run.computer}` : run.device === "metal" ? "on this Mac’s graphics chip" : run.device === "cuda" ? "on the graphics card" : "on this computer"}</span></Stat>,
        ].map((stat, i) => <div key={i} className="bg-card p-4">{stat}</div>)}
      </div>

      <RunWorkflow key={[run.run, state, run.answers?.practice?.matches, run.answers?.["practice-before"]?.matches].join("/")} project={project} run={run} />
      {(metrics?.rows.length ?? 0) > 0 && <section aria-label="Loss" className="min-w-0 rounded-(--radius-panel) border border-border p-panel"><LossChart rows={metrics!.rows} total={run.totalSteps} /></section>}

      {!windows && state === "finished" && <Answers project={project} run={run} busy={!!mine} onChange={again} />}
      {!windows && state === "finished" && <Proof project={project} run={run} runs={runs} busy={!!mine} onChange={again} />}
      {!windows && state === "finished" && run.origin === "made here" && !run.computer && (
        <Panel title="Check this model in Eval" description="Compare the base and trained model on the same labelled cases. This checks answers without executing any agent tools." action={<Button variant="outline" asChild><a href={at("regression", run.run)}>Open regression</a></Button>} />
      )}
      {!windows && state === "finished" && <Try project={project} run={run} />}
      {!windows && state === "finished" && <Elsewhere project={project} run={run} />}

      <Panel title="Details">
        <DescriptionList>
          <DescriptionItem term="Base model">{run.model ?? "not known"}{run.revision && <span className="block font-mono text-xs text-muted-foreground">{run.revision}</span>}</DescriptionItem>
          <DescriptionItem term="Tool">{run.tool ? `${shortTool[run.tool] ?? run.tool} ${run.toolVersion}, ${run.method?.toUpperCase()} with LoRA` : `Its numbers come from ${run.metricsFrom ?? "another tool"}. How it was made is not known`}</DescriptionItem>
          {run.rows && <DescriptionItem term="Rows">{[["train", "training"], ["practice", "practice"], ["test", "test"]].filter(([k]) => run.rows![k as "train"]).map(([k, w]) => `${run.rows![k as "train"]!.toLocaleString("en")} ${w}`).join(", ")}</DescriptionItem>}
          {run.settings && <DescriptionItem term="Settings"><dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5">{["epochs", "maxSteps", "batch", "learningRate", "loraR", "loraAlpha", "maxLength", "maxNewTokens", "answersAtOnce", "seed"].map(k => run.settings![k] != null && <div key={k} className="contents"><dt className="text-muted-foreground">{settingNames[k]}</dt><dd className="tabular-nums">{number(Number(run.settings![k]))}</dd></div>)}</dl></DescriptionItem>}
          {run.thinkingNote && <DescriptionItem term="Thinking">{run.thinkingNote}</DescriptionItem>}
          <DescriptionItem term="Folder"><span className="font-mono text-xs">{run.folder}</span><CopyButton value={run.folder} label="Copy the folder" /></DescriptionItem>
        </DescriptionList>
      </Panel>
      {(run.logTail?.length ?? 0) > 0 && <CodeBlock title="Last lines of the log" label="Log" code={run.logTail!.join("\n")} className="[--code-height:16rem]" />}
    </div>
  )
}

function Answers({ project, run, busy, onChange }: { project: string; run: Run; busy: boolean; onChange: () => void }) {
  const have = run.answers?.practice, had = run.answers?.["practice-before"]
  const { data: after } = useCall<Answer[]>(have ? "answers" : null, { project, run: run.run, part: "practice" })
  const { data: before } = useCall<Answer[]>(had ? "answers" : null, { project, run: run.run, part: "practice", base: true })
  const [only, setOnly] = useState("wrong")
  const [all, setAll] = useState(false)
  const act = useAction()
  const old = new Map(before?.map(a => [a.id, a]))
  const [query, setQuery] = useState("")
  const [inspect, setInspect] = useState("")
  const details = useRef<HTMLDivElement>(null)
  useEffect(() => { if (inspect) details.current?.scrollIntoView({ block: "nearest" }) }, [inspect])
  const fields = (a: Answer) => [a.id, asText(a.question), a.right, a.response, old.get(a.id)?.response]
  const matches = matching(query)
  const subset = after?.filter(a => only === "all" || a.matches === (only === "right")) ?? []
  const rows = subset.filter(a => matches(fields(a)))
  const selected = rows.find(a => a.id === inspect)
  const ask = (base: boolean) => act.run(async () => { await call("answer", { project, run: run.run, part: "practice", base }); onChange() })

  return (
    <Panel
      title="Practice questions"
      description={have ? "Open a question to compare full answers. Use practice scores to choose a run and reserve the test set for final verification." : "Check the trained model on examples held out for practice."}
      action={!busy && <>{have && !had && <Button size="sm" variant="outline" loading={act.going} onClick={() => ask(true)}>Ask the model before training</Button>}{!have && <Button size="sm" loading={act.going} onClick={() => ask(false)}>Ask the practice questions</Button>}</>}
    >
      <ProblemNote problem={act.problem} />
      {after && (
        <div className="grid gap-4">
          {before && <QuestionGrid before={before} after={after} />}
          {have?.atOnce?.text && <p className="max-w-[72ch] text-sm text-pretty text-muted-foreground">{have.atOnce.text}</p>}
          <SegmentedControl aria-label="Which questions to list" value={only} onValueChange={v => { if (v) { setOnly(v); setAll(false) } }}>
            <SegmentedControlItem value="wrong">Wrong {after.filter(a => !a.matches).length}</SegmentedControlItem>
            <SegmentedControlItem value="right">Right {after.filter(a => a.matches).length}</SegmentedControlItem>
            <SegmentedControlItem value="all">All {after.length}</SegmentedControlItem>
          </SegmentedControl>
          {!!subset.length && <RecordSearch label="Search questions and answers" query={query} change={value => { setQuery(value); setAll(false) }}
            total={subset.length} suggestions={() => rows.flatMap(fields)} found={rows.length} />}
          {selected && <div ref={details} className="grid min-w-0 gap-2 border-l-2 border-(--action) pl-3 text-xm [overflow-wrap:anywhere]">
            <div className="flex justify-between gap-2"><span className="font-medium">{selected.id}</span>
              <Button size="icon-xs" variant="ghost" aria-label="Close answer" onClick={() => setInspect("")}><X /></Button>
            </div>
            <p className="whitespace-pre-wrap">{asText(selected.question)}</p>
            <dl className="grid gap-3 sm:grid-cols-3">
              {[["Expected", selected.right], ["After", selected.response], ...(before ? [["Before", old.get(selected.id)?.response]] : [])].map(([label, value]) =>
                <div className="min-w-0" key={label}><dt className="mb-1 text-xs text-muted-foreground">{label}</dt><dd className="max-h-44 overflow-auto whitespace-pre-wrap">{value || "—"}</dd></div>)}
            </dl>
          </div>}
          {!rows.length && subset.length ? <NoMatches reset={() => setQuery("")} /> : rows.length === 0 ? <p className="text-sm text-muted-foreground">{only === "wrong" ? "No wrong answer." : "No question here."}</p> : (
            <Table className="table-fixed">
              <TableHeader><TableRow className="*:px-0 *:pr-4"><TableHead className="w-2/5">Question</TableHead><TableHead>Right answer</TableHead><TableHead>The model said</TableHead>{before && <TableHead className="max-sm:hidden">Before training</TableHead>}</TableRow></TableHeader>
              <TableBody>{rows.slice(0, all ? undefined : 8).map(a => (
                <TableRow key={a.id} className="align-top *:px-0 *:pr-4 *:align-top *:whitespace-normal">
                  <TableCell><button className="line-clamp-3 w-full text-left [overflow-wrap:anywhere] focus-ring hover:underline aria-pressed:font-semibold"
                    title={asText(a.question)} aria-pressed={a.id === inspect} onClick={() => setInspect(inspect === a.id ? "" : a.id)}>{asText(a.question)}</button></TableCell>
                  <TableCell><span className="line-clamp-3">{a.right}</span></TableCell>
                  <TableCell><span className="flex items-start gap-1.5">{a.matches ? <Check aria-label="Right:" className="mt-0.5 size-4 shrink-0 text-success" /> : <X aria-label="Wrong:" className="mt-0.5 size-4 shrink-0 text-destructive" />}<span className="line-clamp-3 [overflow-wrap:anywhere]">{a.response || <i className="text-muted-foreground">nothing</i>}{a.capped && <span className="text-muted-foreground"> (cut)</span>}</span></span></TableCell>
                  {before && <TableCell className="text-muted-foreground max-sm:hidden"><span className="line-clamp-2 [overflow-wrap:anywhere]">{old.get(a.id)?.response || "nothing"}</span></TableCell>}
                </TableRow>
              ))}</TableBody>
            </Table>
          )}
          {rows.length > 8 && <Button variant="ghost" size="sm" className="w-fit" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${rows.length}`}</Button>}
        </div>
      )}
    </Panel>
  )
}

/** The one check that proves something. It uses the test questions up, so it asks first. */
function Proof({ project, run, runs, busy, onChange }: { project: string; run: Run; runs: Run[]; busy: boolean; onChange: () => void }) {
  const { data: verdicts, reload } = useCall<Record<string, Verdict>>("verdicts", { project })
  const found = verdicts?.[run.run]
  const { data: before } = useCall<Answer[]>(found ? "answers" : null, { project, run: run.run, part: "test", base: true })
  const { data: after } = useCall<Answer[]>(found ? "answers" : null, { project, run: run.run, part: "test" })
  const [asking, setAsking] = useState(false)
  const [id, setId] = useState<string | null>(null)
  const { data: task } = useTask(id)
  const act = useAction()
  useWhenEnded(task?.state, () => { reload(); onChange() })
  const questions = run.rows?.test ?? 0
  const others = runs.filter(r => r.run !== run.run && over(r.state)).length

  if (found) return (
    <Panel title="Test questions" description={`Asked once, on ${new Date(found.checkedAt).toLocaleDateString("en", { day: "numeric", month: "long", year: "numeric" })}. ${found.note}`}>
      <p className={cn("font-display text-3xl", found.verdict === "better" ? "text-success" : found.verdict === "worse" ? "text-destructive" : "")}>{words[found.verdict]}</p>
      <p className="mt-1 max-w-[72ch] text-sm text-pretty">{found.sentence}</p>
      {before && after && <div className="mt-5"><QuestionGrid before={before} after={after} /></div>}
    </Panel>
  )
  return (
    <Panel
      title="Is it really better?"
      description={questions ? `${count(questions, "test question")} were kept back. Use them once for final verification.${others ? " Choose your run before continuing." : ""}` : "No test set was supplied for this run."}
      action={questions > 0 && !busy && !(task && !ended(task.state)) && <Button size="sm" variant="outline" loading={act.going} onClick={() => setAsking(true)}><Scale aria-hidden="true" />Use the test questions</Button>}
    >
      {task && !ended(task.state) ? <TaskLine task={task} onCancel={onChange} /> : <ProblemNote problem={act.problem ?? (task?.state === "failed" ? { message: task.reason, detail: task.detail, link: task.link } : null)} />}
      <AlertDialog open={asking} onOpenChange={setAsking}>
        <AlertDialogContent>
          <AlertDialogHeader><AlertDialogTitle>Use the test questions on {run.run}?</AlertDialogTitle><AlertDialogDescription>Bluefold asks {count(questions, "question")} before and after training and tells you whether the difference can be luck. The questions work once. To check another run later you need new ones.</AlertDialogDescription></AlertDialogHeader>
          <AlertDialogFooter><AlertDialogCancel>Not yet</AlertDialogCancel><AlertDialogAction onClick={() => act.run(async () => { setId((await call<Task>("verdict", { project, run: run.run })).id) })}>Use them</AlertDialogAction></AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Panel>
  )
}

type Said = { answers: { response: string; thinking: string | null; capped: boolean }[] }

/** The trained model and the model it came from, side by side. */
function Try({ project, run }: { project: string; run: Run }) {
  const [text, setText] = useState("")
  const [asked, setAsked] = useState<{ question: string; trained?: string; base?: string } | null>(null)
  const act = useAction()
  if (run.origin !== "made here" || run.computer) return null

  async function answer(question: string, base: boolean) {
    const { id } = await call<Task>("ask", { questions: question, project, run: run.run, base })
    for (;;) {
      const task = await call<Task<Said>>("task", { id, wait: 5 })
      if (task.state === "done") return task.result!.answers[0].response || "nothing"
      if (ended(task.state)) throw new Problem(task.reason, task.code ?? "tool_failed", task.detail, task.link)
    }
  }
  return (
    <Panel title="Try it" description="Compare the same question before and after training. The model stays loaded for five minutes.">
      <form className="flex gap-2" onSubmit={event => { event.preventDefault(); const question = text.trim(); if (question && !act.going) void act.run(async () => {
        setAsked({ question })
        const trained = await answer(question, false)
        setAsked({ question, trained })
        setAsked({ question, trained, base: await answer(question, true) })
      }) }}>
        <Input aria-label="Your question" value={text} onChange={e => setText(e.target.value)} placeholder="A question like those in your examples" />
        <Button type="submit" loading={act.going} disabled={!text.trim()} className="h-field">Ask<CornerDownLeft aria-hidden="true" /></Button>
      </form>
      <ProblemNote problem={act.problem} className="mt-3" />
      {asked && !act.problem && (
        <div className="mt-4 grid gap-px overflow-hidden rounded-xl border border-border bg-border sm:grid-cols-2" aria-live="polite">
          {([["After training", asked.trained], ["Before training", asked.base]] as const).map(([title, said]) => (
            <div key={title} className="bg-card p-3"><h3 className="text-xs text-muted-foreground">{title}</h3><div className="mt-1 text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{said ?? <Spinner className="mt-0.5" />}</div></div>
          ))}
        </div>
      )}
    </Panel>
  )
}
