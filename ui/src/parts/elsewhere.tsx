import { useState } from "react"
import { Box } from "lucide-react"
import { call, ended, useAction, useCall, useTask, useWhenEnded, type Command, type Endpoint, type Merged, type Run, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { CopyButton } from "@/components/ui/copy-button"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { count, size } from "@/lib/words"
import { Panel, ProblemNote, TaskLine } from "@/parts/state"

/** The command for one tool at a time, and what is worth knowing about it. */
function Commands({ label, commands, note }: { label: string; commands: Command[]; note?: (c: Command) => string | null }) {
  const [tool, setTool] = useState(commands[0].tool)
  const c = commands.find(x => x.tool === tool) ?? commands[0]
  const said = note?.(c)
  return (
    <div className="grid min-w-0 gap-2">
      <SegmentedControl aria-label={label} value={c.tool} onValueChange={v => { if (v) setTool(v) }} className="scroll-fade-x overflow-x-auto [scrollbar-width:none]">
        {commands.map(x => <SegmentedControlItem key={x.tool} value={x.tool} className="shrink-0">{x.tool}</SegmentedControlItem>)}
      </SegmentedControl>
      <CodeBlock label={`Command for ${c.tool}`} code={c.command} />
      {said && <p className="max-w-[72ch] text-xs text-pretty text-muted-foreground">{said}</p>}
    </div>
  )
}

const text = "max-w-[72ch] text-sm text-pretty text-muted-foreground"

function Serve({ project, run }: { project: string; run: Run }) {
  const { data: made, reload } = useCall<Merged | null>("merged", { project, run: run.run })
  const [id, setId] = useState<string | null>(null)
  const { data: tasks } = useCall<Task[]>("tasks", {}, 2000)
  const mine = id ?? tasks?.find(t => t.kind === "merge" && t.about.run === run.run && !ended(t.state))?.id ?? null
  const { data: task } = useTask(mine)
  const act = useAction()
  useWhenEnded(task?.state, reload)
  if (made === undefined) return null
  if (!made) return (
    <div className="grid justify-items-start gap-3">
      <p className={text}>A run keeps only what was trained, next to a base model that stays as it was. Programs that serve models want both in one folder. This makes that folder, and leaves the run as it is.</p>
      {task && !ended(task.state) ? <TaskLine task={task} className="w-full" /> : <Button size="sm" loading={act.going} onClick={() => act.run(async () => { setId((await call<Task>("merge", { project, run: run.run })).id) })}><Box aria-hidden="true" />Make one model</Button>}
      <ProblemNote problem={act.problem ?? (task?.state === "failed" ? { message: task.reason, detail: task.detail, link: task.link } : null)} className="w-full" />
    </div>
  )
  const changed = made.check.questions - made.check.same
  return (
    <div className="grid min-w-0 gap-4">
      <div className="grid gap-1 text-sm">
        <p className="flex min-w-0 items-center gap-1"><span className="min-w-0 font-mono text-xs [overflow-wrap:anywhere]">{made.folder}</span><CopyButton value={made.folder} label="Copy the folder" size="icon-xs" /><span className="shrink-0 text-muted-foreground">{size(made.size)}</span></p>
        {made.check.questions > 0 && <p className={text}>{changed ? `${made.check.same} of ${count(made.check.questions, "practice answer")} are word for word the same as before. Merging rounds numbers, so some can change.` : `All ${made.check.questions} practice answers we asked are the same as before.`}</p>}
        {made.notes.map(n => <p key={n} className={text}>{n}</p>)}
      </div>
      <Commands label="Program that serves the model" commands={made.commands} note={c => [c.note, c.tried ? null : `We took this command from the documentation of ${c.tool} and have not tried it ourselves yet.`].filter(Boolean).join(" ") || null} />
    </div>
  )
}

function Evaluate({ project, run }: { project: string; run: Run }) {
  const { data: at, problem } = useCall<Endpoint>("endpoint", { project, run: run.run })
  if (!at) return <ProblemNote problem={problem} />
  return (
    <div className="grid min-w-0 gap-4">
      <p className={text}>While this window is open, other tools on this computer can question the run like an OpenAI model. Ask it as <b className="font-mono text-xs font-medium text-foreground">{at.model}</b>, and the model before training as <b className="font-mono text-xs font-medium text-foreground">{at.before}</b>. Then look at both result files under Compare.</p>
      <Commands label="Evaluation tool" commands={at.commands} note={c => c.reads ? null : "Any program that lets you set the address and the key works the same way."} />
      <p className={text}>The key works on this computer only. Answers are always the most likely ones, so a temperature is ignored. Your test questions are refused here too, until you use them.</p>
    </div>
  )
}

function Curves({ project, run }: { project: string; run: Run }) {
  const [made, setMade] = useState<{ folder: string; commands: Command[] } | null>(null)
  const act = useAction()
  if (!made) return (
    <div className="grid justify-items-start gap-3">
      <p className={text}>This writes the numbers of the run as a TensorBoard file into your project. The tools you may already use for curves can open that file.</p>
      <Button size="sm" loading={act.going} onClick={() => act.run(async () => setMade(await call("write_log", { project, run: run.run })))}>Write the file</Button>
      <ProblemNote problem={act.problem} className="w-full" />
    </div>
  )
  return (
    <div className="grid min-w-0 gap-4">
      <p className="flex min-w-0 items-center gap-1 text-sm"><span className="min-w-0 font-mono text-xs [overflow-wrap:anywhere]">{made.folder}</span><CopyButton value={made.folder} label="Copy the folder" size="icon-xs" /></p>
      <Commands label="Tool for curves" commands={made.commands} note={c => c.sends ? `This uploads the numbers of the run to ${c.tool}, with your account there. Loopomi itself sends nothing.` : "Stays on this computer."} />
    </div>
  )
}

/** A finished run is a normal model with normal numbers. Here it goes on to the tools you already use. */
export function Elsewhere({ project, run }: { project: string; run: Run }) {
  const [tab, setTab] = useState("serve")
  const ours = run.origin === "made here"
  if (!ours) return null
  return (
    <Panel title="Use it in other tools" description="Loopomi prepares the files and the commands, and uploads nothing. You run the commands in a terminal.">
      <Tabs value={tab} onValueChange={setTab} className="gap-4">
        <TabsList variant="line"><TabsTrigger value="serve">Serve it</TabsTrigger><TabsTrigger value="evaluate">Evaluate it</TabsTrigger><TabsTrigger value="curves">Show its curves</TabsTrigger></TabsList>
        <TabsContent value="serve"><Serve project={project} run={run} /></TabsContent>
        <TabsContent value="evaluate"><Evaluate project={project} run={run} /></TabsContent>
        <TabsContent value="curves"><Curves project={project} run={run} /></TabsContent>
      </Tabs>
    </Panel>
  )
}
