import { usePreferences } from "@/parts/preferences"
import { useState } from "react"
import { call, ended, useAction, useCall, useTask, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { Progress as ProgressBar } from "@/components/ui/progress"
import { CodeBlock } from "@/components/ui/code-block"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { RetryHistory, RetryLoop, RetryResults, type RetryReport } from "@/parts/reading-retry-loop"
import { ReadingMethod } from "@/parts/reading-source"
import { ReadingOutcome } from "@/parts/reading-advisor"
import { ProblemNote } from "@/parts/state"
import type { HarnessPatch, Trace } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Option = { id: string; name: string; harness?: boolean }
type Preview = { name: string; attempts: number; versions: string[]; instruction: string; patch?: HarnessPatch; count: number; stamp: string; inputs: string[]; version: string }
type Completed = { version: string; workflowId: string; scored: number }
const field = "grid min-w-0 gap-1.5 font-medium"

function Progress({ project, source, id, reset }: { project: string; source: string; id: string; reset: () => void }) {
  const { data: task, problem } = useTask<Completed | RetryReport>(id)
  const cancel = useAction()
  const finished = task && ended(task.state)
  const result = task?.result
  return <section className="grid min-w-0 gap-3 border-y border-border py-4">
    <ProblemNote problem={problem ?? cancel.problem} />
    <div role="status">{task?.reason ?? "Starting workflow…"} {task?.total && <>· {task.done ?? 0} / {task.total}</>}</div>
    {!finished && !problem && <ProgressBar aria-label="Workflow progress" value={task?.total ? task.done ?? 0 : undefined} max={task?.total ?? undefined} />}
    {!finished && task && <Button size="sm" variant="outline" className="justify-self-start" disabled={cancel.going}
      onClick={() => void cancel.run(async () => { await call("cancel", { id }) })}>Cancel verification</Button>}
    {result && <ReadingOutcome project={project} lane="agent" id={source} />}
    {result && ("rounds" in result ? <RetryResults report={result} source={source} /> : <Button className="justify-self-start" asChild><a href={at("regression", "case-" + source, result.version)}>Compare with baseline</a></Button>)}
    {finished && <Button className="justify-self-start" variant="ghost" size="sm" onClick={reset}>New verification</Button>}
  </section>
}

function Setup({ project, trace }: { project: string; trace: Trace }) {
  const list = useCall<Option[]>("workflows")
  const [selected, choose] = useState("")
  const [version, name] = useState("")
  const [packet, review] = useState<Preview>()
  const [approved, approve] = useState(false)
  const { prefs } = usePreferences()
  const [attempts, repeat] = useState(prefs.workflowAttempts)
  const [job, start] = useState("")
  const action = useAction()
  const [automatic, enable] = useState(false)
  const patch = trace.changeHarness?.patch
  const first = trace.changeReading && trace.changeMetric === "correctness" && patch?.op === "limit_retries" ? patch.value : null
  const options = list.data?.filter(w => !patch || w.harness)
  const workflow = selected || options?.[0]?.id || ""
  const args = { project, id: trace.id, revision: trace.revision, workflow, version, attempts }
  function edit() {
    review(undefined)
    approve(false)
    action.clear()
  }
  if (job) return <Progress project={project} source={trace.id} id={job} reset={() => { edit(); start(""); name("") }} />
  return <>
    <SectionHeader title="Run your workflow" description="Each case runs in a fresh process. Compare its answer and elapsed time with the recorded baseline. Token use, cost and tool totals depend on your program." />
    {first != null && <ReadingOutcome project={project} lane="agent" id={trace.id} />}
    {first != null && <RetryHistory project={project} id={trace.id} revision={trace.revision} />}
    <ProblemNote problem={list.problem ?? action.problem} />
    {!list.data && !list.problem ? <p role="status">Checking workflows…</p> : !options?.length ? <section className="grid min-w-0 gap-3">
      {patch && !list.problem && <p>No workflow accepts harness patches. Enable this option only for a program that implements <code>{patch.op}</code>.</p>}
      <p>Add a trusted test program to <code>~/.bluefold/workflows.json</code> on the computer running Bluefold. Use absolute paths and a test account.</p>
      <CodeBlock label="Workflow configuration" title="workflows.json" code={JSON.stringify({ support: {
        name: "Support staging", command: ["/path/to/python", "/path/to/check.py"], harness: patch ? true : undefined
      } }, null, 2)} />
      {patch ? <p>Read <code>task</code>, <code>instruction</code> and <code>patch</code> as one JSON object from standard input. Apply the patch once. Return <code>response</code> and the exact patch in <code>appliedPatch</code> as JSON within 60 seconds.</p> :
        <p>Read one JSON object from standard input with <code>task</code> and <code>instruction</code>. Print one JSON object with <code>response</code>. Each process has 60 seconds.</p>}
      {trace.example && patch?.op === "limit_retries" && <p>The Bluefold repository includes an offline refund example in <code>examples/harness_workflow/refund.py</code>.</p>}
      <Button size="sm" variant="outline" className="justify-self-start" onClick={list.reload}>Refresh workflows</Button>
    </section> : <>
      {patch && <p className="text-muted-foreground">Only workflows configured for harness patches are shown. Choose one that supports <code>{patch.op}</code>.</p>}
      <fieldset className="grid min-w-0 gap-4 sm:grid-cols-[1fr_1fr_7rem]" disabled={action.going || !!packet}>
        <label className={field}>Workflow
          <select className="h-7 min-w-0 rounded-md border border-border bg-background px-2 font-normal" value={workflow} onChange={e => choose(e.target.value)}>
            {options.map(w => <option key={w.id} value={w.id}>{w.name} · {w.id}</option>)}
          </select>
        </label>
        <label className={field}>New version<Input size="sm" className="font-normal" value={version} maxLength={32} onChange={e => name(e.target.value)} placeholder="e.g. support-v2" /></label>
        {first != null && <label className="flex items-center gap-2 sm:col-span-full sm:row-start-2">
          <input type="checkbox" checked={automatic} onChange={e => { edit(); enable(e.target.checked) }} />
          Explore retry limits automatically
        </label>}
        {!automatic && <label className={field}>Attempts
          <select className="h-7 min-w-0 rounded-md border border-border bg-background px-2 font-normal" value={attempts} onChange={e => repeat(Number(e.target.value))}>
            {[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>}
      </fieldset>
      {automatic && first != null ? (version.trim() && workflow ?
        <RetryLoop key={JSON.stringify([workflow, version])} run={{ project, id: trace.id, revision: trace.revision, workflow, version }} first={first} start={start} />
        : <p>Enter a new version to review the limits and workflow inputs.</p>) : !packet ? <Button disabled={!version.trim() || !workflow || action.going} className="justify-self-start" loading={action.going}
        onClick={() => void action.run(async () => review(await call<Preview>("workflow_preview", args)))}>Review inputs</Button> :
        <section className="grid min-w-0 gap-4 border-y border-border py-4">
          <SectionHeader title="Instruction" actions={<Button variant="ghost" size="sm" disabled={action.going} onClick={edit}>Edit setup</Button>} />
          <p className="max-h-40 overflow-auto whitespace-pre-wrap">{packet.instruction}</p>
          {packet.patch && <section aria-label="Harness patch" className="grid min-w-0 gap-2">
            <h3 className="font-medium">Harness patch</h3>
            <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded-md bg-muted p-3 text-xs">{JSON.stringify(packet.patch, null, 2)}</pre>
            <p className="text-muted-foreground">The instruction describes this single change. Bluefold checks that the program reports the same patch on every run. Verify the behavior independently.</p>
          </section>}
          <h3 className="font-medium">Task inputs · {packet.count}</h3>
          <ol tabIndex={0} aria-label="Workflow inputs" className="grid max-h-56 list-decimal gap-1.5 overflow-auto rounded-md border bg-muted/30 py-2 pr-3 pl-8 text-muted-foreground focus-ring-inset">{packet.inputs.map((s, i) => <li className="whitespace-pre-wrap" key={i}>{s}</li>)}</ol>
          <p>{packet.patch ? "The program receives the patch, instruction and each task." : "Only the instruction and each task go to the program."} Expected answers stay local. Run trusted code only. The program can access files, call services, change data and incur charges.</p>
          <label className="flex items-start gap-2"><input type="checkbox" className="mt-1" checked={approved} disabled={action.going} onChange={e => approve(e.target.checked)} />
            <span>Run {packet.name} · {packet.count} {packet.count === 1 ? "case" : "cases"} × {packet.attempts} {packet.attempts === 1 ? "attempt" : "attempts"} ({packet.count * packet.attempts} calls). Save as {packet.versions.join(", ")}.</span></label>
          <Button className="justify-self-start" disabled={!approved || action.going} loading={action.going}
            onClick={() => void action.run(async () => {
              approve(false)
              const task = await call<Task>("run_workflow", { ...args, stamp: packet.stamp, approved })
              start(task.id)
            })}>Run workflow</Button>
        </section>}
    </>}
  </>
}

export default function Workflow({ project, trace }: { project: string; trace: Trace }) {
  const windows = useNativeWindows()
  return <div className="mx-auto grid w-full min-w-0 max-w-workspace gap-4 pb-6 text-xm [overflow-wrap:anywhere]">
    <PageHeader title="Workflow verification" description={trace.name + " · " + trace.version + (trace.example ? " · Sample tasks" : "")}
      actions={<Button asChild variant="ghost" size="sm"><a href={at("cycle", "verify", trace.id)}>Back to Verify</a></Button>} />
    {trace.changeReading && <ReadingMethod source={trace.changeReading} />}
    {windows ? <p>Open Bluefold in WSL 2 to run a workflow.</p> : !trace.changeKind || trace.use !== "regression" ?
      <p>Choose a regression case with a plan in Improve.</p> : <Setup key={trace.id + ":" + trace.revision} project={project} trace={trace} />}
  </div>
}
