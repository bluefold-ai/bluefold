import { useEffect, useRef, useState } from "react"
import { Activity, ArrowRight, Check, Download, FileText, FlaskConical, ListChecks, Upload } from "lucide-react"
import { call, ended, Problem, upload, useAction, useCall, useTask, useWhenEnded, type Model, type Settings, type Split, type Tool } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Dropzone, DropzoneDescription, DropzoneHeader, DropzoneTitle, DropzoneTrigger } from "@/components/ui/dropzone"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { RadioCard, RadioGroup } from "@/components/ui/radio-group"
import { count, shortModel, size } from "@/lib/words"
import { FilePath, type Picked } from "@/parts/file"
import { ProblemNote, TaskLine } from "@/parts/state"
import { datasetTypes, firstTool, methodHint, TrainingMethod, type DatasetDraft } from "@/parts/training-setup"
import type { TraceSummary } from "@/parts/trace"
import { at, go } from "@/route"

type Sample = { files: Record<"train" | "practice" | "test", string>; system: string; settings: Partial<Settings>; model: string; revision: string }

function ReviewedCases({ project }: { project: string | null }) {
  const { data, problem, reload } = useCall<TraceSummary[]>(project ? "traces" : null, { project })
  if (problem) return <ProblemNote problem={problem}><Button variant="link" onClick={reload}>Try again</Button></ProblemNote>
  if (project && !data) return <p role="status">Checking training examples…</p>
  const available = data?.filter(t => t.use === "train").length ?? 0
  return <section className="grid justify-items-start gap-4">
    {available ? <>
      <SectionHeader title={count(available, "training example") + " available"}
        description="Select examples and add a separate practice file. Regression cases are excluded." />
      <Button asChild><a href={at("examples")}>Select examples<ArrowRight /></a></Button>
    </> : <>
      <SectionHeader title="No training examples yet"
        description="Open a trace in Monitor, label the input and expected answer, then save it to Training examples." />
      <Button asChild><a href={at("eval")}>Open Monitor<ArrowRight /></a></Button>
    </>}
  </section>
}

const sourceStyle = "p-3 @2xl:p-4 data-[state=checked]:border-ring data-[state=checked]:bg-(--selection-tint) data-[state=checked]:enabled:hover:border-ring"

type ReadDataset = (project: string) => Promise<Picked>

function FileSetup({ method, change, busy, prepare, reject }: {
  method: string; change: (value: string) => void; busy: boolean; prepare: (read?: ReadDataset) => void; reject: () => void
}) {
  const dpo = method === "dpo"
  const example = dpo
    ? { prompt: "Where is my order?", chosen: "Shipping", rejected: "Billing" }
    : { prompt: "Where is my order?", response: "Shipping" }
  return <div className="grid min-w-0 gap-5 @2xl:grid-cols-[1.2fr_1fr] @2xl:gap-7">
    <section className="grid min-w-0 content-start gap-2 @2xl:col-start-2 @2xl:row-start-1">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-medium">Training method</h2>
        <TrainingMethod method={method} change={change} busy={busy} />
      </div>
      <p className="text-xm text-muted-foreground">{methodHint(method)}</p>
      <figure className="grid min-w-0 gap-1 rounded-lg bg-surface px-3 py-2">
        <figcaption className="flex items-center justify-between text-xs text-muted-foreground">
          Example record<CopyButton size="icon-xs" label="Copy as a JSONL row" value={JSON.stringify(example)} />
        </figcaption>
        <pre className="font-mono text-xs leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]"><code>{JSON.stringify(example, null, 2)}</code></pre>
      </figure>
      <p className="text-xm text-muted-foreground">Review the training, practice and test splits after import.</p>
    </section>
    <div className="grid min-w-0 grid-rows-[1fr_auto] gap-2">
      <Dropzone inputLabel="Training dataset" accept={datasetTypes} disabled={busy}
        onFiles={([file]) => prepare(folder => upload(folder, file))} onReject={() => { reject(); return false }}
        className="min-h-44 rounded-xl border-outline-border @2xl:min-h-52">
        <Upload aria-hidden="true" className="size-5 text-muted-foreground" />
        <DropzoneHeader>
          <DropzoneTitle>{busy ? "Preparing dataset…" : "Drop a dataset here"}</DropzoneTitle>
          <DropzoneDescription className="text-xm">JSONL, NDJSON, JSON, CSV or TSV · 8+ examples</DropzoneDescription>
        </DropzoneHeader>
        <DropzoneTrigger variant="default" loading={busy}>Choose file</DropzoneTrigger>
      </Dropzone>
      <div className="flex flex-wrap items-center justify-between gap-2 text-xm">
        <FilePath label="Training dataset" going={busy} onPick={prepare} />
        <Button className="text-action-ink" variant="ghost" size="sm" disabled={busy} onClick={() => prepare()}>Use separate files<ArrowRight /></Button>
      </div>
    </div>
  </div>
}

function Requirement({ label, name, action }: { label: string; name: string; action?: string }) {
  return <div className="grid min-w-0 gap-1">
    <dt className="text-xs text-muted-foreground">{label}</dt>
    <dd className="grid gap-1 text-sm font-medium [overflow-wrap:anywhere]">{name}
      <span className="flex items-center gap-1.5 text-xm font-normal text-muted-foreground">
        {action ? <Download aria-hidden="true" className="size-3.5" /> : <Check aria-hidden="true" className="size-3.5" />}
        {action ?? "Ready"}
      </span>
    </dd>
  </div>
}

export function StartPage({ project, onChange, onCreated, onFiles }: {
  project: string | null; onChange: () => void; onCreated: (folder: string) => void; onFiles: (draft: DatasetDraft) => void
}) {
  // A large import may finish after the user left the page or selected a different project.
  const owner = useRef<string | null | undefined>(project)
  useEffect(() => {
    owner.current = project
    return () => { owner.current = undefined }
  }, [project])
  const [source, setSource] = useState("files")
  const [method, setMethod] = useState("sft")
  const preview = source === "sample"
  const sample = useCall<Sample>(preview ? "sample" : null)
  const tools = useCall<Tool[]>(preview ? "tools" : null)
  const models = useCall<Model[]>(preview ? "models" : null)
  const tool = firstTool(tools.data)
  const setupProblem = sample.problem ?? tools.problem ?? models.problem
  const here = models.data?.some(m => m.name === sample.data?.model && m.revision === sample.data?.revision)
  const action = useAction()
  const [id, setId] = useState<string | null>(null)
  const { data: task, problem: taskProblem } = useTask<{ run: string }>(id)
  const running = !!id && (!task || !ended(task.state))
  const busy = action.going || running
  useWhenEnded(task?.state, () => {
    if (task?.state === "done" && task.result?.run) { onChange(); go("runs", task.result.run) }
  })

  async function folder() {
    if (project) return project
    const { folder } = await call<{ folder: string }>("make_project", { name: `${preview ? "Sample" : "Training"} ${crypto.randomUUID().slice(0, 6)}` })
    if (owner.current !== null) return
    owner.current = folder
    onCreated(folder)
    return folder
  }

  const reject = () => action.run(async () => {
    throw new Problem("Choose one JSONL, NDJSON, JSON, CSV or TSV file, or use separate files for each split.", "bad_input", null, null)
  })
  const prepare = (read?: ReadDataset) => action.run(async () => {
    const target = await folder()
    if (!target) return
    if (!read) return onFiles({ project: target, method })
    const file = await read(target)
    const split = await call<Split>("split", { project: target, file: file.path, method })
    if (owner.current === target) onFiles({ project: target, method, single: { source: file, split } })
  })

  const start = () => action.run(async () => {
    if (!tool || !sample.data || busy) return
    setId(null)
    const target = await folder()
    if (!target) return
    const { id } = await call<{ id: string }>("begin", { project: target, tool: tool.id, ...sample.data })
    setId(id)
  })

  return <div className="@container mx-auto grid w-full min-w-0 max-w-workspace grid-cols-1 gap-5">
    <PageHeader title="Train a model" description="Choose a data source, then review your setup before training."
      actions={<Button variant="ghost" asChild><a href={at("watch")}><Activity />Watch logs</a></Button>} />
    <RadioGroup aria-label="Data source" value={source} disabled={busy} onValueChange={value => { setSource(value); action.clear(); setId(null) }}
      className="grid-cols-1 gap-2 @2xl:grid-cols-3 @2xl:gap-3">
      <RadioCard className={sourceStyle} value="files" icon={<FileText />} label="Dataset files" description="Import local training data" />
      <RadioCard className={sourceStyle} value="cases" icon={<ListChecks />} label="Reviewed cases" description="Use corrections from Monitor" />
      <RadioCard className={sourceStyle} value="sample" icon={<FlaskConical />} label="Sample dataset" description="Try a small local run" />
    </RadioGroup>
    {source === "files" && <FileSetup method={method} busy={busy} prepare={prepare} reject={reject} change={value => { setMethod(value); action.clear() }} />}
    {source === "cases" && <ReviewedCases project={project} />}
    {preview && <section className="grid min-w-0 gap-4">
      <SectionHeader title="Support ticket routing" description="Train on 220 messages, compare runs on 40 practice cases and reserve 40 for the final test." />
      {setupProblem ? <ProblemNote problem={setupProblem}><Button variant="link" onClick={() => { sample.reload(); tools.reload(); models.reload() }}>Try again</Button></ProblemNote>
        : tools.data && !tool ? <div className="grid justify-items-start gap-3 text-xm">
          <p>No compatible training tool is available on this computer. Explore a simulated run without installing anything.</p>
          <Button asChild><a href={at("watch", "example", "sft")}>View example logs<ArrowRight /></a></Button>
          <Button variant="link" asChild><a href={at("tools")}>Check training requirements</a></Button>
        </div>
        : tool && sample.data && models.data ? <>
          <dl className="grid grid-cols-1 gap-4 rounded-xl bg-surface p-4 @2xl:grid-cols-3">
            <Requirement label="Base model" name={shortModel(sample.data.model)} action={here ? undefined : "Download · 272 MB"} />
            <Requirement label="Training tool" name={tool.name} action={tool.installed ? undefined : tool.needs ? `Install · about ${size(tool.needs)}` : "Install before training"} />
            <div className="grid content-start gap-1"><dt className="text-xs text-muted-foreground">Run on</dt>
              <dd className="text-sm font-medium">This computer<p className="mt-1 text-xm font-normal text-muted-foreground">SFT · {count(sample.data.settings.epochs ?? 1, "epoch")}</p></dd>
            </div>
          </dl>
          {!running && <div className="flex flex-wrap items-center gap-3">
            <Button loading={action.going} onClick={start}>Start training</Button>
            {(!here || !tool.installed) && <p className="text-xm text-muted-foreground">Loopomi downloads missing files before training.</p>}
          </div>}
        </> : <p role="status" className="text-xm text-muted-foreground">Checking local requirements…</p>}
      {running && (task ? <TaskLine task={task} onCancel={() => setId(null)} /> : <p role="status">Preparing the run…</p>)}
      <ProblemNote problem={taskProblem ?? (task?.state === "failed" ? { message: task.reason, detail: task.detail, link: task.link } : null)} />
    </section>}
    <ProblemNote problem={action.problem} />
  </div>
}
