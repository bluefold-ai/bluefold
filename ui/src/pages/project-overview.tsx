import { useRef, useState } from "react"
import { ArrowRight, Bot, FolderInput, RefreshCw } from "lucide-react"
import { useAction, useCall, type Project } from "@/api"
import { Button } from "@/components/ui/button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { firstComponent } from "@/lib/project-insights"
import type { ProjectFinding, ProjectInspection, ProjectNode, ProjectOverview } from "@/lib/project-overview"
import { count, moment } from "@/lib/words"
import { Approval } from "@/parts/agent-approval"
import { useAgentChoice } from "@/parts/agent-switcher"
import { useCodeLaunch } from "@/parts/code-launch"
import { ProjectImport, useProjectImport } from "@/parts/project-import"
import { ProjectInspector } from "@/parts/project-inspector"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { ProblemNote } from "@/parts/state"
import { RunProject } from "@/parts/project-run"
import { AskProject } from "@/parts/ask-project"
import { PlanWithTeam } from "@/parts/team-launch"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

type Inspect = (destination: ProjectInspection) => void
type Answer = { observation: string; experiment: string; verification: string }
const areas = { agent: "Agent", training: "Post-training", inference: "Inference" }

function AgentReview({ report, component }: { report: ProjectOverview; component?: ProjectNode }) {
  const { project, source } = report
  const [open, show] = useState(!!component)
  const [answer, setAnswer] = useState<Answer>()
  const preview = useCall<{ stamp: string; message: string }>(open ? "project_review_preview" : null, { project, component: component?.id })
  const { ask } = useAgentChoice()
  const action = useAction()
  return <section className={component ? "grid min-w-0 gap-3" : "grid min-w-0 gap-3 border-t pt-5"}>
    {!component && <SectionHeader title="Agent review" description="Ask your agent for one controlled experiment and a way to verify the result."
      actions={!open && <Button variant="secondary" size="sm" onClick={() => show(true)}><Bot />Review summary</Button>} />}
    {open && <>
      <p className="text-muted-foreground">Only the summary below goes to your agent. Review the detected settings before sharing.</p>
      {preview.data && <pre className="max-h-56 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{preview.data.message}</pre>}
      <Approval label="Project review" action="Ask for an experiment" description="Send this summary to"
        ready={!!preview.data} busy={action.going} send={agent => void action.run(async () => {
          if (!preview.data) return
          const { stamp, message } = preview.data
          setAnswer(await ask<Answer>("review_project", { project, stamp, preview: message, approved: true, component: component?.id }, agent))
          show(false)
        })} />
      <ProblemNote problem={action.problem ?? preview.problem} />
      {!component && <Button className="justify-self-start" variant="ghost" size="sm" disabled={action.going} onClick={() => { show(false); action.clear() }}>Cancel</Button>}
    </>}
    {answer && <div className="grid gap-3 [overflow-wrap:anywhere]">
      {(["observation", "experiment", "verification"] as const).map(key => <div key={key}>
        <h3 className="font-medium capitalize">{key}</h3><p className="mt-1 whitespace-pre-wrap">{answer[key]}</p>
      </div>)}
      {source.kind === "local" && <div><PlanWithTeam intent={{ root: source.path, area: report.areas[0] ?? "agent",
        goal: answer.experiment + "\n\nVerify the result\n" + answer.verification }} /></div>}
    </div>}
  </section>
}

function NextStep({ finding, report, inspect }: { finding: ProjectFinding; report: ProjectOverview; inspect: Inspect }) {
  const { source, trainingPath } = report
  const windows = useNativeWindows()
  const launch = useCodeLaunch()
  let label: string
  let open: () => void
  switch (finding.action) {
    case "connect":
      if (windows) return null
      label = "Connect an agent"
      open = () => source.kind === "local" ? inspect({ page: "connect", path: source.path }) : go("connect")
      break
    case "watch":
      label = trainingPath ? "Inspect training" : "Open training logs"
      open = () => trainingPath ? inspect({ page: "watch", path: trainingPath }) : go("watch")
      break
    case "inference":
      label = "Live monitor"
      open = () => source.kind === "service" ? inspect({ page: "inference", service: source }) : go("inference", "live")
      break
    case "benchmark":
      label = "Benchmark"
      open = () => go("benchmark")
      break
    default:
      if (windows || source.kind !== "local" || !report.scanned) {
        label = "Import another project"
        open = () => go("overview", "import")
      } else {
        label = "Review code"
        open = () => launch({ source: source.path })
      }
  }
  return <Button type="button" variant="outline" size="sm" onClick={open}>{label}<ArrowRight /></Button>
}

function Report({ report, done, inspect }: { report: ProjectOverview; done: (report: ProjectOverview) => void; inspect: Inspect }) {
  const { name, source, nodes, findings } = report
  const [selected, select] = useState(() => firstComponent(report).id)
  const [review, setReview] = useState<ProjectNode>()
  const [reset, setReset] = useState(0)
  const current = nodes.find(n => n.id === selected) ?? nodes[0]
  const frame = useRef<HTMLDivElement>(null)
  const { start, action, panel } = useProjectImport(done)
  const windows = useNativeWindows()
  const live = source.kind === "service"
  const parts = [live ? "Service sample" : count(report.scanned, "file") + " inspected", ...report.languages, moment(report.scannedAt)]
  const root = source.kind === "local" ? source.path : undefined
  return <div className="@container grid min-w-0 grid-cols-1 gap-5 text-xm">
    <PageHeader title={name} description={<>{report.destination}{report.revision && <span title={report.revision}> · {report.revision.slice(0, 10)}</span>}</>}
      actions={<>
        {root && !windows && <RunProject key={"run-" + root} project={report.project} root={root}/>}
        {root && !windows && <AskProject key={root} project={report.project} root={root}/>}
        <Button variant="ghost" size="sm" asChild><a href={at("overview", "import")}><FolderInput />Import project</a></Button>
        <Button variant="secondary" size="sm" disabled={!!panel || action.going} loading={action.going}
          onClick={() => void action.run(() => start(source))}><RefreshCw />{live ? "Sample again" : "Rescan"}</Button>
      </>} />
    {panel}
    <ProblemNote problem={action.problem} />
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-y py-3">
      {!!report.areas.length && <div className="flex flex-wrap gap-2">
        {report.areas.map(area => <span key={area} className="rounded bg-muted px-2 py-1 text-xs font-medium">{areas[area]}</span>)}
      </div>}
      <span className="text-muted-foreground">{parts.join(" · ")}</span>
    </div>
    {report.truncated && <p role="status" className="rounded-md bg-muted p-3">{live ? "Only the first 16 GPUs are shown." :
      "Partial scan. Some files were skipped or a scan limit was reached. Import a smaller folder to see more detail."}</p>}
    <div className="grid min-w-0 grid-cols-1" ref={frame}>
      <ProjectInspector key={reset} report={report} node={current} select={select} review={setReview} />
    </div>
    {review && <Dialog open onOpenChange={open => { if (!open) setReview(undefined) }}>
      <DialogContent className="sm:max-w-2xl">
        <DialogTitle>Analyze {review.label}</DialogTitle>
        <DialogDescription>Review component behavior, a possible risk and a test. File and symbol names are replaced with numbers.</DialogDescription>
        <AgentReview report={report} component={review} />
      </DialogContent>
    </Dialog>}
    <section aria-label="Suggested next steps" className="grid min-w-0 gap-1">
      <SectionHeader title="What to check next" actions={root && report.scanned > 0 &&
        <PlanWithTeam intent={{ root, area: report.areas[0] ?? "agent", goal: findings.map(f => f.title + ". " + f.detail).join("\n") }} />} />
      <div className="divide-y">
        {findings.map(f => <div key={f.title} className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 py-3">
          <div className="min-w-0 flex-1 basis-80">
            <h3 className="font-medium">{f.title}</h3>
            <p className="mt-1 max-w-[78ch] text-muted-foreground">{f.detail}</p>
          </div>
          <div className="flex flex-wrap items-center gap-1">
            {f.node && <Button type="button" variant="ghost" size="sm" onClick={() => {
              select(f.node!)
              setReset(n => n + 1)
              frame.current?.scrollIntoView({ block: "start" })
            }}>Show evidence</Button>}
            <NextStep report={report} finding={f} inspect={inspect} />
          </div>
        </div>)}
      </div>
    </section>
    {!windows && (live || report.scanned > 0) && <AgentReview report={report} />}
    <p className="border-t pt-3 text-xs text-muted-foreground [overflow-wrap:anywhere]">Results folder · {report.project}</p>
  </div>
}

export default function ProjectOverviewPage({ current, importing, onImported, onInspect }: {
  current?: Project; importing: boolean; onImported: (folder: string) => void; onInspect: Inspect
}) {
  const project = current?.folder
  const loaded = useCall<ProjectOverview | null>(project ? "project_overview" : null, { project })
  const [updated, setUpdated] = useState<{ report: ProjectOverview; version: number }>()
  const report = updated?.report ?? loaded.data
  function done(value: ProjectOverview) {
    if (value.project === project) setUpdated(old => ({ report: value, version: (old?.version ?? 0) + 1 }))
    onImported(value.project)
  }
  if (importing || !current) return <ProjectImport current={!!current} done={done} />
  if (loaded.problem) return <ProblemNote problem={loaded.problem} />
  if (report === undefined) return <p role="status">Opening project overview…</p>
  if (!report) return <div className="mx-auto grid w-full max-w-3xl gap-6 py-3">
    <PageHeader title={current.name} description={current.folder}
      actions={<Button variant="ghost" asChild><a href={at("overview", "import")}><FolderInput />Import project</a></Button>} />
    <SectionHeader className="border-t pt-5" title="Project experiments"
      description="Set a goal for this project or review its experiments."
      actions={<>
        <Button asChild><a href={at("experiments", "goal")}>Set a goal<ArrowRight /></a></Button>
        <Button asChild variant="secondary"><a href={at("experiments")}>View experiments</a></Button>
      </>} />
  </div>
  return <Report key={updated?.version ?? 0} report={report} done={done} inspect={onInspect} />
}
