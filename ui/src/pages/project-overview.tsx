import { useRef, useState } from "react"
import { ArrowRight, Bot, CodeXml, FileText, FolderInput, RefreshCw } from "lucide-react"
import { useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import type { ProjectFinding, ProjectInspection, ProjectNode, ProjectOverview, ProjectSource } from "@/lib/project-overview"
import { count, moment } from "@/lib/words"
import { Approval } from "@/parts/agent-approval"
import { useAgentChoice } from "@/parts/agent-switcher"
import { useCodeLaunch } from "@/parts/code-launch"
import { ProjectImport, useProjectImport } from "@/parts/project-import"
import { ProjectMap } from "@/parts/project-map"
import { ProblemNote } from "@/parts/state"
import { PlanWithTeam } from "@/parts/team-launch"
import { useNativeWindows } from "@/platform"
import { at, go } from "@/route"

type Inspect = (destination: ProjectInspection) => void
type Answer = { observation: string; experiment: string; verification: string }
const areas = { agent: "Agent", training: "Post-training", inference: "Inference" }

function AgentReview({ report }: { report: ProjectOverview }) {
  const { project, source } = report
  const [open, show] = useState(false)
  const [answer, setAnswer] = useState<Answer>()
  const preview = useCall<{ stamp: string; message: string }>(open ? "project_review_preview" : null, { project })
  const { ask } = useAgentChoice()
  const action = useAction()
  return <section className="grid min-w-0 gap-3 border-t pt-5">
    <SectionHeader title="Agent review" description="Ask your agent for one controlled experiment and a way to verify the result."
      actions={!open && <Button variant="secondary" size="sm" onClick={() => show(true)}><Bot />Review summary</Button>} />
    {open && <>
      <p className="text-muted-foreground">Only the summary below goes to your agent. Review the detected settings before sharing.</p>
      {preview.data && <pre className="max-h-56 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{preview.data.message}</pre>}
      <Approval label="Project review" action="Ask for an experiment" description="Send this summary to"
        ready={!!preview.data} busy={action.going} send={agent => void action.run(async () => {
          if (!preview.data) return
          const { stamp, message } = preview.data
          setAnswer(await ask<Answer>("review_project", { project, stamp, preview: message, approved: true }, agent))
          show(false)
        })} />
      <ProblemNote problem={action.problem ?? preview.problem} />
      <Button className="justify-self-start" variant="ghost" size="sm" disabled={action.going} onClick={() => { show(false); action.clear() }}>Cancel</Button>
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

function Inspector({ node, source }: { node: ProjectNode; source: ProjectSource }) {
  const edit = useCodeLaunch()
  const windows = useNativeWindows()
  return <section key={node.id} aria-label="Component details" className="grid min-w-0 content-start gap-4 overflow-y-auto rounded-(--radius-panel) border p-4 [overflow-wrap:anywhere] @min-[950px]:max-h-[500px]">
    <div aria-live="polite">
      <div className="mb-1 text-xs text-muted-foreground">{node.detail}</div>
      <h3 className="text-base font-semibold">{node.label}</h3>
    </div>
    {!!node.facts.length && <dl className="grid gap-2">
      {node.facts.map(fact => <div key={fact.label} className="flex justify-between gap-3">
        <dt className="text-muted-foreground">{fact.label}</dt>
        <dd className="max-w-[60%] text-right font-medium tabular-nums">{fact.value}</dd>
      </div>)}
    </dl>}
    {!!node.files.length && <div className="grid gap-2 border-t pt-3">
      <h4 className="font-medium">Source files</h4>
      <ul className="grid gap-2">
        {node.files.map(file => <li key={file} className="flex min-w-0 items-start gap-2 font-mono text-xs"><FileText className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />{file}</li>)}
      </ul>
    </div>}
    {source.kind === "local" && !windows && <div><Button variant="secondary" size="sm"
      onClick={() => edit({ source: source.path, previewFile: node.files.length === 1 && node.kind !== "data" && node.kind !== "evidence" ? node.files[0] : undefined })}><CodeXml />Open in Code</Button></div>}
    {source.kind === "service" && <p className="text-muted-foreground">This sample describes one moment. A visible GPU may be serving another process.</p>}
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
  const { name, source, nodes, edges, findings } = report
  const [selected, select] = useState(nodes.find(n => n.kind !== "source")?.id ?? nodes[0].id)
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
    <div className="grid gap-3" ref={frame}>
      <SectionHeader title="Architecture" description={live
        ? "Select a component to inspect the reported settings and measurements."
        : "Select a component to see the files behind it. Links show static evidence and may differ from runtime behavior."} />
      <div className="grid min-w-0 grid-cols-1 gap-3 @min-[950px]:grid-cols-[minmax(0,1fr)_18rem]">
        <ProjectMap nodes={nodes} edges={edges} selected={selected} onSelect={select} />
        <Inspector node={current} source={source} />
      </div>
    </div>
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

export default function ProjectOverviewPage({ project, importing, onImported, onInspect }: {
  project: string | null; importing: boolean; onImported: (folder: string) => void; onInspect: Inspect
}) {
  const loaded = useCall<ProjectOverview | null>(project ? "project_overview" : null, { project })
  const [updated, setUpdated] = useState<{ report: ProjectOverview; version: number }>()
  const report = updated?.report ?? loaded.data
  function done(value: ProjectOverview) {
    if (value.project === project) setUpdated(old => ({ report: value, version: (old?.version ?? 0) + 1 }))
    onImported(value.project)
  }
  if (importing) return <ProjectImport current={!!report} done={done} />
  if (loaded.problem) return <ProblemNote problem={loaded.problem} />
  if (project && report === undefined) return <p role="status">Opening project overview…</p>
  if (!report) return <ProjectImport current={false} done={done} />
  return <Report key={updated?.version ?? 0} report={report} done={done} inspect={onInspect} />
}
