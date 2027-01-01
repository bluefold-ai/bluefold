import { useState } from "react"
import { ChevronRight, FileCode2 } from "lucide-react"
import { useCall, type Project } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import type { ProjectOverview } from "@/lib/project-overview"
import type { sources } from "@/lib/investigation"
import type { Location, SourceReport } from "./project-reader"
import { ProblemNote } from "./state"
import "@/styles/inference-codesign.css"

const tabs = ["Diagnosis", "Source", "Experiment", "Verify"] as const
export type View = typeof tabs[number]
export type Links = ReturnType<typeof sources>

export function InvestigationTabs({ view, select, reading }: {
  view: View; select: (value: View) => void; reading: boolean
}) {
  return <div className="cd-row cd-tabs">
    <SegmentedControl aria-label="Investigation view" value={reading ? "Source" : view}
      className="h-auto flex-wrap" onValueChange={v => select(v as View)}>
      {tabs.map(t => <SegmentedControlItem key={t} value={t}>{t}</SegmentedControlItem>)}
    </SegmentedControl>
    {reading && <Button size="xs" variant="ghost" onClick={() => select("Source")}><FileCode2/>All sources</Button>}
  </div>
}

// Change only the source context. The run, endpoint, and polling session stay put.
export function useSourceProject(reset: () => void) {
  const [project, select] = useState<string>()
  const { data, problem } = useCall<ProjectOverview | null>(project ? "project_overview" : null, { project })
  return { project, data, problem, change: (next: string) => { reset(); select(next || undefined) } }
}

export function SourceProject({ link }: { link: ReturnType<typeof useSourceProject> }) {
  const { data, problem } = useCall<Project[]>("projects")
  if (!data?.length) return <ProblemNote problem={problem}/>
  return <div className="grid min-w-0 gap-1.5 px-4 pt-3">
    <Select value={link.project ?? "auto"} onValueChange={v => link.change(v === "auto" ? "" : v)}>
      <SelectTrigger size="sm" className="w-full" aria-label="Source project"><SelectValue/></SelectTrigger>
      <SelectContent>
        <SelectItem value="auto">Automatic project match</SelectItem>
        {data.map(p => <SelectItem key={p.folder} value={p.folder} title={p.folder}>{p.name}</SelectItem>)}
      </SelectContent>
    </Select>
    <ProblemNote problem={link.problem}/>
    {link.project && link.data === null && <p className="cd-muted">This project has no source scan. Choose an imported repository.</p>}
  </div>
}

export function SourceList({ report, files, open, context }: {
  report?: SourceReport | null; files: Links; open: (location: Location) => void; context: string
}) {
  const [query, search] = useState("")
  const matches = files.filter(f => f.path.toLowerCase().includes(query.trim().toLowerCase()))
  return <section className="cd-body">
    <div>
      <h3>{report?.name || "Project sources"}</h3>
      <p className="cd-muted">{context}</p>
      {report && <p className="mt-1">{report.watchRoot ? "Local recipe folder" :
        report.source.kind === "local" ? "Local project" : report.source.kind === "ssh" ? "SSH snapshot" :
        report.source.kind === "github" ? "GitHub snapshot" : "Connected service"} · {files.length} source files</p>}
    </div>
    {files.length ? <>
      <p className="cd-muted">Matching settings and components appear first. Confirm the deployed revision before editing.</p>
      {files.length > 8 && <Input value={query} placeholder="Filter by path" aria-label="Filter sources" onChange={e => search(e.target.value)}/>}
      <div className="divide-y border-y">
        {matches.map(f => <button key={f.path} onClick={() => open(f)} className="flex w-full items-center gap-2 py-2 text-left hover:bg-control-hover focus-ring-inset">
          <FileCode2 className="size-4 shrink-0 text-muted-foreground"/>
          <span className="min-w-0 flex-1"><span className="block font-medium">{f.path}{f.line ? " · L" + f.line : ""}</span>
            <span className="cd-muted">{f.reason}</span></span><ChevronRight className="size-4 shrink-0"/>
        </button>)}
        {!matches.length && <p className="py-2">No matching paths.</p>}
      </div>
    </> : <p>No eligible source files. Import the matching repository in Projects or open a log next to its training recipe.</p>}
  </section>
}
