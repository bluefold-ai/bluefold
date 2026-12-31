import { useState } from "react"
import { ArrowRight, Check, FolderOpen, GitBranch, Radio, Server, ShieldCheck } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import type { ImportPreview, ProjectOverview, ProjectSource } from "@/lib/project-overview"
import { cn } from "@/lib/utils"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

const choices = [
  { kind: "local", title: "Local folder", icon: FolderOpen, note: "On this computer" },
  { kind: "github", title: "GitHub repository", icon: GitBranch, note: "Public default branch" },
  { kind: "ssh", title: "Remote folder", icon: Server, note: "Saved SSH computer" },
  { kind: "service", title: "Running service", icon: Radio, note: "Inference endpoint" },
] as const
type Options = {
  servers: { id: string; name: string; address: string; local: boolean }[]
  computers: { name: string; host: string }[]
}

export function useProjectImport(done: (report: ProjectOverview) => void) {
  const action = useAction()
  const [review, setReview] = useState<ImportPreview>()
  async function analyze(source: ProjectSource, stamp?: string) {
    const result = await call<ProjectOverview>("import_project", { source, stamp, approved: !!stamp })
    setReview(undefined)
    done(result)
  }
  const start = async (source: ProjectSource) => {
    if (source.kind === "local") await analyze(source)
    else setReview(await call<ImportPreview>("project_import_preview", { source }))
  }
  const panel = review && <div className="grid gap-3 rounded-(--radius-panel) border p-4 text-xm">
    <SectionHeader title="Review import" description={review.destination} />
    <p className="whitespace-pre-line [overflow-wrap:anywhere]">{review.operation}</p>
    <p className="text-muted-foreground">Yoomi saves the source location and analysis on this device. Each new read requires approval.</p>
    <div className="flex flex-wrap gap-2">
      <Button loading={action.going} disabled={action.going} onClick={() => void action.run(() => analyze(review.source, review.stamp))}>
        {action.going ? "Analyzing…" : "Approve and analyze"}
      </Button>
      <Button variant="ghost" disabled={action.going} onClick={() => { setReview(undefined); action.clear() }}>Cancel</Button>
    </div>
  </div>
  return { action, start, panel }
}

export function ProjectImport({ done, current }: { done: (report: ProjectOverview) => void; current: boolean }) {
  const windows = useNativeWindows()
  const [kind, choose] = useState<ProjectSource["kind"]>("local")
  const [local, setLocal] = useState("")
  const [repo, setRepo] = useState("")
  const [path, setPath] = useState("")
  const [computer, setComputer] = useState("")
  const [destination, setDestination] = useState("local")
  const [port, setPort] = useState("8000")
  const [gpu, setGpu] = useState(false)
  const { action, start, panel } = useProjectImport(done)
  const options = useCall<Options>(kind === "ssh" || kind === "service" ? "inference_live_options" : null)
  const computers = options.data?.computers ?? []
  const server = options.data?.servers.find(s => "server/" + s.id === destination)
  const pick = window.bluefoldChooseAgentFolder
  const target = server ? { server: server.id } : destination.startsWith("ssh/")
    ? { computer: destination.slice(4), port: Number(port) } : { localPort: Number(port) }
  const canReadGpu = !server || server.local
  const source: ProjectSource = kind === "local" ? { kind, path: local.trim() }
    : kind === "github" ? { kind, repo: repo.trim() }
    : kind === "ssh" ? { kind, computer, path: path.trim() }
    : { kind, target, gpu: gpu && canReadGpu }
  const ready = source.kind === "github" ? !!source.repo : source.kind === "ssh" ? !!source.path && !!computer
    : source.kind === "local" ? !!source.path : !!server || !!port && !destination.startsWith("server/")
  return <div className="mx-auto grid w-full max-w-3xl gap-6 py-3 text-xm">
    <PageHeader title="Import project" description="Map the components of an AI project and see what to measure next."
      actions={current && <Button variant="ghost" asChild><a href={at("overview")}>Back to overview</a></Button>} />
    <div role="group" aria-label="Project source" className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      {choices.map(({ kind: value, title, icon: Icon, note }) => <button type="button" key={value}
        aria-pressed={kind === value} disabled={action.going || !!panel} onClick={() => { choose(value); action.clear() }}
        className={cn("grid content-start gap-1 rounded-(--radius-panel) border p-3 text-left focus-ring enabled:hover:bg-ghost-hover",
          kind === value && "border-action-ink bg-control-pressed text-action-ink")}>
        <span className="mb-2 flex items-center justify-between"><Icon className="size-5" />{kind === value && <Check className="size-4" />}</span>
        <span className="font-medium">{title}</span><span className="text-xs text-muted-foreground">{note}</span>
      </button>)}
    </div>
    {panel || (kind === "ssh" && (windows || options.data && !computers.length)
      ? <SectionHeader title="Connect a computer first"
        description={windows ? "Restart Yoomi with WSL 2 to read a remote folder." : "Save a computer with SSH access and Python 3, then return here to choose a folder."}
        actions={!windows && <Button asChild><a href={at("computers")}>Computers<ArrowRight /></a></Button>} />
      : <form onSubmit={event => { event.preventDefault(); if (ready && !action.going) void action.run(() => start(source)) }}>
        <fieldset disabled={action.going} className="grid min-w-0 gap-4">
          {kind === "local" ? <div className="grid gap-2">
            <label className="font-medium" htmlFor="import-local">Project folder</label>
            <div className="flex flex-wrap gap-2">
              <Input id="import-local" className="min-w-36 flex-1" placeholder={windows ? "C:\\Projects\\assistant" : "~/Projects/assistant"}
                spellCheck={false} autoComplete="off" value={local} onChange={e => setLocal(e.target.value)} />
              {pick && <Button type="button" variant="secondary" onClick={() => void action.run(async () => {
                const chosen = await pick()
                if (chosen) { setLocal(chosen); await start({ kind: "local", path: chosen }) }
              })}><FolderOpen />Choose folder</Button>}
            </div>
            <p className="text-muted-foreground">Select a folder to analyze it immediately, or paste its full path. Yoomi leaves the original files untouched.</p>
          </div> : kind === "github" ? <div className="grid gap-2">
            <label htmlFor="import-github" className="font-medium">Repository URL or owner/repo</label>
            <Input id="import-github" value={repo} spellCheck={false} autoComplete="off" placeholder="https://github.com/owner/repo" onChange={e => setRepo(e.target.value)} />
            <p className="text-muted-foreground">For a private or large repository, choose a local checkout instead.</p>
          </div> : kind === "ssh" ? <>
            <div className="grid gap-2"><label htmlFor="import-computer" className="font-medium">SSH computer</label>
              <Select value={computer} onValueChange={setComputer}>
                <SelectTrigger id="import-computer"><SelectValue placeholder="Choose a computer" /></SelectTrigger>
                <SelectContent>{computers.map(c => <SelectItem key={c.name} value={c.name}>{c.name} · {c.host}</SelectItem>)}</SelectContent>
              </Select>
            </div>
            <div className="grid gap-2"><label htmlFor="import-remote" className="font-medium">Remote project folder</label>
              <Input id="import-remote" value={path} placeholder="~/work/assistant" spellCheck={false} autoComplete="off" onChange={e => setPath(e.target.value)} />
            </div>
          </> : <>
            <div className="flex flex-wrap items-end gap-3">
              <div className="grid min-w-0 flex-1 basis-56 gap-2"><label htmlFor="import-target" className="font-medium">Service location</label>
                <Select value={destination} onValueChange={value => { setDestination(value); setGpu(false) }}>
                  <SelectTrigger id="import-target"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="local">This computer</SelectItem>
                    {computers.map(c => <SelectItem key={c.name} value={"ssh/" + c.name}>SSH · {c.name}</SelectItem>)}
                    {options.data?.servers.map(s => <SelectItem key={s.id} value={"server/" + s.id}>{s.name} · {s.address}</SelectItem>)}
                  </SelectContent>
                </Select>
              </div>
              {!server && <div className="grid w-28 gap-2"><label htmlFor="import-port" className="font-medium">Port</label>
                <Input id="import-port" type="number" min={1} max={65535} required value={port} onChange={e => setPort(e.target.value)} />
              </div>}
            </div>
            {canReadGpu && <label className="flex items-center gap-2"><input type="checkbox" checked={gpu} onChange={e => setGpu(e.target.checked)} />Include NVIDIA GPU inventory and utilization</label>}
          </>}
          <div><Button type="submit" disabled={!ready || action.going} loading={action.going}>
            {action.going ? kind === "local" ? "Analyzing…" : "Preparing review…" : kind === "local" ? "Analyze project" : "Review import"}
            {!action.going && <ArrowRight />}
          </Button></div>
        </fieldset>
      </form>)}
    <ProblemNote problem={action.problem ?? options.problem} />
    <div className="flex items-start gap-2 border-t pt-4 text-muted-foreground">
      <ShieldCheck aria-hidden className="mt-0.5 size-4 shrink-0" />
      <p>{kind !== "service" && "Yoomi checks up to 256 files for imports, dependencies and configuration. "}
        The report stays on this device. Sharing a summary with an AI agent requires your approval.</p>
    </div>
  </div>
}
