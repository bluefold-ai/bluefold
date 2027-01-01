import { lazy, Suspense, useContext, useState } from "react"
import { Users } from "lucide-react"
import { call, useAction, useCall, type Project } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { ProjectOverview } from "@/lib/project-overview"
import { useNativeWindows } from "@/platform"
import { ProblemNote } from "./state"
import { Input } from "@/components/ui/input"
import { TeamMeasurement, type TeamIntent } from "./team-launch"

const TeamPage = lazy(() => import("@/pages/team"))

// Freeze only the reviewed readings. The parent monitor stays mounted and keeps collecting.
export function TeamWorkbench({ project, intent }: { project?: string | null; intent: TeamIntent }) {
  const [snapshot, capture] = useState<TeamIntent>()
  const windows = useNativeWindows()
  const { draft, reload } = useContext(TeamMeasurement)
  const parent = draft?.area === intent.area ? draft : undefined
  const [name, setName] = useState("")
  const create = useAction()
  const projects = useCall<Project[]>(snapshot && !project ? "projects" : null)
  const folder = project || projects.data?.[0]?.folder
  const source = useCall<ProjectOverview | null>(folder && snapshot && !snapshot.root ? "project_overview" : null, { project: folder })
  if (windows) return null
  function open() {
    const combined = [parent?.goal, intent.goal].filter(Boolean).join("\n\n")
    const goal = combined.length <= 4000 ? combined : combined.slice(0, 3960).replace(/[\ud800-\udbff]$/, "") + "\n[Truncated. Review missing details.]"
    capture({ ...intent, root: parent?.root || intent.root, goal })
  }
  const root = snapshot?.root || (source.data?.source.kind === "local" ? source.data.source.path : "")
  return <>
    <Button type="button" variant="outline" size="sm" onClick={open}>
      <Users/>Open team workspace
    </Button>
    {snapshot && <Dialog open onOpenChange={open => { if (!open) capture(undefined) }}>
      <DialogContent className="flex h-[90dvh] flex-col gap-0 overflow-hidden p-0 sm:max-w-[min(92vw,80rem)]">
        <DialogHeader className="border-b px-4 py-3 pr-12 sm:pr-14 sm:pl-4">
          <DialogTitle className="text-sm">Team workspace</DialogTitle>
          <DialogDescription className="text-xs">Frozen evidence · Review the source folder and task before sharing. Background runs continue when you close this window.</DialogDescription>
        </DialogHeader>
        <div className="min-h-0 flex-1">
          <Suspense fallback={<p className="p-4 text-sm">Opening workspace…</p>}>
            {!folder ? <form className="mx-auto grid max-w-sm gap-3 p-6" onSubmit={event => {
              event.preventDefault()
              if (!create.going && name.trim()) void create.run(async () => {
                await call("make_project", { name: name.trim() })
                projects.reload()
                reload()
              })
            }}>
              <ProblemNote problem={projects.problem || create.problem}/>
              {projects.data ? <>
                <p className="text-sm">Create a local project to keep tasks and measurements together. You can select a separate source folder next.</p>
                <Input aria-label="Project name" placeholder="Project name" value={name} onChange={e => setName(e.target.value)}/>
                <Button type="submit" disabled={!name.trim()} loading={create.going}>Create project</Button>
              </> : projects.problem ? <Button type="button" onClick={projects.reload}>Retry</Button> : <p>Loading projects…</p>}
            </form> : root || source.data !== undefined || source.problem ?
              <TeamPage embedded project={folder} workspace={snapshot.area} intent={{...snapshot,root}} clearFocus={() => {}}/> :
              <p className="p-4 text-sm">Looking for a linked checkout…</p>}
          </Suspense>
        </div>
      </DialogContent>
    </Dialog>}
  </>
}
