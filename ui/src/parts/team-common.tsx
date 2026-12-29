import { useState, type ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import { useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { Team, TeamPreview, Worker, WorkerSpec } from "@/lib/team"
import { Briefing } from "@/parts/team-evidence"
import { ProblemNote } from "@/parts/state"

export const provider = { codex: "Codex", claude: "Claude Code" }
export const areas = { agent: "Agent", inference: "Inference", training: "Model" }
export const selectStyle = "h-control-md w-full min-w-0 truncate rounded-(--radius-button) border border-input bg-field-surface px-2 text-xm font-normal text-foreground focus-ring hover:border-input-hover"
export const working = (worker: Worker) => ["waiting", "running", "pausing", "stopping"].includes(worker.state)
export const matches = (path: string, query: string) =>
  query.toLowerCase().trim().split(/\s+/).every(word => path.toLowerCase().includes(word))
export const identity = (w: WorkerSpec, account: string) =>
  [provider[w.agent], account === "Default" ? "Default account" : account, w.model, w.effort && w.effort + " effort"].filter(Boolean).join(" · ")

export type TaskProps = { project: string; team: Team; worker: Worker; refresh: () => void }

export function Sources({ preview }: { preview: TeamPreview }) {
  return <>
    <Briefing items={preview.briefing} />
    <SourceTexts preview={preview} />
  </>
}

function SourceTexts({ preview }: { preview: TeamPreview }) {
  if (!Object.keys(preview.sources).length) return <p className="text-muted-foreground">No source files shared.</p>
  return <div className="divide-y rounded-lg border">
    {Object.entries(preview.sources).map(([path, text]) => <details key={path} className="group">
      <summary className="flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-2 text-xm focus-ring hover:bg-ghost-hover">
        <ChevronRight className="size-3.5 shrink-0 group-open:rotate-90" />
        <code className="break-all">{path}</code>
      </summary>
      <pre tabIndex={0} className="max-h-64 overflow-auto bg-muted/60 p-3 text-xs">{text}</pre>
    </details>)}
  </div>
}

export function Review({ title, description, children, confirm, cancel, submit, consent, danger }: {
  title: string; description: string; children: ReactNode; confirm: string
  cancel: () => void; submit: () => Promise<void>; consent?: string; danger?: boolean
}) {
  const [approved, setApproved] = useState(false)
  const action = useAction()
  return <Dialog open onOpenChange={open => { if (!open && !action.going) cancel() }}>
    <DialogContent className="flex flex-col sm:max-w-2xl" showCloseButton={!action.going}>
      <DialogHeader>
        <DialogTitle>{title}</DialogTitle>
        <DialogDescription>{description}</DialogDescription>
      </DialogHeader>
      <div className="grid min-h-0 gap-3 overflow-y-auto text-xm [overflow-wrap:anywhere]">{children}</div>
      <ProblemNote problem={action.problem} className="max-h-40 overflow-auto" />
      {consent && <label className="flex items-start gap-2 text-xm">
        <input type="checkbox" className="mt-0.5" checked={approved} disabled={action.going} onChange={e => setApproved(e.target.checked)} />
        {consent}
      </label>}
      <DialogFooter>
        <Button variant="ghost" disabled={action.going} onClick={cancel}>Cancel</Button>
        <Button variant={danger ? "destructive" : "default"} disabled={!!consent && !approved} loading={action.going}
          onClick={() => void action.run(submit)}>{confirm}</Button>
      </DialogFooter>
    </DialogContent>
  </Dialog>
}
