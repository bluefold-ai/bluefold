import { useState } from "react"
import { Button } from "@/components/ui/button"
import type { Team, Worker } from "@/lib/team"
import { checkQuestion, managerCheck } from "@/lib/team-manager-checks"
import { teammateName } from "@/lib/team-roster"
import { TeamCheck } from "./goal-check"
import { working } from "./team-common"
import { PairEvidence } from "./team-verification"

export function ManagerChecks({ project, team, refresh, open, draft }: {
  project: string; team: Team; refresh: () => void
  draft?: (text: string) => void
  open: (worker: Worker, pane: "Terminal" | "Changes" | "Memory") => void
}) {
  const [selected, setSelected] = useState<string>()
  const rows = team.workers.map(worker => {
    const check = managerCheck(worker)
    if (!check) return null
    const name = teammateName(team.workers, worker)
    const running = worker.terminal?.running
    const busy = running || working(worker)
    const latest = worker.comparisons?.[0]
    const pair = latest && latest.stamp === worker.patchStamp && latest.baseline.code === 0 && latest.candidate.code === 0
      ? latest.evidence : undefined
    const key = [worker.id, worker.patchStamp, latest?.at].join("/")
    const expanded = selected === key && !worker.applied
    return <div key={worker.id} role="group" aria-label={name} className="min-w-0">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 text-xs text-muted-foreground">
        <button className="max-w-full truncate rounded-sm text-left font-medium text-foreground hover:underline focus-ring"
          title={"View changes from " + name} onClick={() => open(worker, "Changes")}>{name}</button>
        <span className={check.warning && !busy ? "text-warning" : undefined}>
          {running ? "Running command" : busy ? "Working" : check.label}
        </span>
        {!busy && check.saved && <button className="rounded-sm hover:underline focus-ring" onClick={() => open(worker, "Memory")}>
          Saved to memory
        </button>}
        {pair && draft && !busy && <Button size="xs" variant="ghost" title="Draft a question with these measurements"
          onClick={() => draft(checkQuestion(name, pair))}>Use results</Button>}
        {running
          ? <Button variant="outline" size="xs" className="ml-auto" onClick={() => open(worker, "Terminal")}>Terminal</Button>
          : !worker.applied && <Button variant="outline" size="xs" className="ml-auto" disabled={busy}
            aria-expanded={expanded} onClick={() => setSelected(expanded ? undefined : key)}>
            {expanded ? "Hide checks" : "Verify"}
          </Button>}
      </div>
      {!expanded && !busy && pair && <div className="mb-3"><PairEvidence pair={pair}/></div>}
      {expanded && !busy && <TeamCheck key={worker.patchStamp} project={project} team={team} worker={worker} refresh={refresh}/>}
    </div>
  })
  if (!rows.some(Boolean)) return null
  return <section aria-label="Verification" className="min-w-0">
    <h3 className="font-medium">Verification</h3>
    <div className="divide-y">{rows}</div>
  </section>
}
