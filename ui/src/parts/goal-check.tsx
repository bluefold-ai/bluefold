import { useState } from "react"
import { GitCompareArrows } from "lucide-react"
import { call, Problem, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import type { Comparison, TeamDiff, Worker } from "@/lib/team"
import { cn } from "@/lib/utils"
import { ProblemNote } from "@/parts/state"
import { PairEvidence } from "./team-verification"
import { Review, type TaskProps, working } from "@/parts/team-common"

function outcome({ baseline, candidate, evidence }: Comparison) {
  if (evidence?.verdict === "regression") return "Regression detected"
  if (evidence?.verdict === "inconclusive") return "Inconclusive comparison"
  if (evidence) return "No lost passes in this comparison"
  if (candidate.code === 0) return baseline.code === 0 ? "Both commands passed" : "Baseline failed · Candidate passed"
  return baseline.code === 0 ? "Possible regression · Candidate failed" : "Both commands failed"
}

export function CheckSummary({ worker, stamp }: { worker: Worker; stamp: string }) {
  const latest = worker.comparisons?.[0]
  const match = latest?.stamp === stamp
  const kept = worker.loop?.keptStamp === stamp && worker.loop.state === "kept"
  if (kept && !match) return <div className="border-b px-3 py-2 text-xs text-muted-foreground">
    Setting verified against the prior worktree. Compare this full patch with the original commit in Terminal.
  </div>
  return <div className={cn("border-b px-3 py-2 text-xs [overflow-wrap:anywhere]",
    !match || latest.candidate.code || latest.evidence && latest.evidence.verdict !== "matched" ? "text-warning" : "text-foreground")}>
    {match ? <>{outcome(latest)} <code className="text-muted-foreground">{latest.command}</code></>
      : latest ? "Changes since the last comparison. Run it again in Terminal." : "No comparison yet. Test both versions in Terminal."}
    {match && latest.evidence && <div className="mt-2 font-normal text-foreground"><PairEvidence pair={latest.evidence}/></div>}
  </div>
}

function RecordView({ record }: { record: Comparison }) {
  return <details className="border-t py-2 text-xs">
    <summary className="cursor-pointer rounded-sm font-medium focus-ring">
      <span className={record.candidate.code || record.evidence && record.evidence.verdict !== "matched" ? "text-warning" : "text-foreground"}>{outcome(record)}</span>
      <span className="ml-2 text-muted-foreground">{new Date(record.at).toLocaleString("en-US")}</span>
    </summary>
    <code className="mt-2 block break-all">{record.command}</code>
    <p className="my-1 text-muted-foreground">Patch {record.stamp.slice(0,8)}</p>
    {record.evidence && <PairEvidence pair={record.evidence}/>}
    {(["baseline", "candidate"] as const).map(name => <div key={name} className="mt-2">
      <p className="font-medium">{name === "baseline" ? "Baseline" : "Candidate"} · exit {record[name].code}</p>
      <pre tabIndex={0} className="mt-1 max-h-36 overflow-auto rounded-md bg-muted/60 p-2 whitespace-pre-wrap [overflow-wrap:anywhere]">
        {record[name].output || "No output"}
      </pre>
    </div>)}
  </details>
}

type PastCheck = { command: string; goal: string; head: string; at: string; baseline: number; candidate: number }

function PreviousChecks({ project, id, reuse }: { project: string; id: string; reuse: (command: string) => void }) {
  const { data } = useCall<PastCheck[]>("team_check_history", { project, id })
  if (!data?.length) return null
  return <details className="min-w-0 text-xs">
    <summary className="cursor-pointer rounded-sm text-muted-foreground focus-ring hover:text-foreground">Previous checks</summary>
    {data.map(check => <div key={check.command} className="mt-2 grid min-w-0 gap-1 border-t pt-2 [overflow-wrap:anywhere]">
      <span className="truncate font-medium" title={check.goal}>{check.goal}</span>
      <span className="text-muted-foreground">{new Date(check.at).toLocaleDateString("en-US")} · {check.head.slice(0, 8)} · Baseline exit {check.baseline} · Candidate exit {check.candidate}</span>
      <code className="whitespace-pre-wrap">{check.command}</code>
      <Button variant="outline" size="xs" className="w-fit" onClick={() => reuse(check.command)}>Use command</Button>
    </div>)}
  </details>
}

export function TeamCheck({ project, team, worker, refresh }: TaskProps) {
  const params = { project, id: team.id, worker: worker.id }
  const reversed = [...worker.events].reverse()
  const proposed = reversed.find(e => e.type === "agent" && e.patchStamp === worker.patchStamp && e.compareCommand)
  const recommended = proposed?.type === "agent" ? proposed.compareCommand : undefined
  const recent = reversed.find(e => e.type === "tool" && e.startedAt && e.endedAt)
  const suggestion = worker.comparisons?.[0]?.command ?? (recent?.type === "tool" ? recent.argument : undefined) ?? team.workers.find(w => w.comparisons?.length)?.comparisons?.[0]?.command
  const [command, setCommand] = useState("")
  const [preview, setPreview] = useState<{ diff: TeamDiff; command: string; suggested: boolean }>()
  const action = useAction()
  const disabled = working(worker) || worker.terminal?.running || worker.applied || !worker.changed.length
  return <section className="grid min-w-0 gap-2 border-t pt-3">
    <h3 className="flex items-center gap-1.5 font-medium"><GitCompareArrows className="size-4" />Compare against {team.head.slice(0, 8)}</h3>
    <p className="text-xs text-muted-foreground">{team.objective}</p>
    <details className="text-xs text-muted-foreground">
      <summary className="cursor-pointer focus-ring">Report matched cases and metrics</summary>
      <p className="my-1">Exit with 0 and print JSON on the last line. Keep case IDs, inputs and load identical. Include a workload ID for the fixed settings. For example</p>
      <code className="break-all">{JSON.stringify({ workload: "fixed-load-1", cases: { a: true, b: false },
        ...(team.area === "inference" ? { p95_ms: 182, ttft_ms: 50, throughput: 32 } : team.area === "training" ? { loss: 0.25, accuracy: 0.8 } : { cost: 0.01 }) })}</code>
    </details>
    {!worker.applied && <>
      <form className="flex flex-wrap gap-2" onSubmit={e => {
        e.preventDefault()
        const entered = String(new FormData(e.currentTarget).get("comparison") ?? "").trim()
        if (!entered || disabled || action.going) return
        void action.run(async () => {
          const diff = await call<TeamDiff>("team_diff", params)
          if (recommended === entered && worker.patchStamp !== diff.stamp) {
            refresh()
            throw new Problem("The patch changed. Review the new changes before reusing this command.", "changed", null, null)
          }
          setPreview({ diff, command: entered, suggested: recommended === entered })
        })
      }}>
        <Input aria-label="Compare command" name="comparison" disabled={action.going} maxLength={2000} placeholder="Enter a test command" className="min-w-32 flex-1 font-mono md:text-xm"
          spellCheck={false} autoComplete="off" value={command} onChange={e => setCommand(e.target.value)} />
        <Button variant="outline" loading={action.going} disabled={disabled || !command.trim()} type="submit">Compare versions</Button>
      </form>
      {recommended && <div className="grid min-w-0 gap-1 rounded-md border border-dashed p-2 text-xs">
        <span>Suggested by {worker.agent === "codex" ? "Codex" : "Claude Code"} for this patch · Review before running</span>
        <code className="whitespace-pre-wrap [overflow-wrap:anywhere]">{recommended}</code>
        {recommended !== command && <Button className="w-fit" size="xs" variant="outline" disabled={disabled}
          onClick={() => setCommand(recommended)}>Use suggested check</Button>}
      </div>}
      {!recommended && suggestion && !command && <button className="truncate rounded-sm text-left text-xs text-primary focus-ring hover:underline"
        onClick={() => setCommand(suggestion)}>Reuse check · {suggestion}</button>}
      {!worker.changed.length && <p className="text-xs text-muted-foreground">A comparison needs a change in this worktree.</p>}
      <PreviousChecks project={project} id={team.id} reuse={setCommand} />
      <ProblemNote problem={action.problem} />
    </>}
    {worker.comparisons?.map(record => <RecordView key={record.at + record.stamp} record={record} />)}
    {preview && <Review title="Run the same check on both versions?" confirm="Run both checks"
      consent={preview.suggested ? "I trust this agent-suggested command and the code in both versions." : undefined} cancel={() => setPreview(undefined)}
      description="Yoomi runs this local command twice in fresh Git worktrees. Each run has your permissions and a three-minute limit. Use a repeatable command that is safe to run twice. Output stays local."
      submit={async () => {
        await call("team_terminal", { ...params, command: preview.command, stamp: preview.diff.stamp, compare: true, approved: true })
        setCommand("")
        setPreview(undefined)
        refresh()
      }}>
      <code className="break-all">{team.root} · {team.head.slice(0, 8)}</code>
      <pre dir="ltr" className="rounded-lg bg-muted p-3 whitespace-pre-wrap">{preview.command}</pre>
      <p>Baseline uses the original commit. Candidate adds this patch. Check the output before drawing conclusions.</p>
      <pre tabIndex={0} className="max-h-60 overflow-auto rounded-lg bg-muted p-3 text-xs">{preview.diff.diff}</pre>
    </Review>}
  </section>
}
