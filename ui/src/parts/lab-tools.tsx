import { useState } from "react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { grid, studyTrials, type Study } from "@/lib/optuna"
import { EditExperiment } from "./code-launch"
import { Load } from "./diagnostic-reports"
import { ProblemNote } from "./state"

type Proposal = { setting: number; method: string }
function TrialTable({ study }: { study: Study }) {
  const { trials, parameter } = study
  const act = useAction()
  const [direction, setDirection] = useState("")
  const [settings, setSettings] = useState([...new Set(trials.map(t => t.setting))].join(", ") + ", ")
  const [proposal, propose] = useState<Proposal>()
  const complete = trials.filter(t => t.score != null)
  const choices = grid(settings, trials)
  const remaining = choices?.filter(n => !trials.some(t => t.setting === n))
  const best = direction && complete.length ? complete.reduce((a, b) =>
    (direction === "maximize" ? b.score! > a.score! : b.score! < a.score!) ? b : a) : null
  function clear() { propose(undefined); act.clear() }
  return <div className="grid min-w-0 gap-3 text-xs">
    <div className="flex flex-wrap items-center gap-3">
      <select className="rounded-md border bg-background px-2 py-1.5 focus-ring" aria-label="Objective direction" value={direction} disabled={act.going}
        onChange={e => { clear(); setDirection(e.target.value) }}>
        <option value="">Choose objective</option><option value="minimize">Minimize</option><option value="maximize">Maximize</option>
      </select>
      <span>{complete.length} of {trials.length} complete</span>
      {best && <span className="font-medium">Best recorded · Trial {best.number} · {best.score}</span>}
    </div>
    <div className="max-h-60 overflow-auto">
      <table aria-label="Optuna trials" className="w-full text-right tabular-nums [&_td]:py-1.5 [&_td]:pr-3 [&_th]:pr-3">
        <thead className="sticky top-0 bg-background"><tr><th className="text-left">Trial</th><th className="max-w-52 [overflow-wrap:anywhere]">{parameter}</th><th>Objective</th><th>State</th></tr></thead>
        <tbody>{trials.map(t => <tr key={t.number} className="border-t data-[best=true]:bg-selection-tint" data-best={t === best}>
          <td className="text-left">{t.number}</td><td>{t.setting}</td><td>{t.score ?? "—"}</td><td>{t.state}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <label className="grid min-w-0 gap-1.5 font-medium">Allowed settings
      <Input size="sm" autoComplete="off" disabled={act.going} value={settings} maxLength={8192}
        onChange={e => { clear(); setSettings(e.target.value) }} />
    </label>
    <p className="text-muted-foreground">Include previous values and at least one new choice. Use 2–256 distinct numbers separated by commas. Only completed trials inform the sampler. All recorded values stay reserved.</p>
    <div className="flex flex-wrap items-center gap-2">
      <Button size="sm" variant="outline" disabled={act.going || !best || !remaining?.length} loading={act.going} onClick={() => {
        if (!choices) return
        clear()
        void act.run(async () => propose(await call<Proposal>("suggest_trial", {
          trials: trials.map(({ setting, state, score }) => ({ setting, state, score })), choices, direction,
        })))
      }}>Suggest next trial</Button>
      {proposal && <><span role="status">Try {proposal.setting} · {proposal.method}</span>
        <EditExperiment label="Plan trial in Code" experiment={{ workspace: "training", name: "Optuna trial",
          instruction: "Identify the single parameter to vary with me before editing. Suggested numeric value " + proposal.setting +
            " to " + direction + " the objective. Keep the data, seed, hardware and step budget fixed. Check quality on held-out practice cases and record the score." }} /></>}
    </div>
    <p className="text-muted-foreground">The local backend needs yoomi[search]. It receives numeric settings, states, scores and direction. Suggestions use a new in-memory categorical study. No training starts and the original study stays unchanged.</p>
    <ProblemNote problem={act.problem} />
  </div>
}

export function OptunaTrials({ initial }: { initial?: Study }) {
  const [study, setStudy] = useState(initial)
  return <section aria-label="Optuna" className="grid min-w-0 gap-3">
    <SectionHeader title="Optuna trials" description="Review one numeric parameter and one objective. Use comparable trials from a single study."
      actions={study && <Button size="sm" variant="ghost" onClick={() => setStudy(undefined)}>Clear trials</Button>} />
    <Load title="Optuna trials JSON" parse={studyTrials} change={setStudy} accept=".json" />
    <p className="text-xs text-muted-foreground">Export with <code>optuna trials --storage … --study-name … --format json</code>. Keep nested parameters. Up to 8 MiB.</p>
    {study && <TrialTable study={study} />}
  </section>
}

export function McpSetup({ project }: { project: string | null }) {
  const [folder, setFolder] = useState(project ?? "")
  const path = folder.trim()
  const config = JSON.stringify({ mcpServers: { yoomi: { command: "python", args: ["-I", "-m", "yoomi.mcp_server", "--project", path] } } }, null, 2)
  return <section aria-label="MCP setup" className="grid min-w-0 gap-4 text-xm">
    <SectionHeader title="Read-only MCP server" description="Give an external assistant access to numeric summaries for one project over stdio. Yoomi does not change client settings or start a server here." />
    <p>Agent team uses these tools locally by default. Only external assistants need this setup.</p>
    <ol className="grid list-decimal gap-1 pl-5 text-muted-foreground">
      <li>Install yoomi[mcp] in an isolated Python environment.</li>
      <li>Choose a project. Review what your assistant will be able to read.</li>
      <li>Use the configuration in a trusted MCP client. Set command to that environment’s Python executable.</li>
    </ol>
    <div className="grid gap-1 text-xs">
      <p><code>experiment_summary</code> · Counts by workspace and up to 50 benchmark references with status. Archived records are excluded.</p>
      <p><code>compare_benchmark</code> · Paired outcomes and available numeric measurements for a completed benchmark.</p>
      <p><code>agent_regressions</code> · Passes, fixes and regressions from a current prompt comparison.</p>
      <p><code>training_practice</code> · Practice scores and regressions from a current training review.</p>
    </div>
    <label className="grid gap-1.5 font-medium">Project folder
      <Input value={folder} autoComplete="off" spellCheck={false} placeholder="Absolute project path" onChange={e => setFolder(e.target.value)} />
    </label>
    {/^([a-z]:[\\/]|\/).+/i.test(path) && <div className="relative grid min-w-0">
      <pre aria-label="MCP configuration" className="max-h-96 overflow-auto rounded-lg bg-muted p-3 pr-10 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{config}</pre>
      <CopyButton className="absolute top-1 right-1" value={config} label="Copy MCP configuration" />
    </div>}
    <p className="text-xs text-muted-foreground">Your MCP client can send results to its model provider. Keep this configuration private. It contains the project path.</p>
  </section>
}
