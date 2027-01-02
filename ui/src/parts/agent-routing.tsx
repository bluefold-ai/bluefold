import { useEffect, useState, type ReactNode } from "react"
import { ChevronDown } from "lucide-react"
import { call, useAction, type Agent, type AgentTarget } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { matchesTarget, purposes, type ModelRule, type Policy, type Purpose, type Recommendation } from "@/lib/agent-routing"
import { ModelPicker, usual, type Choice } from "./agent-choice"
import { ProblemNote } from "./state"
import type { useAgentChoice } from "./agent-switcher"

const hint = "text-xs text-muted-foreground [overflow-wrap:anywhere]"
const empty: Policy = { automatic: false, routes: [], maxCostUsd: null }

function describe(agents: Agent[], target: AgentTarget) {
  const a = agents.find(row => matchesTarget(row, target))
  const model = target.model && (a?.modelNames?.[target.model] ?? target.model)
  return [a?.name ?? target.agent, a?.profile?.name, model || "Default model", !a && "Unavailable"].filter(Boolean).join(" · ")
}

function evidence(row: Recommendation["ranked"][number]) {
  return [
    row.specialist && "Task match", row.reasoning && "Adjustable reasoning",
    row.attempts > 0 && `${row.answered}/${row.attempts} replied`,
    row.rated > 0 && `${row.helpful}/${row.rated} helpful`,
    row.usedPercent !== null && `${row.usedPercent}% used`,
    row.costUsd !== null && `~$${row.costUsd} per request`,
  ].filter(Boolean).join(" · ") || "No matching evidence yet"
}

export function RoutingResult({ data, ready, apply, disabled }: {
  data: Recommendation; ready: Agent[]; apply: (target: AgentTarget) => void; disabled: boolean
}) {
  const [first, ...others] = data.ranked
  return <div className="grid min-w-0 gap-1.5">
    {first ? <>
      <span className={hint}>Suggested for {purposes[data.task].toLowerCase()}</span>
      <p className="font-medium [overflow-wrap:anywhere]">{describe(ready, first.target)}</p>
      <p className={hint}>{evidence(first)}</p>
      <Button type="button" size="xs" variant="outline" className="justify-self-start" disabled={disabled}
        onClick={() => apply(first.target)}>Use this selection</Button>
    </> : <p className={hint}>No eligible model. Choose an agent manually or update smart routing in Agents.</p>}
    {(others.length > 0 || data.skipped.length > 0) && <details className={hint}>
      <summary className="cursor-pointer">Compare options</summary>
      {others.map((row, i) => <p key={i} className="mt-2">{describe(ready, row.target)}<br />{evidence(row)}</p>)}
      {data.skipped.map((row, i) => <p key={i} className="mt-2">{describe(ready, row.target)} · {row.reason}</p>)}
    </details>}
  </div>
}

type Selection = ReturnType<typeof useAgentChoice>

function RuleEditor({ selection, add }: { selection: Selection; add: (rule: ModelRule) => void }) {
  const { ready, read, readings } = selection
  const [id, select] = useState("")
  const [choice, choose] = useState<Choice>(usual)
  const [tasks, setTasks] = useState<Purpose[]>([])
  const [price, setPrice] = useState("")
  const [vision, setVision] = useState(false)
  const agent = ready.find(a => a.id === id)
  const program = agent?.kind === "program" ? id : undefined
  const reading = readings[id]
  useEffect(() => { if (program) void read(program, "old") }, [program, read])

  return <div className="grid min-w-0 gap-3">
    <div className="grid min-w-0 gap-3 sm:grid-cols-3">
      <label className="grid min-w-0 gap-1">Agent
        <Select value={id} onValueChange={next => {
          select(next); choose({ model: ready.find(a => a.id === next)?.models?.[0] ?? null, effort: null }); setVision(false)
        }}>
          <SelectTrigger aria-label="Routing agent" className="w-full min-w-0"><SelectValue placeholder="Choose agent" /></SelectTrigger>
          <SelectContent>{ready.map(a => <SelectItem key={a.id} value={a.id}>{a.name}{a.profile && " · " + a.profile.name}</SelectItem>)}</SelectContent>
        </Select>
      </label>
      {agent && <>
        <div className="grid min-w-0 gap-1"><span>Model</span>
          {agent.models ? <Select value={choice.model ?? ""} onValueChange={model => choose({ model, effort: null })}>
            <SelectTrigger aria-label="Routing model" className="w-full min-w-0"><SelectValue /></SelectTrigger>
            <SelectContent>{agent.models.map(m => <SelectItem key={m} value={m}>{agent.modelNames?.[m] ?? m}</SelectItem>)}</SelectContent>
          </Select> : <ModelPicker asking={!!reading?.asking} complete={false} label="Routing model" agent={agent.name} choices={reading?.data ?? null}
            disabled={reading?.data?.takesModel === false} value={choice} onChange={choose} />}
        </div>
        <label className="grid min-w-0 gap-1">Est. USD per request
          <Input type="number" min="0" max="1000000" step="any" placeholder="Unknown" value={price} onChange={e => setPrice(e.target.value)} />
        </label>
      </>}
    </div>
    {agent && <>
      <fieldset className="flex flex-wrap gap-x-4 gap-y-2">
        <legend className="mb-2">Best for <span className={hint}>(optional)</span></legend>
        {(Object.keys(purposes) as Purpose[]).map(t => <label key={t} className="flex items-center gap-1.5">
          <input type="checkbox" checked={tasks.includes(t)} onChange={e => setTasks(e.target.checked ? [...tasks, t] : tasks.filter(v => v !== t))} />
          {purposes[t]}
        </label>)}
      </fieldset>
      {agent.kind === "server" && <label className="flex items-center gap-1.5">
        <input type="checkbox" checked={vision} onChange={e => setVision(e.target.checked)} />This model accepts images
      </label>}
      <Button type="button" size="sm" variant="outline" className="justify-self-start" disabled={price !== "" && !(+price >= 0 && +price <= 1000000)}
        onClick={() => {
          add({ target: { agent: id, account: agent.profile?.id ?? null, model: choice.model, effort: null },
            costUsd: price === "" ? null : Number(price), tasks, vision })
          select(""); choose(usual); setTasks([]); setPrice(""); setVision(false)
        }}>Add to routing list</Button>
      <ProblemNote problem={reading?.problem ?? null} />
    </>}
  </div>
}

export function RoutingSettings({ selection, evaluation }: { selection: Selection; evaluation: ReactNode }) {
  const { routing, ready } = selection
  const [draft, edit] = useState<Policy>()
  const [saved, setSaved] = useState(false)
  const action = useAction()
  const policy = draft ?? routing.data ?? empty
  const update = (routes: ModelRule[]) => edit({ ...policy, routes, automatic: !!routes.length && policy.automatic })
  return <details className="group grid min-w-0 text-xm">
    <summary className="flex w-fit cursor-pointer items-center gap-2 rounded-sm font-medium focus-ring">
      Smart routing <ChevronDown className="size-3.5 group-open:rotate-180" />
      <span className={hint}>{routing.data?.automatic ? "Auto" : "Suggestions only"}</span>
    </summary>
    <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
      <p className={hint}>Compare task success, speed and cost against each fixed model.</p>
      {evaluation}
    </div>
    <form className="mt-3 grid gap-4 rounded-(--radius-panel) border border-border p-4" onSubmit={event => {
      event.preventDefault()
      void action.run(async () => {
        await call("set_agent_routing", { routes: policy.routes, automatic: policy.automatic, max_cost_usd: policy.maxCostUsd })
        routing.reload()
        edit(undefined)
        setSaved(true)
      })
    }}>
      <p className={hint}>Open the agent picker in a task to compare available models. Add models here to describe their strengths and estimated cost. All ranking stays on this device.</p>
      <ProblemNote problem={routing.problem} />
      <fieldset disabled={action.going || !routing.data && !routing.problem} className="grid min-w-0 gap-4">
        {policy.routes.length > 0 && <ul className="divide-y divide-border">
          {policy.routes.map((rule, i) => <li key={i} className="flex items-center justify-between gap-2 py-2">
            <div className="min-w-0 [overflow-wrap:anywhere]">{describe(ready, rule.target)}
              <p className={hint}>{[...rule.tasks.map(t => purposes[t]), rule.vision && "Images",
                rule.costUsd === null ? "Cost unknown" : "~$" + rule.costUsd + " per request"].filter(Boolean).join(" · ")}</p>
            </div>
            <Button size="xs" type="button" variant="ghost" aria-label={"Remove " + describe(ready, rule.target) + " from routing"}
              onClick={() => update(policy.routes.filter(r => r !== rule))}>Remove</Button>
          </li>)}
        </ul>}
        <RuleEditor selection={selection} add={rule => update([...policy.routes.filter(r => r.target.agent !== rule.target.agent ||
          r.target.model !== rule.target.model || r.target.account !== rule.target.account), rule])} />
        <label className="flex flex-wrap items-center gap-2 border-t border-border pt-3">Max. estimated USD per request
          <Input className="w-32" type="number" step="any" min="0" max="1000000" placeholder="No limit" value={policy.maxCostUsd ?? ""}
            onChange={e => edit({ ...policy, maxCostUsd: e.target.value === "" ? null : Number(e.target.value) })} />
        </label>
        <p className={hint}>A limit excludes models with unknown costs. Estimates guide selection and do not cap actual charges.</p>
        <label className="flex items-center gap-2"><input type="checkbox" disabled={!policy.routes.length} checked={policy.automatic}
          onChange={e => edit({ ...policy, automatic: e.target.checked })} />Automatically select from this list for new tasks</label>
        <p className={hint}>Only listed accounts and models are eligible for Auto. Manual selections and existing chats take priority. You still approve requests as usual.</p>
        <div className="flex flex-wrap items-center gap-3">
          <Button size="sm" type="submit" disabled={!draft && !routing.problem} loading={action.going}>{routing.problem ? "Reset routing" : "Save routing"}</Button>
          {draft && <Button size="sm" type="button" variant="ghost" onClick={() => { edit(undefined); setSaved(false) }}>Cancel</Button>}
          {saved && !draft && <span role="status" className={hint}>Routing saved</span>}
          <ProblemNote problem={action.problem} />
        </div>
      </fieldset>
    </form>
  </details>
}
