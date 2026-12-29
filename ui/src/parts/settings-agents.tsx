import { useEffect, useId, useRef } from "react"
import { ChevronRight, RefreshCw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { EffortPicker, modelOf, ModelPicker, UsageLine } from "@/parts/agent-choice"
import { AccountPicker, profileName, unconfirmed, useAgentChoice } from "@/parts/agent-switcher"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import { go } from "@/route"

const row = "grid min-w-0 items-center gap-2 py-3 @min-[22rem]:grid-cols-[minmax(0,1fr)_55%]"
const label = "text-xm font-medium"
const hint = "text-xs leading-4 text-muted-foreground [overflow-wrap:anywhere]"

export function AgentSettings({ close }: { close: () => void }) {
  const windows = useNativeWindows()
  const id = useId()
  const { agents, ready, selected, preference, choice, reading, stale, title, names, busy, looking, error, read, discover, choose } = useAgentChoice(true)
  const model = modelOf(choice, reading.data?.models ?? [])
  const program = selected?.kind === "program" ? selected.id : null
  // Load a saved selection on entry. Choosing a new program already asks it for models.
  const consulted = useRef<string | null>(null)
  useEffect(() => {
    if (program && program !== consulted.current) {
      consulted.current = program
      void read(program, "old")
    }
  }, [program, read])

  if (windows) return <p className={hint}>Choose <strong>Loopomi → Restart with WSL 2</strong> to use agents. Sign in to your agent inside the Linux distribution.</p>

  function select(value: string) {
    if (value === "none") return choose(null)
    const next = ready.find(a => "agent:" + a.id === value)
    if (next) {
      consulted.current = next.id
      choose(next)
    }
  }

  return <div className="@container min-w-0 divide-y divide-border">
    <div className="grid gap-1 pb-3">
      <div className={row} data-setting="Default agent">
        <label className={label} htmlFor={id}>Default agent</label>
        <Select value={preference === undefined ? "" : preference ? "agent:" + preference.agent : "none"} disabled={busy} onValueChange={select}>
          <SelectTrigger id={id} aria-label="Default agent" className="min-w-0">
            <SelectValue placeholder={busy ? "Loading…" : "Choose an agent"}><span className="truncate">{preference ? title : "No agent"}</span></SelectValue>
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="none">No agent</SelectItem>
            {ready.map(a => <SelectItem key={a.id} value={"agent:" + a.id}>
              <span className="max-w-[min(16rem,60vw)] truncate">{a.name}</span>
              {a.offline && <span className="text-xs text-muted-foreground">Local</span>}
            </SelectItem>)}
          </SelectContent>
        </Select>
      </div>
      <p className={hint}>New tasks start with this choice. You can switch for one task without changing this default.</p>
      {looking ? <p role="status" className={hint}>Checking availability…</p>
        : agents?.some(a => a.id === preference?.agent && unconfirmed(a)) ? <p role="status" className={hint}>Could not confirm the {title} sign-in. Refresh to check again.</p>
        : stale ? <p role="status" className={hint}>{title}{names.model && " · " + names.model} is unavailable. Refresh or choose another agent or model.</p>
        : agents && !ready.length && <p className={hint}>Sign in to an agent or start a model server, then refresh.</p>}
      <ProblemNote problem={error} />
    </div>
    {selected && profileName(selected) && <div className={row}>
      <span className={label}>Active account</span>
      <AccountPicker agent={selected} disabled={busy} />
    </div>}
    {selected && reading.data?.takesModel !== false && <>
      <div className={row} data-setting="Model">
        <label className={label} htmlFor={id + "-model"}>Model</label>
        <ModelPicker id={id + "-model"} label="Model" agent={selected.name} choices={reading.data} asking={reading.asking}
          complete={selected.kind === "server"} disabled={busy} value={choice} onChange={next => choose(selected, next)} />
      </div>
      {!!model?.efforts.length && <div className={row} data-setting="Reasoning effort">
        <label className={label} htmlFor={id + "-effort"}>Reasoning effort</label>
        <EffortPicker id={id + "-effort"} label="Reasoning effort" model={model} value={choice.effort}
          disabled={busy} onChange={effort => choose(selected, { ...choice, effort })} />
      </div>}
    </>}
    {program && <div className="grid gap-2 py-3 empty:hidden">
      <UsageLine agent={title} choices={reading.data} model={preference?.model ?? null} />
      {reading.asking ? <p role="status" className={hint}>Checking models and usage…</p>
        : reading.problem ? <p role="alert" className={hint}>{reading.problem.message}</p>
        : reading.data?.takesModel === false && <p className={hint}>This command chooses its own model.</p>}
    </div>}
    <div className="grid gap-2 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Button type="button" size="sm" variant="outline" disabled={busy || reading.asking} onClick={() => {
          discover(true)
          if (program) void read(program, "all")
        }}><RefreshCw aria-hidden="true" />Refresh agents</Button>
        <div data-setting="Manage agents"><Button type="button" size="sm" variant="ghost" onClick={() => { close(); go("agents") }}>Manage agents…<ChevronRight aria-hidden="true" /></Button></div>
      </div>
    </div>
  </div>
}
