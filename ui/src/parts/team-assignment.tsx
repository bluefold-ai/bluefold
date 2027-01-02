import { useCallback, useEffect, useId, useRef, useState } from "react"
import { ChevronDown, ChevronRight, Trash2 } from "lucide-react"
import { Popover } from "radix-ui"
import { call, type AgentAccountsState } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { menuPanel } from "@/components/ui/menu-styles"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Textarea } from "@/components/ui/textarea"
import type { WorkerSpec } from "@/lib/team"
import { cn } from "@/lib/utils"
import { effortNames } from "@/lib/words"
import { at } from "@/route"
import { ModelList, modelOf, type ModelCatalog } from "./agent-choice"
import { provider, selectStyle, ToolChoice } from "./team-common"

type Agent = WorkerSpec["agent"]
type Catalog = { data?: ModelCatalog | null; asking?: boolean; failed?: boolean }

// Share listings across the plan, never across accounts. Planning only reads the local cache.
export function useTeamModels() {
  const [catalogs, setCatalogs] = useState<Record<string, Catalog>>({})
  const requests = useRef(new Map<string, "cache" | "refresh" | "ready">())
  const read = useCallback((agent: Agent, account: string, refresh = false) => {
    const key = agent + "/" + account
    const previous = requests.current.get(key)
    if (previous && (!refresh || previous === "refresh")) return
    const kind = refresh ? "refresh" : "cache"
    requests.current.set(key, kind)
    function put(change: Catalog) {
      if (requests.current.get(key) !== kind) return
      setCatalogs(all => ({ ...all, [key]: { ...all[key], ...change } }))
    }
    if (refresh) put({ asking: true, failed: false })
    void call<ModelCatalog | null>("team_models", { agent, account, refresh }).then(
      data => put({ data, asking: false }),
      () => put({ asking: false, failed: refresh }),
    ).finally(() => {
      if (requests.current.get(key) === kind) requests.current.set(key, "ready")
    })
  }, [])
  return { catalogs, read }
}

type Props = {
  worker: WorkerSpec; index: number; accounts: Record<Agent, AgentAccountsState | undefined>
  models: ReturnType<typeof useTeamModels>; update: (patch: Partial<WorkerSpec>) => void
}

function AgentModel({ worker, index, accounts, models, update }: Props) {
  const [browsing, setBrowsing] = useState<Agent>()
  const agent = browsing ?? worker.agent
  const same = agent === worker.agent
  const account = same ? worker.account : accounts[agent]?.active ?? "default"
  const profile = accounts[agent]?.accounts.find(p => p.id === account)
  const current = models.catalogs[worker.agent + "/" + worker.account]?.data
  const { data, asking, failed } = models.catalogs[agent + "/" + account] ?? {}
  const name = modelOf(worker, current?.models ?? [])?.name ?? worker.model ?? current?.usual ?? "Default"
  const { read } = models
  const listing = failed && !data?.models.length
    ? { models: [], usual: null, modelsNote: "Model list unavailable. Use the default or enter a model ID." } : data
  useEffect(() => { read(worker.agent, worker.account) }, [read, worker.agent, worker.account])
  useEffect(() => { if (browsing) read(browsing, account, true) }, [read, browsing, account])
  return <Popover.Root modal open={!!browsing} onOpenChange={open => setBrowsing(open ? worker.agent : undefined)}>
    <Popover.Trigger asChild>
      <Button variant="ghost" aria-label={"Agent and model " + index} aria-description={provider[worker.agent] + " · " + name}
        title={provider[worker.agent] + " · " + (worker.model ?? "Default model")}
        className="h-auto min-h-control-md max-w-full min-w-0 justify-start border border-border bg-field-surface py-1 font-normal @lg:w-full">
        <span className="shrink-0">{provider[worker.agent]}</span>
        <span className="line-clamp-2 min-w-0 text-left whitespace-normal text-muted-foreground [overflow-wrap:anywhere]">{name}</span><ChevronDown className="ml-auto size-3.5 text-muted-foreground"/>
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content aria-label="Choose agent and model" align="end" sideOffset={5} collisionPadding={8}
        onOpenAutoFocus={e => {
          e.preventDefault()
          const panel = e.target as HTMLElement
          panel.querySelector("input")?.focus()
        }}
        className={cn(menuPanel, "flex max-h-[min(26rem,var(--radix-popover-content-available-height))] w-80 max-w-[calc(100vw-1rem)] flex-col overflow-hidden p-0")}>
        <div className="grid shrink-0 gap-1.5 px-2 pt-2">
          <SegmentedControl aria-label="Agent" className="w-full" value={agent} onValueChange={next => setBrowsing(next as Agent)}>
            <SegmentedControlItem className="flex-1" value="codex">Codex</SegmentedControlItem>
            <SegmentedControlItem className="flex-1" value="claude">Claude Code</SegmentedControlItem>
          </SegmentedControl>
          {account !== "default" && <span className="truncate px-1 text-xs text-muted-foreground">{profile?.name ?? account}</span>}
        </div>
        <ModelList key={agent + "/" + account} agent={provider[agent]} choices={listing ?? null} asking={!!asking}
          complete={false} value={same ? worker : null} onPick={choice => {
            if (!same || worker.model !== choice.model) update({ agent, account, ...choice })
            setBrowsing(undefined)
          }}/>
        {failed && !!data?.models.length && <p role="status" className="px-3 pb-2 text-xs text-muted-foreground">Showing saved models.</p>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

export function Assignment({ open, toggle, remove, reviewer, onReviewerChange, review, ...props }: Props & {
  reviewer: boolean; onReviewerChange?: (reviewer: boolean) => void
  review?: { blind: boolean; first: number[]; workers: WorkerSpec[]; selected: number[]; change: (next: number[]) => void }
  open: boolean; toggle: () => void; remove?: () => void
}) {
  const { worker, index, accounts, models, update } = props
  const fields = useId()
  const profiles = accounts[worker.agent]?.accounts ?? []
  const profile = profiles.find(p => p.id === worker.account)
  const model = modelOf(worker, models.catalogs[worker.agent + "/" + worker.account]?.data?.models ?? [])
  const levels = model ? model.efforts.map(e => e.level)
    : worker.agent === "codex" ? ["minimal", "low", "medium", "high", "xhigh"] : ["low", "medium", "high", "max"]
  const details = [worker.account !== "default" && (profile?.name ?? worker.account), profile?.signedIn === false && "Signed out",
    worker.effort && (effortNames[worker.effort] ?? worker.effort) + " effort"].filter(Boolean).join(" · ")
  const summary = worker.instruction.trim().split(/(?<=[.!?])\s+|\n/, 1)[0]
  return <section aria-label={"Task " + index} className="min-w-0 border-t">
    <div className="grid min-w-0 items-center gap-x-4 gap-y-2 py-3 @lg:grid-cols-[minmax(0,1fr)_15rem]">
      <button type="button" aria-label={"Edit task " + index + " · " + worker.role} aria-description={worker.edit ? "Can edit" : "Read only"} aria-expanded={open} aria-controls={open ? fields : undefined} onClick={toggle}
        className="group flex min-w-0 items-start gap-2 rounded-sm text-left focus-ring">
        <ChevronRight className={cn("mt-0.5 size-4 shrink-0 text-muted-foreground group-hover:text-foreground", open && "rotate-90")}/>
        <span className="grid min-w-0 gap-1">
          <span className="flex min-w-0 flex-wrap items-baseline gap-x-2">
            <span className="font-medium [overflow-wrap:anywhere] group-hover:text-action-ink">
              {onReviewerChange && <span className="text-muted-foreground">#{index} </span>}{worker.role.trim() || "Name this role"}
            </span>
            <span className="text-xs text-muted-foreground">{worker.edit ? "Can edit" : "Read only"}{worker.tools && " · Tools on"}
              {review && " · Reviews " + review.selected.map(i => "#" + (i + 1)).join(", ")}</span>
          </span>
          {!open && <span className="line-clamp-2 text-xm text-muted-foreground [overflow-wrap:anywhere]">{summary || "Add instructions"}</span>}
        </span>
      </button>
      <div className="grid min-w-0 justify-items-start gap-1 pl-6 @lg:justify-items-start @lg:pl-0">
        <AgentModel {...props}/>
        {!!details && <span className={cn("max-w-full truncate text-xs", profile?.signedIn === false ? "text-warning" : "text-muted-foreground")}>{details}</span>}
      </div>
    </div>
    {open && <div id={fields} className="grid min-w-0 gap-3 pb-4 @lg:pl-6">
      <label className="grid min-w-0 gap-1 text-xs text-muted-foreground">Role
        <Input aria-label={"Role " + index} placeholder="Role" size="sm" value={worker.role} maxLength={60}
          onChange={e => update({ role: e.target.value })}/>
      </label>
      <label className="grid min-w-0 gap-1 text-xs text-muted-foreground">Instructions
        <Textarea aria-label={"Instructions " + index} placeholder="What should this agent do?" maxLength={2000} value={worker.instruction}
          className="max-h-40 min-h-18 resize-y md:text-xm" onChange={e => update({ instruction: e.target.value })}/>
      </label>
      <div className="grid min-w-0 gap-3 @sm:grid-cols-2">
        <div className="grid min-w-0 gap-1">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <label htmlFor={fields + "-account"}>Account</label>
            <a className="text-action-ink hover:underline focus-ring" href={at("agents")}>Manage accounts</a>
          </div>
          <select id={fields + "-account"} className={selectStyle} aria-label={"Account " + index} value={worker.account}
            onChange={e => update({ account: e.target.value, model: null, effort: null })}>
            {!profile && <option value={worker.account}>{worker.account === "default" ? "Default account" : worker.account}</option>}
            {profiles.map(p => <option key={p.id} value={p.id}>{p.id === "default" ? "Default account" : p.name}{p.signedIn === false ? " · Signed out" : ""}</option>)}
          </select>
        </div>
        {(!!levels.length || worker.effort) && <label className="grid min-w-0 gap-1 text-xs text-muted-foreground">Reasoning effort
          <select className={selectStyle} aria-label={"Effort " + index} value={worker.effort ?? ""} onChange={e => update({ effort: e.target.value || null })}>
            <option value="">Default{model?.effort && " (" + effortNames[model.effort] + ")"}</option>
            {worker.effort && !levels.includes(worker.effort) && <option value={worker.effort}>{worker.effort}</option>}
            {levels.map(level => <option value={level} key={level}>{effortNames[level] ?? level}</option>)}
          </select>
        </label>}
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs">
        <label className="flex items-center gap-1.5 has-disabled:text-muted-foreground" title={review?.blind ? "Blind reviewers are read-only." : undefined}>
          <input type="checkbox" aria-label={"Allow edits " + index} checked={worker.edit} disabled={review?.blind}
          onChange={e => update({ edit: e.target.checked })}/>Allow edits</label>
        <ToolChoice enabled={!!worker.tools} edit={worker.edit} change={tools => update({ tools })} label={"Use tools " + index}/>
        {worker.tools && <label className="flex items-center gap-1.5 text-muted-foreground">Calls per turn
          <select className={cn(selectStyle, "w-auto")} aria-label={"Tool budget " + index} value={worker.budget ?? 4}
            onChange={e => update({ budget: Number(e.target.value) })}>
            {[1, 2, 4, 8, 12].map(n => <option key={n} value={n}>{n}</option>)}
          </select></label>}
        {onReviewerChange && <label className="flex items-center gap-1.5"><input type="checkbox" aria-label={"Review after teammates " + index}
          checked={reviewer} onChange={e => onReviewerChange(e.target.checked)}/>Review after teammates</label>}
        {remove && <Button size="xs" variant="ghost" className="ml-auto text-muted-foreground hover:text-destructive" aria-label={"Remove task " + index} onClick={remove}><Trash2/>Remove</Button>}
      </div>
      {review && review.first.length > 1 && <fieldset className="flex flex-wrap gap-x-4 gap-y-2 text-xs">
        <legend className="mb-1.5 text-muted-foreground">Review work from</legend>
        {review.first.map(i => {
          const checked = review.selected.includes(i)
          return <label key={i} className="flex min-w-0 items-center gap-1.5">
            <input type="checkbox" checked={checked} disabled={checked && review.selected.length === 1}
              onChange={e => review.change(e.target.checked ? [...review.selected, i] : review.selected.filter(j => j !== i))}/>
            <span className="truncate">#{i + 1} {review.workers[i].role}</span>
          </label>
        })}
      </fieldset>}
    </div>}
  </section>
}
