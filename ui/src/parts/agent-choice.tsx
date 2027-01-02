import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react"
import { Check, ChevronDown, ChevronRight, ExternalLink, RotateCw, Search, TriangleAlert } from "lucide-react"
import { Popover } from "radix-ui"
import type { AgentModel, Choices, Problem } from "@/api"
import { Button } from "@/components/ui/button"
import { menuPanel, menuRow } from "@/components/ui/menu-styles"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { selectTrigger, selectTriggerSizes } from "@/components/ui/select-styles"
import { Spinner } from "@/components/ui/spinner"
import { cn } from "@/lib/utils"
import { completeOnTab } from "@/lib/completion"
import { ago, effortNames, moment, until } from "@/lib/words"

/** `model` is the id of a row in the list, or what the person typed. Null is what the agent uses by itself. */
export type Choice = { model: string | null; effort: string | null }
export const usual: Choice = { model: null, effort: null }

/** What an agent said, and whether its program is being asked right now. */
export type Reading = { data: Choices | null; asking: boolean; problem: Problem | null }
export const unread: Reading = { data: null, asking: false, problem: null }

const NEARLY = 80, FULL = 99.5, HOUR = 60 * 60_000

/** The time, again every half minute, for words such as “2 min ago”. */
export function useNow() {
  const [now, setNow] = useState(Date.now)
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 30_000); return () => clearInterval(timer) }, [])
  return now
}

export const modelOf = (choice: Choice, models: AgentModel[]) => models.find(m => choice.model === null ? m.default : m.id === choice.model)

/** What goes to the agent: some have an id of its own for each effort. */
export function sent(choice: Choice, models: AgentModel[]): Choice {
  const own = modelOf(choice, models)?.efforts.find(e => e.level === choice.effort)?.model
  return own ? { model: own, effort: null } : choice
}

/** The other way round, for what was chosen earlier. */
export function chosen(earlier: Choice, models: AgentModel[]): Choice {
  for (const m of models) for (const e of m.efforts) if (e.model && e.model === earlier.model) return { model: m.id, effort: e.level }
  return earlier
}

/** The name of a model for people, and how hard it thinks. */
export function named(choice: Choice, models: AgentModel[] = []) {
  const { model, effort } = chosen(choice, models)
  return { model: model === null ? null : models.find(m => m.id === model)?.name ?? model, effort: effort && `${(effortNames[effort] ?? effort).toLowerCase()} effort` }
}

/** The limits of a plan as they are now. After one has started again, its number is not known until the agent is asked. `counts` is false when it is for other models only. */
export function limits(choices: Choices | null, model: string | null, now: number) {
  const using = model ?? modelOf(usual, choices?.models ?? [])?.id
  return (choices?.usage?.windows ?? []).map(w => {
    const again = w.resetsAt !== null && Date.parse(w.resetsAt) <= now
    const used = again ? 0 : w.usedPercent
    return { ...w, again, used, counts: !w.models || !!using && w.models.some(id => id.includes(using)), tone: used >= FULL ? "full" as const : used >= NEARLY ? "near" as const : null }
  })
}

/** The limit that is closest, for one number next to a name. Until a limit starts again it only grows, so an old number is still a warning, but not good news. */
export function closest(choices: Choices | null, model: string | null, now: number) {
  const first = limits(choices, model, now).filter(l => l.counts && !l.again).sort((a, b) => b.used - a.used)[0]
  return first && (first.tone || now - Date.parse(choices!.usageAt!) < HOUR) ? first : null
}

const tones = { full: "text-destructive", near: "text-warning" }
const bars = { full: "[&>*]:bg-destructive", near: "[&>*]:bg-warning" }

export function Percent({ limit, className }: { limit: { name: string; used: number; tone: "full" | "near" | null }; className?: string }) {
  return <span title={`${limit.name}: ${Math.round(limit.used)}% used`} className={cn("shrink-0 text-xs tabular-nums", limit.tone ? tones[limit.tone] : "text-muted-foreground", className)}>{Math.round(limit.used)}%</span>
}

type Row = { key: string; model?: AgentModel; pick?: string | null; name: string; detail?: string | null }

/**
 * One model out of many: type to find it, or type an id that is not in the list. A server on this computer has a list that is
 * complete, so there is no default and nothing to type. Modal, because a list inside a dialog cannot be scrolled otherwise.
 */
export function ModelPicker({ id, label, agent, choices, asking, complete, value, disabled, size = "default", onChange }: {
  id?: string; label: string; agent: string; choices: Choices | null; asking: boolean; complete: boolean; value: Choice; disabled?: boolean; size?: keyof typeof selectTriggerSizes; onChange: (choice: Choice) => void
}) {
  const [open, setOpen] = useState(false)
  const current = choices?.models.find(m => m.id === value.model)
  return (
    <Popover.Root modal open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild>
        <button id={id} type="button" role="combobox" aria-haspopup="listbox" aria-label={label} disabled={disabled} title={current?.id ?? value.model ?? undefined} className={cn(selectTrigger, selectTriggerSizes[size], "max-w-full min-w-0")}>
          <span className="flex min-w-0 items-baseline gap-2"><span className={value.model === null ? "shrink-0" : "truncate"}>{value.model === null ? size === "sm" ? "Default model" : "Default" : current?.name ?? value.model}</span>{value.model === null && choices?.usual && <span className="truncate text-xs font-normal text-muted-foreground">{choices.usual}</span>}</span>
          {asking && !choices?.models.length ? <Spinner /> : <ChevronDown aria-hidden="true" />}
        </button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="start" sideOffset={4} collisionPadding={8} aria-label={`Models of ${agent}`} className={cn(menuPanel, "flex max-h-[min(24rem,var(--radix-popover-content-available-height))] w-[max(var(--radix-popover-trigger-width),21rem)] max-w-[calc(100vw-1rem)] origin-(--radix-popover-content-transform-origin) flex-col overflow-hidden p-0")}>
          <ModelList agent={agent} choices={choices} asking={asking} complete={complete} value={value} onPick={next => {
            if (next.model !== value.model) onChange(next)
            setOpen(false)
          }}/>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

export type ModelCatalog = Pick<Choices, "models" | "usual" | "modelsNote">

/** A null value means the user is browsing a different provider without changing their selection. */
export function ModelList({ agent, choices, asking, complete, value, onPick }: {
  agent: string; choices: ModelCatalog | null; asking: boolean; complete: boolean
  value: Choice | null; onPick: (choice: Choice) => void
}) {
  const [text, setText] = useState(""), [older, setOlder] = useState(false)
  const list = useId(), box = useRef<HTMLDivElement>(null)
  const models = choices?.models ?? []
  const words = text.toLowerCase().split(/\s+/).filter(Boolean)
  const found = models.filter(m => words.every(w => `${m.name} ${m.id}`.toLowerCase().includes(w)))
  const hidden = words.length || older ? [] : found.filter(m => m.older && m.id !== value?.model)
  const typed = text.trim()
  const rows: Row[] = [
    ...(words.length || complete ? [] : [{ key: "usual", pick: null, name: "Default", detail: choices?.usual ?? `What ${agent} uses by itself` }]),
    ...found.filter(m => !hidden.includes(m)).map(m => ({ key: m.id, model: m, pick: m.id, name: m.name, detail: m.note })),
    ...(hidden.length ? [{ key: "older", name: `More models (${hidden.length})` }] : []),
    ...(!complete && typed && !/\s/.test(typed) && !models.some(m => m.id === typed) ? [{ key: "typed", pick: typed, name: `Use “${typed}”`, detail: "By its id" }] : []),
  ]
  const [at, setAt] = useState(() => Math.max(0, rows.findIndex(r => r.pick === value?.model)))
  const now = Math.min(at, rows.length - 1)

  function take(row?: Row) {
    if (!row) return
    if (row.pick === undefined) return setOlder(true)
    const levels = row.model?.efforts ?? []
    const keep = value && levels.some(e => e.level === value.effort)
    onPick({ model: row.pick, effort: keep ? value.effort : levels.some(e => e.model) ? row.model!.effort : null })
  }
  function key(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing || !rows.length) return
    if (event.key === "Tab") return completeOnTab(event, rows[now]?.model?.id)
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key]
    if (step) setAt((now + step + rows.length) % rows.length)
    else if (event.key === "Enter") take(rows[now])
    else return
    event.preventDefault()
  }
  useEffect(() => { box.current?.querySelector("[data-highlighted]")?.scrollIntoView({ block: "nearest" }) }, [now])
  return <>
    <label className="flex h-9 shrink-0 items-center gap-2 border-b border-border px-3">
      <Search aria-hidden="true" className="size-4 shrink-0 text-muted-foreground" />
      <input role="combobox" aria-expanded="true" aria-controls={list} aria-activedescendant={rows.length ? `${list}-${now}` : undefined} aria-label={`Find a model of ${agent}`} autoComplete="off" spellCheck={false}
        value={text} maxLength={256} onChange={e => { setText(e.target.value); setAt(0) }} onKeyDown={key} placeholder={complete ? "Find a model" : models.length ? "Find a model, or type an ID" : "Type the ID of a model"} className="h-full min-w-0 flex-1 bg-transparent text-base outline-hidden placeholder:text-muted-foreground md:text-xm" />
    </label>
    <div ref={box} id={list} role="listbox" aria-label="Models" className="min-h-0 overflow-y-auto overscroll-contain p-1.25">
      {rows.map((row, i) => (
        <div key={row.key} id={`${list}-${i}`} role="option" data-slot="model-row" aria-selected={row.pick !== undefined && row.pick === value?.model} data-highlighted={i === now ? "" : undefined} title={row.model?.id}
          onMouseMove={() => { if (i !== now) setAt(i) }} onMouseDown={e => e.preventDefault()} onClick={() => take(row)} className={menuRow}>
          <span className="max-w-full truncate">{row.name}</span>
          {row.detail && <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">{row.detail}</span>}
          {i === now && typed && row.model && text !== row.model.id && <kbd aria-hidden className="ml-auto rounded border px-1 text-xs">Tab</kbd>}
          {row.pick === undefined ? <ChevronRight aria-hidden="true" className="ml-auto text-muted-foreground" /> : row.pick === value?.model && <Check aria-hidden="true" className="ml-auto" />}
        </div>
      ))}
      {models.length > 0 && !rows.length && <p role="status" className="px-3 py-2 text-xs text-muted-foreground">No model with these words</p>}
      {!models.length && <p role="status" className="px-3 py-2 text-xs text-pretty text-muted-foreground">{asking ? "Checking models…" : choices?.modelsNote ?? `${agent} did not list its models`}</p>}
    </div>
  </>
}

/** How hard the model thinks. Only there when the model can choose. */
export function EffortPicker({ id, label, model, value, disabled, size = "default", onChange }: {
  id?: string; label: string; model: AgentModel | undefined; value: string | null; disabled?: boolean; size?: keyof typeof selectTriggerSizes; onChange: (effort: string | null) => void
}) {
  if (!model?.efforts.length) return null
  const own = model.efforts.some(e => e.model)
  const word = (level: string) => effortNames[level] ?? level
  return (
    <Select disabled={disabled} value={value ?? "usual"} onValueChange={v => onChange(v === "usual" ? null : v)}>
      <SelectTrigger id={id} size={size} aria-label={label} className={size === "sm" ? "max-w-full" : "w-full"}><SelectValue>{size === "sm" ? `${value ? word(value) : "Default"} effort` : undefined}</SelectValue></SelectTrigger>
      <SelectContent>
        {(!own || value === null) && <SelectItem value="usual">Default{model.effort && ` (${word(model.effort)})`}</SelectItem>}
        {model.efforts.map(e => <SelectItem key={e.level} value={e.level}>{word(e.level)}</SelectItem>)}
      </SelectContent>
    </Select>
  )
}

/** One sentence about the limits that are nearly or quite reached. */
function Warning({ agent, choices, model, now, className }: { agent: string; choices: Choices | null; model: string | null; now: number; className?: string }) {
  const near = limits(choices, model, now).filter(l => l.counts && l.tone), full = near.filter(l => l.tone === "full")
  const last = full.map(l => l.resetsAt).filter(at => at !== null).sort().at(-1)
  if (!near.length) return null
  return <p role="status" className={cn("flex max-w-[72ch] items-start gap-1.5 text-xs text-pretty text-warning", className)}><TriangleAlert aria-hidden="true" className="mt-px size-3.5 shrink-0" />{full.length ? `Limit reached. ${agent} will probably refuse requests${last ? ` until ${moment(last)}` : " for now"}.` : `Close to a limit. ${agent} may refuse requests soon.`}</p>
}

/** The limits that count for the chosen model in one line, for a form. */
export function UsageLine({ agent, choices, model }: { agent: string; choices: Choices | null; model: string | null }) {
  const now = useNow()
  const known = limits(choices, model, now).filter(l => l.counts && !l.again)
  if (!choices?.usage || !known.length) return null
  return <>
    <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-xs text-muted-foreground" title={`Updated ${ago(choices.usageAt!, now)}`}>
      <span>{choices.usage.plan ? `${choices.usage.plan} plan` : "Your plan"}</span>
      {known.map(l => <span key={l.name} title={l.resetsAt ? `Resets ${moment(l.resetsAt)}` : undefined} className={cn("tabular-nums", l.tone && tones[l.tone])}>{l.name}: {Math.round(l.used)}% used</span>)}
    </p>
    <Warning agent={agent} choices={choices} model={model} now={now} />
  </>
}

/** How much of the plan is used, in the agent's own numbers, and when each limit starts again. */
export function PlanUsage({ agent, reading, model, onAgain, className, columns, account }: { agent: string; reading: Reading; model: string | null; onAgain?: () => void; className?: string; columns?: boolean; account?: string | null }) {
  const now = useNow()
  const { data: choices, asking, problem } = reading
  const retry = onAgain && <Button type="button" size="icon-xs" variant="ghost" aria-label={`Refresh ${agent} usage`} title="Refresh usage" disabled={asking} onClick={onAgain}><RotateCw aria-hidden="true" className={cn(asking && "motion-safe:animate-spin")} /></Button>
  if (problem && !asking) return <p role="status" className={cn("flex items-start gap-2 text-xs text-pretty text-muted-foreground", className)}><span className="min-w-0 flex-1 py-0.5 [overflow-wrap:anywhere]">{problem.message}</span>{retry}</p>
  if (!choices) return asking ? <p role="status" className={cn("flex items-center gap-2 text-xs text-muted-foreground", className)}><Spinner />Checking models and usage…</p> : null
  const plan = choices.usage?.plan ? `${choices.usage.plan} plan` : "Your plan"
  return (
    <div className={cn("grid gap-2.5", className)}>
      <div className="flex min-h-6 items-center gap-2 text-xm">
        <span className="min-w-0 truncate font-medium">{account === plan ? "Plan usage" : plan}</span>
        {choices.usageAt && <span className="ml-auto shrink-0 text-xs text-muted-foreground" title={moment(choices.usageAt)}>{asking ? "Updating…" : <><span className="max-sm:sr-only">Updated </span>{ago(choices.usageAt, now)}</>}</span>}
        {retry}
      </div>
      <PlanLimits choices={choices} model={model} now={now} columns={columns} />
      <Warning agent={agent} choices={choices} model={model} now={now} />
    </div>
  )
}

/** A reset invalidates the old reading. Don't draw an empty bar for an unknown balance. */
export function PlanLimits({ choices, model, now, columns }: { choices: Choices; model: string | null; now: number; columns?: boolean }) {
  return <>
    {!!choices.usage?.windows.length && <ul className={cn("grid gap-3", columns && "gap-x-8 sm:grid-cols-2")}>
      {limits(choices, model, now).map(l => (
        <li key={l.name} className="grid min-w-0 content-start gap-1 text-xs">
          <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
            <span className="min-w-0 truncate" title={l.name}>{l.name}</span>
            {l.resetsAt && <span className="text-muted-foreground" title={moment(l.resetsAt)}>{l.again ? "Reset · Refresh to update" : `Resets in ${until(l.resetsAt, now)}`}</span>}
            {!l.again && <span className={cn("ml-auto tabular-nums", l.tone && tones[l.tone])}>{Math.round(l.used)}% used</span>}
          </div>
          {!l.again && <Progress aria-label={`${l.name}: how much is used`} value={l.used} className={cn("h-[3px]", l.tone && bars[l.tone])} />}
        </li>
      ))}
    </ul>}
    {choices.usageNote && <p className="max-w-[72ch] text-xs text-pretty text-muted-foreground">{choices.usageNote}.{choices.usageLink && <> <a href={choices.usageLink} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 rounded-sm whitespace-nowrap underline underline-offset-2 focus-ring">Open account page<ExternalLink aria-hidden="true" className="size-3" /></a></>}</p>}
  </>
}
