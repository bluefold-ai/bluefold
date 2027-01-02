import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode, type Ref } from "react"
import { Bot, ChevronDown, RefreshCw } from "lucide-react"
import { Popover } from "radix-ui"
import type { AgentFrame } from "@/lib/agent-stream"
import { call, Problem, useAction, useCall, type Agent, type AgentAccountsState, type AgentTarget, type Choices } from "@/api"
import { Button } from "@/components/ui/button"
import { menuPanel } from "@/components/ui/menu-styles"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { toast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import { candidates, taskForPicker, type HomeRouting, type Policy, type Purpose, type Recommendation } from "@/lib/agent-routing"
import { RoutingResult } from "./agent-routing"
import { chosen, closest, EffortPicker, modelOf, ModelPicker, named, Percent, sent, unread, UsageLine, useNow, usual, type Choice, type Reading } from "@/parts/agent-choice"
import { ProblemNote } from "@/parts/state"
import { signingIn, useClaudeLogin } from "@/parts/claude-login"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

/** `model` and `effort` are what goes to the agent. `earlier` has the same for each agent that was chosen before. */
type Preference = (Choice & { agent: string; earlier: Record<string, Choice> }) | null
const labels: Record<string, string> = {
  codex: "Codex", claude: "Claude Code", gemini: "Gemini CLI", cursor: "Cursor", antigravity: "Antigravity",
  ollama: "Ollama", lmstudio: "LM Studio", llamacpp: "llama.cpp",
}

export const agentLabel = (id: string) => Object.hasOwn(labels, id) ? labels[id] : id

export const unconfirmed = (a: Agent) => (a.id === "claude" || !!a.profile) && a.installed && a.signedIn === null
export const profileName = (a?: Agent) => a?.profile && a.profile.count > 1 ? a.profile.name : undefined
export const readyAgent = (a: Agent) => a.kind !== "plan" && a.installed && a.signedIn !== false && !unconfirmed(a) && a.models?.length !== 0

function notifySwitch(agent: Agent) {
  if (agent.switchedFrom && agent.profile) toast.info(`${agent.name} switched from ${agent.switchedFrom} to ${agent.profile.name} for new requests.`)
}

/** Selecting an agent and testing its connection must use the same settings. */
export function choiceFor(agent: Agent, preference?: Preference): Choice {
  const old = preference?.agent === agent.id ? { model: preference.model, effort: preference.effort } : preference?.earlier[agent.id]
  if (!agent.models) return old ?? usual
  return { model: agent.models.find(m => m === old?.model) ?? agent.models[0] ?? null, effort: null }
}

function isAvailabilityError(problem: unknown): problem is Problem {
  return problem instanceof Problem && (problem.code === "agent_signed_out" || problem.code === "agent_missing")
}

/** What every agent said last about its models and the plan. All parts of the window share it, so its program is asked once. */
function useReadings() {
  const profiles = useRef(new Map<string, string>())
  const onChange = useRef<(id: string) => void>(() => {})
  const [readings, setReadings] = useState<Record<string, Reading>>({})
  const first = useRef<Record<string, Promise<Choices | null> | null>>({}), turns = useRef<Record<string, number>>({})
  const blocked = useRef(new Set<string>()), refreshing = useRef(new Set<string>())
  const put = useCallback((id: string, change: (old: Reading) => Partial<Reading>) => setReadings(all => {
    const old = all[id] ?? unread
    return { ...all, [id]: { ...old, ...change(old) } }
  }), [])
  // After sign-out a different account may sign in. Ignore both outstanding reads
  // and the on-disk copy until the program supplies a fresh answer.
  const discard = useCallback((id: string, problem: Problem | null = null) => {
    blocked.current.add(id)
    refreshing.current.delete(id)
    turns.current[id] = (turns.current[id] ?? 0) + 1
    first.current[id] = null
    put(id, () => ({ ...unread, problem }))
  }, [put])
  /** What is kept on this computer. No program is started. */
  const peek = useCallback((id: string): Promise<Choices | null> => {
    if (Object.hasOwn(first.current, id)) return first.current[id] ?? Promise.resolve(null)
    const pending = call<Choices | null>("agent_choices", { agent: id, _account: profiles.current.get(id) }).then(data => {
      if (first.current[id] !== pending) return null
      if (data) put(id, old => ({ data: old.data ?? data }))
      return data
    }, error => {
      if (first.current[id] === pending && error instanceof Problem && error.code === "account_changed") onChange.current(id)
      return null
    })
    first.current[id] = pending
    return pending
  }, [put])
  /** Asks its program: for what is no longer new, for the usage in any case, or for the models as well. */
  const read = useCallback(async (id: string, refresh: "old" | "usage" | "all") => {
    // Reopening several selectors should reuse an in-flight refresh.
    if (blocked.current.has(id) || (refresh === "old" && refreshing.current.has(id))) return
    refreshing.current.add(id)
    if (first.current[id] === null) refresh = "all"
    else void peek(id)
    const turn = turns.current[id] = (turns.current[id] ?? 0) + 1
    const say = (more: Partial<Reading>) => { if (turn === turns.current[id]) put(id, () => more) }
    const soon = setTimeout(() => say({ asking: true }), refresh === "old" ? 150 : 0) // often there is nothing to ask
    try {
      const data = await call<Choices | null>("agent_choices", { agent: id, refresh, _account: profiles.current.get(id) })
      if (turn !== turns.current[id]) return
      first.current[id] = Promise.resolve(data)
      say({ data, asking: false, problem: null })
    } catch (problem) {
      if (turn === turns.current[id] && problem instanceof Problem && problem.code === "account_changed") {
        say({ asking: false })
        toast.info(problem.message)
        onChange.current(id)
      } else if (turn === turns.current[id] && isAvailabilityError(problem)) discard(id, problem)
      else say({ asking: false, problem: problem as Problem })
    } finally {
      clearTimeout(soon)
      if (turn === turns.current[id]) refreshing.current.delete(id)
    }
  }, [discard, peek, put])
  const restore = useCallback((id: string) => {
    if (blocked.current.delete(id)) put(id, () => unread)
    else if (id === "claude" || id === "codex") put(id, old => old.problem?.code === "agent_auth_unknown" ? { problem: null } : {})
  }, [put])
  return { readings, peek, read, blocked, discard, restore, onChange, profiles }
}

/** Server discovery returns the full model list. */
const ofServer = (a: Agent): Reading => ({ ...unread, data: {
  agent: a.id, takesModel: true, models: (a.models ?? []).map(id => ({ id, name: a.modelNames?.[id] ?? id, note: null, default: false, older: false, efforts: [], effort: null })),
  usual: null, modelsNote: null, modelsAt: null, usage: null, usageNote: null, usageLink: null, usageAt: null,
} })

/** Translate between a displayed option and the exact model ID the program needs. */
function nextPreference(previous: Preference | undefined, agent: Agent, data: Choices | null, choice?: Choice) {
  const old = previous?.earlier[agent.id]
  const { model, effort } = choice ? sent(choice, data?.models ?? [])
    : agent.models ? { model: agent.models.find(m => m === old?.model) ?? agent.models[0] ?? null, effort: null } : old ?? usual
  return { agent: agent.id, model, effort, earlier: { ...previous?.earlier, [agent.id]: { model, effort } } }
}

function resolve(preference: Preference | undefined, agents: Agent[] | undefined, readings: Record<string, Reading>, busy: boolean, error: Problem | null) {
  const id = preference?.agent
  const ready = agents?.filter(readyAgent) ?? []
  const selected = ready.find(a => a.id === id)
  const reading = selected?.kind === "server" ? ofServer(selected) : id ? readings[id] ?? unread : unread
  // A server has a complete list. What a program offers changes, and people may type an ID.
  const missingModel = !!selected?.models && (!preference?.model || !selected.models.includes(preference.model))
  const stale = !!agents && !!preference && (!selected || missingModel)
  const active = !busy && !error && !stale && selected && preference ? { agent: selected.id, model: preference.model, effort: preference.effort, local: selected.offline } : undefined
  const title = id ? agents?.find(a => a.id === id)?.name ?? agentLabel(id) : "Agent"
  const models = reading.data?.models ?? []
  const choice = chosen(preference ?? usual, models), names = named(choice, models)
  return { active, selected, preference, ready, stale, title, reading, choice, names }
}

function useSelection() {
  const windows = useNativeWindows()
  const routing = useCall<Policy>(windows ? null : "agent_routing")
  const initial = useCall<Preference>(windows ? null : "agent_preference")
  const [changed, setChanged] = useState<Preference>()
  const saved = changed === undefined ? initial.data : changed
  // Older preferences stored just the current model and effort.
  const preference = saved && !saved.earlier?.[saved.agent] ? {
    ...saved, earlier: { ...saved.earlier, [saved.agent]: { model: saved.model, effort: saved.effort } },
  } : saved
  const id = preference?.agent
  const [found, setFound] = useState<Agent[]>()
  const committed = useRef<Preference>(undefined)
  const { run, going: looking, problem } = useAction()
  const { run: check, going: checkingSignIn, problem: checkError } = useAction()
  useEffect(() => { if (checkError) toast.error(checkError.message) }, [checkError])
  const write = useAction(), writes = useRef(Promise.resolve())
  const { readings, peek, read, blocked, discard, restore, onChange, profiles } = useReadings()
  const checks = useRef(new Map<string, symbol>())
  const accountsChanged = useCallback((agent: string, signedIn?: string) => {
    const turn = Symbol()
    checks.current.set(agent, turn)
    return call<Agent[]>("agents", { agent }).then(([next]) => {
      if (!next || checks.current.get(agent) !== turn) return
      const changed = profiles.current.get(agent) !== next.profile?.id
      if (next.profile) profiles.current.set(agent, next.profile.id)
      notifySwitch(next)
      const renewed = signedIn === (next.profile?.id ?? "default")
      if (changed || renewed || (!readyAgent(next) && !unconfirmed(next))) discard(agent)
      if (readyAgent(next) || unconfirmed(next)) restore(agent)
      setFound(old => old?.map(a => a.id === agent ? next : a))
      if ((changed || renewed && id === agent) && readyAgent(next)) void read(agent, "old")
    }).catch(error => { if (checks.current.get(agent) === turn) toast.error(error.message) })
  }, [discard, restore, read, id])
  const login = useClaudeLogin(accountsChanged)
  useEffect(() => { onChange.current = accountsChanged }, [accountsChanged, onChange])
  // A failed request can tell us that an account is no longer available before the next discovery.
  const agents = found?.map(a => {
    const code = readings[a.id]?.problem?.code
    if (code === "agent_signed_out") return { ...a, signedIn: false, account: a.chatgpt ? a.account : null }
    if (code === "agent_auth_unknown") return { ...a, signedIn: null, account: null }
    if (code === "agent_missing") return { ...a, installed: false, account: null }
    return a
  })
  const requested = useRef(false)
  const checking = useRef<symbol | null>(null)
  const discover = useCallback((refresh = false, only?: string) => {
    if (windows || (requested.current && !refresh) || (only && checking.current)) return
    requested.current = true
    const turn = checking.current = Symbol()
    const before = new Map(checks.current)
    const retry = new Set(blocked.current)
    // A focused sign-in check must never disable other agents or report a global failure.
    const runCheck = only ? check : run
    void runCheck(async () => {
      const result = await call<Agent[]>("agents", only ? { agent: only } : {})
      if (turn !== checking.current) return
      // An older discovery must not replace the result of a switch or a completed login.
      const current = (a: Agent) => before.get(a.id) === checks.current.get(a.id)
      const agents = result.filter(current)
      setFound(old => only ? old?.map(a => agents.find(next => next.id === a.id) ?? a)
        : result.map(a => current(a) ? a : old?.find(previous => previous.id === a.id) ?? a))
      for (const agent of agents) {
        notifySwitch(agent)
        if (agent.profile) {
          const previous = profiles.current.get(agent.id)
          profiles.current.set(agent.id, agent.profile.id)
          if (previous && previous !== agent.profile.id) {
            discard(agent.id)
            retry.add(agent.id)
          }
        }
        // A sign-out reported while this check was in progress takes precedence.
        if (blocked.current.has(agent.id) && !retry.has(agent.id)) continue
        if (!readyAgent(agent) && !unconfirmed(agent)) {
          discard(agent.id)
          continue
        }
        restore(agent.id)
        if (only && agent.signedIn && !agent.switchedFrom) toast.success(agent.name + " is signed in")
        if (!only && retry.has(agent.id) && agent.id === id && agent.kind === "program" && readyAgent(agent)) void read(agent.id, "all")
      }
      if (!only && id && !result.some(a => a.id === id)) discard(id)
    }).finally(() => { if (turn === checking.current) checking.current = null })
  }, [windows, run, check, blocked, discard, restore, id, read])

  // A temporary CLI or Keychain failure is not a sign-out. Retry only the local
  // status check, with a finite backoff. Never run a model or initiate a login.
  const uncertain = agents?.find(a => a.id === "claude" && unconfirmed(a))
  const retryAccount = uncertain && (uncertain.profile?.id ?? "default")
  const authorizing = signingIn(login.claudeLogin)
  useEffect(() => {
    if (!retryAccount || authorizing) return
    const timers = [4000, 16000, 46000].map(delay => setTimeout(() => {
      if (!document.hidden && !checking.current) discover(true, "claude")
    }, delay))
    return () => timers.forEach(clearTimeout)
  }, [retryAccount, authorizing, discover])

  // Only the preference and the last answers are read on startup. Discovery can contact configured providers.
  useEffect(() => { if (id) void peek(id) }, [id, peek])
  const busy = looking || (preference === undefined && !initial.problem)
  const unavailable = problem ?? (changed === undefined ? initial.problem : null)
  const error = write.problem ?? unavailable
  const resolved = resolve(preference, agents, readings, busy, error)
  /** Shows at once. One is saved after the other, so the last choice is the one that stays. */
  function save(next: Preference) {
    setChanged(next)
    writes.current = writes.current.then(() => write.run(async () => {
      try {
        const saved = await call<Preference>("set_agent_preference", { agent: next?.agent ?? null, model: next?.model ?? null, effort: next?.effort ?? null })
        committed.current = saved
        setChanged(now => now !== next ? now : saved && next ? { ...saved, earlier: { ...next.earlier, ...saved.earlier } } : saved)
      } catch (err) {
        setChanged(now => now === next ? committed.current : now)
        toast.error("Could not save agent selection")
        throw err
      }
    }))
  }
  /** Without a choice, an agent gets back the model it had. */
  function choose(agent: Agent | null, choice?: Choice) {
    if (busy || (agent && !readyAgent(agent))) return
    if (!agent) return save(null)
    save(nextPreference(preference, agent, readings[agent.id]?.data ?? null, choice))
    if (agent.kind === "program" && agent.id !== id) void read(agent.id, "old")
  }
  /** One request to an agent, with its model. Afterwards its program is asked how much of the plan is used now, also when the request failed. */
  async function ask<T>(name: string, args: object, who: { agent: string; model: string | null; effort: string | null; routingTask?: Purpose } | undefined = resolved.active, update?: (frame: AgentFrame) => void) {
    if (!who) throw new Problem("Choose an agent first", "bad_input", null, null)
    const { agent, model, effort } = who
    const target = agents?.find(a => a.id === agent)
    const account = target?.profile?.id
    let refresh = target?.kind === "program"
    try {
      return await call<T>(name, { ...args, agent, model, effort, _account: account, _route: who.routingTask }, update)
    } catch (problem) {
      if (account && account !== profiles.current.get(agent)) refresh = false
      else if (account && problem instanceof Problem && ["account_changed", "agent_limit", "agent_auth_unknown"].includes(problem.code)) {
        accountsChanged(agent)
        refresh = false
      } else if (isAvailabilityError(problem)) {
        discard(agent, problem)
        refresh = false
      }
      throw problem
    } finally {
      if (refresh && account === profiles.current.get(agent)) void read(agent, "usage")
    }
  }
  return { agents, routing, discover, accountsChanged, choose, ask, busy, looking, checkingSignIn, error, unavailable, readings, peek, read, saving: write.going, ...login, ...resolved }
}

const Context = createContext<ReturnType<typeof useSelection> | null>(null)

export function AgentProvider({ children }: { children: ReactNode }) {
  const value = useSelection()
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function useAgentChoice(discoverNow = false) {
  const selection = useContext(Context)
  if (!selection) throw Error("Agent controls need an AgentProvider")
  const { discover } = selection
  useEffect(() => { if (discoverNow) discover() }, [discoverNow, discover])
  return selection
}

export function ClaudeLoginNotice() {
  const { claudeLogin, cancelClaudeLogin } = useAgentChoice()
  if (!claudeLogin) return null
  if (claudeLogin.state === "failed") return <p role="alert" className="text-xm text-warning">{claudeLogin.message}</p>
  if (!signingIn(claudeLogin)) return null
  return <div className="flex min-w-0 flex-wrap items-center gap-2 text-xm">
    <span role="status" className="flex min-w-0 items-center gap-2 text-muted-foreground">
      <Spinner aria-hidden="true" />{claudeLogin.message}
    </span>
    <Button type="button" size="sm" variant="outline" onClick={cancelClaudeLogin}>Cancel sign-in</Button>
  </div>
}

/** Why a saved choice cannot be used. Discovery may not know the account status. */
export function unavailable(a?: Agent) {
  if (!a) return "Unavailable"
  if (a.kind === "server") {
    if (a.signedIn === false) return a.chatgpt ? "Sign in required" : "Check API key"
    if (!a.installed) return "Not running"
    return a.models?.length ? "Model unavailable" : "No models"
  }
  if (!a.installed) return "Not installed"
  if (unconfirmed(a)) return "Sign-in unconfirmed"
  if (a.signedIn === false) return "Sign in required"
  return "Unavailable"
}

// Only discovered recipients and task metadata enter the ranking call. Key every response
// by the exact selection so an older result cannot replace a manual choice or a new scope.
function useRouting(defaults: ReturnType<typeof useAgentChoice>, pinned: boolean, home?: HomeRouting) {
  const [label, register] = useState("")
  const [inspecting, inspect] = useState(false)
  const [revision, refresh] = useState(0)
  const { ready, preference, routing, readings } = defaults
  const policy = routing.data
  const automatic = !!label && !!policy?.automatic && !pinned
  const compare = automatic || inspecting
  const available = policy && compare ? candidates(ready, policy, automatic, a => ({
    agent: a.id, account: a.profile?.id ?? null, ...choiceFor(a, preference),
  })) : []
  const args = {
    task: home?.task ?? taskForPicker(label), available, automatic, images: home?.images ?? false,
    home_chat: !!home, project: home?.project, preferred: available.find(t => t.agent === preference?.agent && t.model === preference.model),
  }
  const query = compare && policy && defaults.agents ? JSON.stringify(args) : ""
  const stamp = query && JSON.stringify([query, policy, revision, ready.map(a => readings[a.id]?.data?.usageAt)])
  const [result, setResult] = useState<{ stamp: string; data?: Recommendation; error?: Problem }>()
  useEffect(() => {
    if (!query) {
      setResult(undefined)
      return
    }
    let ignore = false
    void call<Recommendation>("recommend_agent", JSON.parse(query)).then(data => {
      if (!ignore) setResult({ stamp, data })
    }, error => {
      if (!ignore) setResult({ stamp, error })
    })
    return () => { ignore = true }
  }, [query, stamp])
  const current = result?.stamp === stamp ? result : undefined
  return { automatic, register, inspect, inspecting, data: current?.data, error: current?.error,
    refresh: () => refresh(n => n + 1), waiting: !!label && !pinned && !policy }
}

/**
 * A task shares discovery and subscription data, never its draft choice. The key
 * identifies a new task when its host stays mounted (e.g. another paper).
 */
export function useTaskAgent(key?: string, home?: HomeRouting) {
  const chat = !!home
  const defaults = useAgentChoice()
  const [draft, setDraft] = useState<{ key?: string; preference: NonNullable<Preference>; account?: string | null }>()
  if (draft && draft.key !== key) setDraft(undefined)
  const pinned = draft?.key === key ? draft : undefined
  const route = useRouting(defaults, !!pinned, home)
  const suggested = route.data?.ranked[0]?.target
  const preference = pinned ? pinned.preference : route.automatic
    ? suggested && { ...suggested, earlier: defaults.preference?.earlier ?? {} }
    : route.waiting ? undefined : defaults.preference
  const { busy, unavailable } = defaults
  const id = preference?.agent
  const account = pinned?.account ?? (route.automatic ? suggested?.account : null)
  const globalAgent = defaults.agents?.find(a => a.id === id)
  // Never substitute another profile's models, quota or recipient during discovery.
  const separate = !!(chat && account && account !== globalAgent?.profile?.id)
  const session = useCall<{ agent: Agent; choices: Choices | null }>(
    separate && globalAgent ? "agent_session" : null, { agent: id, account })
  const agents = separate ? defaults.agents?.map(a => a.id !== id ? a : session.data?.agent ?? { ...a, installed: false }) : defaults.agents
  const readings = separate && id ? { ...defaults.readings, [id]: {
    data: session.data?.choices ?? null, asking: !session.data && !session.problem, problem: session.problem,
  } } : defaults.readings
  const read = useCallback(async (agent: string, refresh: "old" | "usage" | "all") => {
    if (separate && agent === id) {
      if (refresh !== "old") session.reload()
    } else await defaults.read(agent, refresh)
  }, [separate, id, session.reload, defaults.read])
  // A failed attempt to save a default must not block a valid one-off choice or its retry.
  const resolved = resolve(preference, agents, readings, busy, unavailable)
  const task = { ...resolved, active: resolved.active && { ...resolved.active, routingTask: route.automatic ? route.data?.task : undefined } }
  const isDefault = preference?.agent === defaults.preference?.agent && preference?.model === defaults.preference?.model && preference?.effort === defaults.preference?.effort
  function choose(agent: Agent, choice?: Choice) {
    if (busy || !readyAgent(agent)) return
    setDraft({ key, account: chat ? agent.profile?.id : undefined,
      preference: nextPreference(preference, agent, readings[agent.id]?.data ?? null, choice) })
  }
  function restoreTarget(target?: AgentTarget) {
    if (!target) return setDraft(undefined)
    const { account, agent, model, effort } = target
    setDraft({ key, account, preference: { agent, model, effort, earlier: { [agent]: { model, effort } } } })
  }
  function selectAccount(account: string) {
    if (id) restoreTarget({ agent: id, account, model: null, effort: null })
  }
  function setDefault() {
    if (task.selected && task.active && !isDefault) defaults.choose(task.selected, task.choice)
  }
  function ask<T>(name: string, args: object, update?: (frame: AgentFrame) => void) {
    // Passing undefined to defaults.ask would silently send to the default.
    if (!task.active) throw new Problem("Choose an agent first", "bad_input", null, null)
    if (separate) {
      if (name !== "ask_home_agent") throw new Problem("Choose a chat first", "bad_input", null, null)
      const { agent, model, effort } = task.active
      return call<T>(name, { ...args, agent, account, model, effort }, update).finally(session.reload)
    }
    return defaults.ask<T>(name, chat && account ? { ...args, account } : args, task.active, update)
  }
  const reset = useCallback(() => setDraft(undefined), [])
  function pin() {
    if (!draft && target) restoreTarget(target)
  }
  const target = task.active ? { agent: task.active.agent, model: task.active.model, effort: task.active.effort,
    account: task.selected?.profile?.id ?? null } : undefined
  return { ...defaults, ...task, route, agents, readings, read, choose, ask, isDefault, setDefault, reset, pin, chat,
    target, restoreTarget, separate, selectAccount, pinnedAccount: account }
}

type TaskAgent = ReturnType<typeof useTaskAgent>

/** Settings changes the default login. Chats select an isolated profile. */
export function AccountPicker({ agent, disabled, select, value }: {
  agent: Agent; disabled: boolean; select?: (account: string) => void; value?: string
}) {
  const { accountsChanged } = useAgentChoice()
  const action = useAction()
  const { data, problem } = useCall<AgentAccountsState>("agent_accounts", { agent: agent.id })
  return <>
    <Select value={value ?? agent.profile?.id} disabled={disabled || action.going || !data} onValueChange={account => {
      if (select) return select(account)
      void action.run(async () => {
        await call("switch_agent_account", { agent: agent.id, account })
        accountsChanged(agent.id)
      })
    }}>
      <SelectTrigger aria-label={agent.name + (select ? " account for this chat" : " account for new requests")} className="min-w-0"><SelectValue placeholder={agent.profile?.name} /></SelectTrigger>
      <SelectContent>{data?.accounts.map(row => <SelectItem key={row.id} value={row.id}>{row.name}</SelectItem>)}</SelectContent>
    </Select>
    {(problem || action.problem) && <div className="col-span-2"><ProblemNote problem={problem ?? action.problem} /></div>}
  </>
}
const fieldRow = "grid min-w-0 grid-cols-[auto_minmax(0,1fr)] items-center gap-x-4 gap-y-2 text-xm"
const hint = "text-xs leading-4 text-muted-foreground [overflow-wrap:anywhere]"

/** This control only appears at an explicit request surface. Opening the app does not start a program. */
export function AgentFields({ task, label, disabled, defer = false, triggerRef }: {
  task: TaskAgent; label: string; disabled: boolean; defer?: boolean; triggerRef?: Ref<HTMLButtonElement>
}) {
  const { agents, discover, choose, selected, preference, ready, busy, looking, stale, error, title, reading, read, choice, names } = task
  // Opening a selection automatically must not start a CLI or probe model servers.
  const [opened, setOpened] = useState(false)
  const enabled = !defer || opened
  const { route } = task
  const { register } = route
  useLayoutEffect(() => { register(label) }, [register, label])
  const program = enabled && selected?.kind === "program" ? selected.id : null
  useEffect(() => { if (enabled) discover() }, [discover, enabled])
  useEffect(() => { if (program) void read(program, "old") }, [program, read])
  const model = modelOf(choice, reading.data?.models ?? [])
  const limit = closest(reading.data, preference?.model ?? null, useNow())
  const accountAgent = agents?.find(a => a.id === preference?.agent && a.profile)
  const pendingLogin = agents?.some(a => a.id === preference?.agent && unconfirmed(a))
  const signedOut = preference?.agent === "claude" && agents?.find(a => a.id === "claude" && a.installed && a.signedIn === false)
  const account = signedOut && (signedOut.profile?.id ?? "default")
  const waiting = signingIn(task.claudeLogin)
  const displayTitle = !agents && /^gpu-[a-f0-9]{12}$/.test(title) ? "Model server" : title
  const display = pendingLogin ? "Sign-in unconfirmed" : signedOut ? (waiting ? "Signing in…" : "Sign in to Claude Code")
    : stale ? "Unavailable" : preference ? (route.automatic ? "Auto · " + displayTitle : displayTitle) : looking ? "Checking agents…" : "Choose agent"
  const detail = [profileName(selected), names.model ?? reading.data?.usual, names.effort].filter(Boolean).join(" · ")
  const description = [title, detail, stale ? "Unavailable" : limit && `${limit.name} · ${Math.round(limit.used)}% used`].filter(Boolean).join(" · ")
  return <Popover.Root onOpenChange={open => { if (open) setOpened(true); else route.inspect(false) }}>
    <Popover.Trigger asChild>
      <Button ref={triggerRef} type="button" size="sm" variant="ghost" disabled={disabled} aria-label={label + " agent"} aria-description={description}
        title={description} className="group w-fit max-w-full min-w-0 gap-1.5 px-1.5 font-normal data-[state=open]:bg-control-hover">
        <Bot aria-hidden="true" className="text-muted-foreground" />
        <span className={cn("max-w-40 truncate", (stale || error) && "text-warning")}>{display}</span>
        {detail && !stale && <span className="max-w-44 truncate text-xs text-muted-foreground">{detail}</span>}
        {limit?.tone && !stale && <Percent limit={limit} />}
        <ChevronDown aria-hidden="true" className="size-3.5 text-muted-foreground group-data-[state=open]:rotate-180" />
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="top" align="start" sideOffset={6} collisionPadding={8} aria-label={label + " options"}
        className={cn(menuPanel, "grid max-h-(--radix-popover-content-available-height) w-80 max-w-[calc(100vw-1rem)] gap-3 overscroll-contain p-3.5 text-xm")}>
        <div className="flex items-center justify-between gap-2">
          <span className="font-medium">{label === "Review" ? "Reviewer" : label + " agent"}</span>
          <span className={hint}>{task.chat ? "This chat only" : "This task only"}</span>
        </div>
        {agents && (ready.length > 0 || accountAgent) && <div className={fieldRow}>
          <span>Agent</span>
          <Select disabled={disabled || busy} value={selected?.id ?? ""} onValueChange={id => {
            const next = ready.find(a => a.id === id)
            if (next) choose(next)
          }}>
            <SelectTrigger aria-label={label + " agent"} className="min-w-0"><SelectValue placeholder={signedOut ? title : "Choose an agent"} /></SelectTrigger>
            <SelectContent>{ready.map(a => <SelectItem key={a.id} value={a.id}>{a.name}{a.offline ? " · local" : ""}</SelectItem>)}</SelectContent>
          </Select>
          {accountAgent && (profileName(accountAgent) || task.separate) && <>
            <span>Account</span>
            <AccountPicker agent={accountAgent} disabled={disabled || busy} select={task.chat ? task.selectAccount : undefined}
              value={task.pinnedAccount ?? undefined} />
            {!task.chat && <p className={cn(hint, "col-span-2")}>Account changes apply to new requests across Yoomi.</p>}
          </>}
          {selected && reading.data?.takesModel !== false && <>
            <span>Model</span>
            <ModelPicker label={label + " model"} agent={selected.name} choices={reading.data} asking={reading.asking} complete={selected.kind === "server"} value={choice} disabled={disabled || busy} onChange={next => choose(selected, next)} />
            {!!model?.efforts.length && <>
              <span>Effort</span>
              <EffortPicker label={label + " effort"} model={model} value={choice.effort} disabled={disabled || busy} onChange={effort => choose(selected, { ...choice, effort })} />
            </>}
          </>}
        </div>}
        {looking ? <p role="status" className={hint}>Checking availability…</p>
          : signedOut && account ? <div className="grid min-w-0 gap-2">
            {task.claudeLogin?.account === account && <ClaudeLoginNotice />}
            {waiting && task.claudeLogin?.account !== account && <p role="status" className={hint}>Finish signing in to the other account in Agents.</p>}
            {!waiting && <>
              {profileName(signedOut) && <p className={hint}>Account · {profileName(signedOut)}</p>}
              <Button type="button" size="sm" disabled={disabled || busy || task.checkingSignIn} onClick={() => task.loginClaude(account)}>Sign in to Claude Code</Button>
            </>}
          </div>
          : pendingLogin ? <p role="status" className={hint}>Could not confirm the {title} sign-in. {preference?.agent === "claude" ? "Yoomi will retry automatically." : "Refresh to check again."}</p>
          : stale ? <p role="status" className={hint}>{title}{names.model && " · " + names.model} is unavailable. Refresh or choose another agent or model.</p>
          : agents && !ready.length ? <p className={hint}>Sign in to an agent or start a model server, then refresh.</p>
          : selected?.chatgpt ? <p className={hint}>Using ChatGPT plan · <a className="underline" href="https://chatgpt.com/settings/usage" target="_blank" rel="noreferrer">Manage usage</a></p>
          : selected?.offline ? <p className={hint}>Local model</p>
          : selected && <UsageLine agent={title} choices={reading.data} model={preference?.model ?? null} />}
        {!!ready.length && !task.separate && <div className="grid min-w-0 gap-1">
          {task.routing.problem ? <ProblemNote problem={task.routing.problem} /> : route.automatic || route.inspecting ? <>
            {route.data ? <RoutingResult data={route.data} ready={ready} disabled={disabled || busy}
              apply={target => { task.restoreTarget(target); route.inspect(false) }} />
              : !route.error && <p role="status" className={hint}>Comparing available models…</p>}
            <ProblemNote problem={route.error ?? null} />
          </> : <Button type="button" variant="ghost" size="xs" className="justify-self-start" disabled={busy}
            onClick={() => route.inspect(true)}>Suggest an agent</Button>}
        </div>}
        <ProblemNote problem={error ?? (signedOut ? null : reading.problem)} />
        <div className="flex flex-wrap items-center justify-between gap-1 border-t border-border pt-2">
          <div className="flex items-center gap-1.5">
            <Button size="icon-sm" type="button" variant="ghost" aria-label="Refresh agents" title="Refresh agents" disabled={disabled || busy || reading.asking}
              onClick={() => { discover(true); route.refresh(); task.routing.reload(); if (program) void read(program, "all"); else if (task.separate && preference) void read(preference.agent, "all") }}><RefreshCw aria-hidden="true" /></Button>
            <a className="rounded-sm text-xs text-muted-foreground focus-ring hover:underline" href={at("agents")}>Manage agents</a>
          </div>
          {task.active && !task.separate && (task.isDefault ? <span className={hint} role="status">{task.saving ? "Saving…" : "Current default"}</span> :
            <Button type="button" variant="outline" size="xs" disabled={disabled || task.saving} onClick={task.setDefault}>Set as default</Button>)}
        </div>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
