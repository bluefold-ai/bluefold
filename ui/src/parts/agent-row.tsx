import { useEffect, useId, useState } from "react"
import { Asterisk, Box, ChevronDown, ChevronRight, ExternalLink, Gauge, Laptop, PlugZap, Server, Sparkle, SquareTerminal, Triangle, TriangleAlert } from "lucide-react"
import { useAction, type Agent } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { cn } from "@/lib/utils"
import { ago, count, moment } from "@/lib/words"
import { closest, EffortPicker, modelOf, ModelPicker, named, PlanUsage, unread, useNow, type Choice } from "@/parts/agent-choice"
import { AgentAccounts, TerminalFallback } from "@/parts/agent-accounts"
import { signingIn } from "@/parts/claude-login"
import { ClaudeLoginNotice, choiceFor, profileName, readyAgent, unavailable, unconfirmed, useAgentChoice } from "@/parts/agent-switcher"
import { ProblemNote } from "@/parts/state"

type Answer = { seconds: number; model: string | null }

function AgentIcon({ agent }: { agent: Agent }) {
  const icons = {
    claude: [Asterisk, "text-[#c45e3a] dark:text-[#eb9476]"],
    codex: [SquareTerminal, "text-[#246ecc] dark:text-[#82b6f9]"],
    cursor: [Box, "text-foreground"],
    gemini: [Sparkle, "text-[#6554c1] dark:text-[#b8aafb]"],
    antigravity: [Triangle, "text-[#14816a] dark:text-[#6ec9ab]"],
  } as const
  const [Icon, color] = Object.hasOwn(icons, agent.id) ? icons[agent.id as keyof typeof icons]
    : [agent.kind === "program" ? SquareTerminal : agent.offline ? Laptop : Server, "text-muted-foreground"]
  return <Icon aria-hidden="true" className={cn("size-5 shrink-0", color)} />
}

function TestAgent({ agent, choice, onAsked }: { agent: Agent; choice: Choice; onAsked: () => void }) {
  const { ask, busy, readings } = useAgentChoice()
  const act = useAction()
  const [said, setSaid] = useState<Answer | null>(null)
  function test() {
    setSaid(null)
    void act.run(async () => setSaid(await ask<Answer>("test_agent", {}, { agent: agent.id, model: choice.model, effort: choice.effort }))).then(onAsked)
  }
  return <div className="grid gap-2">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <Button size="sm" variant="outline" disabled={busy} loading={act.going} onClick={test}><PlugZap aria-hidden="true" />Test connection</Button>
      {said ? <span role="status" className="text-xs text-success">Replied in {said.seconds.toFixed(1)} s{said.model && ` with ${named({ model: said.model, effort: null }, readings[agent.id]?.data?.models).model}`}</span>
        : <span className="text-xs text-muted-foreground">{agent.offline ? "Sends one local request." : "Sends one request. Usage charges may apply."}</span>}
    </div>
    <ProblemNote problem={act.problem} />
  </div>
}

function SignIn({ command }: { command: string }) {
  const { discover, busy } = useAgentChoice()
  return <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xm">
    <span>Run in Terminal</span>
    <span className="inline-flex max-w-full items-center gap-1 rounded-md bg-gray-alpha-100 py-0.5 pr-0.5 pl-2">
      <code className="min-w-0 select-text font-mono text-xs">{command}</code>
      <CopyButton value={command} label="Copy sign-in command" size="icon-xs" />
    </span>
    <Button size="sm" variant="link" onClick={() => discover(true)} disabled={busy}>Refresh after signing in</Button>
  </div>
}

export function AgentRow({ a, onAsked, open, setOpen }: { a: Agent; onAsked: () => void; open: boolean; setOpen: (open: boolean) => void }) {
  const { choose, discover, busy, checkingSignIn, preference, stale, readings, peek, read, choice, reading: current, claudeLogin, loginClaude } = useAgentChoice()
  const details = useId(), now = useNow()
  const isDefault = a.id === preference?.agent
  const ready = readyAgent(a)
  const program = ready && a.kind === "program" ? a.id : null
  const namedProfile = a.profile && a.profile.id !== "default"
  const signedOut = a.kind === "program" && a.installed && a.signedIn === false
  const browser = signedOut && a.id === "claude"
  const signIn = signedOut && !browser && !namedProfile && a.signIn
  const account = a.profile?.id ?? "default"
  const auth = a.id === "claude" ? claudeLogin : null
  const pending = signingIn(auth)
  const activeLogin = auth?.account === account
  const showNotice = pending && (!open || activeLogin) || activeLogin && auth.state === "failed" && browser
  const accounts = a.profile && a.installed
  const uncertain = unconfirmed(a)
  const awaitingLogin = !pending && (browser || uncertain && a.id === "claude") && (open || isDefault)
  // Browser login already tracks completion. A manual sign-in can finish in another window.
  useEffect(() => {
    if (!awaitingLogin) return
    const check = () => discover(true, "claude")
    window.addEventListener("focus", check)
    return () => window.removeEventListener("focus", check)
  }, [awaitingLogin, discover])
  const reading = isDefault ? current : readings[a.id] ?? unread
  const { data, asking } = reading
  const models = data?.models ?? []
  const request = choiceFor(a, preference)
  const names = named(request, models)
  const issue = !ready || isDefault && stale ? unavailable(a) : null
  const limit = program && !issue ? closest(data, request.model, now) : null
  // Just read the cache here. Opening a row never starts a program or sends a test.
  useEffect(() => { if (program) void peek(program) }, [program, peek])

  const subtitle = a.chatgpt ? [a.account, ready && "Using ChatGPT plan"] : a.kind === "server" ? [a.offline ? "Local" : "Server", ready && a.models && count(a.models.length, "model")]
    : [ready && (a.account || (a.signedIn === null ? "Installed" : "Ready")), !isDefault && ready && (names.model ?? data?.usual), !isDefault && ready && names.effort]
  const info = [profileName(a), activeLogin && pending ? "Signing in…" : issue, ...subtitle].filter(Boolean).join(" · ")
  const showModel = isDefault && ready && data?.takesModel !== false
  const load = program && !data && !reading.problem && <Button size="sm" variant="outline" loading={asking} className="justify-self-start" onClick={() => void read(program, "all")}>Load models and usage</Button>
  const setup = !a.chatgpt && !ready && !browser && !signIn && !uncertain && !accounts && a.link
  const hint = uncertain ? a.id === "claude" ? "Yoomi couldn’t confirm your sign-in. It will check again automatically." : a.name + " didn’t return a clear sign-in status. Check again in Agents."
    : a.kind === "server" && !ready && !a.note ? "Start the server with a model, then refresh agents." : a.note
  const facts = [program && "Uses the installed CLI", a.version && `Version ${a.version}`, models.length > 0 && program && count(models.length, "model"), a.kind === "program" && (!ready || !a.account) && a.plans, hint].filter(Boolean)
  const canExpand = accounts || browser || ready || !!facts.length || !!signIn && !isDefault
  const Chevron = open ? ChevronDown : ChevronRight
  return <li id={"provider-" + a.id} tabIndex={-1} className={cn("min-w-0 text-xm [overflow-wrap:anywhere]", isDefault && "rounded-(--radius-panel) border border-border bg-card px-4 py-1")}>
    <div className="flex min-w-0 items-center gap-2 py-2.5">
      <button type="button" aria-label={`${a.name} details`} aria-description={info} aria-expanded={canExpand ? open : undefined} aria-controls={details}
        disabled={!canExpand} className="group flex min-h-8 min-w-0 flex-1 items-center gap-3 rounded-md text-left focus-ring enabled:cursor-pointer" onClick={() => setOpen(!open)}>
        <AgentIcon agent={a} />
        <span className="min-w-0 flex-1">
          <span className="flex flex-wrap items-center gap-x-2 gap-y-1 font-medium">
            <span>{a.name}</span>
            {isDefault && <Badge variant="secondary">Default</Badge>}
          </span>
          {info && <span className={cn("mt-0.5 block text-xs text-muted-foreground", issue && isDefault && "text-warning")}>{info}</span>}
        </span>
        {!open && limit && <span className={cn("hidden items-center gap-2 text-xs tabular-nums text-muted-foreground sm:flex", limit.tone === "full" && "text-destructive", limit.tone === "near" && "text-warning")}
          title={limit.resetsAt ? `Resets ${moment(limit.resetsAt)}` : undefined}>
          <span className="h-1 w-14 overflow-hidden rounded-full bg-track"><span className="block h-full rounded-full bg-current" style={{ width: Math.min(100, limit.used) + "%" }} /></span>
          {limit.name} · {Math.round(limit.used)}% used
        </span>}
        {!open && program && !limit && !!data?.usage?.windows.length && data.usageAt && <span className="hidden items-center gap-1.5 text-xs text-muted-foreground sm:flex"><Gauge aria-hidden="true" className="size-3.5" />Usage · {ago(data.usageAt, now)}</span>}
        {canExpand && <Chevron aria-hidden="true" className="size-4 shrink-0 text-muted-foreground group-hover:text-foreground" />}
      </button>
      {uncertain && !pending && <Button size="sm" variant="outline" loading={checkingSignIn} disabled={busy} onClick={() => discover(true, a.id)}>Check sign-in</Button>}
      {browser && !pending && <Button size="sm" disabled={busy || checkingSignIn} onClick={() => loginClaude(account)}>Sign in</Button>}
      {isDefault ? <Button size="sm" variant="ghost" disabled={busy} onClick={() => choose(null)}>Clear default</Button>
        : ready ? <Button size="sm" variant="outline" aria-label={`Set ${a.name} as default`} disabled={busy} onClick={() => choose(a)}>Set default</Button>
        : browser || uncertain && a.id === "claude" || pending ? null
        : signIn || accounts ? <Button size="sm" variant="outline" aria-expanded={open} aria-controls={details} onClick={() => setOpen(!open)}>{signIn ? "How to sign in" : "Accounts"}</Button>
        : null}
      {setup && !isDefault && <Button asChild size="sm" variant="outline"><a href={setup} target="_blank" rel="noreferrer" aria-label={`Set up ${a.name}`}>Set up<ExternalLink aria-hidden="true" /></a></Button>}
    </div>
    {showNotice && <div className="pb-3 sm:pl-8"><ClaudeLoginNotice /></div>}
    {isDefault && (showModel || signIn || issue && !browser) && <div className="grid min-w-0 gap-2 pb-3 sm:pl-8">
      {signIn ? <SignIn command={signIn} /> : issue && <p className="flex items-start gap-1.5 text-xs text-warning"><TriangleAlert aria-hidden="true" className="size-3.5 shrink-0" />
        {showModel ? `Choose a model to replace ${preference.model ?? "the missing model"}.` : hint || "Finish setup and refresh agents, or choose another default."}</p>}
      {setup && <Button asChild size="sm" variant="outline" className="justify-self-start"><a href={setup} target="_blank" rel="noreferrer">Set up {a.name}<ExternalLink aria-hidden="true" /></a></Button>}
      {showModel && <div className="flex min-w-0 flex-wrap items-center gap-2">
        <ModelPicker label="Default model" agent={a.name} choices={data} asking={asking} complete={a.kind === "server"} value={choice} disabled={busy} size="sm" onChange={next => choose(a, next)} />
        <EffortPicker label="Reasoning effort" model={modelOf(choice, models)} value={choice.effort} disabled={busy} size="sm" onChange={effort => choose(a, { ...choice, effort })} />
        {load}
      </div>}
      {program && !open && reading.problem && <ProblemNote problem={reading.problem} />}
    </div>}
    <div id={details} hidden={!open} className="grid min-w-0 gap-3 pb-3 sm:pl-8">
      {!isDefault && signIn && <SignIn command={signIn} />}
      {browser && !pending && <div className="grid min-w-0 gap-1.5">
        <p className="text-xs leading-5 text-muted-foreground">Claude Code signs in separately from Claude Desktop. Approve access in your browser and Yoomi will reconnect automatically.</p>
        {a.signIn && <TerminalFallback command={a.signIn} label="Copy sign-in command" customConfig={a.customConfig && !namedProfile}
          busy={busy || checkingSignIn} check={() => discover(true, a.id)} />}
      </div>}
      {open && accounts && <AgentAccounts agent={a} />}
      {!!facts.length && <p className="text-xs leading-5 text-muted-foreground">{facts.join(" · ")}</p>}
      {a.models && !!a.models.length && <p className="text-xs text-muted-foreground">{a.models.map(id => a.modelNames?.[id] ?? id).join(", ")}</p>}
      {!isDefault && load}
      {program && !load && open && <PlanUsage agent={a.name} reading={reading} model={request.model} onAgain={() => void read(program, "all")} columns account={a.account} />}
      {ready && !issue && <TestAgent key={JSON.stringify([request.model, request.effort])} agent={a} choice={request} onAsked={onAsked} />}
    </div>
  </li>
}
