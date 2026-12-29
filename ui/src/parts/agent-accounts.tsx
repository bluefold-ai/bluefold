import { useEffect, useEffectEvent, useId, useRef, useState } from "react"
import { Check, FolderOpen, Plus, RotateCw } from "lucide-react"
import { call, useAction, type Agent, type AgentAccountsState } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Switch } from "@/components/ui/switch"
import { toast } from "@/components/ui/toast"
import { moment, until } from "@/lib/words"
import { useNow } from "@/parts/agent-choice"
import { ClaudeLoginNotice, useAgentChoice } from "@/parts/agent-switcher"
import { signingIn } from "@/parts/claude-login"
import { ForgetResource } from "@/parts/resource-controls"
import { ProblemNote } from "@/parts/state"

type Account = AgentAccountsState["accounts"][number]

export function TerminalFallback({ command, label, check, busy, customConfig, toggle }: {
  command: string; label: string; check: () => void; busy: boolean; customConfig?: boolean; toggle?: (shown: boolean) => void
}) {
  return <details className="min-w-0 text-xs" onToggle={event => toggle?.(event.currentTarget.open)}>
    <summary className="w-fit cursor-pointer rounded-sm text-muted-foreground focus-ring hover:text-foreground">Use Terminal instead</summary>
    {customConfig && <p className="mt-1.5 text-muted-foreground">Use the same CLAUDE_CONFIG_DIR as Loopomi in your terminal.</p>}
    <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-2">
      <span className="flex min-w-0 items-start gap-2 rounded-md bg-gray-alpha-100 py-1 pr-1 pl-2">
        <code className="min-w-0 select-text py-0.5 font-mono text-xs whitespace-pre-wrap">{command}</code>
        <CopyButton value={command} label={label} size="icon-xs" />
      </span>
      <Button size="xs" variant="link" disabled={busy} onClick={check}>Check sign-in</Button>
    </div>
  </details>
}

function AddAccount({ agent, busy, add, cancel }: {
  agent: Agent; busy: boolean; add: (name: string, directory?: string) => void; cancel: () => void
}) {
  const [name, setName] = useState("")
  const [existing, setExisting] = useState(false)
  const [directory, setDirectory] = useState("")
  const pick = window.bluefoldChooseAgentFolder
  const browse = useAction()
  const valid = !!name.trim() && (!existing || !!directory.trim())
  const id = useId()
  return <form aria-label={"Add " + agent.name + " account"} autoComplete="off" className="grid min-w-0 gap-2.5 rounded-lg bg-muted/50 p-3"
    onKeyDown={event => { if (event.key === "Escape" && !busy && !event.nativeEvent.isComposing) { event.preventDefault(); event.stopPropagation(); cancel() } }}
    onSubmit={event => { event.preventDefault(); if (valid && !busy) add(name.trim(), existing ? directory.trim() : undefined) }}>
    <fieldset disabled={busy} className="grid min-w-0 gap-2.5">
      <SegmentedControl aria-label="Account source" value={existing ? "existing" : "new"} onValueChange={value => setExisting(value === "existing")}
        disabled={busy} className="h-auto min-h-control-md flex-wrap">
        <SegmentedControlItem value="new" className="text-xs">New sign-in</SegmentedControlItem>
        <SegmentedControlItem value="existing" className="text-xs">Existing folder</SegmentedControlItem>
      </SegmentedControl>
      <div className="flex min-w-0 flex-wrap items-end gap-2.5">
        <div className="grid min-w-0 flex-1 basis-40 gap-1">
          <label className="text-xs font-medium" htmlFor={id}>Account name</label>
          <Input id={id} size="sm" autoFocus required maxLength={60} value={name} onChange={e => setName(e.target.value)} placeholder="Work" />
        </div>
        {existing && <div className="grid min-w-0 flex-[2_1_16rem] gap-1">
          <label className="text-xs font-medium" htmlFor={id + "-dir"}>CLI configuration folder</label>
          <div className="flex min-w-0 gap-1">
            <Input id={id + "-dir"} size="sm" required maxLength={4096} value={directory} spellCheck={false} autoCapitalize="none"
              onChange={e => setDirectory(e.target.value)} placeholder={agent.id === "claude" ? "~/.claude-work" : "~/.codex-work"} />
            {pick && <Button type="button" size="icon-sm" variant="ghost" aria-label="Choose configuration folder" loading={browse.going}
              onClick={() => void browse.run(async () => { const path = await pick(); if (path) setDirectory(path) })}><FolderOpen /></Button>}
          </div>
        </div>}
        <div className="flex items-center gap-1">
          <Button type="submit" size="sm" disabled={!valid || browse.going} loading={busy}>{!existing && agent.id === "claude" ? "Add and sign in" : "Add"}</Button>
          <Button type="button" size="sm" variant="ghost" onClick={cancel}>Cancel</Button>
        </div>
      </div>
      <p className="text-xs leading-5 text-muted-foreground">{existing
        ? "Choose a trusted folder for " + (agent.id === "claude" ? "CLAUDE_CONFIG_DIR" : "CODEX_HOME") + ". Enter a full path or start with ~/."
        : agent.id === "claude" ? "Sign in through your browser. This account gets its own Claude Code profile. Your active account stays the same."
        : "Loopomi will create a separate folder and show the command to sign in through " + agent.name + "."}</p>
      <ProblemNote problem={browse.problem} />
    </fieldset>
  </form>
}

export function AgentAccounts({ agent }: { agent: Agent }) {
  const { accountsChanged, busy, claudeLogin, loginClaude } = useAgentChoice()
  const claude = agent.id === "claude"
  const auth = claude ? claudeLogin : null
  const [state, setState] = useState<AgentAccountsState>()
  const [adding, setAdding] = useState(false)
  const [login, setLogin] = useState<string>()
  const [checked, setChecked] = useState(false)
  const [pending, setPending] = useState("")
  const trigger = useRef<HTMLButtonElement>(null)
  const inFlight = useRef(false)
  const { run, problem, clear } = useAction()
  const now = useNow(), id = useId()
  const { profile } = agent
  const disabled = busy || !!pending || signingIn(auth)
  const rows = state?.accounts ?? []
  const multiple = rows.length > 1
  const checking = pending === "check" || pending === "verified"
  const showingLogin = login ?? (!claude && profile?.id !== "default" && agent.signedIn === false && !adding ? profile?.id : undefined)

  function update(action: string, args: object, key: string, done?: (next: AgentAccountsState) => void) {
    if (inFlight.current) return
    inFlight.current = true
    setPending(key)
    void run(async () => {
      const result = await call<AgentAccountsState>(action, { agent: agent.id, ...args })
      // Mutations return local metadata. Keep the most recent check for each
      // unchanged account instead of showing every other account as signed out.
      setState(key === "check" || key === "verified" ? result : { ...result, accounts: result.accounts.map(row => {
        const known = row.id === profile?.id ? agent : rows.find(old => old.id === row.id)
        return known ? { ...row, signedIn: known.signedIn, account: known.account } : row
      }) })
      done?.(result)
      if (result.switchedFrom) {
        const next = result.accounts.find(row => row.id === result.active)
        if (next) toast.info(`${agent.name} switched from ${result.switchedFrom} to ${next.name} for new requests.`)
      }
      if (key !== "load" && (key !== "verified" || result.switchedFrom)) accountsChanged(agent.id)
    }).finally(() => { inFlight.current = false; setPending("") })
  }

  // Loading the names of saved accounts is local. Check the CLI only when asked
  // or after signing in, including when a user returns to the account panel.
  const sync = useEffectEvent(() => {
    if (!profile || profile.count < 2) { setState(undefined); return }
    if (state?.active === profile.id && rows.length === profile.count && state.autoSwitch === profile.autoSwitch) return
    update("agent_accounts", {}, "load")
  })
  useEffect(() => { sync() }, [agent.id, profile?.id, profile?.count, profile?.autoSwitch])

  function check(key: "check" | "verified" = "check") {
    update("agent_accounts", { refresh: true }, key, result => {
      setChecked(true)
      if (result.accounts.find(row => row.id === login)?.signedIn) setLogin(undefined)
    })
  }
  const verified = useRef<string | undefined>(undefined)
  const afterLogin = useEffectEvent(() => {
    if (auth?.state !== "done" || verified.current === auth.id || disabled || inFlight.current || !multiple) return
    verified.current = auth.id
    if (auth.account !== profile?.id && rows.some(row => row.id === auth.account)) check("verified")
  })
  useEffect(() => { afterLogin() }, [auth, disabled, multiple, profile?.id])
  const returnFromLogin = useEffectEvent(() => { if (!disabled && !adding) check() })
  useEffect(() => {
    if (!showingLogin || !multiple) return
    const onFocus = () => returnFromLogin()
    window.addEventListener("focus", onFocus)
    return () => window.removeEventListener("focus", onFocus)
  }, [showingLogin, multiple])

  function close() {
    setAdding(false)
    clear()
    requestAnimationFrame(() => trigger.current?.focus())
  }
  function add(name: string, directory?: string) {
    update("add_agent_account", { name, directory }, "add", result => {
      close()
      const added = result.accounts.find(row => row.name === name)
      setChecked(false)
      setLogin(added?.managed && !claude ? added.id : undefined)
      if (claude && added?.managed) loginClaude(added.id)
    })
  }
  function row(account: Account) {
    const active = account.id === state?.active
    const current = active && account.id === profile?.id
    const signedIn = current ? agent.signedIn : account.signedIn
    const plan = current ? agent.account : account.account
    const cooldown = account.cooldownUntil && Date.parse(account.cooldownUntil) > now ? account.cooldownUntil : null
    const ownLogin = auth?.account === account.id && !active
    const inBrowser = ownLogin && signingIn(auth)
    const show = showingLogin === account.id || ownLogin && !checked && (auth.state === "failed" || auth.state === "cancelled")
    // An unchecked profile may already be signed in. Offer verification first.
    const canSignIn = !inBrowser && (signedIn === false || (show && !signedIn)) && !(active && (claude || account.id === "default"))
    return <li key={account.id} className="grid min-w-0 gap-1.5 py-2">
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
        <div className="min-w-0 flex-1 basis-36">
          <div className="flex flex-wrap items-center gap-x-2">
            <span className="font-medium">{account.name}</span>
            {active && <span className="inline-flex items-center gap-1 text-xs text-action-ink"><Check className="size-3.5" aria-hidden="true" />Active</span>}
          </div>
          {!inBrowser && <p className="text-xs leading-5 text-muted-foreground">{signedIn ? plan || "Signed in" : signedIn === false || canSignIn ? "Sign-in required" : current || checked ? "Sign-in unconfirmed" : "Not checked"}</p>}
          {cooldown && <p className="text-xs text-warning" title={moment(cooldown)}>Auto-switch skips this account for {until(cooldown, now)}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-1">
          {!active && signedIn === null && !canSignIn && !inBrowser && <Button size="xs" variant="ghost" disabled={disabled} onClick={() => check()}
            aria-label={"Check sign-in for " + account.name}>Check sign-in</Button>}
          {canSignIn && (claude
            ? <Button size="sm" disabled={disabled} aria-label={"Sign in to " + account.name} onClick={() => { setLogin(undefined); void loginClaude(account.id) }}>Sign in</Button>
            : !(active && signedIn === false && show) && <Button size="xs" variant="ghost" disabled={disabled} aria-expanded={show} aria-label={(show ? "Hide sign-in for " : "Sign in to ") + account.name}
              onClick={() => setLogin(show ? undefined : account.id)}>{show ? "Hide" : "Sign in"}</Button>)}
          {!active && <Button size="sm" variant="outline" disabled={disabled || claude && canSignIn} loading={pending === "switch-" + account.id} aria-label={"Switch to " + account.name}
            onClick={() => update("switch_agent_account", { account: account.id }, "switch-" + account.id, () => setLogin(undefined))}>Switch</Button>}
          {account.id !== "default" && <ForgetResource name={account.name} disabled={disabled || active} loading={pending === "forget-" + account.id}
            description="This removes the account from Loopomi. Its configuration folder and CLI sign-in stay on this computer."
            forget={() => update("forget_agent_account", { account: account.id }, "forget-" + account.id, () => { if (show) setLogin(undefined) })} />}
        </div>
      </div>
      {ownLogin && !signedIn && <ClaudeLoginNotice />}
      {claude && canSignIn && <TerminalFallback command={account.signIn} label={"Copy sign-in command for " + account.name}
        toggle={open => setLogin(current => open ? account.id : current === account.id ? undefined : current)} busy={disabled} check={() => check()} />}
      {!claude && show && canSignIn && <div className="grid min-w-0 gap-1.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
          Run in Terminal
          <Button size="xs" variant="link" disabled={disabled} onClick={() => check()}>Check sign-in</Button>
        </div>
        <div className="flex min-w-0 items-start gap-2 rounded-md bg-gray-alpha-100 py-1 pr-1 pl-2">
          <code className="min-w-0 flex-1 select-text py-0.5 font-mono text-xs whitespace-pre-wrap">{account.signIn}</code>
          <CopyButton value={account.signIn} label={"Copy sign-in command for " + account.name} size="icon-xs" />
        </div>
      </div>}
    </li>
  }

  return <section aria-label={agent.name + " accounts"} className="grid min-w-0 gap-2 text-xm [overflow-wrap:anywhere]">
    <div className="flex flex-wrap items-center gap-1">
      <h3 className="mr-auto font-medium">Accounts</h3>
      {(multiple || problem) && <Button size="icon-sm" variant="ghost" disabled={disabled} loading={checking || pending === "load"}
        aria-label="Check accounts" title="Check accounts" onClick={() => check()}><RotateCw /></Button>}
      <Button ref={trigger} size="sm" variant="outline" aria-expanded={adding} disabled={disabled}
        onClick={() => { if (adding) close(); else { clear(); setLogin(undefined); setAdding(true) } }}><Plus aria-hidden="true" />Add account</Button>
    </div>
    {adding && <AddAccount agent={agent} busy={disabled} add={add} cancel={close} />}
    <ProblemNote problem={problem} />
    {multiple && <>
      <ul className="min-w-0 divide-y divide-border border-y">{rows.map(row)}</ul>
      <div className="flex min-w-0 items-start gap-4">
        <div className="min-w-0 flex-1">
          <label htmlFor={id} className="font-medium">{claude ? "Switch accounts automatically" : "Switch automatically at usage limits"}</label>
          <p id={id + "-help"} className="mt-0.5 max-w-[78ch] text-xs leading-5 text-muted-foreground">{claude
            ? "If Claude Code confirms a sign-out or usage limit, use another signed-in account for new requests."
            : `If ${agent.name} reports a limit, your next request can use another signed-in account.`} Loopomi won’t resend the failed request.</p>
        </div>
        <Switch id={id} aria-describedby={id + "-help"} className="mt-0.5" disabled={disabled} checked={state?.autoSwitch ?? false}
          onCheckedChange={enabled => update("set_agent_auto_switch", { enabled }, "auto")} />
      </div>
    </>}
  </section>
}
