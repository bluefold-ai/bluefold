import { useEffect, useId, useRef, useState, type ReactNode } from "react"
import { ArrowUpRight, Bell, Bot, Check, ChevronDown, ChevronRight, CircleArrowDown, Monitor, Moon, RotateCcw, Search, ShieldCheck, SlidersHorizontal, Sun, Workflow, X } from "lucide-react"
import { RadioGroup, Tabs } from "radix-ui"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { completeOnTab } from "@/lib/completion"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Switch } from "@/components/ui/switch"
import { useMediaQuery } from "@/lib/use-media-query"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"
import { colorThemes, defaults, usePreferences, type Preferences } from "@/parts/preferences"
import { ReadingBackground } from "@/parts/reading-background"
import { UpdateDetails, useUpdates } from "@/parts/updates"
import { AgentSettings } from "@/parts/settings-agents"
import { useNow } from "@/parts/agent-choice"
import { ago } from "@/lib/words"

const sections = [
  ["Appearance", Monitor], ["General", SlidersHorizontal], ["Agents", Bot],
  ["Workflows", Workflow], ["Notifications", Bell], ["Privacy", ShieldCheck], ["Updates", CircleArrowDown],
] as const

const hint = "text-xs leading-4 text-muted-foreground"

function Row({ label, description, children }: { label: string; description?: ReactNode; children: ReactNode }) {
  return <div className="settings-row" data-setting={label}>
    <div className="grid min-w-0 gap-1">
      <span className="text-xm font-medium">{label}</span>
      {description && <span className={hint}>{description}</span>}
    </div>
    {children}
  </div>
}

type ToggleKey = "sidebarCollapsed" | "showRecent" | "rememberLogs" | "reduceMotion" | "openReadingAssistant"
  | "automaticAnnouncements" | "taskNotifications" | "notificationBanners"
function Toggle({ name, label, description }: { name: ToggleKey; label: string; description?: string }) {
  const { prefs, update } = usePreferences()
  const id = useId()
  return <div className="flex items-center justify-between gap-4 py-2.5" data-setting={label}>
    <div className="grid gap-1">
      <label className="cursor-pointer text-xm font-medium" htmlFor={id}>{label}</label>
      {description && <p id={id + "-hint"} className={hint}>{description}</p>}
    </div>
    <Switch id={id} checked={prefs[name]} aria-describedby={description ? id + "-hint" : undefined}
      onCheckedChange={checked => update({ [name]: checked })} />
  </div>
}

function Choice<K extends Exclude<keyof Preferences, ToggleKey>>({ name, label, description, options }: {
  name: K; label: string; description?: ReactNode; options: [Preferences[K], string][]
}) {
  const { prefs, update } = usePreferences()
  return <Row label={label} description={description}>
    <span className="relative grid min-w-0">
      <select className="settings-select focus-ring" aria-label={label} value={prefs[name]} onChange={e => {
        const option = options[e.currentTarget.selectedIndex]
        update({ [name]: option[0] })
      }}>
        {options.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
      </select>
      <ChevronDown aria-hidden="true" className="pointer-events-none absolute top-1/2 right-2 size-3.5 -translate-y-1/2 text-muted-foreground" />
    </span>
  </Row>
}

function Reset({ keys }: { keys: (keyof Preferences)[] }) {
  const { prefs, update } = usePreferences()
  return <div className="pt-3">
    <Button variant="ghost" size="sm" className="-ml-2.5 text-muted-foreground" disabled={keys.every(k => prefs[k] === defaults[k])}
      onClick={() => update(Object.fromEntries(keys.map(k => [k, defaults[k]])))}>
      <RotateCcw aria-hidden="true" className="size-3.5" />Restore defaults
    </Button>
  </div>
}

function Appearance() {
  const { prefs, update } = usePreferences()
  return <>
    <Row label="Mode">
      <SegmentedControl aria-label="Mode" value={prefs.theme} className="appearance-mode"
        onValueChange={theme => update({ theme: theme as Preferences["theme"] })}>
        <SegmentedControlItem value="system"><Monitor aria-hidden="true" />System</SegmentedControlItem>
        <SegmentedControlItem value="light"><Sun aria-hidden="true" />Light</SegmentedControlItem>
        <SegmentedControlItem value="dark"><Moon aria-hidden="true" />Dark</SegmentedControlItem>
      </SegmentedControl>
    </Row>
    <div className="@container py-3" data-setting="Color theme">
      <h3 className="text-xm font-medium">Color theme</h3>
      <RadioGroup.Root aria-label="Color theme" value={prefs.colorTheme} className="grid grid-cols-2 gap-3 pt-2.5 @[430px]:grid-cols-4"
        onValueChange={colorTheme => update({ colorTheme: colorTheme as Preferences["colorTheme"] })}>
        {colorThemes.map(([value, label]) =>
          <RadioGroup.Item key={value} value={value} className="theme-option focus-ring">
            <span className="theme-swatch" data-color-theme={value} aria-hidden="true">
              <span className="theme-rail" /><span className="theme-page" />
            </span>
            <span className="inline-flex items-center justify-center gap-1">
              {prefs.colorTheme === value && <Check aria-hidden="true" className="size-3.5" />}{label}
            </span>
          </RadioGroup.Item>)}
      </RadioGroup.Root>
    </div>
    <div className="py-1 [&>.settings-row]:py-1!">
      <Choice name="font" label="Interface font" description="Aa Bb Cc · 0123456789" options={[["system", "System default"], ["inter", "Inter"], ["serif", "Serif"], ["mono", "Monospace"]]} />
      <Choice name="fontSize" label="Text size" options={[12, 13, 14, 15, 16].map(size => [size, size + " px" + (size === 13 ? " (default)" : "")])} />
      <Row label="Reading background" description="Papers, PDFs and blog posts">
        <div className="w-60 max-w-full"><ReadingBackground compact /></div>
      </Row>
      <Choice name="readingFont" label="Reading font" description="Papers, blog posts and research reports" options={[["app", "Interface font"], ["serif", "Serif"]]} />
      <Choice name="readingSize" label="Reading size" options={[15, 17, 19, 21, 23].map(size => [size, size + " px" + (size === 17 ? " (default)" : "")])} />
      <Choice name="readingWidth" label="Reading width" options={[["compact", "Compact"], ["wide", "Wide (default)"], ["full", "Full"]]} />
      <Choice name="readingSpacing" label="Line spacing" options={[["tight", "Tight"], ["normal", "Normal (default)"], ["relaxed", "Relaxed"]]} />
      <Choice name="codeFont" label="Code font" description={<code className="font-mono">run_018 · 1,024 tokens</code>} options={[["system", "System mono"], ["menlo", "Menlo"], ["consolas", "Consolas"], ["courier", "Courier New"]]} />
    </div>
    <Toggle name="reduceMotion" label="Reduce motion" />
    <Reset keys={["theme", "colorTheme", "font", "fontSize", "readingBackground", "readingFont", "readingSize", "readingWidth", "readingSpacing", "codeFont", "reduceMotion"]} />
  </>
}

function General({ close }: { close: () => void }) {
  const windows = useNativeWindows()
  const shortcuts = windows ? [["tools", "Tools"]] : [["tools", "Tools"], ["models", "Models"], ["computers", "Computers"]]
  return <>
    <Choice name="startPage" label="Open on launch" options={[["home", "Home"], ["experiments", "Experiments"], ["eval", "Monitor"], ["runs", "Runs"], ["research", "Research"]]} />
    <Choice name="workspace" label="Home workspace" options={[["training", "Post-training"], ["inference", "Inference"], ["agent", "Agent"]]} />
    {!windows && <Choice name="homeMode" label="Default Home mode" description="Applies to the Agent workspace."
      options={[["manual", "Manual"], ["agent", "Agent"]]} />}
    <Choice name="researchTab" label="Research starts in"
      options={[["discover", "Inbox"], ["library", "Library"], ["questions", "Questions"], ["compare", "Search & compare"], ["deep", "Deep research"]]} />
    {!windows && <Toggle name="openReadingAssistant" label="Open assistant on selection" description="When reading papers and blog posts." />}
    <Toggle name="sidebarCollapsed" label="Compact sidebar" description="Show only icons when docked." />
    <div data-setting="Manage workspace" className="grid gap-1 py-3">
      <h3 className="text-xm font-medium">Manage workspace</h3>
      <div className="-ml-2.5 flex flex-wrap gap-1">
        {shortcuts.map(([page, text]) => <Button key={page} size="sm" variant="ghost" asChild>
          <a href={at(page)} onClick={close}>{text}<ChevronRight className="size-3.5 text-muted-foreground" aria-hidden="true" /></a>
        </Button>)}
      </div>
    </div>
    <Reset keys={windows ? ["startPage", "workspace", "researchTab", "sidebarCollapsed"] : ["startPage", "workspace", "homeMode", "researchTab", "openReadingAssistant", "sidebarCollapsed"]} />
  </>
}

function Workflows() {
  const windows = useNativeWindows()
  return <>
    <Choice name="liveRefresh" label="Live trace refresh" options={[1, 2, 5, 10].map(s => [s, s === 1 ? "1 second" : s + " seconds"])} />
    <Choice name="logRefresh" label="Training log refresh"
      options={[2, 5, 10, 30].map(s => [s, s + " seconds"])} />
    {windows ? <p className={hint + " py-3"}>Restart with WSL 2 to run external workflows and train models.</p>
      : <Choice name="workflowAttempts" label="Workflow attempts" description="Runs per case. Check total calls before approving."
        options={[1, 2, 3, 4, 5].map(n => [n, n === 1 ? "1 attempt" : n + " attempts"])} />}
    <Reset keys={windows ? ["liveRefresh", "logRefresh"] : ["liveRefresh", "logRefresh", "workflowAttempts"]} />
  </>
}

export function AnnouncementToggle() {
  return <Toggle name="automaticAnnouncements" label="Official announcements" description="Check GitHub every 15 minutes while Yoomi is open. No account or project data is sent." />
}

export function NotificationSettings() {
  return <>
    <AnnouncementToggle />
    <Toggle name="taskNotifications" label="Background tasks" description="Save results from downloads, benchmarks and other background tasks across projects." />
    <Toggle name="notificationBanners" label="In-app banners" description="Show a brief alert for new messages. Turning this off keeps them in your inbox." />
  </>
}

function Privacy() {
  return <>
    <Toggle name="showRecent" label="Show recent activity on Home" description="Include recent experiments, runs, agent tasks and suggested next steps." />
    <Toggle name="rememberLogs" label="Remember log paths" description="Save up to six paths locally. Turning this off clears only the list." />
    <p className={hint + " py-3"}>Yoomi saves preferences locally. Agent requests and workflow runs still require your approval.</p>
    <Reset keys={["showRecent", "rememberLogs"]} />
  </>
}

function Updates({ version }: { version?: string }) {
  const { bridge, state, error, request, setAutomatic, setAutoDownload, retryRead } = useUpdates()
  const now = useNow()
  const desktop = navigator.userAgent.includes("BluefoldDesktop/")
  const dev = navigator.userAgent.includes("BluefoldSettings/") && !bridge
  const checking = state?.phase === "checking" || (!state?.phase && state?.busy)
  const status = [
    version && "Version " + (state?.current ?? version),
    state?.checked && "Last checked " + ago(new Date(state.checked).toISOString(), now),
    state?.unreachable && state.automatic && "Couldn’t reach GitHub, will try again soon",
  ].filter(Boolean).join(" · ")
  return <>
    <Row label={dev ? "Yoomi Dev" : "Yoomi"} description={status}>
      {bridge ? <Button variant="outline" size="sm" disabled={(!state && !error) || state?.busy}
        onClick={() => state ? void request(bridge.check) : void retryRead()}>{checking ? "Checking…" : !state && error ? "Retry" : "Check for Updates…"}</Button>
        : <Button asChild variant="outline" size="sm"><a href="https://github.com/yoomi-labs/yoomi/releases/latest" target="_blank" rel="noreferrer">View releases<ArrowUpRight aria-hidden="true" /></a></Button>}
    </Row>
    {state?.phase && state.phase !== "idle" && <div className="py-3"><UpdateDetails /></div>}
    {bridge ? <>
      <Row label="Automatically check for updates" description={"Check GitHub " +
        (bridge.setAutoDownload ? "after launch and every hour" : "daily") + " while Yoomi is open. You decide when to install."}>
        <Switch aria-label="Automatically check for updates" disabled={!state}
          checked={state?.automatic ?? false} onCheckedChange={setAutomatic} />
      </Row>
      {bridge.setAutoDownload && <Row label="Download app updates automatically"
        description="Get small updates ready in the background. Full installers wait for your click. Yoomi never restarts by itself.">
        <Switch aria-label="Download app updates automatically" disabled={!state?.automatic}
          checked={!!state?.automatic && !!state.autoDownload} onCheckedChange={setAutoDownload} />
      </Row>}
    </> : <p className={hint + " py-3"}>{dev ? "Automatic updates are off in development builds."
      : desktop ? "Use Yoomi → Check for Updates… in the application menu. Install the latest desktop app to manage updates here."
      : "Use the desktop app to check for updates and install them in Yoomi."}</p>}
    {error && <p role="alert" className="py-3 text-xs text-destructive">{error}</p>}
  </>
}

type Section = typeof sections[number][0]

// Search the control names without mounting provider settings or checking for updates.
function settingsIndex(windows: boolean): Record<Section, string[]> {
  return {
    Appearance: ["Mode", "Color theme", "Interface font", "Text size", "Reading background", "Reading font", "Reading size", "Reading width", "Line spacing", "Code font", "Reduce motion"],
    General: ["Open on launch", "Home workspace", ...windows ? [] : ["Default Home mode"], "Research starts in", ...windows ? [] : ["Open assistant on selection"], "Compact sidebar", "Manage workspace"],
    Agents: windows ? ["WSL 2"] : ["Default agent", "Model", "Reasoning effort", "Manage agents"],
    Workflows: ["Live trace refresh", "Training log refresh", ...windows ? [] : ["Workflow attempts"]],
    Notifications: ["Official announcements", "Background tasks", "In-app banners"],
    Privacy: ["Show recent activity on Home", "Remember log paths"],
    Updates: ["Yoomi", ...window.bluefoldUpdates ? ["Automatically check for updates"] : [],
      ...window.bluefoldUpdates?.setAutoDownload ? ["Download app updates automatically"] : []],
  }
}

function SettingsPanel({ close, query, search }: { close: () => void; query: string; search: (next: string) => void }) {
  const { saving, error, retry } = usePreferences()
  const { data: version } = useCall<string>("version")
  const compact = useMediaQuery("(max-width: 640px)")
  const [section, setSection] = useState("Appearance")
  const windows = useNativeWindows()
  const input = useRef<HTMLInputElement>(null)
  const content = useRef<HTMLDivElement>(null)
  const [cursor, setCursor] = useState(0)
  const index = settingsIndex(windows)
  const needle = query.trim().toLowerCase()
  const results = needle ? sections.flatMap(([name]) => index[name].flatMap(label => {
    const text = [name, label, label === "Mode" ? "system light dark" : "", label === "Color theme" ? colorThemes.flat().join(" ") : ""].join(" ").toLowerCase()
    return needle.split(/\s+/).every(word => text.includes(word)) ? [{ name, label }] : []
  })) : []
  const active = cursor < results.length ? cursor : 0
  const id = useId()
  useEffect(() => {
    if (needle) document.getElementById(id + active)?.scrollIntoView({ block: "nearest" })
  }, [id, active, needle])
  function open({ name, label }: { name: string; label: string }) {
    search("")
    setSection(name)
    requestAnimationFrame(() => {
      const pane = content.current?.querySelector<HTMLElement>('[role="tabpanel"]:not([hidden])')
      const row = pane?.querySelector<HTMLElement>('[data-setting="' + label + '"]')
      const control = row?.querySelector<HTMLElement>('select, button:not([disabled]), a') ?? pane
      control?.focus({ preventScroll: true })
      row?.scrollIntoView({ block: "center" })
    })
  }
  return <Tabs.Root value={section} onValueChange={name => { search(""); setSection(name) }} orientation={compact ? "horizontal" : "vertical"} className="settings-layout"
    onKeyDown={event => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "f") {
        event.preventDefault()
        input.current?.focus()
        input.current?.select()
      }
    }}>
    <div className="settings-nav">
      <DialogTitle className="px-2.5 text-[.9375rem] font-semibold">Settings</DialogTitle>
      <DialogDescription className="sr-only">Manage local preferences, agents and desktop updates.</DialogDescription>
      <Tabs.List aria-label="Settings sections" className="settings-tabs">
        {sections.map(([name, Icon]) => <Tabs.Trigger className="focus-ring-inset" value={name} key={name} onClick={() => search("")}>
          <Icon className="size-4" aria-hidden="true" />{name}
        </Tabs.Trigger>)}
      </Tabs.List>
      {version && <span className="mt-auto hidden px-2.5 pb-1 text-xs text-muted-foreground min-[641px]:block">Yoomi {version}</span>}
    </div>
    <div ref={content} className="flex min-h-0 min-w-0 flex-col">
      <header className="settings-header">
        <h2 className="text-[.9375rem] font-semibold max-[640px]:sr-only">{section}</h2>
        <div role="status" className="ml-auto text-xs text-muted-foreground empty:hidden">{saving && "Saving…"}</div>
        <div className="relative ml-auto min-w-0 flex-1 min-[641px]:max-w-52">
          <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
          <Input size="sm" ref={input} type="text" role="combobox" aria-label="Search settings" placeholder="Search settings"
            autoComplete="off" spellCheck={false} aria-controls={needle ? id : undefined} aria-expanded={!!needle} aria-autocomplete="list"
            aria-activedescendant={results.length ? id + active : undefined} className="px-7 text-xm md:text-xm"
            value={query} onChange={e => { search(e.target.value); setCursor(0) }}
            onKeyDown={event => {
              if (event.nativeEvent.isComposing || !results.length) return
              if (event.key === "Tab") completeOnTab(event, results[active].label)
              else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                event.preventDefault()
                setCursor((active + (event.key === "ArrowDown" ? 1 : -1) + results.length) % results.length)
              } else if (event.key === "Enter") { event.preventDefault(); open(results[active]) }
            }} />
          {query && <Button variant="ghost" size="icon-xs" className="absolute top-1/2 right-1 -translate-y-1/2" aria-label="Clear search"
            onClick={() => { search(""); input.current?.focus() }}><X /></Button>}
        </div>
        <DialogClose asChild><Button aria-label="Close" variant="ghost" size="icon-sm"><X aria-hidden="true" /></Button></DialogClose>
      </header>
      {error && <div role="alert" className="mx-5 flex items-center gap-2 border-b border-border py-2 text-xs">
        {error}<Button size="sm" variant="outline" onClick={retry}>Retry</Button>
      </div>}
      {needle && <div className="min-h-0 overflow-y-auto px-4 pb-4">
        <div id={id} role="listbox" aria-label="Matching settings">
          {results.map(({ name, label }, i) => <button key={name + label} role="option" id={id + i} aria-selected={i === active} tabIndex={-1}
            onMouseMove={() => setCursor(i)} onClick={() => open({ name, label })}
            className="flex min-h-9 w-full items-center justify-between gap-2 rounded-md px-2 py-1 text-left text-xm aria-selected:bg-muted">
            {label}<span className="text-xs text-muted-foreground">{name}
              {i === active && query !== label && <kbd aria-hidden className="ml-2 rounded border px-1">Tab</kbd>}</span>
          </button>)}
        </div>
        {!results.length && <p role="status" className="p-2 text-xm text-muted-foreground">No matching settings</p>}
      </div>}
      {!needle && sections.map(([name]) => <Tabs.Content key={name} value={name} className="settings-content focus-ring-inset">
        {name === "Appearance" ? <Appearance /> : name === "General" ? <General close={close} />
          : name === "Agents" ? <AgentSettings close={close} /> : name === "Workflows" ? <Workflows />
          : name === "Notifications" ? <><NotificationSettings /><Reset keys={["automaticAnnouncements", "taskNotifications", "notificationBanners"]} /></>
          : name === "Privacy" ? <Privacy /> : <Updates version={version} />}
      </Tabs.Content>)}
    </div>
  </Tabs.Root>
}

/** Keep the keyboard and desktop menu actions available when the sidebar is hidden. */
export function SettingsDialog({ open, setOpen }: { open: boolean; setOpen: (open: boolean) => void }) {
  const returnTo = useRef<HTMLElement | null>(null)
  const [query, search] = useState("")
  useEffect(() => { if (!open) search("") }, [open])
  const mac = navigator.userAgent.includes("Macintosh")
  useEffect(() => {
    function show() {
      if (document.querySelector('[role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]')) return
      returnTo.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
      setOpen(true)
    }
    function shortcut(event: KeyboardEvent) {
      if (event.key !== "," || event.defaultPrevented || event.repeat || event.altKey || event.shiftKey || !(mac ? event.metaKey : event.ctrlKey)) return
      event.preventDefault()
      show()
    }
    const command = (event: Event) => { if ((event as CustomEvent).detail === "settings") show() }
    window.addEventListener("bluefold-navigation", command)
    if (!navigator.userAgent.includes("BluefoldSettings/")) window.addEventListener("keydown", shortcut)
    return () => {
      window.removeEventListener("bluefold-navigation", command)
      window.removeEventListener("keydown", shortcut)
    }
  }, [mac, setOpen])
  return <Dialog open={open} onOpenChange={setOpen}>
    <DialogContent className="settings-dialog" showCloseButton={false} onEscapeKeyDown={e => { if (query) { e.preventDefault(); search("") } }} onCloseAutoFocus={event => {
      event.preventDefault()
      const source = document.getElementById("settings-trigger")
      const menu = document.querySelector<HTMLElement>('[data-slot="sidebar-trigger"][aria-label="Open sidebar"]')
      const target = returnTo.current?.isConnected ? returnTo.current : source ?? menu
      returnTo.current = null
      target?.focus()
    }}>
      <SettingsPanel query={query} search={search} close={() => setOpen(false)} />
    </DialogContent>
  </Dialog>
}
