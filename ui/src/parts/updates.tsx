import { createContext, useContext, useEffect, useState, type ReactNode } from "react"
import { ArrowUpCircle, ArrowUpRight, CheckCircle2, ChevronRight, CircleAlert, Download, Minus } from "lucide-react"
import { Popover } from "radix-ui"
import { call } from "@/api"
import { Button } from "@/components/ui/button"
import { menuPanel } from "@/components/ui/menu-styles"
import { Progress } from "@/components/ui/progress"
import { useSidebar } from "@/components/ui/sidebar"
import { cn } from "@/lib/utils"

type Phase = "idle" | "checking" | "current" | "available" | "downloading" | "ready" | "applying" | "opened" | "revealed" | "error"
type UpdateState = {
  automatic: boolean; busy: boolean
  // Runtime 8 checks hourly and reports its last successful check.
  autoDownload?: boolean; checked?: number; unreachable?: boolean
  // Older shells only report the two fields above and own the entire check flow.
  phase?: Phase; current?: string; version?: string; size?: number; percent?: number
  kind?: "restart" | "dmg" | "windows" | "installer" | "appimage"
  failed?: "checking" | "downloading" | "applying"
}

declare global {
  interface Window {
    bluefoldUpdates?: {
      read(): Promise<UpdateState>
      setAutomatic(value: boolean): Promise<UpdateState>
      setAutoDownload?(value: boolean): Promise<UpdateState>
      check(): Promise<void>
      download?(): Promise<void>
      cancel?(): Promise<void>
      apply?(): Promise<void>
      subscribe(listener: (state: UpdateState, reveal?: boolean) => void): () => void
    }
  }
}

function useDesktopUpdates(training: boolean) {
  const bridge = window.bluefoldUpdates
  const [state, setState] = useState<UpdateState>()
  const [error, setError] = useState("")
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (!bridge) return
    let reading = true
    const stop = bridge.subscribe((next, reveal) => {
      reading = false
      setState(next)
      setError("")
      if (next.phase === "idle") setOpen(false)
      else if (reveal && !document.querySelector('[aria-modal=true], [data-slot=dialog-content], [role=alertdialog]')) setOpen(true)
    })
    bridge.read().then(next => { if (reading) setState(next) },
      () => { if (reading) setError("Could not read update settings. Try again.") })
    return () => { reading = false; stop() }
  }, [bridge])

  async function request(action: () => Promise<unknown>) {
    setError("")
    try { await action() }
    catch { setError("Could not reach the desktop updater. Try again.") }
  }

  async function install() {
    if (!bridge?.apply || training) return
    // A different project can hold the local training lock.
    try {
      if (await call<boolean>("local_training_active")) {
        setError("Local training is running. Finish or stop it before updating.")
        return
      }
    } catch {
      setError("Couldn’t check for local training. Try again.")
      return
    }
    // Give editors the same opportunity to protect unsaved work as on normal close.
    if (!window.dispatchEvent(new Event("beforeunload", { cancelable: true }))) {
      setError("Save or discard your changes before updating.")
      return
    }
    void request(bridge.apply)
  }

  return { bridge, state, error, request, open, setOpen, training, install,
    setAutomatic: (value: boolean) => bridge && request(async () => setState(await bridge.setAutomatic(value))),
    setAutoDownload: (value: boolean) => request(async () => setState(await bridge!.setAutoDownload!(value))),
    retryRead: () => bridge && request(async () => setState(await bridge.read())) }
}

const Updates = createContext<ReturnType<typeof useDesktopUpdates> | null>(null)
export function UpdateProvider({ training, children }: { training: boolean; children: ReactNode }) {
  return <Updates.Provider value={useDesktopUpdates(training)}>{children}</Updates.Provider>
}
export function useUpdates() {
  return useContext(Updates)!
}

function installLabel(kind: UpdateState["kind"]) {
  if (kind === "restart") return "Restart to update"
  if (kind === "appimage") return "Show AppImage"
  if (kind === "windows") return "Quit and install"
  return "Open installer"
}

function describe({ phase, kind, failed }: UpdateState, training: boolean) {
  switch (phase) {
    case "available": return kind === "restart" ? "Keep working while it downloads. Restart when you’re ready."
      : kind === "appimage" ? "Download now and replace your AppImage later."
      : "Download in the background. Open the installer when you’re ready."
    case "ready": case "opened": case "revealed":
      if (training) return "Wait for local training to finish or stop the run first. Your download is saved."
      if (phase === "revealed") return kind === "appimage" ? "Quit Yoomi and replace your old AppImage with the downloaded file." : "Open the downloaded file in the folder to finish installing."
      if (phase === "opened") return kind === "dmg" ? "Quit Yoomi, drag it to Applications and reopen it from there." : "Follow the installer steps, then reopen Yoomi."
      if (kind === "restart") return "Save your work before restarting. You can also update later."
      if (kind === "windows") return "Save your work and stop local training. Yoomi will quit when the installer opens."
      if (kind === "appimage") return "Quit Yoomi before replacing your current AppImage."
      return "Save your work and stop local training before installing."
    case "error": return failed === "downloading" ? "Check your connection and free space, then try the download again."
      : failed === "applying" ? "Check for updates again to verify the download. Your current version is unchanged."
      : "Check your connection and try again, or download the latest release from GitHub."
  }
}

const titles = {
  idle: "Updates", checking: "Checking for updates…", current: "Yoomi is up to date",
  available: "Update available", downloading: "Downloading update", ready: "Ready to install",
  applying: "Verifying update…", opened: "Installer opened", revealed: "Download located", error: "Update unavailable",
}

export function UpdateDetails({ minimize }: { minimize?: () => void }) {
  const { bridge, state, training, install, request, error } = useUpdates()
  const [confirmExit, setConfirmExit] = useState(false)
  useEffect(() => { setConfirmExit(false) }, [state?.version, state?.phase])
  if (!bridge || !state?.phase || state.phase === "idle") return null
  const { phase, size, version, percent, kind, failed } = state
  const ready = phase === "ready" || phase === "opened" || phase === "revealed"
  const downloading = phase === "downloading"
  const title = phase === "error" && failed === "downloading" ? "Download failed"
    : phase === "error" && failed === "applying" ? "Couldn’t install update"
    : downloading && percent === 100 ? titles.applying : titles[phase]
  const notes = version && phase !== "checking" && failed !== "checking"
  const text = confirmExit && !training ? "Restarting or quitting will discard unsaved edits. Save any drafts you want to keep." : describe(state, training)
  function apply() {
    // Research keeps the editor mounted while you work on other pages.
    const quits = kind === "windows" || kind === "restart"
    const hasDraft = [...document.querySelectorAll<HTMLTextAreaElement>("main textarea:not([readonly])")].some(field => field.value.trim())
    if (quits && hasDraft && !confirmExit) setConfirmExit(true)
    else void install()
  }
  const { cancel, download } = bridge
  const retry = failed === "downloading" ? download : bridge.check
  return <div className="grid min-w-0 gap-3 text-xm">
    <div className="flex items-start gap-2.5">
      <img alt="" src="/icon.svg" className="size-9 rounded-lg border border-border bg-background p-0.5" />
      <div role="status" className="min-w-0 flex-1">
        <div className="font-semibold">{title}</div>
        <div className="text-xs text-muted-foreground tabular-nums">Yoomi {notes ? version : state.current}
          {notes && size && !ready ? " · " + (size / 1048576).toFixed(1) + " MB" : ""}</div>
      </div>
      {minimize && <Button size="icon-xs" variant="ghost" className="-mt-1 -mr-1 text-muted-foreground"
        aria-label="Minimize update" onClick={minimize}><Minus aria-hidden="true" /></Button>}
    </div>
    {(downloading || phase === "checking" || phase === "applying") && <div className="flex items-center gap-3">
      <Progress className="h-1.5 [&>div]:bg-(--action)" aria-label="Update progress" value={percent} />
      {downloading && <span className="text-xs tabular-nums">{percent}%</span>}
    </div>}
    {text && <p className="text-pretty text-muted-foreground">{text}</p>}
    <div className="flex flex-wrap items-center justify-end gap-1.5 empty:hidden">
      {(notes || phase === "error") && <Button asChild size="xs" variant="link" className="mr-auto text-muted-foreground">
        <a href={"https://github.com/yoomi-labs/yoomi/releases/" + (notes ? "tag/v" + version : "latest")}
          target="_blank" rel="noreferrer">{notes ? "Release notes" : "View releases"}<ArrowUpRight aria-hidden="true" /></a>
      </Button>}
      {confirmExit && !training ? <Button variant="ghost" size="sm" onClick={() => setConfirmExit(false)}>Cancel</Button>
        : minimize && (phase === "available" || ready || phase === "error") &&
        <Button variant="ghost" size="sm" onClick={minimize}>Later</Button>}
      {minimize && phase === "current" && <Button variant="outline" size="sm" onClick={minimize}>Done</Button>}
      {(phase === "checking" || downloading) && cancel &&
        <Button variant="outline" size="sm" onClick={() => void request(cancel)}>Cancel</Button>}
      {phase === "available" && download && <Button size="sm" onClick={() => void request(download)}>Download</Button>}
      {ready && <Button size="sm" disabled={training} onClick={event => { if (event.detail < 2) apply() }}>{confirmExit ? (kind === "windows" ? "Quit and install" : "Restart now") : installLabel(kind)}</Button>}
      {phase === "error" && retry && <Button size="sm" onClick={() => void request(retry)}>Try again</Button>}
    </div>
    {minimize && error && <p role="alert" className="text-xs text-destructive">{error}</p>}
  </div>
}

// When the sidebar turns into a drawer, keep the same control visible in the toolbar.
export function UpdatePill({ toolbar = false }: { toolbar?: boolean }) {
  const { mobile, collapsed } = useSidebar()
  const { state, open, setOpen } = useUpdates()
  const phase = state?.phase
  if (mobile !== toolbar || !phase || phase === "idle" || (!open && (phase === "checking" || phase === "current"))) return null
  const ready = ["ready", "opened", "revealed"].includes(phase)
  const Icon = ready ? CheckCircle2 : phase === "error" ? CircleAlert : phase === "downloading" ? Download : ArrowUpCircle
  const label = phase === "downloading" ? "Downloading " + state.percent + "%" : ready ? "Update ready"
    : phase === "error" ? "Update failed" : phase === "current" ? "Up to date" : titles[phase]
  const compact = toolbar || collapsed
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <Popover.Trigger asChild>
      <button type="button" aria-label={label} title={label}
        className={cn("relative flex h-8 shrink-0 items-center gap-2 overflow-hidden rounded-lg bg-(--selection-tint) text-xm font-medium focus-ring-inset hover:bg-control-hover",
          compact ? "w-8 justify-center" : "mt-2 w-full px-2")}>
        <Icon aria-hidden="true" className={cn("size-4 shrink-0", ready ? "text-success" : phase === "error" ? "text-destructive" : "text-(--action) dark:text-foreground")} />
        {!compact && <><span className="truncate tabular-nums">{label}</span><ChevronRight aria-hidden="true" className="ml-auto size-3.5 shrink-0 text-muted-foreground" /></>}
        {phase === "downloading" && <span className="absolute bottom-0 left-0 h-0.5 bg-(--action)" style={{ width: state.percent + "%" }} />}
      </button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content align={toolbar ? "end" : "start"} side={toolbar ? "bottom" : "top"} sideOffset={8} collisionPadding={8}
        aria-label="Yoomi update" className={cn(menuPanel, "max-h-(--radix-popover-content-available-height) w-80 max-w-[calc(100vw-1rem)] bg-popover p-4")}>
        <UpdateDetails minimize={() => setOpen(false)} />
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
