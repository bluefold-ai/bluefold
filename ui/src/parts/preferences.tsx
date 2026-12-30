import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { call } from "@/api"
import { toast } from "@/components/ui/toast"

export const colorThemes = [
  ["bluefold", "Yoomi"], ["github", "GitHub"], ["vscode", "VS Code"], ["solarized", "Solarized"],
] as const

export type Preferences = {
  theme: "system" | "light" | "dark"
  colorTheme: typeof colorThemes[number][0]
  font: "system" | "inter" | "serif" | "mono"
  fontSize: number
  readingSize: number
  readingFont: "app" | "serif"
  readingBackground: string
  readingWidth: "compact" | "wide" | "full"
  readingSpacing: "tight" | "normal" | "relaxed"
  openReadingAssistant: boolean
  automaticAnnouncements: boolean
  taskNotifications: boolean
  notificationBanners: boolean
  codeFont: "system" | "menlo" | "consolas" | "courier"
  reduceMotion: boolean
  sidebarCollapsed: boolean
  startPage: "home" | "eval" | "runs" | "research" | "experiments"
  workspace: "agent" | "training" | "inference"
  homeMode: "manual" | "agent"
  showRecent: boolean
  rememberLogs: boolean
  liveRefresh: number
  logRefresh: number
  workflowAttempts: number
  researchTab: "discover" | "deep" | "library" | "questions" | "compare"
}

export const defaults: Preferences = {
  theme: "system", colorTheme: "bluefold", font: "system", fontSize: 13, readingSize: 17, readingFont: "app", readingWidth: "wide",
  readingSpacing: "normal", readingBackground: "auto", openReadingAssistant: true, codeFont: "system", reduceMotion: false,
  sidebarCollapsed: false, startPage: "home", workspace: "training", homeMode: "manual", researchTab: "discover",
  showRecent: true, rememberLogs: true, liveRefresh: 2, logRefresh: 5, workflowAttempts: 1,
  automaticAnnouncements: false, taskNotifications: true, notificationBanners: true,
}

type Changes = Partial<Preferences>
type State = {
  prefs: Preferences
  update: (changes: Changes) => void
  saving: boolean
  error: string
  retry: () => void
}

const PreferencesContext = createContext<State | null>(null)
export function usePreferences() {
  const state = useContext(PreferencesContext)
  if (!state) throw new Error("Missing preferences provider")
  return state
}

// Desktop sessions have a new loopback origin on each launch. Import old browser
// values only for keys the local service has never saved.
function legacy(saved: Changes) {
  const found: Changes = {}
  try {
    const theme = localStorage.getItem("bluefold-theme")
    if (!saved.theme && (theme === "light" || theme === "dark")) found.theme = theme
    if (saved.sidebarCollapsed == null && localStorage.getItem("bluefold-compact-sidebar") === "true") found.sidebarCollapsed = true
  } catch { /* Storage can be disabled. */ }
  return found
}

function useAppearance({ theme, colorTheme, font, fontSize, readingSize, readingFont, readingWidth, readingSpacing, codeFont, reduceMotion }: Preferences) {
  useLayoutEffect(() => {
    const root = document.documentElement
    const system = matchMedia("(prefers-color-scheme: dark)")
    const apply = () => root.classList.toggle("dark", theme === "system" ? system.matches : theme === "dark")
    apply()
    system.addEventListener("change", apply)
    root.dataset.colorTheme = colorTheme
    root.dataset.font = font
    root.dataset.codeFont = codeFont
    root.dataset.readingFont = readingFont
    root.dataset.readingWidth = readingWidth
    root.dataset.readingSpacing = readingSpacing
    root.style.setProperty("--reading-size", readingSize + "px")
    root.dataset.fontSize = String(fontSize)
    root.toggleAttribute("data-reduce-motion", reduceMotion)
    return () => system.removeEventListener("change", apply)
  }, [theme, colorTheme, font, fontSize, readingSize, readingFont, readingWidth, readingSpacing, codeFont, reduceMotion])
}

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [prefs, setPrefs] = useState<Preferences>(defaults)
  const [load, setLoad] = useState<"waiting" | "ready" | "failed">("waiting")
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")
  const pending = useRef<Changes>({})
  const writing = useRef(false)
  const [attempt, setAttempt] = useState(0)
  useAppearance(prefs)

  // Apply immediately, serialize writes and coalesce fast key presses. A stale
  // response must never undo a newer choice, including after closing Settings.
  const flush = useCallback(async () => {
    if (writing.current) return
    writing.current = true
    setSaving(true)
    setError("")
    while (Object.keys(pending.current).length) {
      const changes = pending.current
      pending.current = {}
      try {
        await call("set_client_preferences", { changes })
        try {
          if ("theme" in changes) localStorage.removeItem("bluefold-theme")
          if ("sidebarCollapsed" in changes) localStorage.removeItem("bluefold-compact-sidebar")
        } catch { /* Old browser storage is optional. */ }
      } catch {
        pending.current = { ...changes, ...pending.current }
        const message = "Changes only apply to this window until Yoomi can save them."
        setError(message)
        toast.error(message)
        break
      }
    }
    writing.current = false
    setSaving(false)
  }, [])
  const update = useCallback((changes: Changes) => {
    setPrefs(current => ({ ...current, ...changes }))
    Object.assign(pending.current, changes)
    void flush()
  }, [flush])

  useEffect(() => {
    let closed = false
    call<Changes>("client_preferences").then(saved => {
      if (closed) return
      const imported = legacy(saved)
      setPrefs({ ...defaults, ...saved, ...imported })
      setError("")
      if (Object.keys(imported).length) update(imported)
      setLoad("ready")
    }, () => {
      if (closed) return
      // A temporary read failure must not expose a hidden history or erase saved shortcuts.
      setPrefs(current => ({ ...current, showRecent: false, rememberLogs: false }))
      setError("Could not load settings. Recent activity and log history are hidden.")
      setLoad("failed")
    })
    return () => { closed = true }
  }, [attempt, update])

  useEffect(() => {
    if (load === "ready" && !prefs.rememberLogs) {
      try { localStorage.removeItem("bluefold-logs") } catch { /* Disabled. */ }
    }
  }, [load, prefs.rememberLogs])

  const retry = () => Object.keys(pending.current).length ? void flush() : setAttempt(n => n + 1)
  return <PreferencesContext.Provider value={{ prefs, update, saving, error, retry }}>
    {load !== "waiting" && children}
  </PreferencesContext.Provider>
}
