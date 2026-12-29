// Sandboxed desktop preload. Never expose the IPC sender, event or channel names
// to the page, or accept a URL, path or command from it.
const { contextBridge, ipcRenderer } = require("electron")

if (process.isMainFrame && process.argv.includes("--bluefold-origin=" + location.origin) &&
    location.pathname === "/" && !location.search) {
  if (process.argv.includes("--bluefold-folder-picker")) {
    contextBridge.exposeInMainWorld("bluefoldChooseAgentFolder", () => ipcRenderer.invoke("bluefold:choose-agent-folder"))
  }
  // A background check or a timer must never trigger a download or a restart.
  async function userAction(channel) {
    if (!navigator.userActivation.isActive) throw Error("Choose the update action in Loopomi.")
    return ipcRenderer.invoke(channel)
  }
  if (!process.argv.includes("--bluefold-dev")) contextBridge.exposeInMainWorld("bluefoldUpdates", {
    read: () => ipcRenderer.invoke("bluefold:read-updates"),
    async setAutomatic(value) {
      if (typeof value !== "boolean") throw Error("Expected a boolean")
      return ipcRenderer.invoke("bluefold:set-automatic", value)
    },
    check: () => ipcRenderer.invoke("bluefold:check-updates"),
    download: () => userAction("bluefold:download-update"),
    cancel: () => ipcRenderer.invoke("bluefold:cancel-update"),
    apply: () => userAction("bluefold:apply-update"),
    subscribe(listener) {
      if (typeof listener !== "function") throw Error("Expected a function")
      const onChange = (_event, state, reveal) => listener(state, reveal === true)
      ipcRenderer.on("bluefold:updates-changed", onChange)
      return () => { ipcRenderer.removeListener("bluefold:updates-changed", onChange) }
    }
  })
}
