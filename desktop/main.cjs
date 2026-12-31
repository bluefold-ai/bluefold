const { app, BrowserWindow, dialog, Menu, nativeTheme, powerMonitor, shell } = require("electron")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const { start } = require("./backend.cjs")
const { identity } = require("./channel.cjs")
const { UpdateStore, UpdateController } = require("./updates.cjs")
const { bindUpdateSettings } = require("./update-settings.cjs")

const testing = process.argv.includes("--bluefold-smoke")
const mac = process.platform === "darwin"
const windows = process.platform === "win32"
const wsl = windows && process.argv.includes("--bluefold-wsl")
const { release, name, profile, home } = identity(app.isPackaged)
const resources = app.isPackaged ? process.resourcesPath : __dirname
let main, backend, updates, syncUpdates, store, boot, current, closing = false
if (testing) {
  app.setPath("userData", fs.mkdtempSync(path.join(os.tmpdir(), "bluefold-test-")))
  app.disableHardwareAcceleration()
} else if (!app.commandLine.hasSwitch("user-data-dir")) {
  // The single-instance lock is in this folder too, so set it before asking for the lock.
  app.setPath("userData", path.join(app.getPath("appData"), profile))
}
app.setName(name)

function progress(stage) {
  if (testing) fs.appendFileSync(path.join(app.getPath("userData"), "smoke.log"), stage + "\n")
}

async function failure(error) {
  if (closing) return
  closing = true
  await backend?.stop()
  const hint = wsl ? "Make sure your default WSL 2 distribution is installed, runs on x86-64 and supports localhost forwarding. Reopen Yoomi to use Windows mode.\n\n" : ""
  const message = hint + String(error.message).replace(/key=[^\s]+/g, "key=[redacted]").slice(0, 1200)
  if (testing) { progress(message); console.error(message) }
  else dialog.showErrorBox(name + " could not connect to its local service", message)
  app.exit(1)
}

// The renderer handles the same command for a menu click and its shortcut,
// so an open dialog or editor can keep focus. Only fixed menu IDs go across.
function navigation(label, key, command) {
  return {
    label, accelerator: "CommandOrControl+" + key,
    click(_item, win) {
      if (!win || win !== main || win.isDestroyed()) return
      const event = `new CustomEvent("bluefold-navigation", { detail: ${JSON.stringify(command)} })`
      win.webContents.executeJavaScript(`window.dispatchEvent(${event})`).catch(() => {})
    }
  }
}

function restart() {
  const args = wsl ? ["--bluefold-wsl"] : []
  if (!app.isPackaged) args.unshift(app.getAppPath())
  const image = process.platform === "linux" && process.env.APPIMAGE
  app.relaunch(image ? { execPath: image, args } : { args })
  app.quit()
}

function updateUI() {
  return {
    status(label, progress, cancel = true) {
      if (closing || main.isDestroyed()) return
      main.setProgressBar(progress)
      const menu = Menu.getApplicationMenu()
      const item = menu.getMenuItemById("check-updates")
      item.label = label || "Check for Updates…"
      item.enabled = !label
      menu.getMenuItemById("cancel-update").visible = !!label && cancel
      syncUpdates()
    },
    error(detail) {
      if (!closing && !main.isDestroyed()) dialog.showMessageBox(main, {
        type: "warning", title: "Yoomi", message: "Update unavailable", detail
      })
    },
    restart,
    async install(installer) {
      if (installer.endsWith(".AppImage")) {
        fs.chmodSync(installer, 0o700)
        shell.showItemInFolder(installer)
        return "revealed"
      }
      // Preserve Windows' normal checks for a file received from the internet.
      if (windows) fs.writeFileSync(installer + ":Zone.Identifier", "[ZoneTransfer]\r\nZoneId=3\r\n")
      const error = await shell.openPath(installer)
      if (error) {
        shell.showItemInFolder(installer)
        return "revealed"
      }
      if (windows) app.quit()
      return "opened"
    }
  }
}

function menu() {
  const items = [
    { role: "about" },
    { type: "separator" },
    navigation("Settings…", ",", "settings"),
    { type: "separator" }
  ]
  if (updates) items.push(
    { id: "check-updates", label: "Check for Updates…", click() {
      void updates.check()
      syncUpdates(true)
    } },
    { id: "cancel-update", label: "Cancel Update", visible: false, click: () => updates.cancel() },
    { id: "automatic-updates", label: "Automatically Check for Updates", type: "checkbox", checked: !!store.state.automatic,
      click(item) { updates.automatic(item.checked); syncUpdates() } },
    { type: "separator" }
  )
  if (windows) items.push({
    label: wsl ? "Restart in Windows" : "Restart with WSL 2",
    click() {
      app.relaunch({ args: wsl ? [] : ["--bluefold-wsl"] })
      app.quit()
    }
  }, { type: "separator" })
  if (mac) items.push({ role: "hide" }, { role: "hideOthers" }, { role: "unhide" }, { type: "separator" })
  items.push({ role: "quit" })
  return Menu.buildFromTemplate([
    { label: name, submenu: items },
    { role: "editMenu" },
    { label: "View", submenu: [
      ...(mac ? [
        navigation("Toggle Sidebar", "\\", "sidebar"),
        { type: "separator" },
        navigation("Agent Monitor", "1", "eval"),
        navigation("Training Runs", "2", "runs"),
        navigation("Research", "3", "research"),
        navigation("Home", "4", "home"),
        { type: "separator" }
      ] : []),
      { role: "reload" }, { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { role: "togglefullscreen" }
    ] },
    { role: "windowMenu" },
    { label: "Help", submenu: [
      { label: "Desktop guide", click: () => shell.openExternal("https://github.com/yoomi-labs/yoomi/blob/main/docs/desktop.md") },
      { label: "GitHub releases", click: () => shell.openExternal("https://github.com/yoomi-labs/yoomi/releases") }
    ] }
  ])
}

async function open() {
  progress("Starting backend")
  // A published update would replace the code under test with the released one.
  if (release) store = new UpdateStore(path.join(app.getPath("userData"), "updates"), app.getVersion(),
    fs.readFileSync(path.join(__dirname, "update-public.pem"), "utf8"))
  boot = store?.boot() || {}
  current = boot.update?.version || app.getVersion()
  const about = { applicationVersion: current, version: current }
  if (mac) {
    // The running copy may be outside Applications, even after installing a newer one.
    const location = app.isPackaged ? path.resolve(resources, "../..") : app.getAppPath()
    about.credits = "Running from\n" + location
  }
  app.setAboutPanelOptions(about)
  backend = start(resources, wsl, current, failure, boot.update, home)
  const url = await backend.ready
  progress("Local service ready")
  main = new BrowserWindow({
    width: testing && (windows || !app.isPackaged) ? 900 : 1250, height: 820, minWidth: 790, minHeight: 560,
    show: false, title: name,
    // Without an explicit background color, Electron reveals the native material
    // behind the transparent sidebar and toolbar while retaining normal resizing.
    ...(mac ? {
      titleBarStyle: "hiddenInset", trafficLightPosition: { x: 16, y: 15 }, titleBarOverlay: true,
      vibrancy: "sidebar", visualEffectState: "followWindow"
    } : { backgroundColor: nativeTheme.shouldUseDarkColors ? "#1c1d20" : "#fafafa" }),
    icon: path.join(resources, app.isPackaged ? "icon.png" : "build/icon.png"),
    webPreferences: {
      nodeIntegration: false, contextIsolation: true, sandbox: true, webviewTag: false,
      preload: path.join(__dirname, "preload.cjs"),
      additionalArguments: ["--bluefold-origin=" + url.origin, ...(release ? [] : ["--bluefold-dev"]),
        ...(wsl ? [] : ["--bluefold-folder-picker"])],
      partition: "bluefold", devTools: !app.isPackaged, spellcheck: false
    }
  })
  const web = main.webContents
  if (!wsl) web.ipc.handle("bluefold:choose-agent-folder", async event => {
    const frame = event.senderFrame
    if (web.isDestroyed() || event.sender !== web || !frame || frame !== web.mainFrame || frame.detached ||
        frame.url.split("#", 1)[0] !== url.origin + "/") throw Error("Unavailable outside Yoomi")
    const selection = await dialog.showOpenDialog(main, { title: "Choose a project folder", properties: ["openDirectory"] })
    return selection.canceled ? null : selection.filePaths[0] ?? null
  })
  // Keep the capability tokens understood by the renderer across upgrades.
  web.setUserAgent(web.getUserAgent() + " BluefoldDesktop/" + current + " BluefoldSettings/1" + (mac ? " BluefoldNativeMenu/1" : ""))
  web.session.setPermissionRequestHandler((_web, _access, respond) => respond(false))
  web.session.setPermissionCheckHandler(() => false)
  web.on("will-navigate", (event, target) => {
    if (new URL(target).origin !== url.origin) event.preventDefault()
  })
  web.setWindowOpenHandler(({ url: link }) => {
    if (/^https:\/\//i.test(link)) shell.openExternal(link).catch(() => {})
    return { action: "deny" }
  })
  web.session.webRequest.onBeforeRequest((request, done) => {
    done({ cancel: new URL(request.url).origin !== url.origin })
  })
  // The session is in memory only. Keep the local secret out of navigation history.
  await web.session.cookies.set({
    url: url.origin, name: "bluefold_" + url.port, value: url.searchParams.get("key"),
    path: "/", httpOnly: true, sameSite: "strict"
  })
  if (store) updates = new UpdateController(store, current, updateUI())
  const applicationMenu = menu()
  Menu.setApplicationMenu(applicationMenu)
  if (updates) syncUpdates = bindUpdateSettings(web, url.origin, updates, applicationMenu.getMenuItemById("automatic-updates"))
  main.on("closed", () => app.quit())
  const suffix = (release ? "" : " (Dev)") + (wsl ? " (WSL 2)" : "")
  if (suffix) main.on("page-title-updated", (event, title) => {
    event.preventDefault()
    main.setTitle(title + suffix)
  })
  // On WSL the forwarding service can take a moment to see a new port.
  for (let i = 0; ; i++) {
    try { await main.loadURL(url.origin + "/"); break }
    catch (err) {
      if (!wsl || i >= 12 || closing) throw err
      await new Promise(resolve => setTimeout(resolve, 350))
    }
  }
  if (boot.update) {
    // Do not commit a trial on the strength of a handshake alone. A broken
    // renderer or missing web assets must also roll back.
    const healthy = await web.executeJavaScript(`(async () => {
      for (let i = 0; i < 150; i++) {
        if (document.querySelector("main h1") && document.querySelector("[data-slot=sidebar-trigger]")) return true
        await new Promise(resolve => setTimeout(resolve, 100))
      }
      return false
    })()`)
    if (!healthy) throw Error("The updated interface did not start.")
    if (boot.trial) store.save({ active: boot.update.id })
  }
  if (!testing) {
    main.show()
    if (boot.rejected) updates.ui.error("A saved update failed verification. Yoomi has opened the last working version.")
    if (updates) {
      updates.schedule()
      powerMonitor.on("resume", () => updates.wake())
      main.on("focus", () => updates.wake())
    }
    return
  }
  progress("Page loaded")
  const status = await web.executeJavaScript(`(async () => {
    const call = async (name) => {
      const result = await fetch('/api/' + name, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' })
      if (!result.ok) throw Error('Desktop API unavailable: ' + name)
      return result.json()
    }
    if (!!window.bluefoldUpdates !== ${release}) throw Error("Unexpected update controls")
    if (window.bluefoldUpdates) {
      const state = await window.bluefoldUpdates.read()
      if (state.automatic !== false || state.autoDownload !== false || state.busy !== false) throw Error("Expected fresh update preferences")
    }
    const version = await call('version'), platform = await call('platform'), tools = await call('tools')
    // The same project has three different sidebars. Test each in the packaged
    // client, including its lazy-loaded pages, without changing launch preferences.
    const homeTitle = platform === 'windows' ? 'Yoomi for Windows' : 'Ask Yoomi'
    const views = [
      ['', homeTitle, 'Post-training',
        ['Runs', 'Training examples', 'Watch', 'Compare', platform === 'windows' ? 'Prepare data' : 'Plan runs']],
      ['#/home/agent', homeTitle, 'Agent',
        ['Monitor', 'Evaluate', 'Diagnose', 'Improve', 'Verify', 'Regression', 'Compare']],
      ['#/home/inference', homeTitle, 'Inference', ['Import results', 'Compare files']],
      ['#/experiments', 'Experiments', 'Inference', []],
    ]
    for (const [route, expected, workspace, links] of views) {
      if (route) location.hash = route
      let ready = false
      for (let i = 0; i < 150; i++) {
        const opener = document.querySelector('button[aria-label="Open sidebar"]')
        if (opener?.getClientRects().length && opener.getAttribute('aria-expanded') === 'false') opener.click()
        const sidebar = document.querySelector('[data-slot="sidebar-nav"]')
        sidebar?.querySelectorAll('[data-slot="sidebar-group"] > button[aria-expanded="false"]').forEach(button => button.click())
        const current = sidebar?.querySelector('button[aria-label="Switch workspace"]')
        const nav = sidebar?.innerText || ''
        // Home stays mounted while hidden to preserve the conversation and draft.
        const heading = [...document.querySelectorAll('main h1')].find(node => node.getClientRects().length)
        if (current?.innerText.trim() === workspace && heading?.textContent === expected &&
            ['Home', 'Experiments', 'Research', 'Tools', ...links].every(item => nav.includes(item))) {
          ready = true
          break
        }
        await new Promise(resolve => setTimeout(resolve, 100))
      }
      if (!ready) throw Error('Missing desktop navigation for ' + workspace + ' / ' + expected + ' at width ' + innerWidth + ', title ' + document.title)
      if (expected === homeTitle) {
        const shortcuts = document.querySelectorAll('main [aria-label="Shortcuts"] button')
        if ([...shortcuts].map(button => button.textContent.trim()).join('|') !== 'Post-training|Inference|Agent|Research')
          throw Error('Missing Home shortcuts in ' + workspace)
        const composer = document.querySelector('main textarea[aria-label="Message for Yoomi"]')
        if (Boolean(composer) !== (platform !== 'windows')) throw Error('Unexpected chat controls in ' + workspace)
      }
      const controls = navigator.windowControlsOverlay?.getTitlebarAreaRect()
      if (controls?.x) {
        const toggle = [...document.querySelectorAll('[data-slot="sidebar-trigger"]')].find(b => b.clientWidth)
        const first = document.querySelector('[data-slot="sidebar-item"]')
        if (!toggle || toggle.getBoundingClientRect().left < controls.x ||
            !first || first.getBoundingClientRect().top < controls.height) {
          throw Error('Desktop navigation overlaps the native window controls')
        }
      }
    }
    return { version, platform, count: tools.length, width: innerWidth, isolated: !window.require && !window.process }
  })()`)
  if (status.version !== current || !status.isolated || !status.count ||
      status.platform !== (wsl ? "linux" : { win32: "windows", linux: "linux", darwin: "macos" }[process.platform])) {
    throw Error("Unexpected desktop state: " + JSON.stringify(status))
  }
  fs.writeFileSync(path.join(app.getPath("userData"), "smoke.json"), JSON.stringify({ ...status, release }))
  console.log(name + " desktop ready", status)
  app.quit()
}

if (!app.requestSingleInstanceLock()) app.quit()
else {
  app.on("second-instance", () => {
    if (main && !main.isDestroyed()) { if (main.isMinimized()) main.restore(); main.show(); main.focus() }
  })
  let drained = false
  app.on("before-quit", event => {
    updates?.close()
    if (drained || !backend) return
    event.preventDefault()
    if (closing) return
    closing = true
    backend.stop().then(() => { drained = true; app.quit() })
  })
  app.on("window-all-closed", () => app.quit())
  app.whenReady().then(open).catch(async error => {
    if (!boot?.update || testing || closing) return failure(error)
    // A trial has already been consumed. If an older, previously accepted
    // package also fails, allow one last restart with the bundled version.
    if (!boot.trial) {
      try { store.save({ active: null }) } catch { return failure(error) }
    }
    await dialog.showMessageBox({
      type: "warning", message: "Yoomi could not start version " + current,
      detail: "Yoomi will reopen the previous version. Your projects are unchanged.", buttons: ["Reopen"]
    })
    restart()
  })
}
