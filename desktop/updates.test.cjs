const test = require("node:test")
const assert = require("node:assert/strict")
const crypto = require("node:crypto")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const feed = require("./update-feed.cjs")
const { chooseFile, UpdateController, UpdateStore } = require("./updates.cjs")
const { runtime } = require("./update-runtime.json")

function fixture(t, { version = "1.1.0", bundled = "1.0.0", generation = runtime, schema = 1 } = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "bluefold updates "))
  t.after(() => fs.rmSync(root, { recursive: true, force: true }))
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519")
  const bytes = Buffer.from("package")
  const files = feed.names(version, schema).map(name => ({
    name, size: bytes.length, sha256: crypto.hash("sha256", bytes)
  }))
  const manifest = { version, files, schema, runtime: generation }
  const payload = Buffer.from(JSON.stringify(manifest))
  const raw = JSON.stringify({
    payload: payload.toString("base64"), signature: crypto.sign(null, payload, privateKey).toString("base64")
  })
  const requests = [], messages = [], errors = [], progress = [], installs = []
  const network = { offline: false, broken: false }
  t.mock.method(globalThis, "fetch", async url => {
    requests.push(url)
    if (network.offline) throw Error("Offline")
    const desktop = schema === 2 ? bundled : version
    if (url.endsWith("/latest")) return Response.json({ tag_name: "v" + desktop, draft: false, prerelease: false })
    if (url.endsWith("/updates.json")) return Response.json({ desktop, version })
    if (url.endsWith("Loopomi-update.json")) return new Response(raw)
    return new Response(network.broken ? "invalid" : bytes)
  })
  const open = () => new UpdateStore(root, bundled, publicKey)
  const store = open()
  function createController(saved) {
    const controller = new UpdateController(saved, saved.current, {
      message: (...args) => messages.push(args),
      status: (_label, value, cancel = true) => progress.push({ value, cancel, ...controller.snapshot() }),
      error: detail => errors.push(detail),
      restart: () => installs.push("restart"),
      install: async file => { installs.push(path.basename(file)); return "opened" }
    })
    t.after(() => controller.close())
    return controller
  }
  const controller = createController(store)
  t.after(() => assert.deepEqual(messages, [], "update actions must not prompt with a blocking native dialog"))
  return { store, controller, createController, open, requests, network, errors, progress, installs, manifest, root, raw, bytes }
}

test("0.0.1 ignores both active and pending packages signed for the previous release series", t => {
  const f = fixture(t, { version: "0.6.0", generation: 1, bundled: "0.0.1" })
  const dir = fs.mkdtempSync(path.join(f.root, "package-"))
  fs.writeFileSync(path.join(dir, "Loopomi-update.json"), f.raw)
  fs.writeFileSync(path.join(dir, "loopomi-0.6.0-py3-none-any.whl"), f.bytes)
  const id = path.basename(dir)
  f.store.save({ active: id, pending: id, automatic: true })
  const boot = f.open().boot()
  assert.ok(!boot.update && !boot.rejected)
  assert.equal(f.open().state.pending, null)
  assert.equal(f.open().state.automatic, true)
  assert.throws(() => chooseFile(f.manifest), /older desktop runtime/)
  assert.deepEqual(f.requests, [])
})

test("0.0.1 can install the next signed patch in its release series", async t => {
  const f = fixture(t, { version: "0.0.2", bundled: "0.0.1" })
  await f.controller.check()
  await f.controller.download()
  await f.controller.apply()
  assert.deepEqual(f.installs, ["restart"])
  assert.equal(f.open().boot().update.version, "0.0.2")
})

test("a patch only downloads the signed wheel after approval and restarts offline", async t => {
  const f = fixture(t, { bundled: "0.2.1", version: "0.2.123", schema: 2 })
  const root = "https://github.com/bluefold-ai/bluefold/releases/download/v0.2.123/"
  await f.controller.check()
  assert.equal(f.controller.snapshot().kind, "restart")
  assert.deepEqual(f.requests, [
    "https://api.github.com/repos/bluefold-ai/bluefold/releases/latest",
    "https://bluefold-ai.github.io/bluefold/updates.json",
    root + "Loopomi-update.json"
  ])
  await f.controller.download()
  assert.equal(f.requests[3], root + "loopomi-0.2.123-py3-none-any.whl")
  f.network.offline = true
  assert.deepEqual(f.installs, [])
  const offline = f.createController(f.open())
  assert.equal(offline.snapshot().phase, "ready")
  await offline.apply()
  assert.deepEqual(f.installs, ["restart"])
  assert.equal(f.open().boot().update.version, "0.2.123")
  assert.equal(f.requests.length, 4)
})

test("check, download and restart require separate actions and ignore duplicate or out-of-order requests", async t => {
  const f = fixture(t)
  const c = f.controller
  const idle = { automatic: false, busy: false, current: "1.0.0", phase: "idle" }
  const available = { ...idle, phase: "available", version: "1.1.0", size: f.bytes.length, kind: "restart" }
  assert.deepEqual(c.snapshot(), idle)
  await c.download()
  await c.apply()
  assert.deepEqual(f.requests, [])
  const checking = c.check()
  assert.deepEqual(c.snapshot(), { ...idle, phase: "checking", busy: true })
  await Promise.all([checking, c.check(), c.download(), c.apply()])
  assert.deepEqual(c.snapshot(), available)
  assert.equal(f.requests.length, 2)
  assert.deepEqual(fs.readdirSync(f.root), [])
  await c.apply()
  assert.deepEqual(c.snapshot(), available)

  const downloading = c.download()
  assert.deepEqual(c.snapshot(), { ...available, phase: "downloading", percent: 0, busy: true })
  await Promise.all([downloading, c.download(), c.check(), c.apply()])
  assert.deepEqual(c.snapshot(), { ...available, phase: "ready" })
  assert.ok(f.progress.some(p => p.phase === "downloading" && p.percent === 100 && p.value === 1))
  assert.deepEqual(f.installs, [])
  assert.ok(!f.open().state.pending)
  assert.ok(!f.open().boot().update, "an ordinary restart cannot install a download")
  await c.download()
  assert.equal(f.requests.length, 3)
  assert.match(f.requests[2], /loopomi-1\.1\.0-py3-none-any\.whl$/)

  const applying = c.apply()
  assert.deepEqual(c.snapshot(), { ...available, phase: "applying", busy: true })
  assert.equal(f.progress.at(-1).cancel, false)
  c.cancel() // A stale menu click must not interrupt activation.
  await Promise.all([applying, c.apply(), c.check(), c.download()])
  assert.deepEqual(f.installs, ["restart"])
  assert.deepEqual(f.errors, [])
  const start = f.open()
  const { update, trial } = start.boot()
  assert.ok(trial)
  assert.equal(update.version, "1.1.0")
  assert.ok(!f.open().boot().update, "a crash must not try the candidate twice")
  start.save({ active: update.id })
  assert.equal(f.open().boot().update.version, "1.1.0")
  fs.writeFileSync(update.wheel, "changed")
  const recovery = f.open().boot()
  assert.ok(recovery.rejected && !recovery.update)
  assert.equal(f.requests.length, 3, "offline launches must not call GitHub")
})

test("a discarded second trial leaves the previously accepted package active", async t => {
  const f = fixture(t)
  await f.controller.check()
  await f.controller.download()
  await f.controller.apply()
  const store = f.open()
  const { update } = store.boot()
  store.save({ active: update.id, pending: "package-000000" })
  const retry = f.open().boot()
  assert.equal(retry.update.version, "1.1.0")
  assert.equal(retry.rejected, true)
  assert.equal(f.open().boot().rejected, false)
  assert.ok(!new UpdateStore(f.root, "1.2.0", store.key).boot().update)
})

test("automatic checks are opt-in, persisted and scheduled once a day without downloading", async t => {
  const f = fixture(t)
  const c = f.controller
  const timers = t.mock.method(globalThis, "setTimeout")
  const delay = () => timers.mock.calls.find(call => call.result === c.timer).arguments[1]
  await c.check(true)
  assert.deepEqual(f.requests, [])
  assert.equal(c.automatic(true), true)
  assert.equal(f.open().state.automatic, true)
  assert.equal(delay(), 15000)
  await c.check(true)
  assert.equal(f.requests.length, 2)
  assert.equal(c.snapshot().phase, "available")
  assert.ok(Date.now() - f.open().state.checked < 10000)
  assert.ok(Math.abs(delay() - 86400000) < 10000)
  assert.deepEqual(f.installs, [])
  assert.deepEqual(f.errors, [])
  assert.equal(c.automatic(false), false)
  assert.equal(f.open().state.automatic, false)
  await c.check(true)
  assert.equal(f.requests.length, 2)
})

test("automatic checks stay quiet when offline, up to date or switched off mid-check", async t => {
  const f = fixture(t, { bundled: "1.1.0" })
  const c = f.controller
  c.automatic(true)
  f.network.offline = true
  await c.check(true)
  assert.equal(c.snapshot().phase, "idle")
  f.network.offline = false
  await c.check(true)
  assert.equal(c.snapshot().phase, "idle")
  const check = c.check(true)
  const { signal } = globalThis.fetch.mock.calls.at(-1).arguments[1]
  assert.equal(signal.aborted, false)
  c.automatic(false)
  assert.equal(signal.aborted, true)
  await check
  assert.equal(c.snapshot().phase, "idle")
  assert.equal(c.snapshot().automatic, false)
  await c.check()
  assert.equal(c.snapshot().phase, "current")
  assert.equal(f.requests.length, 6)
  assert.deepEqual(f.errors, [])
  assert.deepEqual(f.installs, [])
})

test("cancel restores the previous phase and removes a partially downloaded package", async t => {
  const f = fixture(t)
  const c = f.controller
  const checking = c.check()
  c.cancel()
  await checking
  assert.equal(c.snapshot().phase, "idle")
  assert.equal(f.requests.length, 1)
  await c.check()
  const before = c.snapshot()
  const status = c.ui.status
  let cancelled = false
  c.ui.status = (...args) => {
    status(...args)
    if (args[1] > 0 && !cancelled) {
      cancelled = true
      c.cancel()
    }
  }
  await c.download()
  assert.equal(cancelled, true)
  assert.deepEqual(c.snapshot(), before)
  assert.deepEqual(fs.readdirSync(f.root), [])
  await c.download()
  assert.equal(c.snapshot().phase, "ready")
  assert.deepEqual(f.errors, [])
  assert.deepEqual(f.installs, [])
})

test("failed checks and corrupt downloads report inline errors and allow a retry", async t => {
  const f = fixture(t)
  const c = f.controller
  f.network.offline = true
  await c.check()
  assert.deepEqual(c.snapshot(), {
    current: "1.0.0", automatic: false, busy: false, phase: "error", failed: "checking"
  })
  await c.download()
  assert.equal(f.requests.length, 1)
  f.network.offline = false
  await c.check()
  const available = c.snapshot()
  assert.equal(available.phase, "available")
  f.network.broken = true
  await c.download()
  assert.deepEqual(c.snapshot(), { ...available, phase: "error", failed: "downloading" })
  assert.deepEqual(fs.readdirSync(f.root), [])
  f.network.broken = false
  await c.download()
  assert.deepEqual(c.snapshot(), { ...available, phase: "ready" })
  assert.deepEqual(f.errors, [])
  assert.deepEqual(f.installs, [])
})

test("a staged download remains ready after relaunch and a failed check, until explicitly applied", async t => {
  const f = fixture(t)
  await f.controller.check()
  await f.controller.download()
  const ready = f.controller.snapshot()
  f.controller.close()
  const store = f.open()
  assert.ok(!store.boot().update)
  const c = f.createController(store)
  assert.deepEqual(c.snapshot(), ready)
  c.automatic(true)
  await c.check(true)
  assert.deepEqual(c.snapshot(), { ...ready, automatic: true })
  c.automatic(false)
  f.network.offline = true
  await c.check()
  assert.deepEqual(c.snapshot(), ready)
  assert.deepEqual(f.installs, [])
  await c.apply()
  assert.deepEqual(f.installs, ["restart"])
  assert.deepEqual(f.errors, [])
})

test("closing during verification cannot restart or queue the package", async t => {
  const f = fixture(t)
  await f.controller.check()
  await f.controller.download()
  const applying = f.controller.apply()
  f.controller.close()
  await applying
  await f.controller.apply()
  assert.ok(!f.open().state.pending)
  assert.deepEqual(f.installs, [])
})

test("a runtime change selects the signed native installer for the platform", async t => {
  const f = fixture(t, { generation: runtime + 1 })
  for (const [platform, arch, image, end] of [
    ["darwin", "arm64", "", "mac-arm64.dmg"], ["darwin", "x64", "", "mac-x64.dmg"],
    ["win32", "x64", "", "win-x64.exe"], ["linux", "x64", "", "linux-x64.deb"],
    ["linux", "x64", "/local/Loopomi.AppImage", "linux-x64.AppImage"]
  ]) assert.equal(chooseFile(f.manifest, platform, arch, image).name, "Loopomi-1.1.0-" + end)
  assert.throws(() => chooseFile(f.manifest, "linux", "arm64"))
  await f.controller.check()
  const file = chooseFile(f.manifest)
  const kind = { ".AppImage": "appimage", ".dmg": "dmg", ".exe": "windows", ".deb": "installer" }
  assert.equal(f.controller.snapshot().kind, kind[path.extname(file.name)])
  await f.controller.download()
  assert.ok(f.requests[2].endsWith("/" + file.name))
  assert.deepEqual(f.installs, [])
  const install = f.controller.ui.install
  f.controller.ui.install = async () => { throw Error("Could not open") }
  await f.controller.apply()
  assert.equal(f.controller.snapshot().failed, "applying")
  await f.controller.check()
  assert.equal(f.controller.snapshot().phase, "ready")
  f.controller.ui.install = async file => { await install(file); return "revealed" }
  await f.controller.apply()
  assert.equal(f.controller.snapshot().phase, "revealed")
  f.controller.ui.install = install
  await f.controller.apply()
  assert.equal(f.controller.snapshot().phase, "opened")
  assert.deepEqual(f.installs, [file.name, file.name])
  assert.deepEqual(f.errors, [])
  assert.ok(!f.open().boot().update)
})

function settings(t) {
  const { bindUpdateSettings } = require("./update-settings.cjs")
  const f = fixture(t)
  const origin = "http://127.0.0.1:45678"
  const handlers = new Map(), sent = []
  const web = {
    ipc: { handle: (channel, fn) => handlers.set(channel, fn) },
    mainFrame: { url: origin + "/#/runs" },
    isDestroyed: () => false,
    send: (channel, state, reveal) => {
      assert.equal(channel, "bluefold:updates-changed")
      sent.push({ state, reveal })
    }
  }
  const checkbox = { checked: false }
  const sync = bindUpdateSettings(web, origin, f.controller, checkbox)
  f.controller.ui.status = () => sync()
  const event = { sender: web, senderFrame: web.mainFrame }
  const invoke = (action, ...args) => handlers.get("bluefold:" + action)(event, ...args)
  return { ...f, web, event, sent, invoke, sync, checkbox }
}

test("Settings and the native menu reflect the same persisted opt-in and check state", async t => {
  const f = settings(t)
  const off = { automatic: false, busy: false, current: "1.0.0", phase: "idle" }, on = { ...off, automatic: true }
  assert.deepEqual(f.invoke("read-updates"), off)
  assert.deepEqual(f.invoke("set-automatic", true), on)
  assert.equal(f.checkbox.checked, true)
  assert.equal(f.open().state.automatic, true)
  f.controller.automatic(false)
  f.sync()
  assert.deepEqual(f.sent, [{ state: on, reveal: false }, { state: off, reveal: false }])
  assert.deepEqual(f.invoke("read-updates"), off)
  assert.equal(f.open().state.automatic, false)
  assert.deepEqual(f.requests, [])
  const checking = f.invoke("check-updates")
  const busy = { ...off, busy: true, phase: "checking" }
  assert.deepEqual(f.invoke("read-updates"), busy)
  f.sync()
  f.sync(true)
  await checking
  const available = { ...off, phase: "available", version: "1.1.0", size: f.bytes.length, kind: "restart" }
  assert.deepEqual(f.sent.slice(2), [
    { state: busy, reveal: false }, { state: busy, reveal: true }, { state: available, reveal: false }
  ])
  assert.equal(f.requests.length, 2)
  const download = f.invoke("download-update")
  f.invoke("cancel-update")
  await download
  assert.deepEqual(f.invoke("read-updates"), available)
  await f.invoke("download-update")
  assert.deepEqual(f.sent.at(-1), { state: { ...available, phase: "ready" }, reveal: false })
  assert.deepEqual(f.installs, [])
  await f.invoke("apply-update")
  assert.deepEqual(f.installs, ["restart"])
})

test("automatic checks synchronize state without revealing the update panel", async t => {
  const f = settings(t)
  f.invoke("set-automatic", true)
  await f.controller.check(true)
  assert.deepEqual(f.sent.map(({ state, reveal }) => [state.phase, reveal]), [
    ["idle", false], ["checking", false], ["available", false]
  ])
  assert.deepEqual(f.installs, [])
})

test("a failed update preference save leaves Settings and the native checkbox unchanged", t => {
  const f = settings(t)
  f.store.save = () => { throw Error("Read only") }
  f.checkbox.checked = true
  assert.deepEqual(f.invoke("set-automatic", true), { automatic: false, busy: false, current: "1.0.0", phase: "idle" })
  assert.equal(f.checkbox.checked, false)
  assert.equal(f.errors.length, 1)
  assert.deepEqual(f.requests, [])
})

test("only the current Loopomi main frame can read or change update settings", t => {
  const f = settings(t)
  const frame = f.web.mainFrame, url = frame.url
  for (const value of [undefined, 1, "true", {}, null]) {
    assert.throws(() => f.invoke("set-automatic", value), /boolean/)
  }
  function denied() {
    for (const action of ["read-updates", "set-automatic", "check-updates",
      "download-update", "cancel-update", "apply-update"]) {
      assert.throws(() => f.invoke(action, true), /outside Loopomi/)
    }
  }
  f.event.sender = {}
  denied()
  f.event.sender = f.web
  for (const other of [null, { url }]) {
    f.event.senderFrame = other
    denied()
  }
  f.event.senderFrame = frame
  for (const bad of [url.replace("45678", "45679"), url.replace("127.0.0.1", "example.org"),
    url.replace("#/runs", "file"), url.replace("#/runs", "?key=fake"), "about:blank"]) {
    frame.url = bad
    denied()
    f.sync(true)
  }
  frame.url = url
  frame.detached = true
  denied()
  frame.detached = false
  f.web.isDestroyed = () => true
  denied()
  assert.deepEqual(f.requests, [])
  assert.deepEqual(f.sent, [])
  assert.equal(f.store.state.automatic, undefined)
})

test("sandboxed preload exposes only update controls and strips the IPC event", async () => {
  const { runInNewContext } = require("node:vm")
  const { EventEmitter } = require("node:events")
  const source = fs.readFileSync(path.join(__dirname, "preload.cjs"), "utf8")
  const origin = "http://127.0.0.1:45678"
  const renderer = new EventEmitter(), calls = []
  const userActivation = { isActive: false }
  renderer.invoke = async (...args) => { calls.push(args) }
  function load(address, isMainFrame = true) {
    let controls
    const contextBridge = { exposeInMainWorld(key, api) {
      assert.equal(key, "bluefoldUpdates")
      controls = api
    } }
    runInNewContext(source, {
      require: () => ({ contextBridge, ipcRenderer: renderer }),
      location: new URL(address), navigator: { userActivation }, process: { isMainFrame, argv: ["--bluefold-origin=" + origin] }
    })
    return controls
  }
  assert.equal(load(origin, false), undefined)
  for (const bad of [origin + "/other", origin + "/?query", "http://127.0.0.1:45679/", "about:blank"]) {
    assert.equal(load(bad), undefined)
  }
  const api = load(origin + "/#/home")
  assert.deepEqual(Object.keys(api).sort(), ["apply", "cancel", "check", "download", "read", "setAutomatic", "subscribe"])
  const received = []
  const stop = api.subscribe((...args) => received.push(args))
  const state = { automatic: false, busy: true }
  renderer.emit("bluefold:updates-changed", { sender: renderer }, state)
  renderer.emit("bluefold:updates-changed", { sender: renderer }, state, true, "ignored")
  renderer.emit("bluefold:updates-changed", { sender: renderer }, state, "true")
  stop()
  renderer.emit("bluefold:updates-changed", { sender: renderer }, state)
  assert.deepEqual(received, [[state, false], [state, true], [state, false]])
  await api.read("ignored")
  await api.check("ignored")
  await assert.rejects(api.setAutomatic("true"), /boolean/)
  await api.setAutomatic(true, "ignored")
  await api.cancel("ignored")
  await assert.rejects(api.download(true), /Choose the update action/)
  await assert.rejects(api.apply(true), /Choose the update action/)
  userActivation.isActive = true
  await api.download("ignored")
  await api.apply("ignored")
  userActivation.isActive = false
  await assert.rejects(api.apply(), /Choose the update action/)
  assert.deepEqual(calls, [
    ["bluefold:read-updates"], ["bluefold:check-updates"], ["bluefold:set-automatic", true],
    ["bluefold:cancel-update"], ["bluefold:download-update"], ["bluefold:apply-update"]
  ])
})

test("development preload exposes only a no-argument project chooser on the app origin", async () => {
  const { runInNewContext } = require("node:vm")
  const source = fs.readFileSync(path.join(__dirname, "preload.cjs"), "utf8")
  const origin = "http://127.0.0.1:45678"
  const calls = []
  function load(address, isMainFrame = true) {
    const exposed = {}
    runInNewContext(source, {
      require: () => ({ contextBridge: { exposeInMainWorld: (key, api) => { exposed[key] = api } },
        ipcRenderer: { invoke: async (...args) => { calls.push(args) } } }),
      location: new URL(address),
      process: { isMainFrame, argv: ["--bluefold-origin=" + origin, "--bluefold-dev", "--bluefold-folder-picker"] }
    })
    return exposed
  }
  assert.deepEqual(load(origin, false), {})
  assert.deepEqual(load(origin + "/other"), {})
  const bridge = load(origin + "/#/connect")
  assert.deepEqual(Object.keys(bridge), ["bluefoldChooseAgentFolder"])
  await bridge.bluefoldChooseAgentFolder("ignored")
  assert.deepEqual(calls, [["bluefold:choose-agent-folder"]])
})
