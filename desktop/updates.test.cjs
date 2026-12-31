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
    if (url.endsWith("Yoomi-update.json")) return new Response(raw)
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
  function view(c) {
    const { checked, ...state } = c.snapshot()
    return state
  }
  const delay = c => setTimeout.mock.calls.findLast(call => call.result === c.timer)?.arguments[1]
  const packages = () => fs.readdirSync(root).filter(name => name.startsWith("package-"))
  async function settled(c) {
    do {
      await c.running
      await new Promise(setImmediate)
    } while (c.request)
  }
  return { view, delay, packages, settled, store, controller, createController, open, requests, network, errors, progress, installs, manifest, root, raw, bytes }
}

test("0.0.1 ignores both active and pending packages signed for the previous release series", t => {
  const f = fixture(t, { version: "0.6.0", generation: 1, bundled: "0.0.1" })
  const dir = fs.mkdtempSync(path.join(f.root, "package-"))
  fs.writeFileSync(path.join(dir, "Yoomi-update.json"), f.raw)
  fs.writeFileSync(path.join(dir, "yoomi-0.6.0-py3-none-any.whl"), f.bytes)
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
  const root = "https://github.com/yoomi-labs/yoomi/releases/download/v0.2.123/"
  await f.controller.check()
  assert.equal(f.controller.snapshot().kind, "restart")
  assert.deepEqual(f.requests, [
    "https://api.github.com/repos/yoomi-labs/yoomi/releases/latest",
    "https://yoomi-labs.github.io/yoomi/updates.json",
    root + "Yoomi-update.json"
  ])
  await f.controller.download()
  assert.equal(f.requests[3], root + "yoomi-0.2.123-py3-none-any.whl")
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
  const idle = { automatic: false, autoDownload: false, busy: false, current: "1.0.0", phase: "idle" }
  const available = { ...idle, phase: "available", version: "1.1.0", size: f.bytes.length, kind: "restart" }
  assert.deepEqual(f.view(c), idle)
  await c.download()
  await c.apply()
  assert.deepEqual(f.requests, [])
  const checking = c.check()
  assert.deepEqual(f.view(c), { ...idle, phase: "checking", busy: true })
  await Promise.all([checking, c.check(), c.download(), c.apply()])
  assert.deepEqual(f.view(c), available)
  assert.equal(f.requests.length, 2)
  assert.deepEqual(f.packages(), [])
  await c.apply()
  assert.deepEqual(f.view(c), available)

  const downloading = c.download()
  assert.deepEqual(f.view(c), { ...available, phase: "downloading", percent: 0, busy: true })
  await Promise.all([downloading, c.download(), c.check(), c.apply()])
  assert.deepEqual(f.view(c), { ...available, phase: "ready" })
  assert.ok(f.progress.some(p => p.phase === "downloading" && p.percent === 100 && p.value === 1))
  assert.deepEqual(f.installs, [])
  assert.ok(!f.open().state.pending)
  assert.ok(!f.open().boot().update, "an ordinary restart cannot install a download")
  await c.download()
  assert.equal(f.requests.length, 3)
  assert.match(f.requests[2], /yoomi-1\.1\.0-py3-none-any\.whl$/)

  const applying = c.apply()
  assert.deepEqual(f.view(c), { ...available, phase: "applying", busy: true })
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

test("automatic checks are opt-in, run after every launch and then hourly without downloading", async t => {
  const f = fixture(t)
  const c = f.controller
  t.mock.method(globalThis, "setTimeout")
  c.schedule()
  await c.check(true)
  assert.equal(c.timer, undefined)
  assert.deepEqual(f.requests, [])
  assert.equal(c.automatic(true), true)
  await c.running
  assert.equal(f.requests.length, 2, "turning the switch on checks now")
  assert.equal(c.snapshot().phase, "available")
  assert.ok(Math.abs(f.delay(c) - 3600000) < 10000)
  assert.ok(Date.now() - c.snapshot().checked < 10000)
  assert.deepEqual(f.installs, [])
  assert.deepEqual(f.errors, [])
  c.close()
  const store = f.open()
  assert.equal(store.state.automatic, true)
  // Several releases can come out on one day. A recent check must not delay the next launch.
  const next = f.createController(store)
  next.schedule()
  assert.equal(f.delay(next), 15000)
  assert.equal(next.automatic(false), false)
  assert.equal(f.open().state.automatic, false)
  await next.check(true)
  assert.equal(f.requests.length, 2)
})

test("an unreachable GitHub is retried soon, backs off to an hour and never counts as a check", async t => {
  const f = fixture(t)
  const c = f.controller
  t.mock.method(globalThis, "setTimeout")
  f.network.offline = true
  c.automatic(true)
  await c.running
  const minutes = []
  for (let i = 0; i < 8; i++) {
    minutes.push(Math.round(f.delay(c) / 60000))
    await c.check(true)
  }
  assert.deepEqual(minutes, [2, 4, 8, 16, 32, 60, 60, 60])
  assert.deepEqual(f.view(c), {
    automatic: true, autoDownload: false, busy: false, current: "1.0.0", phase: "idle", unreachable: true
  })
  assert.equal(c.snapshot().checked, undefined)
  assert.ok(!f.open().state.checked)
  f.network.offline = false
  await c.check(true)
  assert.equal(c.snapshot().phase, "available")
  assert.ok(!c.snapshot().unreachable)
  assert.equal(Math.round(f.delay(c) / 60000), 60)
  assert.deepEqual(f.errors, [])
})

test("waking or focusing the window catches up on a missed check without postponing one that is due", async t => {
  const f = fixture(t)
  const c = f.controller
  const real = Date.now
  let slept = 0
  t.mock.method(Date, "now", () => real() + slept)
  const timers = t.mock.method(globalThis, "setTimeout")
  c.wake()
  assert.equal(c.timer, undefined, "automatic checks are off")
  c.automatic(true)
  await c.running
  c.wake()
  assert.ok(Math.abs(f.delay(c) - 3600000) < 10000)
  slept = 8 * 3600000
  c.wake()
  assert.equal(f.delay(c), 15000)
  const { timer } = c, count = timers.mock.callCount()
  c.wake()
  c.wake()
  assert.equal(c.timer, timer)
  assert.equal(timers.mock.callCount(), count)
  slept = -8 * 3600000 // The system clock was corrected.
  c.schedule()
  assert.equal(f.delay(c), 15000)
  c.close()
  c.wake()
  assert.equal(timers.mock.callCount(), count + 1)
})

test("a scheduled check stays invisible and gives way to every click", async t => {
  const f = fixture(t)
  const c = f.controller
  c.automatic(true)
  await c.running
  const before = f.view(c)
  assert.equal(before.phase, "available")
  const { length } = f.progress
  let quiet = c.check(true)
  assert.deepEqual(f.view(c), before)
  await quiet
  assert.deepEqual(f.view(c), before)
  assert.ok(f.progress.slice(length).every(p => p.value === -1 && p.phase === "available" && !p.busy))

  quiet = c.check(true)
  const download = c.download()
  await Promise.all([quiet, download])
  assert.equal(c.snapshot().phase, "ready")

  quiet = c.check(true)
  const checking = c.check()
  await quiet
  assert.equal(c.snapshot().phase, "checking")
  assert.equal(c.snapshot().busy, true)
  await checking
  assert.equal(c.snapshot().phase, "ready")

  quiet = c.check(true)
  await Promise.all([quiet, c.apply(), c.apply()])
  assert.deepEqual(f.installs, ["restart"])
  assert.deepEqual(f.errors, [])
})

test("automatic downloads need their own switch and try each application update once", async t => {
  const f = fixture(t)
  const c = f.controller
  c.autoDownload(true)
  assert.deepEqual(f.requests, [], "downloads depend on automatic checks")
  f.network.broken = true
  c.automatic(true)
  await f.settled(c)
  assert.equal(f.requests.length, 3)
  assert.equal(c.snapshot().phase, "available", "a failed background download stays quiet")
  await c.check(true)
  assert.equal(f.requests.length, 5, "do not download the same version again")
  f.network.broken = false
  c.autoDownload(false)
  c.autoDownload(true)
  await f.settled(c)
  assert.equal(c.snapshot().phase, "ready")
  assert.ok(f.progress.some(p => p.phase === "downloading" && p.percent === 100 && p.busy))
  assert.ok(f.progress.every(p => p.value === -1), "background work does not use the Dock progress bar")
  assert.deepEqual(f.installs, [])
  assert.deepEqual(f.errors, [])
  const saved = f.open()
  assert.equal(saved.state.autoDownload, true)
  assert.ok(!saved.boot().update, "a background download never installs itself")
})

test("turning automatic downloads off cancels only a background download", async t => {
  const f = fixture(t)
  const c = f.controller
  const status = c.ui.status
  c.ui.status = (...args) => {
    status(...args)
    if (c.snapshot().percent > 0 && c.store.state.autoDownload) c.autoDownload(false)
  }
  c.store.save({ automatic: true, autoDownload: true })
  await c.check(true)
  assert.equal(c.snapshot().phase, "available")
  assert.deepEqual(f.packages(), [])
  await c.download()
  assert.equal(c.snapshot().phase, "ready")
})

test("a full installer is offered but never downloaded in the background or replaced once opened", async t => {
  const f = fixture(t, { generation: runtime + 1 })
  const c = f.controller
  c.store.save({ automatic: true, autoDownload: true })
  await c.check(true)
  assert.equal(c.snapshot().phase, "available")
  assert.equal(f.requests.length, 2)
  await c.download()
  await c.apply()
  assert.equal(c.snapshot().phase, "opened")
  await c.check(true)
  assert.equal(c.snapshot().phase, "opened")
  assert.equal(f.requests.length, 3)
  assert.ok(c.timer)
})

test("automatic checks stay quiet when offline, up to date or switched off mid-check", async t => {
  const f = fixture(t, { bundled: "1.1.0" })
  const c = f.controller
  f.network.offline = true
  c.automatic(true)
  await c.running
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
  assert.deepEqual(f.packages(), [])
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
    current: "1.0.0", automatic: false, autoDownload: false, busy: false, phase: "error", failed: "checking", unreachable: true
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
  assert.deepEqual(f.packages(), [])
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
  const ready = f.view(f.controller)
  f.controller.close()
  const store = f.open()
  assert.ok(!store.boot().update)
  const c = f.createController(store)
  assert.deepEqual(f.view(c), ready)
  c.automatic(true)
  await c.check(true)
  assert.deepEqual(f.view(c), { ...ready, automatic: true })
  c.automatic(false)
  f.network.offline = true
  await c.check()
  assert.deepEqual(f.view(c), { ...ready, unreachable: true })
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
    ["linux", "x64", "/local/Yoomi.AppImage", "linux-x64.AppImage"]
  ]) assert.equal(chooseFile(f.manifest, platform, arch, image).name, "Yoomi-1.1.0-" + end)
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
  f.network.offline = true
  const off = { automatic: false, autoDownload: false, busy: false, current: "1.0.0", phase: "idle" }, on = { ...off, automatic: true }
  assert.deepEqual(f.invoke("read-updates"), off)
  assert.deepEqual(f.invoke("set-automatic", true), on)
  assert.equal(f.checkbox.checked, true)
  assert.equal(f.open().state.automatic, true)
  f.controller.automatic(false)
  f.sync()
  await f.controller.running // Switching off cancelled the first check.
  f.network.offline = false
  f.requests.length = 0
  assert.deepEqual(f.sent, [{ state: on, reveal: false }, { state: off, reveal: false }])
  assert.deepEqual(f.invoke("read-updates"), off)
  assert.equal(f.open().state.automatic, false)
  const checking = f.invoke("check-updates")
  const busy = { ...off, busy: true, phase: "checking" }
  assert.deepEqual(f.invoke("read-updates"), busy)
  f.sync()
  f.sync(true)
  await checking
  const available = { ...off, checked: f.store.state.checked, phase: "available", version: "1.1.0", size: f.bytes.length, kind: "restart" }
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
  await f.settled(f.controller)
  assert.deepEqual(f.sent.map(({ state, reveal }) => [state.phase, reveal]), [["idle", false], ["available", false]])
  assert.equal(f.invoke("set-auto-download", true).autoDownload, true)
  await f.settled(f.controller)
  assert.deepEqual(f.sent.at(-1).state.phase, "ready")
  assert.ok(f.sent.every(({ reveal }) => !reveal))
  assert.deepEqual(f.installs, [])
})

test("a failed update preference save leaves Settings and the native checkbox unchanged", t => {
  const f = settings(t)
  f.store.save = () => { throw Error("Read only") }
  f.checkbox.checked = true
  assert.deepEqual(f.invoke("set-automatic", true), {
    automatic: false, autoDownload: false, busy: false, current: "1.0.0", phase: "idle"
  })
  assert.equal(f.checkbox.checked, false)
  assert.equal(f.errors.length, 1)
  assert.deepEqual(f.requests, [])
})

test("only the current Yoomi main frame can read or change update settings", t => {
  const f = settings(t)
  const frame = f.web.mainFrame, url = frame.url
  for (const value of [undefined, 1, "true", {}, null]) {
    assert.throws(() => f.invoke("set-automatic", value), /boolean/)
    assert.throws(() => f.invoke("set-auto-download", value), /boolean/)
  }
  function denied() {
    for (const action of ["read-updates", "set-automatic", "set-auto-download", "check-updates",
      "download-update", "cancel-update", "apply-update"]) {
      assert.throws(() => f.invoke(action, true), /outside Yoomi/)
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
  assert.deepEqual(Object.keys(api).sort(), ["apply", "cancel", "check", "download", "read", "setAutoDownload", "setAutomatic", "subscribe"])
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
  await assert.rejects(api.setAutoDownload("true"), /boolean/)
  await assert.rejects(api.setAutoDownload(true), /Choose the update action/)
  await api.setAutoDownload(false, "ignored")
  userActivation.isActive = true
  await api.setAutoDownload(true, "ignored")
  await api.download("ignored")
  await api.apply("ignored")
  userActivation.isActive = false
  await assert.rejects(api.apply(), /Choose the update action/)
  assert.deepEqual(calls, [
    ["bluefold:read-updates"], ["bluefold:check-updates"], ["bluefold:set-automatic", true],
    ["bluefold:cancel-update"], ["bluefold:set-auto-download", false], ["bluefold:set-auto-download", true],
    ["bluefold:download-update"], ["bluefold:apply-update"]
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
