// Update checks and installation stay in the main process. The web page has
// no release URL input or access to installer paths or signed packages.
const fs = require("node:fs")
const path = require("node:path")
const crypto = require("node:crypto")
const feed = require("./update-feed.cjs")
const { runtime } = require("./update-runtime.json")
const day = 24 * 60 * 60 * 1000

function chooseFile(manifest, platform = process.platform, arch = process.arch, image = process.env.APPIMAGE) {
  const { version, files } = manifest
  const [wheel, ...installers] = feed.names(version, manifest.schema)
  let name = wheel
  if (manifest.runtime !== runtime) {
    if (manifest.runtime < runtime) throw Error("This update requires an older desktop runtime.")
    const suffix = {
      darwin: "mac-" + arch + ".dmg",
      win32: "win-" + arch + ".exe",
      linux: "linux-" + arch + (image ? ".AppImage" : ".deb")
    }[platform]
    name = installers.find(item => item.endsWith("-" + suffix))
  }
  const file = files.find(item => item.name === name)
  if (!file) throw Error("No compatible update.")
  return file
}

const readFlags = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0) | (fs.constants.O_NONBLOCK || 0)

function sameFile(a, b) {
  return b.isFile() && a.dev === b.dev && a.ino === b.ino && a.size === b.size &&
    a.mtimeMs === b.mtimeMs && a.ctimeMs === b.ctimeMs
}

// Native installers can be up to 1 GiB. Hash in bounded chunks off the startup
// path, and check the opened descriptor against the regular file we inspected.
async function digestFile({ destination, stat }, signal) {
  const handle = await fs.promises.open(destination, readFlags)
  try {
    if (!sameFile(stat, await handle.stat())) throw Error("The saved package changed.")
    const digest = crypto.createHash("sha256")
    const buffer = Buffer.allocUnsafe(Math.min(stat.size, 256 * 1024))
    let remaining = stat.size
    while (remaining > 0) {
      signal?.throwIfAborted()
      const { bytesRead } = await handle.read(buffer, 0, Math.min(remaining, buffer.length))
      if (!bytesRead) throw Error("The saved package was truncated.")
      digest.update(buffer.subarray(0, bytesRead))
      remaining -= bytesRead
    }
    return digest.digest("hex")
  } finally {
    await handle.close()
  }
}

// The JSON pointer is a preference, never the authority for what can run.
// Recheck the signature and local wheel before every launch, even offline.
class UpdateStore {
  constructor(root, bundled, publicKey) {
    this.root = path.resolve(root)
    this.bundled = bundled
    this.current = bundled
    this.key = publicKey
    this.state = {}
    this.file = path.join(this.root, "settings.json")
    try {
      const data = JSON.parse(fs.readFileSync(this.file, "utf8"))
      this.state = {
        automatic: data.automatic === true,
        checked: Number.isSafeInteger(data.checked) ? data.checked : 0,
        active: data.active, pending: data.pending, staged: data.staged
      }
    } catch { /* A missing or broken preference starts offline with the bundled app. */ }
  }

  save(changes) {
    fs.mkdirSync(this.root, { recursive: true, mode: 0o700 })
    const next = { ...this.state, ...changes }
    const tmp = this.file + "." + crypto.randomUUID()
    try {
      fs.writeFileSync(tmp, JSON.stringify(next), { flag: "wx", mode: 0o600, flush: true })
      fs.renameSync(tmp, this.file)
      this.state = next
    } finally {
      fs.rmSync(tmp, { force: true })
    }
  }

  metadata(id) {
    if (typeof id !== "string" || !/^package-[a-zA-Z0-9]{6}$/.test(id)) throw Error("Invalid package.")
    const dir = path.join(this.root, id)
    if (!fs.lstatSync(this.root).isDirectory() || !fs.lstatSync(dir).isDirectory()) throw Error("Invalid package directory.")
    let nameOnDisk = path.join(dir, "Loopomi-update.json")
    let info = fs.lstatSync(nameOnDisk, { throwIfNoEntry: false })
    if (!info) {
      nameOnDisk = path.join(dir, "Bluefold-update.json")
      info = fs.lstatSync(nameOnDisk)
    }
    if (!info.isFile() || info.size > 65536) throw Error("Invalid saved metadata.")
    const fd = fs.openSync(nameOnDisk, readFlags)
    try {
      if (!sameFile(info, fs.fstatSync(fd))) throw Error("The saved metadata changed.")
      const manifest = feed.verifyManifest(fs.readFileSync(fd), this.key)
      if (path.basename(nameOnDisk) !== feed.manifestName(manifest.version)) throw Error("Unexpected saved metadata name.")
      return { dir, manifest }
    } finally {
      fs.closeSync(fd)
    }
  }

  read(id) {
    const { dir, manifest } = this.metadata(id)
    const { version } = manifest
    if (manifest.runtime !== runtime || !feed.newer(version, this.bundled)) return null
    const { name, sha256, size } = chooseFile(manifest)
    const wheel = path.join(dir, name)
    const stat = fs.lstatSync(wheel)
    if (!stat.isFile() || stat.size !== size ||
        crypto.createHash("sha256").update(fs.readFileSync(wheel)).digest("hex") !== sha256) {
      throw Error("The saved package failed verification.")
    }
    return { id, wheel, sha256, version }
  }

  // Consume the candidate once. Until the new service AND interface have
  // started, another launch (including after a crash) uses the working copy.
  boot() {
    let active, rejected = false
    if (this.state.active) {
      try { active = this.read(this.state.active) } catch { rejected = true }
    }
    if (this.state.pending) {
      const id = this.state.pending
      try {
        this.save({ pending: null })
        const candidate = this.read(id)
        if (candidate && feed.newer(candidate.version, active?.version || this.bundled)) {
          this.current = candidate.version
          return { update: candidate, trial: true }
        }
      } catch { rejected = true }
    }
    if (rejected && !active) {
      try { this.save({ active: null }) } catch { /* still use the bundled app */ }
    }
    this.current = active?.version || this.bundled
    return { update: active, rejected }
  }

  inspect(id) {
    const { dir, manifest } = this.metadata(id)
    if (!feed.newer(manifest.version, this.current)) throw Error("This update is out of date.")
    const file = chooseFile(manifest)
    const destination = path.join(dir, file.name)
    const stat = fs.lstatSync(destination)
    if (!stat.isFile() || stat.size !== file.size) throw Error("Invalid saved package.")
    return { manifest, file, destination, stat }
  }

  // Offer a saved download offline without hashing a large installer at startup.
  staged() {
    if (!this.state.staged) return null
    try {
      const { manifest } = this.inspect(this.state.staged)
      return { manifest }
    } catch { return null }
  }

  async prepare({ manifest, raw }, options = {}) {
    options.signal?.throwIfAborted()
    const signed = feed.verifyManifest(raw, this.key, manifest.version)
    if (!feed.newer(signed.version, this.current)) throw Error("This update is out of date.")
    const file = chooseFile(signed)
    fs.mkdirSync(this.root, { recursive: true, mode: 0o700 })
    if (!fs.lstatSync(this.root).isDirectory()) throw Error("Invalid update directory.")
    const dir = fs.mkdtempSync(path.join(this.root, "package-"))
    const dest = path.join(dir, file.name)
    try {
      await feed.download(signed.version, file, dest, options)
      options.signal?.throwIfAborted()
      fs.writeFileSync(path.join(dir, feed.manifestName(signed.version)), raw, { flag: "wx", mode: 0o600, flush: true })
      const id = path.basename(dir)
      this.save({ staged: id })
      return { manifest: signed }
    } catch (error) {
      fs.rmSync(dir, { recursive: true, force: true })
      throw error
    }
  }

  async activate(version, { signal } = {}) {
    signal?.throwIfAborted()
    const id = this.state.staged
    const saved = this.inspect(id)
    if (saved.manifest.version !== version) throw Error("The selected update changed.")
    const digest = await digestFile(saved, signal)
    signal?.throwIfAborted()
    // Recheck the pointer, signature and path after yielding to the event loop.
    if (id !== this.state.staged) throw Error("The selected update changed.")
    const current = this.inspect(id)
    if (current.destination !== saved.destination || !sameFile(saved.stat, current.stat) ||
        digest !== saved.file.sha256 || digest !== current.file.sha256) {
      this.save({ staged: null })
      throw Error("The saved package failed verification.")
    }
    if (current.manifest.runtime !== runtime) return { installer: current.destination }
    this.save({ pending: id, staged: null })
    return { restart: true }
  }
}

class UpdateController {
  constructor(store, current, ui) {
    this.store = store
    this.current = current
    this.ui = ui
    this.release = store.staged()
    this.phase = this.release ? "ready" : "idle"
  }

  // Only display data crosses the bridge. Keep the signed release and file paths here.
  snapshot() {
    const state = { automatic: !!this.store.state.automatic, busy: !!this.request,
      current: this.current, phase: this.phase }
    if (this.release) {
      const { manifest } = this.release
      const file = chooseFile(manifest)
      state.version = manifest.version
      state.size = file.size
      state.kind = manifest.runtime === runtime ? "restart" : file.name.endsWith(".AppImage") ? "appimage"
        : file.name.endsWith(".dmg") ? "dmg" : file.name.endsWith(".exe") ? "windows" : "installer"
    }
    if (this.phase === "downloading") state.percent = this.percent
    if (this.phase === "error") state.failed = this.failed
    return state
  }

  schedule() {
    clearTimeout(this.timer)
    if (!this.store.state.automatic || this.closed) return
    const age = Date.now() - (this.lastAttempt || this.store.state.checked || 0)
    const delay = age < 0 ? 0 : day - age
    this.timer = setTimeout(() => this.check(true), Math.max(delay, 15000))
    this.timer.unref()
  }

  automatic(value) {
    try { this.store.save({ automatic: value }) }
    catch { this.ui.error("Could not save your update preference.") }
    if (!value && this.background) this.cancel()
    this.schedule()
    return !!this.store.state.automatic
  }

  cancel() {
    if (this.phase !== "applying") this.request?.abort()
  }

  close() {
    this.closed = true
    clearTimeout(this.timer)
    this.request?.abort()
  }

  async run(phase, action, background = false) {
    if (this.closed || this.request) return
    clearTimeout(this.timer)
    this.request = new AbortController()
    const { signal } = this.request
    this.background = background
    const previous = this.phase
    this.phase = phase
    try {
      await action(signal)
    } catch {
      if (signal.aborted || background || (phase === "checking" && previous === "ready")) this.phase = previous
      else {
        this.failed = phase
        this.phase = "error"
      }
    } finally {
      this.request = undefined
      this.background = false
      if (!this.closed) {
        this.ui.status(null, -1)
        this.schedule()
      }
    }
  }

  async check(background = false) {
    if (background && !this.store.state.automatic) return
    return this.run("checking", async signal => {
      this.lastAttempt = Date.now()
      if (this.store.state.automatic) this.store.save({ checked: this.lastAttempt })
      this.ui.status("Checking for Updates…", -1)
      const release = await feed.check(this.current, this.store.key, { signal })
      signal.throwIfAborted()
      if (release) chooseFile(release.manifest)
      const staged = this.store.staged()
      if (staged && (!release || !feed.newer(release.manifest.version, staged.manifest.version))) {
        this.release = staged
        this.phase = "ready"
      } else {
        this.release = release
        this.phase = release ? "available" : background ? "idle" : "current"
      }
    }, background)
  }

  async download() {
    if (this.phase !== "available" && !(this.phase === "error" && this.failed === "downloading")) return
    return this.run("downloading", async signal => {
      this.percent = 0
      this.ui.status("Downloading Update…", 0)
      await this.store.prepare(this.release, {
        signal,
        onProgress: (bytes, total) => {
          const percent = Math.floor(bytes * 100 / total)
          if (signal.aborted || this.percent === percent) return
          this.percent = percent
          this.ui.status("Downloading Update… " + percent + "%", percent / 100)
        }
      })
      this.phase = "ready"
    })
  }

  async apply() {
    if (!["ready", "opened", "revealed"].includes(this.phase)) return
    return this.run("applying", async signal => {
      this.ui.status("Verifying Update…", -1, false)
      const ready = await this.store.activate(this.release.manifest.version, { signal })
      signal.throwIfAborted()
      if (ready.restart) this.ui.restart()
      else this.phase = await this.ui.install(ready.installer)
    })
  }
}

module.exports = { chooseFile, UpdateStore, UpdateController }
