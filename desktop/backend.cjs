const { spawn } = require("node:child_process")
const crypto = require("node:crypto")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const readline = require("node:readline")

function handshake(line, version) {
  const message = JSON.parse(line)
  if (message.version !== version || typeof message.owned !== "boolean" ||
    typeof message.url !== "string" || !/^http:\/\/127\.0\.0\.1:\d{1,5}\/\?key=[\w-]{32,64}$/.test(message.url)) {
    throw Error("The local service returned an invalid address or version.")
  }
  return { url: new URL(message.url), owned: message.owned }
}

// AppImage mounts disappear on exit and get a different path on the next launch.
// Keep Python and its workers at a stable path, including virtual environment links.
function persistentRuntime(folder, data) {
  const digest = crypto.createHash("sha256")
    .update(fs.readFileSync(path.join(folder, "bluefold-runtime.json")))
    .update(fs.readFileSync(path.join(folder, "lib/python3.12/site-packages", "loopomi-" + require("./package.json").version + ".dist-info", "RECORD")))
    .digest("hex")
  const base = path.join(data, "bluefold")
  const cached = path.join(base, "runtime-" + digest)
  if (fs.existsSync(path.join(cached, "bin/python3"))) return cached
  fs.mkdirSync(base, { recursive: true, mode: 0o700 })
  const staging = fs.mkdtempSync(path.join(base, ".install-"))
  try {
    fs.cpSync(folder, staging, { recursive: true })
    fs.renameSync(staging, cached)
  } finally {
    fs.rmSync(staging, { recursive: true, force: true })
  }
  return cached
}

// Finder and desktop launchers may omit the shell's NVM path. Keep explicit PATH entries first.
function nvmAgentPaths(root) {
  const versions = path.join(root, "versions", "node")
  let entries
  try { entries = fs.readdirSync(versions) } catch { return [] }
  return entries.filter(name => /^v\d+\.\d+\.\d+$/.test(name))
    .sort((a, b) => b.localeCompare(a, "en", { numeric: true }))
    .map(name => path.join(versions, name, "bin"))
    .filter(bin => fs.existsSync(path.join(bin, "node")) &&
      ["codex", "claude"].some(name => fs.existsSync(path.join(bin, name))))
}

function command(resources, wsl, update, own) {
  // Read through Electron's asar support. The sidecar cannot open files inside it.
  const launch = update ? [
    fs.readFileSync(path.join(__dirname, "launch-update.py"), "utf8").replaceAll("\r\n", "\n"),
    update.wheel, update.sha256, update.version
  ] : []
  const home = os.homedir()
  const env = { ...process.env }
  for (const key of ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "ELECTRON_RUN_AS_NODE", "NODE_OPTIONS"]) delete env[key]
  // Both apps would otherwise find each other's service in window.json. With the
  // same version, one of them would show the other's window.
  if (own && !wsl) env.BLUEFOLD_HOME ||= path.join(home, own)
  if (wsl) {
    // Windows variables do not reach the distribution, which has its own home folder.
    const place = own ? `export BLUEFOLD_HOME="\${BLUEFOLD_HOME:-$HOME/${own}}"\n` : ""
    const archive = path.join(resources, "linux-runtime.tar.gz")
    const digest = crypto.createHash("sha256").update(fs.readFileSync(archive)).digest("hex")
    return {
      exe: path.join(process.env.SystemRoot, "System32", "wsl.exe"), env,
      args: ["--cd", "~", "--exec", "/bin/sh", "-c", place + fs.readFileSync(path.join(__dirname, "wsl.sh"), "utf8").replaceAll("\r\n", "\n"), "bluefold", archive, digest, ...launch]
    }
  }
  const windows = process.platform === "win32"
  let folder = path.join(resources, "runtime")
  if (process.platform === "linux" && env.APPIMAGE) {
    folder = persistentRuntime(folder, env.XDG_DATA_HOME || path.join(home, ".local", "share"))
  }
  const pathKey = Object.keys(env).find(k => k.toUpperCase() === "PATH") || "PATH"
  const available = [path.join(folder, windows ? "Scripts" : "bin"), env[pathKey]]
  if (!windows) {
    available.push(path.join(home, ".local", "bin"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin")
    const nvm = env.NVM_DIR && path.isAbsolute(env.NVM_DIR) ? env.NVM_DIR : path.join(home, ".nvm")
    for (const bin of nvmAgentPaths(nvm)) {
      if (!available.some(entry => entry?.split(path.delimiter).includes(bin))) available.push(bin)
    }
  }
  env[pathKey] = available.filter(Boolean).join(path.delimiter)
  return {
    exe: path.join(folder, windows ? "python.exe" : "bin/python3"), env,
    args: ["-I", "-B", "-u", "-X", "utf8", ...(update
      ? ["-c", ...launch, path.dirname(update.wheel)]
      : ["-m", "bluefold.desktop"])]
  }
}

function start(resources, wsl, version, disconnected, update, own) {
  const { exe, args, env } = command(resources, wsl, update, own)
  const child = spawn(exe, args, { cwd: os.homedir(), env, windowsHide: true, stdio: ["pipe", "pipe", "pipe"] })
  let closed = false, owned = false, errorText = "", stopping
  const finished = new Promise(resolve => child.once("close", resolve))
  const stop = () => {
    if (stopping) return stopping
    closed = true
    // Send an explicit byte and wait for Python to remove its window marker.
    // On Windows the OS can tear down child processes as soon as Electron exits.
    child.stdin.end("\n")
    stopping = new Promise(resolve => {
      const timer = setTimeout(() => {
        if (child.exitCode === null) child.kill()
        resolve()
      }, 8000)
      finished.then(() => { clearTimeout(timer); resolve() })
    })
    return stopping
  }
  child.stdin.on("error", () => {})
  child.stderr.on("data", buf => { errorText = (errorText + buf.toString("utf8")).slice(-1200) })
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => { stop(); reject(Error("The local service did not start in time.")) }, wsl ? 120000 : 90000)
    function fail(reason) {
      clearTimeout(timer)
      reject(reason)
      if (owned && !closed) disconnected(reason)
    }
    child.once("error", fail)
    child.once("exit", code => {
      if (!closed) fail(Error(errorText.trim() || "The local service stopped (exit " + code + ")."))
    })
    const lines = readline.createInterface({ input: child.stdout })
    lines.once("line", line => {
      clearTimeout(timer)
      try {
        const received = handshake(line, version)
        owned = received.owned
        resolve(received.url)
      } catch {
        stop()
        reject(Error("Loopomi could not verify the local service."))
      }
    })
  })
  return { ready, stop }
}
module.exports = { handshake, command, start, persistentRuntime }
