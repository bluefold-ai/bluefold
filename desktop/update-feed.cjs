// Only the main process checks the public release feed. The release tag locates
// the manifest. An independent signing key authenticates the exact payload bytes.
const crypto = require("node:crypto")
const fs = require("node:fs/promises")

const latest = "https://api.github.com/repos/yoomi-labs/yoomi/releases/latest"
const updates = "https://yoomi-labs.github.io/yoomi/updates.json"
const releases = "https://github.com/yoomi-labs/yoomi/releases/download/"
const manifestLimit = 64 * 1024

function parts(version) {
  const values = typeof version === "string" && version.length <= 50 ? version.split(".") : []
  if (values.length !== 3 || !values.every(v => /^(?:0|[1-9]\d*)$/.test(v) && Number.isSafeInteger(Number(v)))) {
    throw Error("Expected a stable Yoomi version.")
  }
  return values.map(Number)
}

function newer(version, current) {
  const a = parts(version), b = parts(current)
  for (let i = 0; i < 3; i++) if (a[i] !== b[i]) return a[i] > b[i]
  return false
}

// These two published releases are still linked by the live feed. Their signed
// payloads include the original filenames and runtime, which must remain exact.
function legacy(version) {
  parts(version)
  return version === "0.2.3" || version === "0.2.4"
}

function releaseRuntime(version) {
  // The first Yoomi shell still uses the previous repository for updates.
  if (version === "0.2.5") return 6
  if (legacy(version)) return 5
  // 0.2.12 is the last release on runtime 7, before hourly update checks.
  if (!newer(version, "0.2.12")) return 7
  // 0.2.22 adds the Python dependencies for ChatGPT sign-in.
  return newer(version, "0.2.21") ? require("./update-runtime.json").runtime : 8
}

function manifestName(version) {
  return legacy(version) ? "Bluefold-update.json" : "Yoomi-update.json"
}

function names(version, schema = 1) {
  const product = legacy(version) ? "Bluefold" : "Yoomi"
  const wheel = product.toLowerCase() + "-" + version + "-py3-none-any.whl"
  if (schema === 2) return [wheel]
  if (schema !== 1) throw Error("Unknown update schema.")
  return [
    wheel,
    ...["mac-arm64.dmg", "mac-x64.dmg", "win-x64.exe", "linux-x64.deb", "linux-x64.AppImage"]
      .map(target => product + "-" + version + "-" + target)
  ]
}

function validateFile(file, remaining) {
  if (!file || !remaining.delete(file.name) || Object.keys(file).length !== 3 ||
      !Number.isSafeInteger(file.size) || file.size <= 0 ||
      file.size > (file.name.endsWith(".whl") ? 64 : 1024) * 1024 * 1024 ||
      typeof file.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(file.sha256)) {
    throw Error("The update lists an invalid file.")
  }
}

function validateManifest(payload, expectedVersion) {
  if (![1, 2].includes(payload?.schema) || Object.keys(payload).length !== 4 ||
      !Number.isSafeInteger(payload.runtime) || payload.runtime < 1 ||
      (expectedVersion !== undefined && payload.version !== expectedVersion) ||
      !Array.isArray(payload.files)) {
    throw Error("The update manifest does not match this release.")
  }
  const remaining = new Set(names(payload.version, payload.schema))
  if (payload.files.length !== remaining.size) throw Error("Unexpected number of update files.")
  for (const file of payload.files) validateFile(file, remaining)
  return payload
}

function decode(value) {
  if (typeof value === "string" && value.length) {
    const bytes = Buffer.from(value, "base64")
    if (bytes.toString("base64") === value) return bytes
  }
  throw Error("Invalid update signature encoding.")
}

function json(data) {
  try { return JSON.parse(typeof data === "string" ? data : new TextDecoder("utf8", { fatal: true }).decode(data)) }
  catch { throw Error("Invalid update metadata.") }
}

function verifyManifest(raw, publicKey, expectedVersion) {
  if (Buffer.byteLength(raw) > manifestLimit) throw Error("Update manifest too large.")
  const envelope = json(raw)
  if (!envelope || Object.keys(envelope).length !== 2) throw Error("Invalid update manifest.")
  const bytes = decode(envelope.payload), signature = decode(envelope.signature)
  const key = publicKey instanceof crypto.KeyObject ? publicKey : crypto.createPublicKey(publicKey)
  if (key.type !== "public" || key.asymmetricKeyType !== "ed25519" ||
      signature.length !== 64 || !crypto.verify(null, bytes, key, signature)) {
    throw Error("Could not verify Yoomi’s update signature.")
  }
  return validateManifest(json(bytes), expectedVersion)
}

// Never follow a URL supplied in release notes or the manifest. GitHub redirects
// binary downloads to its CDN, where the URL can contain temporary query tokens.
async function* chunks(address, limit, signal, fetch) {
  const source = new URL(address)
  let url = source
  for (let hop = 0; hop <= 3; hop++) {
    signal.throwIfAborted()
    const response = await fetch(url.href, {
      signal, credentials: "omit", redirect: "manual", cache: "no-store", referrerPolicy: "no-referrer",
      headers: { "User-Agent": "YoomiDesktop" }
    })
    if (response.status !== 200 || response.redirected || !response.body) {
      await response.body?.cancel()
      const location = response.headers.get("location")
      if (!location || response.redirected || address === latest || address === updates ||
          ![301, 302, 303, 307, 308].includes(response.status)) {
        throw Error("GitHub could not provide the update (HTTP " + response.status + ").")
      }
      url = new URL(location, url)
      if (url.protocol !== "https:" || url.username || url.password || url.hash ||
          !(url.origin === "https://release-assets.githubusercontent.com" ||
            (url.origin === source.origin && url.pathname === source.pathname))) {
        throw Error("Unexpected update redirect.")
      }
      continue
    }
    let received = 0
    for await (const chunk of response.body) {
      signal.throwIfAborted()
      received += chunk.byteLength
      if (received > limit) throw Error("The update response exceeded its size limit.")
      yield chunk
    }
    signal.throwIfAborted()
    return
  }
  throw Error("Too many update redirects.")
}

function deadline(signal, milliseconds) {
  const timeout = AbortSignal.timeout(milliseconds)
  return signal ? AbortSignal.any([signal, timeout]) : timeout
}

async function text(address, limit, signal, fetch) {
  const buffers = []
  for await (const chunk of chunks(address, limit, signal, fetch)) buffers.push(chunk)
  return new TextDecoder("utf8", { fatal: true }).decode(Buffer.concat(buffers))
}

async function check(current, publicKey, { signal, fetch = globalThis.fetch } = {}) {
  const until = deadline(signal, 30000)
  const release = json(await text(latest, 512 * 1024, until, fetch))
  if (release?.draft !== false || release.prerelease !== false ||
      typeof release.tag_name !== "string" || !release.tag_name.startsWith("v")) {
    throw Error("GitHub did not return a stable Yoomi release.")
  }
  // Older desktops only know about /latest. Always offer a new full release
  // first, even when Pages is unreachable or still advertises an older patch.
  const desktop = release.tag_name.slice(1)
  const full = newer(desktop, current)
  let version = desktop
  if (!full) {
    // Pages can only suggest a version. It cannot authorize a download,
    // specify its location or override the signed runtime requirement.
    const hint = json(await text(updates, 1024, until, fetch))
    if (!hint || Object.keys(hint).length !== 2) throw Error("Invalid update index.")
    const [major, minor] = parts(hint.desktop)
    if (!newer(hint.version, current) || hint.desktop !== desktop ||
        !hint.version.startsWith(major + "." + minor + ".")) return null
    version = hint.version
  }
  const raw = await text(releases + "v" + version + "/" + manifestName(version), manifestLimit, until, fetch)
  const manifest = verifyManifest(raw, publicKey, version)
  if (manifest.schema !== (full ? 1 : 2)) throw Error("Unexpected update schema for this release.")
  if (!full && manifest.runtime !== require("./update-runtime.json").runtime) {
    throw Error("The patch requires a different desktop runtime.")
  }
  return { manifest, raw }
}

// The caller supplies a fresh path in a private staging directory. Only promote
// the file after this promise succeeds. Never overwrite an existing file.
async function download(version, file, destination, { signal, fetch = globalThis.fetch, onProgress } = {}) {
  validateFile(file, new Set(names(version)))
  const until = deadline(signal, 30 * 60 * 1000)
  const { name, size, sha256 } = file
  const digest = crypto.createHash("sha256")
  const output = await fs.open(destination, "wx", 0o600)
  try {
    try {
      let received = 0
      for await (const chunk of chunks(releases + "v" + version + "/" + name, size, until, fetch)) {
        digest.update(chunk)
        await output.writeFile(chunk)
        received += chunk.byteLength
        onProgress?.(received, size)
      }
      if (received !== size || digest.digest("hex") !== sha256) {
        throw Error("Update verification failed. Please try again.")
      }
      await output.sync()
    } finally {
      await output.close()
    }
    until.throwIfAborted()
  } catch (error) {
    await fs.unlink(destination)
    throw error
  }
}

module.exports = { newer, names, manifestName, releaseRuntime, validateManifest, verifyManifest, check, download }
