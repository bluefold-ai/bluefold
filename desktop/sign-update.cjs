// Offline release tool. Keep all signing code and key material out of the desktop app.
const crypto = require("node:crypto")
const fs = require("node:fs")
const path = require("node:path")
const { isDeepStrictEqual, parseArgs } = require("node:util")
const { names, manifestName, releaseRuntime, validateManifest, verifyManifest } = require("./update-feed.cjs")

const usage = "node desktop/sign-update.cjs --dir DIR (--key FILE | --verify) [--patch --version X.Y.Z] [--runtime N] [--assets FILE]"

function regular(file) {
  const stat = fs.lstatSync(file)
  if (!stat.isFile()) throw Error("Expected a regular file for " + path.basename(file))
  return stat
}

function readSmall(file, limit = 65536) {
  if (regular(file).size > limit) throw Error("File too large for " + path.basename(file))
  return fs.readFileSync(file)
}

function privateKey(file, dir, pinned) {
  const stat = regular(file)
  for (const root of [path.resolve(__dirname, ".."), dir]) {
    const rel = path.relative(fs.realpathSync(root), fs.realpathSync(file))
    if (!path.isAbsolute(rel) && !rel.startsWith(".." + path.sep)) {
      throw Error("Keep the signing key outside the repository and release directory.")
    }
  }
  if (process.platform !== "win32" && (stat.mode & 0o077)) throw Error("Restrict signing key permissions to its owner.")
  const key = crypto.createPrivateKey(readSmall(file))
  if (key.asymmetricKeyType !== "ed25519" || !crypto.createPublicKey(key).equals(pinned)) {
    throw Error("The signing key does not match the pinned Ed25519 public key.")
  }
  return key
}

function readAssets(file, sums) {
  const rows = JSON.parse(readSmall(file, 1024 * 1024))
  if (!Array.isArray(rows)) throw Error("Expected a list of uploaded assets.")
  const assets = new Map()
  for (const row of rows) {
    if (row.state !== "uploaded" || assets.has(row.name)) throw Error("Incomplete or duplicate release asset.")
    assets.set(row.name, row)
  }
  const checksums = assets.get("SHA256SUMS")
  if (checksums) {
    if (checksums.size !== sums.length || checksums.digest !== "sha256:" + crypto.hash("sha256", sums)) {
      throw Error("Uploaded SHA256SUMS differs from the trusted copy.")
    }
    assets.delete("SHA256SUMS")
  }
  return assets
}

async function release(dir, version, runtime, assetFile, schema) {
  const sums = readSmall(path.join(dir, "SHA256SUMS"))
  const assets = assetFile && readAssets(assetFile, sums)
  const remaining = new Set(names(version, schema))
  for (const name of fs.readdirSync(dir)) {
    if (/\.(whl|dmg|exe|deb|AppImage)$/i.test(name) && !remaining.has(name)) {
      throw Error("Unexpected package in the release directory.")
    }
  }
  const files = []
  for (const line of sums.toString("utf8").replace(/\r?\n$/, "").split(/\r?\n/)) {
    const match = /^([0-9a-f]{64})  ([A-Za-z0-9][A-Za-z0-9_.-]*)$/.exec(line)
    if (!match || !remaining.delete(match[2])) throw Error("Invalid or duplicate SHA256SUMS entry.")
    const [, sha256, name] = match
    const row = assets?.get(name)
    if (assets && row?.digest !== "sha256:" + sha256) throw Error("Missing or mismatched upload for " + name)
    files.push({ name, size: row ? row.size : regular(path.join(dir, name)).size, sha256 })
  }
  if (assets && assets.size !== files.length) throw Error("Unexpected release assets.")
  const manifest = { schema, version, runtime, files }
  // Enforce the same format, platform set and download limits as the installed client.
  validateManifest(manifest, version)
  for (const file of files) {
    const local = path.join(dir, file.name)
    if (assets && !fs.existsSync(local)) continue
    if (regular(local).size !== file.size) throw Error("Incorrect size for " + file.name)
    const hash = crypto.createHash("sha256")
    for await (const chunk of fs.createReadStream(local)) hash.update(chunk)
    if (hash.digest("hex") !== file.sha256) throw Error("Incorrect SHA-256 for " + file.name)
  }
  return manifest
}

async function main() {
  const string = { type: "string" }
  const { values } = parseArgs({ options: {
    patch: { type: "boolean" }, key: string, dir: string, version: string, runtime: string, assets: string, verify: { type: "boolean" }
  } })
  if (!values.dir || values.assets === "" || Boolean(values.key) === Boolean(values.verify)) throw Error(usage)
  const version = values.version ?? require("./package.json").version
  if (values.runtime !== undefined && !/^[1-9]\d*$/.test(values.runtime)) throw Error("Invalid runtime number.")
  const runtime = values.runtime === undefined ? releaseRuntime(version) : Number(values.runtime)
  const output = path.join(values.dir, manifestName(version))
  const pinned = crypto.createPublicKey(readSmall(path.join(__dirname, "update-public.pem")))
  if (values.patch && (!values.version || runtime < 5)) throw Error("A patch requires an explicit version and a compatible desktop.")
  const manifest = await release(values.dir, version, runtime, values.assets, values.patch ? 2 : 1)
  if (values.verify) {
    const signed = verifyManifest(readSmall(output).toString("utf8"), pinned, version)
    if (!isDeepStrictEqual(signed, manifest)) throw Error("The signed release differs from these packages.")
    console.log("Verified", output)
    return
  }
  const key = privateKey(values.key, values.dir, pinned)
  const payload = Buffer.from(JSON.stringify(manifest))
  const signature = crypto.sign(null, payload, key)
  const raw = JSON.stringify({ payload: payload.toString("base64"), signature: signature.toString("base64") }) + "\n"
  verifyManifest(raw, pinned, version)
  fs.writeFileSync(output, raw, { flag: "wx" })
  console.log("Signed", output)
}

main().catch(error => {
  console.error(error.message)
  process.exitCode = 1
})
