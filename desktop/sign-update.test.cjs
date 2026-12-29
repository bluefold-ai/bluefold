const test = require("node:test")
const assert = require("node:assert/strict")
const { spawnSync } = require("node:child_process")
const crypto = require("node:crypto")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const { names, verifyManifest } = require("./update-feed.cjs")

const version = "3.2.1"
const hash = data => crypto.hash("sha256", data)
const pem = key => key.export({ format: "pem", type: "pkcs8" })

// Exercise the standalone CLI in a disposable checkout with its own signing identity.
function fixture(t, { assetVersion = version, schema = 1, runtime = 1 } = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "bluefold signing "))
  t.after(() => fs.rmSync(root, { recursive: true, force: true }))
  const repo = path.join(root, "repo", "desktop"), dir = path.join(root, "release")
  fs.mkdirSync(repo, { recursive: true })
  fs.mkdirSync(dir)
  for (const file of ["sign-update.cjs", "update-feed.cjs"]) {
    fs.copyFileSync(path.join(__dirname, file), path.join(repo, file))
  }
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519")
  const key = path.join(root, "test.pem")
  fs.writeFileSync(key, pem(privateKey), { mode: 0o600 })
  fs.writeFileSync(path.join(repo, "update-public.pem"), publicKey.export({ format: "pem", type: "spki" }))
  fs.writeFileSync(path.join(repo, "package.json"), JSON.stringify({ version }))
  fs.writeFileSync(path.join(repo, "update-runtime.json"), JSON.stringify({ runtime }))

  const files = names(assetVersion, schema).map(name => {
    const bytes = Buffer.from("test package " + name)
    fs.writeFileSync(path.join(dir, name), bytes)
    return { name, size: bytes.length, sha256: hash(bytes) }
  })
  const sums = path.join(dir, "SHA256SUMS")
  fs.writeFileSync(sums, files.map(f => f.sha256 + "  " + f.name + "\n").join(""))
  const output = path.join(dir, "Loopomi-update.json")
  const run = (...args) => spawnSync(process.execPath, ["sign-update.cjs", "--dir", dir, ...args], { cwd: repo, encoding: "utf8" })
  const sign = (...args) => run("--key", key, ...args)
  function rejected(result) {
    assert.equal(result.status, 1, result.stdout + result.stderr)
    assert.equal(fs.existsSync(output), false)
  }
  return { files, dir, root, key, publicKey, sums, output, run, sign, rejected }
}

test("offline signing creates a pinned, verifiable release and never overwrites it", t => {
  const f = fixture(t)
  const signed = f.sign()
  assert.equal(signed.status, 0, signed.stderr)
  const raw = fs.readFileSync(f.output, "utf8")
  assert.deepEqual(verifyManifest(raw, f.publicKey, version), { schema: 1, version, runtime: 1, files: f.files })
  assert.equal(f.run("--verify").status, 0)
  assert.equal(f.run("--verify", "--runtime", "2").status, 1)
  assert.equal(f.sign().status, 1)
  assert.equal(fs.readFileSync(f.output, "utf8"), raw)
  const envelope = JSON.parse(raw)
  envelope.payload = Buffer.from("{}").toString("base64")
  fs.writeFileSync(f.output, JSON.stringify(envelope))
  assert.equal(f.run("--verify").status, 1)
})

test("historical signed releases verify with their original runtime and filenames", t => {
  for (const [assetVersion, schema] of [["0.2.3", 1], ["0.2.4", 2]]) {
    const f = fixture(t, { assetVersion, schema, runtime: 6 })
    const args = ["--version", assetVersion, ...(schema === 2 ? ["--patch"] : [])]
    const signed = f.sign(...args)
    assert.equal(signed.status, 0, signed.stderr)
    const raw = fs.readFileSync(path.join(f.dir, "Bluefold-update.json"))
    assert.deepEqual(verifyManifest(raw, f.publicKey, assetVersion), { schema, version: assetVersion, runtime: 5, files: f.files })
    assert.equal(f.run("--verify", ...args).status, 0)
    assert.equal(f.run("--verify", ...args, "--runtime", "6").status, 1)
    assert.equal(fs.existsSync(f.output), false)
  }
})

test("patch signing uses the explicit patch version and only the matching wheel", t => {
  const patch = "3.2.123"
  const f = fixture(t, { assetVersion: patch, schema: 2, runtime: 5 })
  const args = ["--patch", "--version", patch]
  const signed = f.sign(...args)
  assert.equal(signed.status, 0, signed.stderr)
  const raw = fs.readFileSync(f.output)
  assert.deepEqual(verifyManifest(raw, f.publicKey, patch), { schema: 2, version: patch, runtime: 5, files: f.files })
  assert.equal(f.run("--verify", ...args).status, 0)
  assert.equal(f.run("--verify", ...args, "--runtime", "6").status, 1)
  assert.equal(f.run("--verify", "--version", patch).status, 1)
  assert.equal(f.sign(...args).status, 1)
  assert.deepEqual(fs.readFileSync(f.output), raw)
})

test("a patch requires an explicit version, a compatible runtime, the pinned key and exactly one wheel", t => {
  const f = fixture(t, { schema: 2, runtime: 5 })
  const args = ["--patch", "--version", version]
  f.rejected(f.sign("--patch"))
  f.rejected(f.sign("--patch", "--version", "3.2.2"))
  f.rejected(f.sign(...args, "--runtime", "4"))
  f.rejected(f.sign("--version", version))
  const installer = path.join(f.dir, names(version)[1])
  fs.writeFileSync(installer, "unexpected desktop installer")
  f.rejected(f.sign(...args))
  fs.unlinkSync(installer)
  const wheel = path.join(f.dir, f.files[0].name)
  const bytes = fs.readFileSync(wheel)
  fs.unlinkSync(wheel)
  f.rejected(f.sign(...args))
  fs.writeFileSync(wheel, bytes)
  fs.writeFileSync(f.key, pem(crypto.generateKeyPairSync("ed25519").privateKey))
  f.rejected(f.sign(...args))
})

test("offline patch signing accepts only matching uploaded wheel metadata", t => {
  const patch = "3.2.123"
  const f = fixture(t, { assetVersion: patch, schema: 2, runtime: 5 })
  const assets = path.join(f.root, "assets.json")
  const args = ["--patch", "--version", patch, "--assets", assets]
  const [{ name, size, sha256 }] = f.files
  const wheel = { name, size, digest: "sha256:" + sha256, state: "uploaded" }
  fs.unlinkSync(path.join(f.dir, name))
  for (const rows of [[], [{ ...wheel, digest: "sha256:" + hash("bad") }], [wheel, { ...wheel, name: names(patch)[1] }]]) {
    fs.writeFileSync(assets, JSON.stringify(rows))
    f.rejected(f.sign(...args))
  }
  fs.writeFileSync(assets, JSON.stringify([wheel]))
  const signed = f.sign(...args)
  assert.equal(signed.status, 0, signed.stderr)
  assert.equal(f.run("--verify", ...args).status, 0)
})

test("a valid full signature cannot verify a patch with the same version, runtime and wheel", t => {
  const f = fixture(t, { runtime: 5 })
  const args = ["--patch", "--version", version]
  f.rejected(f.sign(...args))
  assert.equal(f.sign().status, 0)
  assert.equal(f.run("--verify").status, 0)
  for (const { name } of f.files.slice(1)) fs.unlinkSync(path.join(f.dir, name))
  const [wheel] = f.files
  fs.writeFileSync(f.sums, wheel.sha256 + "  " + wheel.name + "\n")
  const result = f.run("--verify", ...args)
  assert.equal(result.status, 1)
  assert.match(result.stderr, /signed release differs/)
})

test("rejects invalid version, runtime, signing key, missing or changed files and ambiguous checksums", t => {
  const f = fixture(t)
  f.rejected(f.sign("--version", "1.0.0-beta"))
  f.rejected(f.sign("--version", "3.2.2"))
  f.rejected(f.sign("--runtime", "0"))
  const original = fs.readFileSync(f.sums, "utf8")
  fs.appendFileSync(f.sums, original)
  f.rejected(f.sign())
  fs.writeFileSync(f.sums, original)
  const extra = path.join(f.dir, "older.whl")
  fs.writeFileSync(extra, "another package")
  f.rejected(f.sign())
  fs.unlinkSync(extra)
  const file = path.join(f.dir, f.files[0].name)
  const bytes = fs.readFileSync(file)
  fs.writeFileSync(file, Buffer.alloc(bytes.length))
  f.rejected(f.sign())
  fs.unlinkSync(file)
  f.rejected(f.sign())
  fs.writeFileSync(file, bytes)
  const insideRelease = path.join(f.dir, "unsafe.pem")
  fs.copyFileSync(f.key, insideRelease)
  f.rejected(f.run("--key", insideRelease))
  fs.writeFileSync(f.key, pem(crypto.generateKeyPairSync("ed25519").privateKey))
  f.rejected(f.sign())
})

test("trusted CI metadata supports offline signing only when all release hashes and sizes agree", t => {
  const f = fixture(t)
  const assets = path.join(f.root, "assets.json")
  const rows = f.files.map(({ name, size, sha256 }) => ({ name, size, digest: "sha256:" + sha256, state: "uploaded" }))
  const sums = fs.readFileSync(f.sums)
  rows.push({ name: "SHA256SUMS", size: sums.length, digest: "sha256:" + hash(sums), state: "uploaded" })
  for (const { name } of f.files.slice(1)) fs.unlinkSync(path.join(f.dir, name))
  const sign = data => {
    fs.writeFileSync(assets, JSON.stringify(data))
    return f.sign("--runtime", "2", "--assets", assets)
  }
  for (const change of [{ state: "new" }, { size: -1 }, { size: rows[0].size + 1 }, { digest: "sha256:" + hash("bad") }]) {
    f.rejected(sign([{ ...rows[0], ...change }, ...rows.slice(1)]))
  }
  f.rejected(sign(rows.slice(1)))
  f.rejected(sign([...rows, rows[0]]))
  f.rejected(sign([...rows.slice(0, -1), { ...rows.at(-1), size: sums.length + 1 }]))
  const result = sign(rows)
  assert.equal(result.status, 0, result.stderr)
  assert.deepEqual(verifyManifest(fs.readFileSync(f.output), f.publicKey, version), { schema: 1, version, runtime: 2, files: f.files })
  assert.equal(f.run("--verify", "--runtime", "2", "--assets", assets).status, 0)
})
