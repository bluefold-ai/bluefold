const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const crypto = require("node:crypto")
const { check, download, newer, names, manifestName, releaseRuntime, verifyManifest } = require("./update-feed.cjs")
const { runtime } = require("./update-runtime.json")

const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519")
const version = "0.10.0"
const stable = { tag_name: "v" + version, draft: false, prerelease: false }
const latest = "https://api.github.com/repos/yoomi-labs/yoomi/releases/latest"
const updates = "https://yoomi-labs.github.io/yoomi/updates.json"
const base = "https://github.com/yoomi-labs/yoomi/releases/download/v0.10.0/"
const bytes = Buffer.from("Yoomi")
const sha256 = crypto.createHash("sha256").update(bytes).digest("hex")
const files = names(version).map(name => ({ name, sha256, size: bytes.length }))
const wheel = files.find(f => f.name.endsWith(".whl"))
const payload = { schema: 1, version, runtime: 1, files }

function sign(data) {
  const buffer = Buffer.from(JSON.stringify(data))
  return JSON.stringify({
    payload: buffer.toString("base64"),
    signature: crypto.sign(null, buffer, privateKey).toString("base64")
  })
}

function target(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "Yoomi updates "))
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }))
  return path.join(dir, wheel.name)
}

test("compare stable versions numerically, refusing ambiguous tags", () => {
  assert.ok(newer(version, "0.9.99"))
  assert.ok(newer("1.0.0", version))
  assert.ok(newer("1.0.10", "1.0.9"))
  assert.equal(newer(version, version), false)
  for (const invalid of [null, 2, "v0.1.2", "01.2.3", "1.2", "1.2.3.4", "1.2.3\n", "1.0.0-beta", "1.0.0+meta", "9007199254740992.0.0"]) {
    assert.throws(() => newer(invalid, version))
    assert.throws(() => newer(version, invalid))
  }
})

test("preserve release names and runtimes across the brand and repository moves", () => {
  for (const [tag, product] of [["0.2.3", "Bluefold"], ["0.2.4", "Bluefold"], ["0.2.5", "Yoomi"], ["0.2.6", "Yoomi"], ["0.2.12", "Yoomi"], ["0.2.13", "Yoomi"], ["0.2.21", "Yoomi"], ["0.2.22", "Yoomi"], ["0.3.0", "Yoomi"]]) {
    const legacy = product === "Bluefold"
    assert.equal(manifestName(tag), product + "-update.json")
    assert.equal(releaseRuntime(tag), { "0.2.5": 6, "0.2.6": 7, "0.2.12": 7, "0.2.13": 8, "0.2.21": 8, "0.2.22": 9 }[tag] ?? (legacy ? 5 : runtime))
    assert.deepEqual(names(tag, 2), [product.toLowerCase() + "-" + tag + "-py3-none-any.whl"])
    assert.equal(names(tag)[1], product + "-" + tag + "-mac-arm64.dmg")
    const other = (legacy ? "yoomi" : "bluefold") + "-" + tag + "-py3-none-any.whl"
    const patch = { schema: 2, version: tag, runtime: releaseRuntime(tag), files: [{ ...wheel, name: other }] }
    assert.throws(() => verifyManifest(sign(patch), publicKey, tag), /invalid file/)
  }
})

test("verify signatures with the pinned key before accepting the payload", () => {
  const raw = sign(payload)
  const pem = publicKey.export({ type: "spki", format: "pem" })
  assert.deepEqual(verifyManifest(raw, pem, version), payload)
  assert.deepEqual(verifyManifest(Buffer.from(raw), publicKey), payload)
  assert.throws(() => verifyManifest(raw, publicKey, "0.10.1"))
  const other = crypto.generateKeyPairSync("ed25519").publicKey
  assert.throws(() => verifyManifest(raw, other), /signature/)
  const forged = JSON.parse(raw)
  forged.payload = JSON.parse(sign({ ...payload, version: "1.0.0" })).payload
  assert.throws(() => verifyManifest(JSON.stringify(forged), publicKey), /signature/)
  for (const invalid of ["", "{}", raw.repeat(100), JSON.stringify({ ...JSON.parse(raw), signature: "AA" })]) {
    assert.throws(() => verifyManifest(invalid, publicKey))
  }
})

test("a signed manifest must name the entire release exactly once and bound each file", () => {
  const bad = [{ schema: 2 }, { version: "1.0.0" }, { runtime: 0 }, { runtime: "1" }, { files: files.slice(1) }]
  for (const change of [{ size: 0 }, { size: 64 * 1024 * 1024 + 1 }, { size: 1.5 }, { sha256: "b" },
    { url: "https://example.com" }, { name: "../" + wheel.name }, { name: files[1].name }]) {
    bad.push({ files: files.map(f => f === wheel ? { ...f, ...change } : f) })
  }
  for (const change of bad) assert.throws(() => verifyManifest(sign({ ...payload, ...change }), publicKey))
  assert.equal(verifyManifest(sign({ ...payload, runtime: 2 }), publicKey).runtime, 2)
})

test("a patch must contain precisely one version-matched wheel, even when signed", () => {
  const patch = { schema: 2, version, runtime, files: [wheel] }
  assert.deepEqual(names(version, 2), [wheel.name])
  assert.throws(() => names(version, 3))
  assert.deepEqual(verifyManifest(sign(patch), publicKey, version), patch)
  for (const change of [
    { schema: 1 }, { schema: "2" }, { schema: 3 }, { runtime: 0 }, { url: base },
    { files: [] }, { files }, { files: [wheel, wheel] }, { files: [files[1]] },
    { files: [{ ...wheel, name: names("0.10.1", 2)[0] }] },
    { files: [{ ...wheel, size: 64 * 1024 * 1024 + 1 }] }
  ]) assert.throws(() => verifyManifest(sign({ ...patch, ...change }), publicKey))
})

test("only newer, published stable versions trigger a manifest request", async () => {
  const fetch = async address => {
    if (address === latest) return Response.json(stable)
    assert.equal(address, updates)
    return Response.json({ desktop: version, version })
  }
  for (const current of [version, "1.0.0"]) assert.equal(await check(current, publicKey, { fetch }), null)
  for (const invalid of [{ draft: true }, { prerelease: true }, { tag_name: "1.2.3" }, { tag_name: "v0.10.0-rc1" }]) {
    await assert.rejects(check("0.1.0", publicKey, { fetch: async () => Response.json({ ...stable, ...invalid }) }))
  }
  await assert.rejects(check("0.1.0", publicKey, { fetch: async () => new Response("denied", { status: 403 }) }), /403/)
  await assert.rejects(check("0.1.0", publicKey, { fetch: async () => new Response("x".repeat(512 * 1024 + 1)) }), /limit/)
})

test("a stale or invalid Pages index cannot direct a download or downgrade a patch", async () => {
  const hint = { desktop: version, version: "0.10.123" }
  const lookup = response => check("0.10.99", publicKey, {
    fetch: async (url, options) => {
      if (url === latest) return Response.json(stable)
      assert.equal(url, updates)
      assert.equal(options.redirect, "manual")
      assert.equal(options.credentials, "omit")
      return response
    }
  })
  for (const change of [
    { desktop: "0.9.9" }, { desktop: "0.11.0" }, { version }, { version: "0.10.98" }, { version: "0.10.99" },
    { version: "0.11.0" }, { version: "1.10.123" }
  ]) assert.equal(await lookup(Response.json({ ...hint, ...change })), null)
  for (const invalid of [
    null, {}, { ...hint, url: "https://example.org/" }, { ...hint, version: "../0.10.100" },
    { ...hint, desktop: 1 }, { ...hint, version: "0.10.001" }
  ]) await assert.rejects(lookup(Response.json(invalid)), /index|stable/)
  await assert.rejects(lookup(new Response(" ".repeat(1025))), /size limit/)
  await assert.rejects(lookup(Response.redirect("https://release-assets.githubusercontent.com/file")), /302/)
})

test("a patch requires the pinned signature, exact tag, patch schema and installed runtime", async () => {
  const hint = { desktop: "0.2.1", version: "0.2.123" }
  const patch = { schema: 2, version: hint.version, runtime, files: [{ ...wheel, name: names(hint.version, 2)[0] }] }
  const lookup = raw => check("0.2.99", publicKey, {
    fetch: async url => {
      if (url === latest) return Response.json({ ...stable, tag_name: "v" + hint.desktop })
      if (url === updates) return Response.json(hint)
      assert.equal(url, "https://github.com/yoomi-labs/yoomi/releases/download/v0.2.123/Yoomi-update.json")
      return new Response(raw)
    }
  })
  const raw = sign(patch)
  assert.deepEqual(await lookup(raw), { raw, manifest: patch })
  await assert.rejects(lookup(JSON.stringify({ ...JSON.parse(raw), signature: JSON.parse(sign(payload)).signature })), /signature/)
  await assert.rejects(lookup(sign(payload)), /does not match/)
  await assert.rejects(lookup(sign({ ...patch, runtime: runtime + 1 })), /runtime/)
  const full = { ...patch, schema: 1, files: names(hint.version).map(name => ({ ...wheel, name })) }
  await assert.rejects(lookup(sign(full)), /schema/)
  // /latest must remain usable by old clients, even if a patch is marked latest by mistake.
  await assert.rejects(check(hint.desktop, publicKey, {
    fetch: async url => url === latest ? Response.json({ ...stable, tag_name: "v" + hint.version }) : new Response(raw)
  }), /schema/)
})

test("requests are anonymous, confined to GitHub and bound to the release version", async () => {
  const cdn = "https://release-assets.githubusercontent.com/assets/1?token=temporary"
  const raw = sign(payload)
  const seen = []
  async function fetch(address, options) {
    seen.push(address)
    assert.equal(options.redirect, "manual")
    assert.equal(options.credentials, "omit")
    assert.ok(options.signal instanceof AbortSignal)
    assert.equal(new Headers(options.headers).has("Authorization"), false)
    if (address === latest) return Response.json({ ...stable, assets: [{ url: "https://example.org/" }] })
    if (address === cdn) return new Response(raw)
    return Response.redirect(cdn)
  }
  assert.deepEqual(await check("0.1.0", publicKey, { fetch }), { raw, manifest: payload })
  assert.deepEqual(seen, [latest, base + "Yoomi-update.json", cdn])
  const mismatch = async address => address === latest ? Response.json({ ...stable, tag_name: "v0.10.1" }) : new Response(raw)
  await assert.rejects(check("0.1.0", publicKey, { fetch: mismatch }), /does not match/)
})

test("refuse downgraded, credentialed, redirected and looping URLs", async () => {
  for (const location of ["http://release-assets.githubusercontent.com/file", "https://github.com/not-bluefold/",
    "https://release-assets.githubusercontent.com.example.org", "https://user:@release-assets.githubusercontent.com/",
    "https://release-assets.githubusercontent.com:8443/", "blob:https://release-assets.githubusercontent.com/id"]) {
    let count = 0
    async function fetch(address) {
      if (address === latest) return Response.json(stable)
      count++
      return Response.redirect(location)
    }
    await assert.rejects(check("0.1.0", publicKey, { fetch }), /redirect/)
    assert.equal(count, 1)
  }
  const loop = async address => address === latest ? Response.json(stable) : Response.redirect(address)
  await assert.rejects(check("0.1.0", publicKey, { fetch: loop }), /Too many/)
})

test("download verified bytes, report progress and never overwrite a file", async t => {
  const destination = target(t), totals = []
  const fetch = async address => {
    assert.equal(address, base + wheel.name)
    return new Response(new ReadableStream({ start(controller) {
      controller.enqueue(bytes.subarray(0, 2))
      controller.enqueue(bytes.subarray(2))
      controller.close()
    } }))
  }
  await download(version, wheel, destination, { fetch, onProgress: (n, total) => totals.push([n, total]) })
  assert.deepEqual(totals, [[2, bytes.length], [bytes.length, bytes.length]])
  await assert.rejects(download(version, wheel, destination, { fetch }), { code: "EEXIST" })
  assert.deepEqual(fs.readFileSync(destination), bytes)
})

test("reject and remove incomplete, oversized, modified and cancelled files", async t => {
  const destination = target(t)
  for (const data of [bytes.subarray(1), Buffer.concat([bytes, bytes]), Buffer.from("Yoom!")]) {
    await assert.rejects(download(version, wheel, destination, { fetch: async () => new Response(data) }))
    assert.equal(fs.existsSync(destination), false)
  }
  const controller = new AbortController()
  let fetched = 0
  const options = {
    signal: controller.signal, fetch: async () => { fetched++; return new Response(bytes) },
    onProgress: () => controller.abort()
  }
  for (let i = 0; i < 2; i++) {
    await assert.rejects(download(version, wheel, destination, options), { name: "AbortError" })
    assert.equal(fs.existsSync(destination), false)
  }
  assert.equal(fetched, 1)
})
