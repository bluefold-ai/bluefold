const test = require("node:test")
const assert = require("node:assert/strict")
const path = require("node:path")
const { handshake, command } = require("./backend.cjs")
const { version } = require("./package.json")

test("local service supplies its version, random port and secret", () => {
  const url = "http://127.0.0.1:45678/?key=" + "a".repeat(32)
  const read = data => handshake(JSON.stringify({ version, url, owned: true, ...data }), version)
  assert.equal(read({}).url.port, "45678")
  assert.equal(read({ owned: false }).owned, false)
  for (const bad of [url.replace("127.0.0.1", "example.org"), url + "#leak", "file:///tmp/index.html", "http://127.0.0.1:1/", ""]) {
    assert.throws(() => read({ url: bad }))
  }
  const otherVersion = version.replace(/\d+$/, patch => String(Number(patch) + 1))
  assert.throws(() => read({ version: otherVersion }))
})
test("launch the bundled interpreter with a path containing spaces", () => {
  const root = path.resolve("Loopomi App")
  const { exe, args, env } = command(root, false)
  assert.equal(path.relative(root, exe).split(path.sep)[0], "runtime")
  assert.equal(args.at(-1), "bluefold.desktop")
  assert.ok(args.includes("-I"))
  assert.equal(env.PYTHONPATH, undefined)
})

test("AppImage environments survive moving the image and update with the package", t => {
  const fs = require("node:fs")
  const { persistentRuntime } = require("./backend.cjs")
  const tmp = fs.mkdtempSync(path.join(require("node:os").tmpdir(), "bluefold-"))
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }))
  const source = path.join(tmp, "mount point")
  const dest = path.join(tmp, "data")
  const metadata = path.join(source, "lib/python3.12/site-packages", "loopomi-" + version + ".dist-info")
  fs.mkdirSync(metadata, { recursive: true })
  fs.mkdirSync(path.join(source, "bin"))
  fs.writeFileSync(path.join(metadata, "RECORD"), "original")
  fs.writeFileSync(path.join(source, "bluefold-runtime.json"), "{}")
  fs.writeFileSync(path.join(source, "bin/python3"), "test")
  const first = persistentRuntime(source, dest)
  fs.renameSync(source, source + "2")
  assert.equal(persistentRuntime(source + "2", dest), first)
  fs.writeFileSync(path.join(source + "2", "bluefold-runtime.json"), '{"changed":true}')
  assert.notEqual(persistentRuntime(source + "2", dest), first)
  assert.equal(fs.readFileSync(path.join(first, "bin/python3"), "utf8"), "test")
})

test("desktop discovery can find npm agent CLIs when a launcher omits NVM", { skip: process.platform === "win32" }, t => {
  const fs = require("node:fs")
  const root = fs.mkdtempSync(path.join(require("node:os").tmpdir(), "bluefold-nvm-"))
  const original = process.env.NVM_DIR
  t.after(() => {
    if (original === undefined) delete process.env.NVM_DIR
    else process.env.NVM_DIR = original
    fs.rmSync(root, { recursive: true, force: true })
  })
  process.env.NVM_DIR = root
  const dirs = ["v24.9.0", "v24.12.0", "v22.0.0", "latest"].map(v => path.join(root, "versions", "node", v, "bin"))
  for (const bin of dirs) {
    fs.mkdirSync(bin, { recursive: true })
    fs.writeFileSync(path.join(bin, "node"), "")
  }
  for (const i of [0, 1, 3]) fs.writeFileSync(path.join(dirs[i], i ? "codex" : "claude"), "")
  const paths = command(root, false).env.PATH.split(path.delimiter)
  assert.deepEqual(paths.slice(-2), [dirs[1], dirs[0]])
  assert.ok(paths.indexOf(process.env.PATH.split(path.delimiter)[0]) < paths.indexOf(dirs[1]))
})
