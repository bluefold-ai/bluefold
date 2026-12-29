const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const { load } = require("js-yaml")
const { identity } = require("./channel.cjs")
const { command } = require("./backend.cjs")
const read = name => load(fs.readFileSync(path.join(__dirname, name), "utf8"))
const dev = read("electron-builder.yml"), release = read("electron-builder.release.yml")

function without(t, name) {
  const original = process.env[name]
  delete process.env[name]
  t.after(() => {
    if (original === undefined) delete process.env[name]
    else process.env[name] = original
  })
}

test("only a packaged release build takes the published identity", () => {
  assert.equal(identity(true, "release").release, true)
  for (const [packaged, channel] of [[true, undefined], [true, "dev"], [false, "release"], [false, undefined]]) {
    assert.equal(identity(packaged, channel).release, false)
  }
  // The source must not carry the channel, or every build would be a release.
  assert.equal(identity(true).release, false)
})

test("Loopomi keeps installed app IDs and existing profiles", () => {
  assert.equal(release.appId, "org.bluefold.desktop")
  assert.equal(release.productName, "Loopomi")
  assert.equal(identity(true, "release").name, release.productName)
  assert.equal(release.artifactName, "Loopomi-${version}-${os}-${arch}.${ext}")
  assert.equal(release.linux.executableName, "bluefold-desktop")
  assert.deepEqual(release.extraMetadata, { name: "bluefold-desktop", channel: "release" })
  assert.equal(identity(true, "release").profile, require("./package.json").name)
  // Electron would move everyone's profile folder to a productName found here.
  assert.equal(require("./package.json").productName, undefined)
})

test("a development build shares no identifier with the published app", () => {
  for (const pick of [c => c.appId, c => c.productName, c => c.artifactName, c => c.linux.executableName, c => c.extraMetadata.name]) {
    assert.ok(pick(dev))
    assert.notEqual(pick(dev), pick(release))
  }
  assert.equal(dev.productName, "Loopomi Dev")
  assert.equal(dev.artifactName, "Loopomi-Dev-${version}-${os}-${arch}.${ext}")
  assert.equal(dev.extraMetadata.channel, undefined)
  assert.equal(identity(true).name, dev.productName)
  assert.equal(identity(true).profile, dev.extraMetadata.name)
  assert.ok(dev.files.includes("channel.cjs"))
})

test("a development copy starts its own local service", t => {
  without(t, "BLUEFOLD_HOME")
  const { home } = identity(false)
  assert.equal(command("app", false, undefined, home).env.BLUEFOLD_HOME, path.join(os.homedir(), ".bluefold-dev"))
  assert.equal(command("app", false, undefined, identity(true, "release").home).env.BLUEFOLD_HOME, undefined)
  process.env.BLUEFOLD_HOME = path.resolve("chosen")
  assert.equal(command("app", false, undefined, home).env.BLUEFOLD_HOME, path.resolve("chosen"))
})

test("a development copy keeps its own data folder inside WSL", t => {
  without(t, "BLUEFOLD_HOME")
  without(t, "SystemRoot")
  process.env.SystemRoot = "C:\\Windows"
  const resources = fs.mkdtempSync(path.join(os.tmpdir(), "bluefold-wsl-"))
  t.after(() => fs.rmSync(resources, { recursive: true, force: true }))
  fs.writeFileSync(path.join(resources, "linux-runtime.tar.gz"), "")
  const script = own => {
    const { args } = command(resources, true, undefined, own)
    return args[args.indexOf("-c") + 1]
  }
  const original = fs.readFileSync(path.join(__dirname, "wsl.sh"), "utf8").replaceAll("\r\n", "\n")
  assert.equal(script(), original)
  const [first, ...rest] = script(identity(true).home).split("\n")
  assert.equal(rest.join("\n"), original)
  if (process.platform === "win32") return
  const run = env => require("node:child_process").execFileSync("/bin/sh", ["-c", first + '\nprintf %s "$BLUEFOLD_HOME"'], { env, encoding: "utf8" })
  assert.equal(run({ HOME: "/home/some one" }), "/home/some one/.bluefold-dev")
  assert.equal(run({ HOME: "/home/x", BLUEFOLD_HOME: "/data" }), "/data")
})
