const test = require("node:test")
const assert = require("node:assert/strict")
const { createHash } = require("node:crypto")
const { spawnSync, execFileSync } = require("node:child_process")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const { command } = require("./backend.cjs")

// Prefer the packaged interpreter in CI. Source checkouts only need Python.
const native = command(__dirname, false).exe
const python = fs.existsSync(native) ? native : (process.platform === "win32" ? "python" : "python3")

function fixture(t, extra = "") {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "Loopomi test "))
  t.after(() => fs.rmSync(home, { recursive: true, force: true }))
  const wheel = path.join(home, "updated package.whl")
  execFileSync(python, ["-I", "-B", "-c", `
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w") as z:
    z.writestr("bluefold/__init__.py", '__version__ = "9.8.7"')
    z.writestr("loopomi/__init__.py", "from bluefold import __version__")
    z.writestr("loopomi-9.8.7.dist-info/METADATA", "Name: loopomi\\nVersion: 9.8.7\\n")
    z.writestr("bluefold/web/index.html", "updated")
    z.writestr("bluefold/testworker.py", "import bluefold; print(bluefold.__version__)")
    z.writestr("bluefold/desktop.py", """
import os, subprocess, sys
import loopomi
from pathlib import Path
from importlib.metadata import version
assert sys.flags.isolated and sys.dont_write_bytecode
assert version("loopomi") == loopomi.__version__ == "9.8.7"
assert (Path(__file__).parent / "web/index.html").read_text() == "updated"
if os.name != "nt":
    subprocess.run([sys.executable, "-m", "bluefold.testworker"], cwd="/", check=True)
print("ready")
""")
    if sys.argv[2]:
        z.writestr(sys.argv[2], "unexpected")
`, wheel, extra], { cwd: home })
  const sha256 = createHash("sha256").update(fs.readFileSync(wheel)).digest("hex")
  const run = overrides => {
    const { args, env } = command(__dirname, false, { wheel, version: "9.8.7", sha256, ...overrides })
    return spawnSync(python, args, { cwd: home, env, encoding: "utf8", timeout: 30000 })
  }
  return { run, target: path.join(home, "update-" + sha256) }
}

test("a wheel updates the isolated service, UI and detached Python workers", t => {
  const { run, target } = fixture(t)
  for (let trial = 0; trial < 2; trial++) {
    const result = run()
    assert.equal(result.status, 0, result.stderr)
    assert.equal(result.stdout.trim(), process.platform === "win32" ? "ready" : "9.8.7\nready")
  }
  fs.writeFileSync(path.join(target, "bluefold", "desktop.py"), 'print("unverified")')
  assert.match(run().stderr, /installed update has changed/)
})

test("reject a wrong digest or version before activating a wheel", t => {
  const { run, target } = fixture(t)
  assert.match(run({ sha256: "0".repeat(64) }).stderr, /checksum/)
  assert.match(run({ version: "9.8.6" }).stderr, /Unexpected update entry/)
  assert.equal(fs.existsSync(target), false)
})

test("reject traversal, unrelated packages and a modified import path", t => {
  for (const entry of ["bluefold/../bad", "bluefold/..\\bad", "loopomi/../bad", "bluefold-9.8.7.dist-info/METADATA",
    "sitecustomize.py", "other/module.py"]) {
    const { run, target } = fixture(t, entry)
    assert.match(run().stderr, /Unexpected update entry/)
    assert.equal(fs.existsSync(target), false)
  }
  const { run, target } = fixture(t)
  assert.equal(run().status, 0)
  fs.writeFileSync(path.join(target, "sitecustomize.py"), "")
  assert.match(run().stderr, /installed update has changed/)
})
