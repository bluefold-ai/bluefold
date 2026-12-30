// After npm run build, run node auto-improve.mjs [screenshots]. Only the provider is a stand-in.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-improve-")))
const folder = join(place, "refund-agent"), source = join(folder, "agent.py")
const original = 'def run_agent(task):\n    return "settled"\n'
const broken = { path: "agent.py", old: 'return "settled"', new: 'return "unknown"' }
const answer = { summary: "Require a receipt for every refund.", edits: [broken] }
const fixed = { ...broken, new: 'return "settled" if task.startswith("Confirmed") else "unknown"' }
const revision = { summary: "Keep the status of confirmed payments.", edits: [fixed] }
const read = () => readFileSync(source, "utf8")
const log = join(place, "requests.jsonl")
const requests = () => readFileSync(log, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
mkdirSync(folder)
writeFileSync(source, original)
writeFileSync(join(folder, "notes.py"), '# Not selected\nexample = "unselected-marker"\n')
symlinkSync(join(root, ".venv"), join(folder, ".venv"))
writeFileSync(log, "")

// Exercise the real loopback server, approval checks and filesystem in a temporary home.
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1", PYTHONPATH: root }
const backend = spawn(join(root, ".venv/bin/python"), ["-B", "-c", `
import json
from bluefold import agents, api, server

sent = 0
def ask(id, prompt, *args, **kwargs):
    global sent
    with open("requests.jsonl", "a") as log:
        print(json.dumps([id, prompt]), file=log)
    sent += 1
    if sent > 1:
        return {"answer": ${JSON.stringify(revision)}}
    return {"answer": ${JSON.stringify(answer)}}

agents.ask = ask
agents.listing = lambda: [agents.shown("codex", agents.known("codex"), "program", offline=False)]
api.agent_choices = lambda **kwargs: None
api.set_agent_preference("codex")
server.serve(port=0, browser=False)
`], { cwd: place, env, stdio: ["ignore", "pipe", "inherit"] })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.on("exit", () => reject(Error("Test service exited")))
  })
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 850 }, colorScheme: "dark" })
  page.setDefaultTimeout(13000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin === new URL(address).origin) return route.continue()
    errors.push("Unexpected request to " + url.origin)
    return route.abort()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const text = match => page.getByText(match).first().waitFor()
  const shot = async name => {
    if (screens) await page.screenshot({path: join(screens, name + ".png"), fullPage: true})
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await page.getByRole("link", { name: /^Connect an agent/ }).click()
  await page.getByLabel("Source folder or Python script").fill(folder)
  await button("Detect").click()
  await button("Auto improve").click()
  await button("Add task").click()
  const tasks = ["Missing receipt", "Timed out", "Confirmed payment"]
  for (const [i, task] of tasks.entries()) {
    await page.getByLabel("Task " + (i+1), { exact: true }).fill(task)
    await page.getByLabel("Expected answer " + (i+1), { exact: true }).fill(i === 2 ? "settled" : "unknown")
  }
  await page.getByLabel("Save version as").fill("Original")
  await button("Review checks").click()
  await button("Run baseline").click()
  await text("1/3 passed")
  assert.equal(requests().length, 0)
  await shot("baseline")
  for (const patch of [broken, fixed]) {
    await button("Review fix request").click()
    const approve = page.getByRole("checkbox", {name: /Send the selected file/})
    await approve.waitFor()
    assert.ok(await button("Propose fix").isDisabled())
    await approve.check()
    await button("Propose fix").click()
    await button("Apply change").waitFor()
    assert.equal(read(), original)
    const packet = JSON.parse(requests().at(-1)[1])
    assert.deepEqual(packet.files, { "agent.py": original })
    assert.ok(packet.requests[0].includes("Missing receipt"))
    assert.ok(!packet.requests[0].includes("Confirmed payment") && !packet.requests[0].includes("unknown"))
    await button("Apply change").click()
    await button("Run candidate").waitFor()
    assert.equal(read(), original.replace(patch.old, patch.new))
    await button("Run candidate").click()
    if (patch === broken) {
      await text("1/3 → 2/3 passed · 2 fixed · 1 regression")
      await text(/Regression detected/)
      await shot("regression")
    } else {
      await text("1/3 → 3/3 passed · 2 fixed · 0 regressions")
      await text(/Improved on these cases/)
      await page.setViewportSize({width: 390, height: 810})
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
      await shot("fixed")
    }
    await button("Undo change").click()
    await text("Change undone")
    assert.equal(read(), original)
  }
  writeFileSync(source, original.replace(fixed.old, fixed.new))
  await button("Verify local change").click()
  await button("Run candidate").click()
  await text(/Improved on these cases/)
  assert.equal(requests().length, 2)
  assert.deepEqual(errors, [])
  console.log("Agent improvement passed. Local execution, approved edit, regression, repair, undo and manual verification.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600))
  throw e
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
