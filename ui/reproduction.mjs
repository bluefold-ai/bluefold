// Replay a recorded refund and run the paired SQLite workflow from the desktop.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { writeFileSync, mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-replay-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const example = join(root, "examples", "reproduce-save")
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "workflows.json"), JSON.stringify({
  save: { name: "SQLite test", command: [join(root, ".venv/bin/python"), join(example, "workflow.py")] }
}))
let launches = 0
const backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: place, env })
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
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(12000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const req = route.request()
    const url = new URL(req.url())
    if (url.pathname === "/api/run_reproduction") launches++
    if (url.origin !== new URL(address).origin || url.pathname === "/api/agents" || req.postData()?.includes("PRIVATE_RECORD")) {
      errors.push("Unexpected request at " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true })
  const dialog = page.getByRole("dialog", { name: "Replay & reproduce" })
  const shot = async name => {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").click()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  await button("Replay & reproduce").click()
  await button("First difference · Step 6").waitFor()
  await shot("recorded")
  await button("First difference · Step 6").click()
  await button("Previous paired step").click()
  await dialog.getByRole("listbox").press("ArrowRight")
  await button("Play both").click()
  await button("Pause both").click()
  assert.equal(launches, 0)
  await page.keyboard.press("Escape")
  await link("Home").click()
  await button("Agent").click()
  await page.getByRole("link", { name: /^Import agent results/ }).click()
  await field("Agent results JSONL").setInputFiles(join(example, "baseline.jsonl"))
  await field("Baseline version").fill("Before")
  await button("Evaluate baseline").click()
  await link("Diagnose selected case").click()
  await link("Inspect evidence").click()
  await button("Replay & reproduce").click()
  await dialog.getByRole("link", { name: "Plan a change" }).click()
  await field("Proposed change").fill("Commit before reply.")
  await button("Save change").click()
  await link("Verify change").waitFor()
  await button("Replay & reproduce").click()
  await button("Run again").click()
  await dialog.getByRole("checkbox", { name: /Test saved change/ }).waitFor()
  await button("Review inputs").click()
  await button("Run test").waitFor()
  assert.ok(await button("Run test").isDisabled())
  assert.equal(launches, 0)
  assert.match(await dialog.innerText(), /Commit before reply/)
  await shot("approval")
  await dialog.getByRole("checkbox", { name: /Run SQLite test twice/ }).check()
  await button("Run test").click()
  await button("First difference · Step 2").waitFor()
  assert.equal(launches, 1)
  assert.match(await dialog.innerText(), /Failure reproduced · Passed with the change/)
  assert.match(await dialog.innerText(), /Same answer · Same check · Different state/)
  assert.match(await dialog.getByRole("option", { selected: true }).filter({ hasText: "Write" }).innerText(), /Write/)
  assert.doesNotMatch(await dialog.innerText(), /fresh-read-equals|cba06b|runId/)
  await shot("paired")
  await dialog.getByText("Tested instruction", { exact: true }).click()
  await dialog.getByText("Commit before reply.", { exact: true }).waitFor()
  await button("Previous paired step").click()
  await button("Play both").click()
  await button("Pause both").click()
  await button("Original vs rerun").click()
  await dialog.getByText(/Same answer · Same check · Same state/).waitFor()
  assert.equal(await button("Play both").count(), 0)
  await page.keyboard.press("Escape")
  await page.reload()
  await button("Replay & reproduce").click()
  await button("Run history").click()
  await button("First difference · Step 2").waitFor()
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("narrow")
  await page.setViewportSize({ width: 1250, height: 820 })
  await page.keyboard.press("Escape")
  await link("Experiments").click()
  await page.getByRole("list", { name: "Project experiments" }).getByRole("link", { name: /Retest/i }).click()
  await link("View retest").click()
  await button("First difference · Step 2").waitFor()
  assert.match(page.url(), /\/retest\//)
  assert.equal(launches, 1)
  await button("Remove saved test").click()
  await button("Delete test").click()
  await dialog.getByText(/No tests saved/).waitFor()
  await page.keyboard.press("Escape")
  assert.equal(launches, 1)
  assert.deepEqual(errors, [])
  console.log("Paired reproduction, approval, live state, saved history, removal and read-only playback passed.")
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
