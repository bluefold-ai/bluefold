// Go from an observed symptom to a reviewed experiment and a suite check, all offline.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { readFileSync, writeFileSync, mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-diagnosis-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const example = join(root, "examples", "reproduce-save")
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "workflows.json"), JSON.stringify({
  save: { name: "SQLite test", command: [join(root, ".venv/bin/python"), join(example, "workflow.py")] }
}))
const plans = []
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
    if (url.pathname === "/api/plan_trace_change") plans.push(req.postDataJSON())
    if (url.pathname === "/api/run_reproduction") launches++
    if (url.origin !== new URL(address).origin || ["/api/agents", "/api/diagnose_traces", "/api/review_trace", "/api/run_workflow"].includes(url.pathname) || req.postData()?.includes("PRIVATE_RECORD")) {
      errors.push("Unexpected request at " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true })
  const dialog = page.getByRole("dialog", { name: "Replay & reproduce" })
  const nav = name => page.locator("aside").getByRole("link", { name, exact: true })
  const report = page.getByRole("region", { name: "Automatic diagnosis" })
  const shot = async name => {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    assert.ok(await report.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").click()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  await nav("Evaluate").click()
  const group = page.locator("section").filter({ has: page.getByRole("heading", { name: "Reply after a tool error", exact: true }) })
  await group.getByRole("link", { name: /RF-018/ }).click()
  await report.getByRole("link", { name: "RF-013", exact: true }).waitFor()
  await report.getByRole("link", { name: "1.8", exact: true }).waitFor()
  assert.match(await report.innerText(), /First visible difference at step 6/)
  assert.match(await report.innerText(), /Hypothesis/)
  assert.equal(await report.getByRole("link", { name: /^Step / }).count(), 3)
  await shot("refund")
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("narrow")
  await page.setViewportSize({ width: 1250, height: 820 })
  await report.getByRole("link", { name: "Step 4", exact: true }).click()
  await page.getByText("Step 4 of 6", { exact: true }).waitFor()
  await link("Back to diagnostics").click()
  await button("Replay & reproduce").click()
  await button("First difference · Step 6").waitFor()
  await page.keyboard.press("Escape")
  await button("Review suggested change").click()
  assert.equal(await field("What to change").innerText(), "Workflow")
  assert.match(await field("Proposed change").inputValue(), /fallback/)
  await button("Cancel").click()
  assert.equal(plans.length, 0)
  await nav("Home").click()
  await button("Agent").click()
  await page.getByRole("link", { name: /^Import agent results/ }).click()
  await field("Agent results JSONL").setInputFiles(join(example, "baseline.jsonl"))
  await field("Baseline version").fill("Before")
  await button("Evaluate baseline").click()
  await link("Diagnose selected case").click()
  await report.getByText("State check failed", { exact: true }).waitFor()
  assert.match(await report.innerText(), /reply matched the reference/)
  assert.equal(await report.getByRole("link", { name: /^Step / }).count(), 0)
  await button("Review suggested change").click()
  assert.match(await field("Proposed change").inputValue(), /state independently/)
  await field("Proposed change").fill("Commit before reply.")
  await button("Save change").click()
  await link("Verify change").waitFor()
  assert.equal(plans.length, 1)
  assert.ok(plans[0].diagnosis_stamp)
  await nav("Diagnose").click()
  await report.getByText("State check failed", { exact: true }).waitFor()
  assert.equal(await button("Review suggested change").count(), 0)
  await button("Replay & reproduce").click()
  await button("Review inputs").click()
  await button("Run test").waitFor()
  assert.ok(await button("Run test").isDisabled())
  assert.equal(launches, 0)
  await dialog.getByRole("checkbox", { name: /Run SQLite test twice/ }).check()
  await button("Run test").click()
  await button("First difference · Step 2").waitFor()
  await page.keyboard.press("Escape")
  await report.getByRole("link", { name: "Verify full suite", exact: true }).waitFor()
  assert.match(await report.innerText(), /Failure reproduced/)
  assert.match(await report.innerText(), /step 2 .*added/)
  assert.doesNotMatch(await report.innerText(), /fresh-read-equals|cba06b|runId|Commit before/)
  await shot("retest")
  await button("Replay & reproduce").click()
  await button("Remove saved test").click()
  await button("Delete test").click()
  await dialog.getByText(/No tests saved/).waitFor()
  await page.keyboard.press("Escape")
  await report.getByRole("link", { name: "Verify full suite", exact: true }).waitFor({ state: "detached" })
  assert.doesNotMatch(await report.innerText(), /Failure reproduced/)
  // A passing reply under a weaker rule is evidence of a changed test.
  const diagnosis = page.url()
  await nav("Home").click()
  await button("Agent").click()
  await page.getByRole("link", { name: /^Import agent results/ }).click()
  const row = JSON.parse(readFileSync(join(example, "baseline.jsonl"), "utf8"))
  delete row.state
  row.check = { kind: "reply", id: "reply", fingerprint: "matches-string" }
  row.verdict = "pass"
  await field("Agent results JSONL").setInputFiles({
    name: "weaker.jsonl", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(row)),
  })
  await field("Baseline version").fill("Reply only")
  await button("Evaluate baseline").click()
  await page.getByRole("heading", { name: "Passing tasks", exact: true }).waitFor()
  await page.goto(diagnosis)
  await report.getByText("Check changed.", { exact: true }).waitFor()
  assert.match(await report.innerText(), /cannot confirm a fix/)
  assert.match(await report.innerText(), /same check ID/)
  await shot("changed-rule")
  assert.equal(launches, 1)
  assert.deepEqual(errors, [])
  console.log("Automatic diagnosis, passing controls, evidence links, review and retest updates passed.")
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
