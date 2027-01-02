// Exercise the local optimizer and the real offline refund workflow with an intentional regression.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-optimization-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
let backend, browser, page
try {
  mkdirSync(env.BLUEFOLD_HOME)
  const command = [join(root, ".venv/bin/python"), "-I", join(root, "examples/harness_workflow/refund.py")]
  writeFileSync(join(env.BLUEFOLD_HOME, "workflows.json"), JSON.stringify({
    legacy: { name: "Ordinary workflow", command },
    refund: { name: "Refund staging", harness: true, command }
  }))
  backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: place, env })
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
  const desktop = { width: 1250, height: 820 }
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: desktop })
  page.setDefaultTimeout(12000)
  const errors = [], calls = [], outcomes = []
  let approvedSource
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => { if (r.status() >= 400) errors.push(new URL(r.url()).pathname) })
  const local = new Set(["automatic_diagnosis", "platform", "projects", "tasks", "runs", "agent_preference", "agent_routing",
    "list_agent_sessions", "notification_inbox", "client_preferences",
    "make_project", "example_traces", "traces", "trace", "case_contrast", "prompt_experiments",
    "harness_optimization_options", "harness_optimization_preview", "save_harness_optimization",
    "workflows", "workflow_preview", "run_workflow", "task", "agent_scorecard", "reading_outcome"])
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    const name = url.pathname.startsWith("/api/") ? url.pathname.slice(5) : null
    if (url.origin !== new URL(address).origin || name && !local.has(name)) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    if (name === "run_workflow") {
      const { project, id } = route.request().postDataJSON()
      approvedSource = { project, id, lane: "agent" }
    }
    // The results view reads local evidence for this run. Agent explanations still require consent.
    if (name === "reading_outcome") outcomes.push(route.request().postDataJSON())
    if (name) calls.push(name)
    return route.continue()
  })
  const requested = name => calls.filter(c => c === name).length
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const link = name => role("link", name)
  const shot = async name => {
    await page.setViewportSize({ width: 390, height: 810 })
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name + " at 390px")
    await page.setViewportSize(desktop)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }

  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").click()
  await role("heading", "RF-018").waitFor()
  await link("Harness diagnostics").click()
  const diagnostics = role("region", "Harness diagnostics")
  await diagnostics.getByText("Retry after failure", { exact: true }).waitFor()
  assert.match(await role("combobox", "Working case").innerText(), /RF-018 · 1\.7/)
  await diagnostics.getByRole("button", { name: "Optimize", exact: true }).click()
  const dialog = role("dialog", "Harness optimization")
  const retries = dialog.getByLabel("Additional retries", { exact: true })
  assert.equal(await retries.inputValue(), "1")
  assert.equal(await dialog.getByLabel("Minimum pass rate (%)", { exact: true }).inputValue(), "100")
  await retries.fill("4")
  assert.ok(await button("Preview change").isDisabled())
  await retries.fill("0")
  await button("Preview change").click()
  await dialog.getByText(/RF-016/).first().waitFor()
  assert.equal(requested("save_harness_optimization"), 0)
  await shot("preview")
  await button("Save optimization").click()
  await page.waitForURL("**/#/cycle/improve/*")
  await link("Run workflow").waitFor()
  assert.equal(requested("save_harness_optimization"), 1)
  assert.equal(requested("run_workflow"), 0)
  await shot("plan")

  await link("Run workflow").click()
  const workflow = role("combobox", "Workflow")
  assert.equal(await workflow.inputValue(), "refund")
  assert.equal(await workflow.locator("option").count(), 1)
  await role("textbox", "New version").fill("no-retry")
  await role("combobox", "Attempts").selectOption("1")
  await button("Review inputs").click()
  const patch = role("region", "Harness patch")
  assert.deepEqual(JSON.parse(await patch.locator("pre").innerText()), { schema: 1, op: "limit_retries", value: 0 })
  await page.getByText("Task inputs · 8", { exact: true }).waitFor()
  const consent = page.getByRole("checkbox", { name: /Run Refund staging/ })
  assert.ok(await button("Run workflow").isDisabled())
  await consent.check()
  await button("Edit setup").click()
  await button("Review inputs").click()
  assert.ok(!await consent.isChecked())
  assert.ok(await button("Run workflow").isDisabled())
  assert.equal(requested("run_workflow"), 0)
  await shot("approval")
  await consent.check()
  await button("Run workflow").click()
  await link("Compare with baseline").waitFor()
  assert.equal(requested("run_workflow"), 1)

  // More tasks pass overall, but removing the retry loses the recovery in RF-016.
  const scored = page.waitForResponse(r => r.url().endsWith("/api/agent_scorecard") && r.request().postDataJSON().after === "no-retry")
  await link("Compare with baseline").click()
  const report = await (await scored).json()
  assert.equal(report.rows.length, 8)
  assert.ok(report.rows.every(row => row.after.harnessApplied && row.after.toolCalls === 1))
  assert.equal(report.goal.reason, "regression")
  assert.equal(report.evidence.status, "blocked")
  const verification = role("region", "Verify change")
  await verification.getByText("6/8 → 7/8 passed", { exact: true }).waitFor()
  await verification.getByText("Blocked", { exact: true }).waitFor()
  await verification.getByText("This case · Tool calls 2 → 1 · Errors 2 → 1", { exact: true }).waitFor()
  await verification.getByRole("link", { name: "Investigate RF-016" }).waitFor()
  await shot("verification")
  await verification.getByRole("link", { name: "no-retry · Pass" }).click()
  await page.getByText(/workflow reported applying the approved harness patch/i).waitFor()
  assert.deepEqual(errors, [])
  assert.ok(outcomes.length > 0)
  for (const result of outcomes) assert.deepEqual(result, approvedSource)
  console.log("Harness patch, workflow approval, eight receipts, blocked regression and narrow layout passed.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1900))
  throw e
} finally {
  await browser?.close()
  if (backend?.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
