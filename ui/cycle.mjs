// From ui after npm run build. The store and sample traces are real. No external program is called.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-cycle-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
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
  const errors = []
  const desktop = { width: 1250, height: 840 }
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: desktop })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  const local = new Set(["automatic_diagnosis", "diagnosis_groups",
    "platform", "projects", "tasks", "runs", "project_experiments", "agent_preference", "agent_routing",
    "list_agent_sessions", "notification_inbox", "client_preferences", "make_project", "example_traces",
    "traces", "agent_efficiency", "case_contrast", "monitor_insights", "prompt_experiments", "trace", "agent_scorecard", "plan_trace_change", "record_iteration", "iterations", "delete_iteration"
  ])
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || (url.pathname.startsWith("/api/") && !local.has(url.pathname.slice(5)))) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const nav = name => page.locator("aside").getByRole("link", { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true })
  const see = text => page.getByText(text, { exact: true }).first().waitFor()
  const choose = async (label, name) => {
    await field(label).click()
    await page.getByRole("option", { name, exact: true }).click()
  }
  const narrow = async () => {
    await page.setViewportSize({ width: 390, height: 800 })
    await page.waitForTimeout(180)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Page overflows at 390px")
  }
  const shot = async name => {
    if (screens) {
      await page.mouse.move(0, 0)
      await page.evaluate(() => document.fonts.ready)
      await page.waitForTimeout(200)
      await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
    }
    await narrow()
    await page.setViewportSize(desktop)
  }
  const idea = "Return unknown when both refund lookups fail."
  const target = "No false settlement claims on RF-013 or RF-018."
  const reason = "Both failed lookups now return unknown. Investigate the new failure on RF-012 separately."
  const privateHome = async () => {
    await nav("Home").click()
    await button("Agent").click()
    await page.reload()
    await see("Recent activity")
    const text = await page.locator("body").innerText()
    for (const value of [idea, target, reason]) assert.ok(!text.includes(value))
  }
  page.on("response", r => { if (r.status() >= 400) errors.push(new URL(r.url()).pathname) })
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").waitFor()
  assert.ok(await page.getByRole("radio", { name: "Manual", exact: true }).isChecked())
  await button("Open sample project").click()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  const original = new URL(page.url()).hash.split("/").pop()
  await nav("Evaluate").click()
  const usage = page.getByRole("region", { name: "Efficiency", exact: true })
  await usage.getByText("1,484 of 5,828 tokens (25.5%)", { exact: true }).waitFor()
  await usage.getByText("Highest usage by tokens").click()
  assert.match(await usage.innerText(), /11 recorded tool calls · 5 errors across 3 tasks/)
  assert.match(await usage.getByRole("link").first().innerText(), /RF-018/)
  await shot("efficiency")
  await button("Review experiment").click()
  assert.equal(await field("What to change").innerText(), "Tools")
  assert.match(await field("Proposed change").inputValue(), /fallback rule/)
  assert.match(await field("Target").inputValue(), /retain every previous pass/)
  await button("Cancel").click()
  await page.goBack()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  await button("Plan a change").click()
  await choose("What to change", "Prompt")
  await field("Proposed change").fill(idea)
  await field("Target").fill(target)
  await field("Set a suite goal").check()
  const threshold = field("Minimum pass rate (%)")
  await threshold.fill("101")
  assert.ok(await button("Save change").isDisabled())
  await threshold.fill("85")
  await shot("plan")
  await button("Save change").click()
  await see("Planned change · Prompt")
  await page.reload()
  await page.getByText(/Pass rate ≥ 85%/).waitFor()
  await privateHome()

  await nav("Evaluate").click()
  await page.waitForURL("**/#/cycle/evaluate")
  await see("6 / 8")
  await see("971.3")
  await shot("score")
  await button("Browse cases").click()
  const queue = page.getByRole("dialog", { name: "Working cases" })
  await queue.getByRole("button", { name: "Failed", exact: true }).click()
  await field("Search working cases").fill("RF-018")
  await queue.getByText("RF-018 · 1.7", { exact:true }).waitFor()
  assert.equal(await queue.getByText("RF-018 · 1.8", { exact:true }).count(), 0)
  await shot("case-queue")
  await field("Search working cases").press("Enter")
  await queue.waitFor({state:"hidden"})
  assert.match(await field("Working case").innerText(), /RF-018 · 1\.7/)
  await nav("Verify").click()
  await see(idea)
  await link("Verify change").click()
  await page.waitForURL("**/#/regression/case-" + original)
  const verification = page.getByRole("region", { name: "Verify change" })
  await verification.getByText("Recorded comparison · Plan unverified", { exact: true }).waitFor()
  await field("Candidate includes this change").waitFor()
  await verification.getByText("Blocked", { exact: true }).waitFor()
  const summary = await verification.innerText()
  for (const value of [idea, target, "1.7 · Fail", "1.8 · Pass", "2 fixed", "1 regression",
    "Suite goal missed", "87.5% passed", "6/8 → 7/8 passed", "Investigate RF-012"]) assert.ok(summary.includes(value), value)
  await field("Candidate includes this change").check()
  await page.getByRole("radio", { name: "Keep", exact: true }).click()
  await field("Reason for decision").fill("Draft to review")
  assert.ok(await button("Save decision").isEnabled())
  await page.getByText("Scoring rules", { exact: true }).click()
  await field("Deadline (s)").fill("2")
  assert.ok(await button("Save decision").isDisabled())
  await button("Apply").click()
  await verification.getByText(/Within 2 s · 4\/8 → 4\/8/).waitFor()
  assert.equal(await field("Reason for decision").inputValue(), "Draft to review")
  assert.ok(!(await field("Candidate includes this change").isChecked()))
  await field("Reason for decision").clear()
  assert.ok(await button("Save decision").isDisabled())
  await field("Candidate includes this change").check()
  await page.getByRole("radio", { name: "Keep", exact: true }).click()
  assert.ok(await button("Save decision").isDisabled())
  await field("Reason for decision").fill(reason)
  await field("Reason for decision").blur()
  await shot("verify")
  await button("Save decision").click()
  await see("Decision saved · Keep")
  await link("View history").click()
  await page.waitForURL("**/#/cycle/repeat")
  await see(reason)
  await page.reload()
  await see("RF-018 · Keep")
  await see("Blocked")
  await see("Correctness · Fail → Pass")
  for (const text of [idea, target, reason]) await see(text)
  await see("Suite goal missed")
  await page.getByText(/Within 2 s · 4\/8 → 4\/8/).waitFor()
  await page.getByText("Saved measurements").click()
  await see("Tokens per pass")
  await shot("repeat")
  await link("Investigate RF-012").click()
  await see("Local checks")
  assert.match(await field("Working case").innerText(), /RF-012 · 1\.8/)
  await link("Improve this case").click()
  await see("What would you change?")
  assert.match(await field("Working case").innerText(), /RF-012 · 1\.8/)
  await privateHome()
  await button("Evidence").click()
  await nav("Repeat").click()
  await link("Plan next change").click()
  await see("What would you change?")
  assert.match(await field("Working case").innerText(), /RF-018 · 1\.8/)
  await narrow()

  await page.getByRole("link", { name: /^Memory / }).click()
  await button("Use starter").click()
  assert.equal(await field("What to change").innerText(), "Memory")
  assert.ok((await field("Proposed change").inputValue()).length > 0)
  assert.ok((await field("Target").inputValue()).length > 0)
  await button("Cancel").click()
  await button("Keep editing").click()
  await choose("Metric", "Tokens")
  await field("Set a suite goal").check()
  await field("Minimum reduction in tokens per pass (%)").fill("20")
  await choose("Metric", "Cost")
  assert.ok(!(await field("Set a suite goal").isChecked()))
  await choose("Metric", "Reliability")
  assert.equal(await field("Set a suite goal").count(), 0)
  const memoryTarget = await field("Target").inputValue()
  assert.match(memoryTarget, /5/)
  await button("Save change").click()
  await see("Planned change · Memory")
  await page.reload()
  await see(memoryTarget)
  await narrow()
  await page.setViewportSize(desktop)
  await button("Evidence").click()
  await nav("Repeat").click()
  await button("Delete decision…").click()
  await button("Cancel").click()
  await see(reason)
  await button("Delete decision…").click()
  await button("Delete decision").click()
  await link("Review changes").waitFor()
  await page.reload()
  await link("Review changes").waitFor()
  assert.equal(await page.getByText(reason).count(), 0)
  await nav("Monitor").click()
  await link("RF-018 · 1.7 · fail").waitFor()
  await link("RF-018 · 1.8 · pass").click()
  await see("Planned change · Memory")
  assert.deepEqual(errors, [])
  console.log("Manual cycle, private plan, matched decision, history, next experiment and narrow layout passed.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1100))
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
