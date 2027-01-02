// Run after building the window. Exercise real, local experiments in a disposable home.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "yoomi-reports-")))
const env = { PATH: "/usr/bin:/bin", HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: home, env })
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
  page.setDefaultTimeout(13000)
  const errors = [], runs = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) {
      errors.push("Unexpected request to " + url.origin)
      return route.abort()
    }
    if (/^\/api\/(run_goal_experiment|run_routing|start_goal_training)$/.test(url.pathname)) runs.push(url.pathname)
    return route.continue()
  })

  const role = (type, name) => page.getByRole(type, { name, exact: true })
  const click = name => role("button", name).click()
  const view = name => role("radio", name).click()
  const heading = name => role("heading", name).waitFor()
  const experiments = () => role("navigation", "Workspace").getByRole("link", { name: "Experiments" }).click()
  const rows = name => role("list", "Project experiments").getByRole("link", { name })
  const main = page.locator("main")
  const evidence = role("region", "Report evidence")
  const save = role("switch", "Save report in project")
  const history = role("switch", "Use local project history")
  const saved = role("link", "Saved in project")
  async function newExperiment() {
    await click("New experiment")
    await role("menuitem", "Goal-based experiment").click()
  }
  async function create(current, name) {
    await click(current)
    await role("menuitem", "New project").click()
    await page.getByLabel("Name", { exact: true }).fill(name)
    await click("Create")
    await role("button", name).waitFor()
  }
  async function importCases(reorder = false) {
    await click("Edit or import JSON")
    const editor = role("textbox", "Experiment JSON")
    const data = JSON.parse(await editor.inputValue())
    delete data.example
    data.protocol = "support-v2"
    if (reorder) {
      data.development.reverse()
      data.validation.reverse().forEach((row, i) => { row.id = "renamed-" + i })
    }
    await editor.fill(JSON.stringify(data))
    await click("Use cases")
    await editor.waitFor({ state: "hidden" })
    assert.equal(await history.isChecked(), false)
  }
  async function downloadJSON(name = "Export report") {
    const download = page.waitForEvent("download")
    await click(name)
    return JSON.parse(readFileSync(await (await download).path(), "utf8"))
  }
  async function checkSource(data) {
    const picker = page.waitForEvent("filechooser")
    await click("Check source JSON")
    await (await picker).setFiles({
      name: "routing.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(data, null, 2))
    })
  }
  async function shot(name) {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true, animations: "disabled" })
  }
  async function reopen(label, original) {
    await role("link", "Open report").click()
    await page.waitForURL(/#\/experiments\/goal\/[^/]+$/)
    await saved.waitFor()
    await page.reload()
    await saved.waitFor()
    assert.ok((await evidence.innerText()).includes(label))
    await shot(original.record.mode + "-" + original.record.validation)
    assert.equal(await main.getByRole("button", { name: /Edit experiment|Edit routing|Back to setup|Run experiment|Run routing|Start training/ }).count(), 0)
    assert.deepEqual(await downloadJSON(), original)
  }

  // Real input without a project and simulated history in a project both stay temporary.
  await page.goto(address)
  await experiments()
  await role("link", "Try a goal-based experiment").click()
  await importCases()
  assert.equal(await save.count(), 0)
  await click("Run experiment")
  await heading("Ready for review")
  assert.equal(await saved.count(), 0)
  await create("Projects", "Support")
  await role("switch", "Simulate project history").waitFor()
  assert.equal(await save.count(), 0)
  await click("Run experiment")
  await heading("Ready for review")
  assert.equal(await saved.count(), 0)
  await click("Edit experiment")

  // Saving and cross-project learning are independent controls.
  await importCases()
  assert.equal(await save.isChecked(), true)
  await save.click()
  assert.equal(await history.isChecked(), false)
  await click("Run experiment")
  await heading("Ready for review")
  assert.equal(await saved.count(), 0)
  await click("Edit experiment")
  await save.click()
  assert.equal(await save.isChecked(), true)
  await page.getByLabel("Target (%)", { exact: true }).fill("100")
  await click("Run experiment")
  await saved.waitFor()
  assert.match(await evidence.innerText(), /Recorded predictions · Source unverified/)
  const first = await downloadJSON()
  assert.equal(first.selected, "compact")
  assert.match(await main.innerText(), /Recorded cost · 0.02 → 0.01/)
  assert.match(await main.innerText(), /Maximize accuracy · Target 100%/)
  assert.equal(first.record.validation, "unverified")
  assert.doesNotMatch(JSON.stringify(first), /I am locked out|Where is my receipt/)

  // Renaming IDs, shuffling splits and changing budget cannot make validation fresh.
  await click("Edit experiment")
  await importCases(true)
  await page.getByLabel("Trial budget", { exact: true }).fill("1")
  await click("Run experiment")
  await heading("Needs fresh validation")
  assert.match(await evidence.innerText(), /Previously seen inputs/)
  const repeated = await downloadJSON()
  assert.equal(repeated.budget, 1)
  assert.equal(repeated.decision, "needs_validation")
  assert.equal(repeated.record.reused, 2)
  assert.notEqual(first.record.id, repeated.record.id)
  assert.notEqual(first.budget, repeated.budget)
  assert.equal(existsSync(join(env.BLUEFOLD_HOME, "goal-experiments.json")), false)
  await saved.click()
  await role("link", "Open report").waitFor()
  assert.equal(await rows(/Prediction replay/).count(), 2)
  await shot("reports-list")
  await click("Pin")
  await role("button", "Unpin").waitFor()
  await page.reload()
  await role("button", "Unpin").waitFor()
  await click("Archive")
  await role("button", "Archive").waitFor({ state: "detached" })
  await view("Archived")
  await rows(/Prediction replay/).click()
  await reopen("Previously seen inputs", repeated)
  await page.setViewportSize({ width: 390, height: 810 })
  await evidence.getByText(/^Completed /).click()
  await shot("replay-reused-narrow")
  await page.setViewportSize({ width: 1250, height: 820 })
  await experiments()
  await rows(/Prediction replay/).click()
  await reopen("Source unverified", first)
  await experiments()
  await view("Archived")
  await rows(/Prediction replay/).click()
  await click("Restore")
  await heading("No archived experiments")
  await view("Active")
  await rows(/Prediction replay/).nth(1).waitFor()

  // Routing and training reports are reachable from the same project list.
  await newExperiment()
  await view("Route requests")
  const box = role("textbox", "Routing JSON")
  const routing = JSON.parse(await box.inputValue())
  delete routing.example
  await box.fill(JSON.stringify(routing))
  assert.equal(await save.isChecked(), true)
  await click("Run routing")
  await saved.waitFor()
  const routed = await downloadJSON()
  assert.equal(routed.record.mode, "routing")
  assert.ok(routed.policy)
  await click("Edit routing")
  await click("Run routing")
  await heading("Needs fresh validation")
  const rerouted = await downloadJSON()
  assert.equal(rerouted.record.reused, routing.validation.length)
  assert.equal(rerouted.policy, null)
  assert.equal(await role("button", "Export policy").count(), 0)

  await view("Train models")
  await importCases()
  assert.equal(await save.isChecked(), true)
  await click("Start training")
  await saved.waitFor()
  const trained = await downloadJSON()
  assert.equal(trained.record.mode, "training")
  assert.equal(trained.record.validation, "unverified")
  assert.equal(trained.study.efficiency.validatedImprovements, 0)
  assert.match(await main.innerText(), /0 validated improvements/)
  assert.doesNotMatch(await main.innerText(), /Per improvement/)

  await experiments()
  await rows(/Request routing.*Source unverified/).click()
  await reopen("Recorded routing", routed)
  // An input change makes the saved policy historical. Matching the original restores it.
  const different = structuredClone(routing)
  different.validation[0].input = "A different question"
  await checkSource(different)
  await heading("Historical result")
  assert.equal(await role("button", "Export policy").count(), 0)
  assert.equal((await downloadJSON()).policy, null)
  await shot("routing-different-source")
  await checkSource(routing)
  await main.getByText("Source JSON matches this report", { exact: true }).waitFor()
  await heading("Ready for review")
  assert.deepEqual(await downloadJSON("Export policy"), routed.policy)
  await experiments()
  await rows(/Request routing.*Previously seen inputs/).click()
  await reopen("Previously seen inputs", rerouted)
  assert.equal(await role("button", "Export policy").count(), 0)
  await experiments()
  await rows(/Model training/).click()
  await reopen("Model training", trained)
  assert.equal((await downloadJSON("Export model")).config.unit, "char")
  assert.deepEqual(runs, [...Array(5).fill("/api/run_goal_experiment"), "/api/run_routing", "/api/run_routing", "/api/start_goal_training"],
    "Opening a report must never rerun an experiment")

  // Switching projects must clear both the current report and any cached lookup by URL.
  const privateReport = page.url()
  await create("Support", "Blank workspace")
  await saved.waitFor({ state: "hidden" })
  await experiments()
  await heading("No active experiments")
  await page.goto(privateReport)
  await main.getByText(/unavailable in the selected project/).waitFor()
  assert.equal(await role("button", "Export report").count(), 0)
  assert.equal(await saved.count(), 0)
  // Editor choices belong to the current project too.
  await experiments()
  await newExperiment()
  await importCases()
  await save.click()
  await history.click()
  assert.equal(await history.isChecked(), true)
  assert.equal(await save.isChecked(), false)
  await click("Blank workspace")
  await role("menuitem", "Support").click()
  await role("button", "Support").waitFor()
  await role("switch", "Simulate project history").waitFor()
  await importCases()
  assert.equal(await save.isChecked(), true)
  assert.deepEqual(errors, [])
  console.log("Project report saving, validation reuse, archival, read-only exports and project isolation passed.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const done = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await done
  }
  rmSync(home, { recursive: true, force: true })
}
