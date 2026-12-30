// Run after npm run build. Synthetic training and refund records share one offline project.
import assert from "node:assert/strict"
import { spawn, execFileSync } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-workspaces-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
mkdirSync(env.BLUEFOLD_HOME)
execFileSync(python, ["-I", "-c", `
from pathlib import Path
from bluefold import api
from bluefold.engine.files import write, lines
from bluefold.engine.project import Project
model = Path("models--test--receipt/snapshots") / ("a" * 40)
model.mkdir(parents=True)
(model / "config.json").write_text("{}")
(model / "model.safetensors").write_text("stub")
(model / "tokenizer_config.json").write_text('{"chat_template": "{{ messages }}"}')
for part in ("train", "practice"):
    write(Path(part), lines([dict(prompt=f"{part} PRIVATE {i}", response="yes") for i in range(40)]))
project = api.make_project("Receipt tuning")["folder"]
p = Project(project)
run = api.create_run(project, "train", "practice", model_dir=str(model.resolve()), device="cpu", settings={"maxSteps":120})["run"]
with p.lock():
    p.add("ended", run, state="finished", endedBy="done", step=120, practiceLossAfter=1.26)
api.example_traces(project)
cases = {(t["name"], t["version"]): t for t in api.traces(project)}
for name in ("RF-018", "RF-014"):
    source = cases[name, "1.7"]
    plan = api.plan_trace_change(project, source["id"], source["revision"], "workflow", "PRIVATE_PLAN")
    if name == "RF-014":
        other = cases[name, "1.8"]
        api.record_iteration(project, plan["id"], plan["revision"], other["id"], other["revision"], "revise", "PRIVATE_DECISION")
`], { cwd: place, env })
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
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(13000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || ["/api/start", "/api/start_team", "/api/team_refine", "/api/improve", "/api/begin", "/api/run_reproduction", "/api/agents"].includes(url.pathname)) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: typeof name === "string" })
  const heading = name => page.getByRole("heading", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: typeof name === "string" })
  const shot = async name => {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: name !== "switcher", animations:"disabled" })
  }
  async function planWithTeam(area, pattern) {
    const from = page.url()
    await button("Plan with team").click()
    await page.waitForURL(/#\/team$/)
    await page.getByRole("radio", { name: area, checked: true, exact: true }).waitFor()
    const goal = await page.getByRole("textbox", { name: "Goal", exact: true }).inputValue()
    assert.match(goal, pattern)
    assert.doesNotMatch(goal, /PRIVATE|RF-0|run-0001/)
    await page.goto(from)
  }
  const choose = name => page.getByRole("menuitemradio", { name, exact: true }).click()
  const workspace = button("Switch workspace")
  const row = name => page.getByRole("list", { name: "Project experiments" }).getByRole("link", { name })
  const view = name => page.getByRole("radio", { name, exact: true }).click()
  const scope = name => page.getByRole("navigation", { name: "Experiment workspace" }).getByRole("link", { name }).click()
  const reads = []
  page.on("request", req => { if (req.url().endsWith("/api/project_experiments")) reads.push(req.url()) })
  await page.goto(address)
  const shortcut = name => page.locator("main").getByRole("button", { name, exact: true }).click()
  await heading("Ask Yoomi").waitFor()
  assert.equal(await page.getByRole("table", { name: "Recent runs" }).count(), 0)
  await workspace.click()
  await shot("switcher")
  await choose("Post-training")
  await shortcut("Post-training")
  await link(/^Analyze training/).waitFor()
  assert.deepEqual(reads, [], "Home should wait to load project experiments until requested")
  await shortcut("Recent experiments")
  const recent = page.getByRole("region", { name: "Recent experiments" })
  await recent.getByRole("table", { name: "Recent runs" }).getByRole("link", { name: "run-0001" }).waitFor()
  const plan = recent.getByRole("link", { name: /RF-018/ })
  await plan.waitFor()
  assert.ok(reads.length > 0)
  assert.equal(await link(/^Analyze training/).count(), 0)
  assert.doesNotMatch(await recent.innerText(), /PRIVATE/)
  await shot("training")
  await plan.click()
  await link("Open plan").waitFor()
  await button("Go back").click()
  await plan.waitFor()
  await workspace.click()
  await choose("Inference")
  await heading("Ask Yoomi").waitFor()
  await shortcut("Inference")
  await page.getByRole("button", { name: "Plan a latency test at concurrency 1, 2 and 4." }).waitFor()
  await shortcut("Recent experiments")
  await recent.getByRole("link", { name: /run-0001/ }).waitFor()
  assert.equal(await recent.getByRole("table").count(), 0)
  await shortcut("Inference")
  await link("Open inference").click()
  const table = page.getByRole("table", { name: "Inference measurements" })
  await table.waitFor()
  assert.match(await page.locator("main").innerText(), /RF-012/)
  const findCase = page.getByRole("searchbox", { name: "Find a case" })
  await findCase.fill("012")
  await findCase.press("Tab")
  assert.equal(await findCase.inputValue(), "RF-012")
  assert.ok(await findCase.evaluate(el => document.activeElement === el), "Tab completes a partial case ID in place")
  await findCase.press("Tab")
  assert.ok(await page.getByLabel("Case change", { exact: true }).evaluate(el => document.activeElement === el), "Next Tab leaves the completed search")
  await link(/RF-012/).waitFor()
  assert.equal(await link(/RF-014/).count(), 0)
  await findCase.fill("no-matches")
  await button("Clear filters").click()
  await link(/RF-014/).waitFor()
  await page.getByLabel("Case change", { exact: true }).click()
  await page.getByRole("option", { name: "Regression", exact: true }).click()
  await link(/RF-012/).waitFor()
  assert.equal(await link(/RF-014/).count(), 0)
  await button("Swap versions").click()
  await page.getByRole("combobox", { name: "Baseline" }).filter({ hasText: "1.8" }).waitFor()
  await button("Swap versions").click()
  await page.getByRole("combobox", { name: "Baseline" }).filter({ hasText: "1.7" }).waitFor()
  await shot("inference")
  await button("Save comparison").click()
  await heading("Saved comparison").waitFor()
  const saved = page.url()
  await planWithTeam("Inference", /cost per successful request/)
  await link("All experiments").click()
  await row(/1\.7 → 1\.8/).waitFor()
  assert.equal(await row(/RF-018/).count(), 0)
  await scope("All")
  await row(/RF-018/).click()
  await button("Pin").click()
  await button("Unpin").waitFor()
  await page.reload()
  await button("Unpin").waitFor()
  assert.match(await row(/./).first().innerText(), /RF-018/)
  assert.doesNotMatch(await page.locator("main").innerText(), /PRIVATE/)
  await shot("experiments")
  await planWithTeam("Agent", /change plan/)
  const experiment = page.url()
  await link("Inspect case").click()
  await button("Jump to evidence").waitFor()
  await planWithTeam("Agent", /protect previous passes/)
  await page.goto(experiment)
  await button("Unpin").waitFor()
  const filters = [
    page.getByRole("navigation", { name: "Experiment workspace" }),
    page.getByRole("searchbox", { name: "Search experiments" }),
    page.getByRole("combobox", { name: "Experiment status" }),
    page.getByRole("radiogroup", { name: "Experiment view" })
  ]
  const boxes = await Promise.all(filters.map(control => control.boundingBox()))
  assert.ok(Math.max(...boxes.map(b => b.y)) < Math.min(...boxes.map(b => b.y + b.height)), "The desktop filters share one row")
  await button("Next experiment").click()
  await button("Previous experiment").click()
  await button("Unpin").waitFor()
  await button(/Pinned · 1/).click()
  assert.equal(await row(/./).count(), 1)
  await button(/Pinned · 1/).click()
  await row(/RF-018/).click()
  await button("Unpin").waitFor()
  await button("Archive").click()
  await row(/RF-018/).waitFor({ state: "detached" })
  await view("Archived")
  await row(/RF-018/).click()
  await button("Restore").click()
  await heading("No archived experiments").waitFor()
  await view("Active")
  await page.getByRole("combobox", { name: "Experiment status" }).click()
  await page.getByRole("option", { name: "Planned" }).click()
  await row(/RF-018/).waitFor()
  assert.equal(await row(/./).count(), 1)
  await row(/RF-018/).click()
  await link("Open plan").click()
  await page.getByText("PRIVATE_PLAN", { exact: true }).waitFor()
  assert.equal(await workspace.innerText(), "Agent")
  await link("Experiments").click()
  const search = page.getByRole("searchbox", { name: "Search experiments" })
  await search.fill("decis")
  await search.press("Tab")
  assert.equal(await search.inputValue(), "Decision")
  assert.equal(await row(/RF-018/).count(), 0)
  await search.fill("RF-014")
  await row(/RF-014/).click()
  await link("View decision").click()
  await link("All decisions").waitFor()
  await page.getByRole("region", { name: "Decision history" }).getByText("PRIVATE_DECISION").waitFor()
  await link("Experiments").click()
  await scope("Post-training")
  await row(/Training run/).click()
  await link("Open run").click()
  await page.waitForURL(/#\/runs\//)
  await page.getByRole("heading", { level: 1, name: "run-0001", exact: true }).waitFor()
  assert.equal(await workspace.innerText(), "Post-training")
  await planWithTeam("Model", /held-out data/)
  await link("Experiments").click()
  await row(/Inference comparison/).click()
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("narrow")
  await link("View comparison").click()
  await heading("Saved comparison").waitFor()
  await table.waitFor()
  assert.equal(page.url(), saved)
  await shot("inference-narrow")
  await page.setViewportSize({ width: 1250, height: 820 })
  await page.goto(address)
  await heading("Inference").waitFor()
  assert.equal(await workspace.innerText(), "Inference")
  await workspace.click()
  await choose("Agent")
  await link("Experiments").click()
  await button("New experiment").click()
  await page.getByRole("menuitem", { name: "Compare inference" }).click()
  await table.waitFor()
  // Exercise the same JSONL import as a developer with two sets of measurements.
  for (const [version, ms] of [["standard", 200], ["cached", 150]]) {
    await page.locator("main").getByRole("link", { name: "Import results" }).click()
    await heading("Import inference results").waitFor()
    const item = { id: "R1", prompt: "No receipt", expected: "unknown", response: "unknown",
      inputTokens: 20, outputTokens: 10, durationMs: ms, generationMs: ms / 2, costUsd: ms / 10000 }
    await page.getByLabel("Inference results JSONL").setInputFiles({
      name: version + ".jsonl", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(item))
    })
    const coverage = page.getByRole("region", { name: "Measurement coverage" })
    await coverage.getByText("Generation 1/1").waitFor()
    await page.getByLabel("Version name", { exact: true }).fill(version)
    await button("Import version").click()
    await heading("Inference").waitFor()
    if (version === "standard") await page.getByText(/import a second recorded version/i).waitFor()
  }
  await table.getByText("P95 generation").waitFor()
  assert.match(await table.innerText(), /75 ms/)
  assert.equal(await table.getByText("−25%", { exact: true }).count(), 3)
  await shot("metrics")
  await button("Save comparison").click()
  await heading("Saved comparison").waitFor()
  await table.getByText("75 ms", { exact: true }).waitFor()
  // Paging and reviewing flagged cases must never silently trim the imported version.
  await page.goto(new URL("/#/baseline/inference", address).href)
  const cases = Array.from({ length: 13 }, (_, i) => ({
    id: "task-" + (i + 1), prompt: "Order " + (i + 1) + " has no receipt. What is the status?",
    expected: "unknown", response: i === 6 ? "settled" : "unknown", verdict: i === 6 ? "fail" : "pass",
    durationMs: 120 + i, inputTokens: 30, outputTokens: 3,
  }))
  await page.getByLabel("Inference results JSONL").setInputFiles({
    name: "recorded.jsonl", mimeType: "application/json", buffer: Buffer.from(cases.map(row => JSON.stringify(row)).join("\n"))
  })
  await button("Next page").click()
  await button("task-7").click()
  assert.equal(await button("task-7").getAttribute("aria-expanded"), "true")
  await shot("preview")
  await button("Needs review").click()
  assert.equal(await button(/^task-/).count(), 1)
  await page.getByLabel("Version name", { exact: true }).fill("reviewed")
  const imported = page.waitForRequest("**/api/import_agent_run")
  await button("Import version").click()
  assert.equal((await imported).postDataJSON().answers.length, cases.length)
  await heading("Inference").waitFor()

  // A shortcut temporarily changes workspace without changing the launch preference.
  await page.keyboard.press("Meta+4")
  await heading("Ask Yoomi").waitFor()
  assert.equal(await workspace.innerText(), "Inference")
  const message = page.getByRole("textbox", { name: "Message for Yoomi" })
  await message.fill("Unsent project question")
  await shortcut("Agent")
  await heading("Agent tools").waitFor()
  await shortcut("Research")
  await link("Deep research").waitFor()
  assert.equal(await workspace.innerText(), "Agent")
  assert.equal(await heading("Agent tools").count(), 0)
  assert.deepEqual(await page.locator('main [aria-label="Shortcuts"] [aria-expanded="true"]').allTextContents(), ["Research"])
  assert.equal(await message.inputValue(), "Unsent project question")
  await page.goto(new URL("/#/home/inference", address).href)
  await shortcut("Inference")
  await heading("Inference tools").waitFor()
  await button("Receipt tuning").click()
  await page.getByRole("menuitem", { name: "New project" }).click()
  await page.getByLabel("Name", { exact: true }).fill("Blank workspace")
  await button("Create").click()
  await button("Blank workspace").waitFor()
  await shortcut("Recent experiments")
  await recent.getByText("No active experiments in this project.").waitFor()
  assert.equal(await message.inputValue(), "")
  assert.equal(await workspace.innerText(), "Inference")
  assert.doesNotMatch(await page.locator("main").innerText(), /RF-018|run-0001|Unsent project question/)

  await button("Settings").click()
  await page.getByRole("tab", { name: "Privacy" }).click()
  const savedPrefs = page.waitForResponse("**/api/set_client_preferences")
  await page.getByRole("switch", { name: "Show recent activity on Home" }).click()
  await savedPrefs
  await page.keyboard.press("Escape")
  await recent.waitFor({ state: "detached" })
  reads.length = 0
  await button("Blank workspace").click()
  await page.getByRole("menuitem", { name: "Receipt tuning" }).click()
  await button("Receipt tuning").waitFor()
  await page.reload()
  await shortcut("Inference")
  await heading("Inference tools").waitFor()
  await link("View experiments").waitFor()
  assert.equal(await button("Recent experiments").count(), 0)
  assert.equal(await recent.count(), 0)
  assert.deepEqual(reads, [])
  assert.deepEqual(errors, [])
  console.log("Workspace persistence, experiment filters, pin/archive, original records and inference snapshots passed.")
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
