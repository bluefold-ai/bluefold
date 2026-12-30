// Review one real workflow across changing attempt selections, Markdown export and saved history.
import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-efficiency-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
const options = { cwd: place, env }
let backend, browser, page
try {
  // The same task succeeds three times, consuming 60, 140 and 160 tokens.
  const program = join(place, "agent.py")
  writeFileSync(program, `import json, sys
from pathlib import Path
assert json.load(sys.stdin)["task"] == "PRIVATE task"
counter = Path(sys.argv[1])
attempt = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(attempt + 1))
print(json.dumps(dict(response="ok", inputTokens=[50, 130, 150][attempt], outputTokens=10)))
`)
  mkdirSync(env.BLUEFOLD_HOME)
  writeFileSync(join(env.BLUEFOLD_HOME, "workflows.json"), JSON.stringify({
    local: { name: "Token test", command: [python, "-I", program, join(place, "count")] }
  }))
  execFileSync(python, ["-I", "-c", `
from bluefold import api
project = api.make_project("Efficiency")["folder"]
api.import_agent_run(project, "base", [
    dict(id="PRIVATE-1", prompt="PRIVATE task", expected="ok", response="ok", inputTokens=90, outputTokens=10)
])
source, = api.traces(project)
plan = api.plan_trace_change(project, source["id"], source["revision"], "prompt", "Shorten the reply.",
                             metric="tokens", threshold=20)
params = dict(project=project, id=plan["id"], revision=plan["revision"], workflow="local", version="short", attempts=3)
preview = api.workflow_preview(**params)
job = api.run_workflow(**params, stamp=preview["stamp"], approved=True)
result = api.task(job["id"], wait=30)
assert result["state"] == "done", result
`], options)
  backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], options)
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
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => { if (r.status() >= 400) errors.push(new URL(r.url()).pathname) })
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || url.pathname === "/api/agents") {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const region = name => page.getByRole("region", { name, exact: true })
  const checkResult = async (scope, attempt) => {
    await scope.getByText("Selected attempt " + attempt + " of 3", { exact: true }).waitFor()
    await scope.getByText("Blocked", { exact: true }).waitFor()
    const summary = scope.getByRole("region", { name: "Efficiency across all attempts" })
    await summary.getByText("100 → 120", { exact: true }).waitFor()
    assert.match(await summary.innerText(), /Suite goal missed · 20% increase/)
    assert.doesNotMatch(await scope.innerText(), /Metric target met|40% reduction/)
  }

  await page.goto(address + "#/home/agent")
  await page.locator("aside").getByRole("link", { name: "Verify", exact: true }).click()
  await link("Verify change").click()
  const outcomes = region("Workflow stability").getByText("Outcomes by attempt")
  const tokens = page.getByRole("table", { name: "Agent metrics" }).getByRole("row", { name: /Tokens per pass/ })
  for (const [attempt, measured] of [[1, 60], [2, 140], [3, 160], [1, 60]]) {
    await outcomes.waitFor()
    const select = button("Attempt " + attempt)
    if (!await select.isVisible()) await outcomes.click()
    await select.click()
    await checkResult(region("Verify change"), attempt)
    assert.deepEqual(await tokens.getByRole("cell").allTextContents(), ["100", String(measured)])
    if (screens) await region("Verify change").screenshot({ path: join(screens, "attempt-" + attempt + ".png") })
  }

  await page.setViewportSize({ width: 390, height: 810 })
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await page.setViewportSize({ width: 1250, height: 820 })
  await button("Review report").click()
  await page.getByRole("dialog").getByText("Blocked", { exact: true }).waitFor()
  await page.getByRole("dialog").getByText("100 → 120", { exact: true }).waitFor()
  if (screens) await page.getByRole("dialog").screenshot({ path: join(screens, "report.png") })
  const saving = page.waitForEvent("download")
  await button("Save Markdown").click()
  const markdown = readFileSync(await (await saving).path(), "utf8")
  assert.ok(markdown.includes("| Tokens per passed task | 100 | 120 |"))
  assert.match(markdown, /20% increase/)
  assert.doesNotMatch(markdown, /PRIVATE/)
  await button("Done").click()

  await page.getByLabel("Candidate includes this change").check()
  await page.getByRole("radio", { name: "Revise", exact: true }).click()
  await page.getByLabel("Reason for decision").fill("The first attempt hides higher usage overall.")
  await button("Save decision").click()
  await link("View history").click()
  const history = region("Decision history")
  await history.getByText("PRIVATE-1 · Revise").waitFor()
  await page.reload()
  await checkResult(history, 1)
  await history.getByText(/Saved measurements/).click()
  await history.getByText("100 → 60", { exact: true }).waitFor()

  // A fresh proposal can start from the measured baseline without changing the saved decision.
  await page.locator("aside").getByRole("link", { name: "Evaluate", exact: true }).click()
  await page.getByLabel("Working case", { exact: true }).click()
  await page.getByRole("option", { name: "PRIVATE-1 · base", exact: true }).click()
  await region("Efficiency").getByText("Highest usage by tokens").click()
  await button("Review experiment").click()
  assert.equal(await page.getByLabel("Metric", { exact: true }).innerText(), "Tokens")
  assert.equal(await page.getByLabel("What to change", { exact: true }).innerText(), "Context")
  assert.ok(await button("Save change").isDisabled())
  await page.getByLabel("Minimum reduction in tokens per pass (%)").fill("15")
  await button("Save change").click()
  await page.getByText(/Reduce tokens per pass by at least 15%/).waitFor()
  await link("Verify change").waitFor()
  assert.deepEqual(errors, [])
  console.log("Three attempts, pooled efficiency, aggregate Markdown export and saved decision passed.")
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
