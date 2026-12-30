// Compare a saved value with a reply-only check. All records and state tokens are synthetic.
import assert from "node:assert/strict"
import { spawn, spawnSync } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-verification-")))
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
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(12000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const req = route.request()
    const url = new URL(req.url())
    if (url.origin !== new URL(address).origin || url.pathname === "/api/agents" || req.postData()?.includes("PRIVATE_RECORD")) {
      errors.push("Unexpected request at " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true })
  const upload = (target, rows) => field(target).setInputFiles({
    name: "results.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(rows.map(r => JSON.stringify(r)).join("\n"))
  })
  const score = async (version, answers) => {
    await button("Score a new version").click()
    await field("New version").fill(version)
    await upload("Answers file", answers)
    await button("Score answers").click()
    await page.getByText("Saved 4 answers for " + version + ".", { exact: true }).waitFor()
  }
  const check = { id: "save@1", name: "Persistence", fingerprint: "PRIVATE_RULE", kind: "state" }
  const state = (runId, fingerprint = "PRIVATE_EMPTY", source = "live") => ({ source, fingerprint, runId })
  const baseline = ["A-format", "B-save", "C-replay", "D-history"].map(id => ({
    id, prompt: "Save this run’s value for " + id, expected: "saved", response: "saved", verdict: "fail", check,
    state: state("before-" + id),
  }))
  await page.goto(address + "#/home/agent/shortcuts")
  await page.getByRole("link", { name: /^Import agent results/ }).click()
  await upload("Agent results JSONL", [{ ...baseline[0], state: { ...baseline[0].state, raw: "PRIVATE_RECORD" } }])
  await page.getByText(/Line 1 state accepts only/).waitFor()
  await upload("Agent results JSONL", baseline)
  await page.getByText(/4 identified checks/).waitFor()
  await field("Baseline version").fill("Before")
  await button("Evaluate baseline").click()
  await link("Diagnose selected case").click()
  await link("Inspect evidence").click()
  await page.getByText("State check · Live state", { exact: true }).waitFor()
  await button("Plan a change").click()
  await field("Proposed change").fill("Read back the newly written value before confirming.")
  await button("Save change").click()
  await link("Verify change").click()
  const candidates = baseline.map(({ id }) => ({
    id, response: "saved", verdict: "pass", check: { ...check, name: "Fresh read" }, state: state("after-" + id, "PRIVATE_SAVED"),
  }))
  await score("Mixed", [
    { ...candidates[0], check: { ...check, fingerprint: "PRIVATE_FORMAT", kind: "reply" }, state: state("after-A-format") },
    candidates[1],
    { ...candidates[2], state: state("after-C-replay", "PRIVATE_REPLAY", "replay") },
    { id: "D-history", response: "saved", verdict: "pass" },
  ])
  const region = page.getByRole("region", { name: "Verify change" })
  const table = page.getByRole("table", { name: "Cases by version" })
  const row = name => table.getByRole("row").filter({ hasText: name })
  await region.getByText(/Run both versions with the same check ID/).waitFor()
  assert.equal(await field("Candidate includes this change").count(), 0)
  assert.match(await region.innerText(), /1 fixed · 0 regressions/)
  assert.match(await row("B-save").innerText(), /Same check · Different state/)
  assert.match(await row("B-save").innerText(), /Fixed/)
  await row("A-format").locator("summary").click()
  assert.match(await row("A-format").innerText(), /Check changed\s+Same state/)
  assert.match(await row("A-format").innerText(), /Unverified/)
  await row("C-replay").locator("summary").click()
  assert.match(await row("C-replay").innerText(), /Live → Replay/)
  assert.match(await row("D-history").innerText(), /Check identity missing/)
  assert.doesNotMatch(await page.locator("body").innerText(), /PRIVATE_/)
  const capture = async file => {
    if (!screens) return
    await page.mouse.move(0, 0)
    await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
    await page.screenshot({ path: join(screens, file) })
  }
  await capture("compare.png")
  await field("Filter changes").click()
  await page.getByRole("option", { name: "Evidence gaps · 3" }).click()
  assert.equal(await row("B-save").count(), 0)
  await page.setViewportSize({ width: 390, height: 810 })
  await page.evaluate(() => document.fonts.ready)
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await capture("narrow.png")
  await page.setViewportSize({ width: 1250, height: 820 })
  await button("Review report").click()
  const report = page.getByRole("dialog")
  await report.getByText("3 cases without comparable evidence", { exact: true }).waitFor()
  await report.getByText("Preview Markdown", { exact: true }).click()
  assert.doesNotMatch(await report.innerText(), /PRIVATE_|A-format|B-save|C-replay|D-history/)
  await report.getByText("Preview Markdown", { exact: true }).click()
  const command = report.getByLabel("Regression command", { exact: true })
  await report.getByText("CLI & CI", { exact: true }).click()
  assert.match(await command.innerText(), /^yoomi regression --baseline baseline\.jsonl --candidate candidate\.jsonl/)
  assert.doesNotMatch(await command.innerText(), /Mixed|Before|PRIVATE_|--stamp|--plan-id/)
  await button("Show local command").click()
  const local = await command.innerText()
  assert.match(local, /^yoomi regression --project \. --baseline='Before' --candidate='Mixed' --plan-id='[^']+' --stamp='[a-f0-9]{64}'/)
  assert.doesNotMatch(local, /PRIVATE_|A-format|B-save|C-replay|D-history/)
  const [project] = await page.evaluate(() => fetch("/api/projects", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: "{}"
  }).then(r => r.json()))
  // Parse the generated command with shlex and pass argv to the installed CLI.
  const checkCommand = (text, status) => {
    const run = spawnSync(join(root, ".venv/bin/python"), ["-I", "-c",
      "import sys,shlex;from bluefold.cli import main;sys.exit(main(shlex.split(sys.argv[1])[1:]+['--json']))", text],
      { cwd: project.folder, env, encoding: "utf8" })
    assert.equal(run.status, status, run.stderr + run.stdout)
    assert.doesNotMatch(run.stdout, /PRIVATE_|A-format|B-save|C-replay|D-history/)
  }
  checkCommand(local, 3)
  await button("Show CI template").click()
  await capture("ci.png")
  await page.setViewportSize({ width: 390, height: 810 })
  assert.ok(await report.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
  await capture("ci-narrow.png")
  await page.setViewportSize({ width: 1250, height: 820 })
  await button("Done").click()
  await score("Live", candidates)
  await field("Candidate includes this change").waitFor()
  assert.match(await region.innerText(), /4 fixed · 0 regressions/)
  assert.match(await row("A-format").innerText(), /Same check · Different state/)
  await button("Review report").click()
  await report.getByText("CLI & CI", { exact: true }).click()
  await button("Show local command").click()
  checkCommand(await command.innerText(), 0)
  await button("Done").click()
  assert.deepEqual(errors, [])
  console.log("Check identity, state changes, replay, incomplete evidence, report privacy and fresh live retry passed.")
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
