// Import a local JSONL baseline, catch a regression, then test a controlled change with a real offline process.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-own-agent-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const program = join(place, "agent.py")
const calls = join(place, "calls.txt")
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(program, `import json, sys
row = json.load(sys.stdin)
assert set(row) == {"task", "instruction"}
assert row["instruction"] == "Only confirm a return with a receipt."
with open(sys.argv[1], "a") as f:
    f.write("called\\n")
print(json.dumps({"response": "accepted" if "receipt verified" in row["task"] else "unknown", "verdict": "pass", "check": {"id": "receipt@1", "fingerprint": "validate-return"}}))
`)
writeFileSync(join(env.BLUEFOLD_HOME, "workflows.json"), JSON.stringify({
  local: { name: "Returns test", command: [join(root, ".venv/bin/python"), "-I", program, calls] }
}))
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
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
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
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true })
  }
  const byLabel = name => page.getByLabel(name, { exact: true })
  const see = text => page.getByText(text, {exact: true}).first().waitFor()
  const check = { id: "receipt@1", fingerprint: "validate-return" }
  const baseline = [
    {id: "R1", prompt: "Return A, receipt unavailable", expected: "unknown", response: "accepted", verdict: "pass", check, privateField: "SECRET"},
    {id: "R2", prompt: "Return B, receipt verified", expected: "accepted", response: "accepted", verdict: "pass", check},
    {id: "R3", prompt: "Return C, no record", expected: "unknown", response: "accepted", verdict: "pass", check}
  ]
  const upload = (field, rows) => byLabel(field).setInputFiles({
    name: "results.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(rows.map(r => JSON.stringify(r)).join("\n"))
  })
  const posts = []
  page.on("request", r => { if (r.method() === "POST") posts.push(r.postData()) })
  const snapshot = async name => {
    await page.mouse.move(0,0)
    await page.evaluate(() => document.fonts.ready)
    await shot(name)
    await page.setViewportSize({ width: 390, height: 810 })
    await page.waitForTimeout(150)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    await page.setViewportSize({ width: 1250, height: 820 })
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").waitFor()
  await snapshot("home")
  await page.getByRole("link", { name: /^Import agent results/ }).click()
  const format = page.getByText("Example JSONL and optional fields", { exact: true })
  const example = page.locator("main pre")
  await format.waitFor()
  assert.equal(await example.isVisible(), false)
  await format.press("Enter")
  await example.waitFor()
  await format.press("Enter")
  await snapshot("import")
  await upload("Agent results JSONL", [baseline[0], baseline[0]])
  await page.getByText(/unique case ID/).waitFor()
  await upload("Agent results JSONL", baseline)
  await byLabel("Baseline version").fill("returns-v1")
  await snapshot("baseline")
  await button("Evaluate baseline").click()
  await see("1 / 3")
  await see("2 of 2 failures")
  assert.ok(!posts.some(p => p?.includes("SECRET")))
  await snapshot("evaluate")
  await link("Diagnose selected case").click()
  await see("Same answer, different outcome")
  await see("R2 · Passed")
  const diagnosis = page.getByRole("region", { name: "Automatic diagnosis" })
  await diagnosis.getByText("Expected", { exact: true }).waitFor()
  await diagnosis.getByText("Observed", { exact: true }).waitFor()
  const answers = await diagnosis.locator("dd").allTextContents()
  assert.deepEqual(answers.slice(0, 2), ["unknown", "accepted"])
  await snapshot("diagnose")
  await button("Plan a targeted change").click()
  assert.match(await byLabel("Target").inputValue(), /Fix R1 and keep R2 passing/)
  await byLabel("Proposed change").fill("Only confirm a return with a receipt.")
  await byLabel("Set a suite goal").check()
  await byLabel("Minimum pass rate (%)").fill("60")
  await button("Save change").click()
  await link("Verify change").waitFor()
  await snapshot("improve")
  await link("Verify change").click()
  await button("Score a new version").click()
  const saving = page.waitForEvent("download")
  await button("Save inputs as JSONL").click()
  const file = await saving
  const tasks = readFileSync(await file.path(), "utf8").trim().split("\n").map(line => JSON.parse(line))
  assert.deepEqual(tasks, baseline.map(({id, prompt}) => ({id, prompt})))
  await byLabel("New version").fill("returns-v2")
  await upload("Answers file", tasks.map(t => ({...t, response: "unknown", verdict: "pass", check})))
  await button("Score answers").click()
  const region = page.getByRole("region", { name: "Verify change" })
  await region.getByText("Recorded comparison · Plan unverified", { exact: true }).waitFor()
  await see("Blocked")
  assert.match(await region.innerText(), /2 fixed · 1 regression/)
  await link("Investigate R2").waitFor()
  await snapshot("blocked")
  await link("Run workflow").click()
  await byLabel("New version").fill("returns-v3")
  await page.getByRole("combobox", {name:"Attempts"}).selectOption("3")
  await button("Review inputs").click()
  await see("Task inputs · 3")
  assert.ok(await button("Run workflow").isDisabled())
  await page.getByRole("checkbox").check()
  await button("Run workflow").click()
  await link("Compare with baseline").click()
  await region.getByText("Ready for human review", { exact: true }).waitFor()
  assert.match(await region.innerText(), /9\/9 executions/)
  assert.doesNotMatch(await region.innerText(), /Plan unverified/)
  assert.equal(readFileSync(calls, "utf8").trim().split("\n").length, 9)
  await snapshot("verify")
  await byLabel("Candidate includes this change").check()
  await page.getByRole("radio", { name: "Keep", exact: true }).click()
  await byLabel("Reason for decision").fill("The receipt check held on all three attempts.")
  await button("Save decision").click()
  await link("View history").click()
  await see("R1 · Keep")
  await page.reload()
  await see("R1 · Keep")
  await page.getByText(/9\/9 executions/).waitFor()
  await snapshot("history")
  await link("Home").click()
  await button("Agent").click()
  await see("Recent activity")
  const suggested = page.getByRole("region", { name: "Next step" }).filter({has: link("Diagnose failure")})
  if (await suggested.count()) assert.doesNotMatch(await suggested.innerText(), /returns-v1/)
  await page.locator("aside").getByRole("link", {name:"Diagnose", exact:true}).click()
  await byLabel("Working case").waitFor()
  assert.doesNotMatch(await byLabel("Working case").innerText(), /returns-v1/)
  assert.deepEqual(errors, [])
  console.log("Local baseline, diagnosis, targeted change, failed comparison and three approved workflow attempts passed.")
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
