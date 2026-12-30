// From ui after npm run build. Use a temporary home and synthetic native session files. No external program is called.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync, appendFileSync, utimesSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-connect-")))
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
  const errors = [], calls = []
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
    if (url.pathname.startsWith("/api/")) {
      calls.push(url.pathname.slice(5))
      assert.ok(!route.request().postData()?.includes("sensitive"))
    }
    return route.continue()
  })
  const replies = []
  page.on("response", response => {
    if (response.url().includes("/api/")) replies.push(response.text().catch(() => ""))
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true })
  }
  const codex = join(place, ".codex/sessions/2026/12/01")
  const claude = join(place, ".claude/projects/-sensitive-kestrel")
  const roll = i => join(codex, "rollout-test-" + i + ".jsonl")
  const write = (file, rows, minute) => {
    writeFileSync(file, rows.map(row => JSON.stringify(row) + "\n").join(""))
    const when = new Date(Date.UTC(2026, 11, 1, 11, minute))
    utimesSync(file, when, when)
  }
  const event = (type, extra = {}) => ({ type: "event_msg", payload: { type, ...extra } })
  mkdirSync(codex, { recursive: true })
  for (const i of [1, 2, 3, 4]) {
    write(roll(i), [
      { type: "session_meta", payload: { id: "sensitive-original", cwd: "/sensitive/" + (i === 1 ? "swift" : "kestrel") } },
      event("task_started"),
      { type: "response_item", payload: { type: "function_call", name: "exec_command", arguments: "sensitive command", call_id: "sensitive-1" } },
      event("exec_command_end", { call_id: "sensitive-1", exit_code: 1 }),
      { type: "response_item", payload: { type: "function_call", name: "exec_command", arguments: "sensitive retry", call_id: "sensitive-2" } },
      event("exec_command_end", { call_id: "sensitive-2", exit_code: 0 }),
      event("token_count", { info: { total_token_usage: { input_tokens: 3250, output_tokens: 492 } } }),
      event("task_complete", { duration_ms: 12540, last_agent_message: "sensitive reply" })
    ], i * 10)
  }
  const connect = () => page.getByRole("link", { name: /^Connect an agent/ }).click()
  const check = page.getByRole("checkbox")
  const active = () => page.getByRole("dialog", { name: "Session preview" })
  const fit = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await page.goto(address + "#/home/agent/shortcuts")
  await connect()
  await button("Find sessions").waitFor()
  assert.ok(!calls.includes("discover_sessions"))
  await shot("connect")
  await button("Find sessions").click()
  await button("Select recent").waitFor()
  assert.ok(!calls.includes("preview_session") && !calls.includes("import_sessions"))
  assert.equal(await check.count(), 3)
  await button("Preview").first().click()
  await active().getByText("1 error", { exact: true }).waitFor()
  await page.waitForTimeout(240)
  await shot("preview")
  await page.setViewportSize({ width: 390, height: 780 })
  assert.ok(await active().evaluate(el => el.scrollWidth <= el.clientWidth))
  await shot("narrow-preview")
  await page.keyboard.press("Escape")
  await active().waitFor({ state: "hidden" })
  assert.equal(await page.getByRole("checkbox", { checked: true }).count(), 0)
  await button("Preview").first().click()
  await button("Select session").click()
  await page.setViewportSize({ width: 1250, height: 820 })
  assert.ok(await check.first().isChecked())
  await page.getByLabel("New project name").fill("Kestrel")
  await page.getByLabel("Case name").fill("Fix the build")
  await shot("selection")
  await page.setViewportSize({ width: 390, height: 780 })
  await fit()
  await shot("narrow")
  await page.setViewportSize({ width: 1250, height: 820 })
  appendFileSync(roll(4), JSON.stringify(event("task_started")) + "\n")
  await button("Import 1 session").click()
  await page.getByText(/A selected session changed/).waitFor()
  await button("Refresh").click()
  await check.first().waitFor()
  await page.getByRole("button", { name: /swift 1/ }).click()
  assert.equal(await check.count(), 1)
  await page.getByRole("button", { name: /kestrel 3/ }).click()
  await button("Select recent").click()
  await page.getByLabel("New project name").fill("Kestrel")
  await button("Import 3 sessions").click()
  await page.getByRole("heading", { name: "Traces · 3" }).waitFor()
  await page.getByText("3 unverified").waitFor()
  await shot("monitor")
  await connect()
  await button("Find sessions").click()
  await link("View trace").first().waitFor()
  assert.equal(await link("View trace").count(), 3)
  await page.getByRole("radio", { name: "Claude Code", exact: true }).click()
  await button("Find sessions").click()
  await page.getByText("No sessions found.").waitFor()
  mkdirSync(claude, { recursive: true })
  write(join(claude, "135a01f7-60cd-4089-856f-34e3677e64d4.jsonl"), [
    { type: "user", sessionId: "sensitive-c", cwd: "/sensitive/kestrel", message: { role: "user", content: "sensitive question" } },
    { type: "assistant", sessionId: "sensitive-c", cwd: "/sensitive/kestrel", message: { role: "assistant", content: "sensitive answer", stop_reason: "end_turn" } }
  ], 25)
  await button("Refresh").click()
  await check.check()
  await page.getByLabel("Case name").fill("Retry checkout")
  await page.getByLabel("Version", { exact: true }).fill("v2")
  await button("Import 1 session").click()
  await page.getByRole("heading", { name: "Retry checkout" }).waitFor()
  await page.getByText("Unverified", { exact: true }).first().waitFor()
  await shot("trace")
  assert.equal(calls.filter(c => c === "import_sessions").length, 3)
  const choose = async (label, name) => {
    await page.getByRole("combobox", { name: label, exact: true }).click()
    await page.getByRole("option", { name, exact: true }).click()
  }
  await button("Label task").click()
  await page.getByLabel("Task input", { exact: true }).fill("Was checkout retried?")
  await page.getByLabel("Expected answer", { exact: true }).fill("yes")
  await page.getByLabel("Observed answer", { exact: true }).fill("no")
  await choose("Save to", "Regression")
  await button("Save labels").click()
  await button("Edit labels").waitFor()
  write(roll(5), [
    { type: "session_meta", payload: { id: "sensitive-new", cwd: "/sensitive/kestrel" } },
    event("task_started"), event("task_complete", { last_agent_message: "sensitive response" })
  ], 50)
  await link("Monitor").last().click()
  await connect()
  await button("Find sessions").click()
  await check.check()
  await choose("Baseline case", "Retry checkout · v2")
  await page.getByText("Was checkout retried?", { exact: true }).waitFor()
  const answer = page.getByLabel("Observed answer for this run")
  assert.equal(await answer.inputValue(), "")
  await answer.fill("yes")
  const candidate = page.getByLabel("Candidate version", { exact: true })
  await candidate.fill("v2")
  const submit = button("Import and compare")
  assert.ok(await submit.isDisabled())
  await candidate.fill("v3")
  assert.ok(await submit.isDisabled())
  await page.getByRole("checkbox", { name: /same input/ }).check()
  await page.setViewportSize({ width: 390, height: 780 })
  await fit()
  await shot("link")
  await page.setViewportSize({ width: 1250, height: 820 })
  await submit.click()
  const verify = page.getByRole("region", { name: "Verify change" })
  await verify.getByText("v2 · Fail").waitFor()
  await verify.getByText("v3 · Pass").waitFor()
  await verify.getByText("Fixed", { exact: true }).waitFor()
  assert.equal(calls.filter(c => c === "import_sessions").length, 4)
  await link("Monitor").last().click()
  await connect()
  await button("Find sessions").click()
  await link("View trace").last().click()
  await button("Link to baseline").click()
  await choose("Baseline case", "Retry checkout · v2")
  await candidate.fill("v4")
  await answer.fill("no")
  await page.getByRole("checkbox", { name: /same input/ }).check()
  await button("Link and compare").click()
  await verify.getByText("v2 · Fail").waitFor()
  await verify.getByText("v4 · Fail").waitFor()
  await verify.getByText("Unchanged", { exact: true }).waitFor()
  assert.equal(calls.filter(c => c === "link_trace").length, 1)
  assert.ok(!calls.some(c => /review_trace|diagnose_traces|set_agent_preference/.test(c)))
  for (const body of await Promise.all(replies)) assert.ok(!body.includes("sensitive"))
  assert.deepEqual(errors, [])
  console.log("Connect passed. Preview, stale selection, batch import, explicit Claude Code to Codex comparison, privacy and narrow layout.")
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
