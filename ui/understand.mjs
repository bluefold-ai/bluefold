// From ui after npm run build. The store and sample traces are real. No external program is called.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-understand-")))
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
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  const local = new Set(["platform", "projects", "tasks", "runs", "agent_preference", "agent_routing", "notification_inbox", "client_preferences", "make_project",
    "example_traces", "traces", "trace", "monitor_insights", "import_trace", "label_trace", "paper_library"])
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || (url.pathname.startsWith("/api/") && !local.has(url.pathname.slice(5)))) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const monitor = () => page.locator("aside").getByRole("link", { name: "Monitor", exact: true }).click()
  const see = text => page.getByText(text, { exact: true }).first().waitFor()
  const choose = async (label, value) => {
    await page.getByLabel(label, { exact: true }).click()
    await page.getByRole("option", { name: value, exact: true }).click()
  }
  const shot = async name => {
    for (const width of [390, 1024, 1250]) {
      await page.setViewportSize({ width, height: 820 })
      await page.waitForTimeout(120)
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name + " at " + width)
    }
    if (screens) await page.screenshot({ path: join(screens, name + ".png") })
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").waitFor()
  await button("Open sample project").click()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  await monitor()
  await see("13 / 16")
  await see("10 / 22")
  await see("11,656 total")
  await see("0 of 16 reported")
  await choose("Trace version", "1.7")
  await see("6 / 8")
  await see("971.3")
  await page.getByRole("button", { name: /^Reply after a tool error/ }).click()
  const evidence = page.getByRole("link", { name: /RF-018 · 1.7 .*Steps 4, 6/ })
  await evidence.waitFor()
  await shot("monitor")
  await evidence.click()
  await see("Step 4 of 6")
  await page.getByRole("heading", { name: "Reply after a tool error" }).waitFor()
  await shot("evidence")
  await button("Step 6").click()
  await see("Step 6 of 6")
  await button("Plan a change").click()
  assert.match(await page.getByLabel("What to change").innerText(), /Workflow/)
  await page.keyboard.press("Escape")
  await monitor()
  await evidence.waitFor()
  await see("6 / 8")
  await choose("Filter traces", "Failed tasks")
  await see("0 / 2")
  await page.getByLabel("Search traces").fill("absent")
  await see("No traces match these filters.")
  assert.equal(await page.getByText("Efficiency", { exact: true }).count(), 0)
  await button("Clear filters").click()
  await see("13 / 16")

  // Add only synthetic stream-json through the same local service used by the import form.
  await page.evaluate(async () => {
    async function call(name, args) {
      const r = await fetch("/api/" + name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args) })
      if (!r.ok) throw Error(name + " failed")
      return r.json()
    }
    const [{ folder: project }] = await call("projects", {})
    for (let i = 0; i < 5; i++) {
      const text = JSON.stringify({ type: "result", is_error: false, subtype: "success", result: "PRIVATE",
        total_cost_usd: .02, duration_ms: i ? 500 : 8000, usage: { input_tokens: i ? 400 : 4900, output_tokens: 100 } })
      const { id, revision } = await call("import_trace", { project, name: "Run " + i, version: "v1", text })
      if (i) await call("label_trace", { project, id, revision, prompt: "Task", expected: "ok", actual: "ok", use: "none" })
    }
  })
  await page.reload()
  await choose("Trace source", "Claude Code")
  await see("4 / 4")
  await see("1 unverified")
  await see("$0.025")
  await see("1,750")
  await page.getByRole("button", { name: /^High token use/ }).click()
  await see("5,000 tokens vs. a median of 500 tokens across 5 comparable records.")
  await shot("outlier")
  await page.getByRole("link", { name: /Run 0 · v1 .*5,000 tokens/ }).click()
  await see("5,000 tokens vs. a median of 500 tokens across 5 comparable records.")
  await page.getByText(/No issues found in the recorded steps/).waitFor()
  await see("Reported cost · $0.02")
  assert.ok(!await page.locator("body").innerText().then(text => text.includes("PRIVATE")))
  await monitor()
  await page.getByRole("button", { name: /^Long runtime/ }).click()
  await see("8,000 ms vs. a median of 500 ms across 5 comparable records.")
  await page.getByLabel("Search traces").fill("Run 0")
  await see("Traces · 1")
  await page.getByText(/No issues found in the recorded data/).waitFor()
  assert.equal(await page.getByRole("button", { name: /^Long runtime/ }).count(), 0)
  assert.deepEqual(errors, [])
  console.log("Filtered local checks, evidence navigation, measured costs, outliers and privacy passed.")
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
