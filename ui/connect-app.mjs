// After npm run build. Set BLUEFOLD_TEST_ENV to a local LangGraph venv to also test the workflow view.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-app-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const graph = process.env.BLUEFOLD_TEST_ENV
const src = join(place, "receipt")
mkdirSync(src)
symlinkSync(graph || join(root, ".venv"), join(src, ".venv"))
const script = join(src, "main.py")
if (graph) copyFileSync(join(root, "examples/agent-eval/trace_agent.py"), script)
else writeFileSync(script, 'import time\nprint("TEST-01")\ntime.sleep(1.5)\n')
const original = readFileSync(script, "utf8")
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
  page = await browser.newPage({ viewport: { width: 1250, height: 900 } })
  page.setDefaultTimeout(13000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || url.pathname === "/api/suggest_setup") {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    if (url.pathname.startsWith("/api/")) calls.push(url.pathname.slice(5))
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const mode = name => page.getByRole("radio", { name, exact: true })
  const heading = name => page.getByRole("heading", { name, exact: true })
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true })
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await page.getByRole("link", { name: /^Connect an agent/ }).click()
  const connect = page.url()
  await page.getByLabel("Source folder or Python script").fill(src)
  await button("Detect").click()
  await heading("Review one test run").waitFor()
  assert.ok(!calls.includes("run_agent_capture"))
  if (graph) {
    await page.getByText("LangGraph / LangChain", { exact: true }).first().waitFor()
    await page.getByRole("checkbox", { name: /Download missing/ }).uncheck()
    await page.getByRole("checkbox", { name: /Show matching/ }).check()
  }
  await button("Run and capture").click()
  await heading("Capturing a test run").waitFor()
  await mode("Calls").waitFor()
  await heading(graph ? "Run captured" : "Limited capture").waitFor()
  assert.equal(readFileSync(script, "utf8"), original)
  assert.ok(!(await page.locator("body").innerText()).includes("TEST-01"))
  await shot("calls")
  if (graph) {
    await page.getByText(/Name match · line/).first().waitFor()
    await page.getByText("find_receipt", { exact: true }).first().waitFor()
    await page.getByText(/2 tool calls/).first().waitFor()
    await button("Retried at #5").click()
    await button("Retry of #4").click()
    await mode("Workflow").click()
    await page.getByText("Not observed").first().waitFor()
    await shot("workflow")
  }
  await mode("Timing").click()
  await shot("timing")
  await page.setViewportSize({ width: 390, height: 810 })
  await mode("Calls").click()
  await shot("mobile")
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await page.setViewportSize({ width: 1250, height: 900 })
  if (!graph) {
    await button("Review next run").click()
    await heading("Review one test run").waitFor()
    assert.equal(calls.filter(n => n === "run_agent_capture").length, 1)
    await page.reload()
  }
  await button("Inspect saved run").click()
  await button("Label task").waitFor()
  if (graph) await mode("Workflow").click()
  assert.ok(!(await page.locator("body").innerText()).includes("find_receipt"))
  await shot("saved")
  await page.goto(connect)
  await button("New connection").click()
  await mode("Receive traces").click()
  const response = page.waitForResponse(r => r.url().endsWith("/api/receive_agent_traces"))
  await button("Start receiver").click()
  const {url, key} = await (await response).json()
  await heading("Waiting for a trace").waitFor()
  assert.ok((await page.locator("body").innerText()).includes(url))
  const result = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
    body: readFileSync(join(root, "tests/files/trace-otlp.json")) })
  assert.equal(result.status, 200)
  await heading("Receiving completed spans").waitFor()
  await button("Finish and save").click()
  await heading("Run captured").waitFor()
  assert.ok(!(await page.locator("body").innerText()).includes(key))
  assert.equal(await mode("Workflow").count(), 0)
  assert.equal(calls.filter(n => n === "run_agent_capture").length, 1)
  assert.deepEqual(errors, [])
  console.log("App connection passed. Launch, live updates, saved trace, mobile layout and OTLP receiver.", graph ? "LangGraph" : "Process")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).replace(/Bearer%20\S+/g, "[key]").slice(-1450))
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
