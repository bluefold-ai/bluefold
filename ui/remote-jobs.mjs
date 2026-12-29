// File and OTLP reads go only to the isolated test backend. SSH and Zotero are mocked.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-remote-")))
const backend = spawn(join(root, ".venv/bin/loopomi"), ["open", "--no-browser", "--port", "0"], {
  cwd: home, env: { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" },
})
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", part => {
      text += part
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.once("exit", () => reject(Error("Test service exited")))
  })
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1100, height: 850 } })
  page.setDefaultTimeout(10000)
  const errors = [], ssh = [], reads = [], traces = []
  page.on("pageerror", error => errors.push(error.message))
  const machine = { name: "lab", host: "demo@gpu.invalid", cards: [], free: null, seenAt: new Date().toISOString() }
  await page.route("**/*", route => {
    const request = route.request()
    const { origin, pathname } = new URL(request.url())
    if (origin !== new URL(address).origin || /^\/api\/(lookup_paper|search_papers|add_computer|look_at_computer|start|install)$/.test(pathname)) {
      errors.push("Unexpected request to " + pathname)
      return route.abort()
    }
    if (pathname === "/api/computers") return route.fulfill({ json: [machine] })
    if (pathname === "/api/remote_jobs") {
      const args = request.postDataJSON()
      if (typeof args.text === "string" && !args.host && !args.computer) return route.continue()
      ssh.push(args)
      if (args.source === "ray-log") return route.fulfill({ json: {
        lines: 14, clipped: false, signals: [{ label: "GPU out of memory", count: 1, lastLine: 8 }], training: [],
      } })
      return route.fulfill({ json: { skipped: 0, jobs: [{ id: "example-12", status: "FAILED", canRead: true }] } })
    }
    if (pathname === "/api/zotero_library") {
      const args = request.postDataJSON()
      reads.push(args)
      return route.fulfill({ json: { omitted: 0, next: null, items: [args.collection ?
        { key: "2203.11171v4", label: "Private paper title" } : { key: "ABCD1234", label: "Selected papers" }] } })
    }
    if (["/api/preview_trace", "/api/import_trace"].includes(pathname)) traces.push(request.postDataJSON())
    return route.continue()
  })
  const main = page.getByRole("main")
  const button = name => main.getByRole("button", { name, exact: true })
  const link = name => main.getByRole("link", { name, exact: true })
  const input = name => main.getByLabel(name, { exact: true })
  const open = async (label, name, text) => input(label).setInputFiles({ name, mimeType: "text/plain", buffer: Buffer.from(text) })
  await page.goto(address + "#/computers")
  await link("Remote jobs").click()
  await input("Job format").waitFor()
  await open("Job export", "queue.txt", "42|RUNNING|12:34|01:00:00|2\n")
  await main.getByText("RUNNING", { exact: true }).waitFor()
  assert.match(await main.innerText(), /12:34 elapsed/)
  await input("Job format").selectOption("sacct")
  await open("Job export", "jobs.txt", "42|COMPLETED|00:18:23|01:00:00|2|0:0\n")
  await main.getByText("COMPLETED", { exact: true }).waitFor()
  await input("Job format").selectOption("slurm-log")
  await open("Job export", "out.txt", "steps: 12 loss: 1.5000 iter time (s): 0.250 samples/sec: 32.000\n")
  await main.getByText("DeepSpeed · Step 12").waitFor()
  await input("Job format").selectOption("ray")
  await input("Job source").selectOption({ label: "lab · demo@gpu.invalid" })
  assert.deepEqual(ssh, [])
  await button("Read over SSH").click()
  await button("Read log for example-12").click()
  await main.getByText(/GPU out of memory/).waitFor()
  assert.deepEqual(ssh, [
    { source: "ray", computer: "lab", host: "demo@gpu.invalid", approved: true },
    { source: "ray-log", computer: "lab", host: "demo@gpu.invalid", approved: true, job: "example-12" },
  ])
  await page.setViewportSize({ width: 450, height: 800 })
  assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
  await page.goto(address + "#/tools/zotero/agent")
  await button("Load collections").waitFor()
  assert.deepEqual(reads, [])
  await button("Load collections").click()
  await button("Read collection").click()
  await link("Open in Research").click()
  await input("Paper search").waitFor()
  await page.waitForFunction(() => document.querySelector('[aria-label="Paper search"]')?.value === "2203.11171v4")
  assert.deepEqual(reads, [{ start: 0, approved: true }, { collection: "ABCD1234", start: 0, approved: true }])
  assert.doesNotMatch(page.url(), /ABCD1234|Private/)
  await link("Browse Zotero").waitFor()
  await page.setViewportSize({ width: 1100, height: 850 })
  await page.goto(address + "#/import")
  const first = { traceId: "a".repeat(32), spanId: "1".repeat(16), status: { code: 1 }, name: "PRIVATE_OTHER" }
  const second = { traceId: "b".repeat(32), spanId: "2".repeat(16), status: { code: 2 }, name: "PRIVATE_SELECTED" }
  const third = { ...first, traceId: first.traceId.toUpperCase(), parentSpanId: first.spanId, spanId: "3".repeat(16) }
  await open("Runtime log", "export.json", JSON.stringify({
    resourceSpans: [{ scopeSpans: [{ spans: [first, second] }] }, { scopeSpans: [{ spans: [third] }] }],
  }))
  await input("Trace in batch").waitFor()
  assert.deepEqual(traces, [])
  assert.match(await input("Trace in batch").innerText(), /Trace 1 · 2 spans/)
  await input("Trace in batch").selectOption("1")
  await input("Case name").fill("Selected job")
  await input("Version").fill("v1")
  assert.doesNotMatch(await main.innerText(), /PRIVATE_/)
  const saved = page.waitForResponse(r => r.url().endsWith("/api/import_trace"))
  await button("Save trace").click()
  assert.equal((await saved).status(), 200)
  assert.equal(traces.length, 2)
  for (const trace of traces) assert.deepEqual(JSON.parse(trace.text).resourceSpans[0].scopeSpans[0].spans, [second])
  assert.deepEqual(errors, [])
  console.log("Remote job files, simulated SSH, Zotero handoff and selected OTLP trace import passed.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(-1800))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = once(backend, "exit")
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
