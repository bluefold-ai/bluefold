// Run after npm run build. A fresh home has no project, endpoint or provider keys.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-inference-local-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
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
  const errors = [], calls = []
  const allowed = new Set(["platform", "version", "projects", "tasks", "agent_preference", "agent_routing", "notification_inbox",
    "client_preferences", "set_client_preferences", "benchmark_example"])
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 850 } })
  await page.clock.install()
  page.setDefaultTimeout(13000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    const api = url.pathname.startsWith("/api/") && url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || (api ? !allowed.has(api) : request.method() !== "GET") ||
        request.postData()?.includes("PRIVATE_")) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    if (api) calls.push(api)
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const link = name => role("link", name)
  const button = name => role("button", name)
  const heading = name => role("heading", name).waitFor()
  const main = page.locator("main")
  const shot = async (name, width = 1250) => {
    await page.setViewportSize({ width, height: 850 })
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: !name.includes("metrics"), animations: "disabled" })
  }

  const projects = page.waitForResponse(response => response.url().endsWith("/api/projects"))
  await page.goto(address)
  assert.deepEqual(await (await projects).json(), [])
  await button("Switch workspace").click()
  await role("menuitemradio", "Inference").click()
  await heading("Inference")
  await main.getByRole("button", { name: "Inference", exact: true }).click()
  await link("Explore an inference example").click()
  await heading("Inference example")
  await heading("Baseline at concurrency 2")
  await button("Try concurrency 3").waitFor()
  assert.equal(await button("Verify recommendation").count(), 0)
  await shot("example")
  const dialog = page.getByRole("dialog")

  // Advance reading time only. Each step waits for the real offline API results.
  await button("Watch investigation").click()
  const investigation = role("region", "Inference investigation")
  const activeStep = investigation.locator('[aria-current="step"]')
  const advance = async (step, title) => {
    await page.clock.fastForward(6000)
    await heading(title)
    assert.equal(await activeStep.innerText(), step)
  }
  await heading("Throughput by concurrency")
  await button("Pause").click()
  await page.clock.fastForward(6000)
  assert.equal(await activeStep.innerText(), "Compare serving speeds")
  await investigation.getByText("INT4 serves 24.32 requests/s at load 4.").waitFor()
  await investigation.getByText("7/8 correct on INT4 vs. 8/8 on BF16").waitFor()
  await button("Resume").click()
  await advance("Check answer changes", "RF-001 · Answer regression")
  assert.deepEqual(await investigation.locator("code").allTextContents(), ["settled", "settled", "pending"])
  await advance("Trace slow requests", "BF16 · Request timing")
  await investigation.getByText(/RF-004 and RF-006 finish late/).waitFor()
  await investigation.getByText("First token · 246 ms and 244 ms").waitFor()
  await advance("Test an intermediate load", "Test concurrency 3")
  await investigation.getByRole("row", { name: /4 255 ms 6\/8 11\.86/ }).waitFor()
  await advance("Verify the result", "BF16 · Concurrency 3")
  await investigation.getByText("14.29 correct answers/s within 250 ms").waitFor()
  await investigation.getByText("8/8 correct · P95 189 ms · 0 regressions").waitFor()
  await button("Replay").waitFor()
  await button("Back to results").click()
  await heading("Baseline at concurrency 2")

  // Keep agent discovery in the browser. The test backend never sees a provider or an analysis request.
  const discovery = new URL("/api/agents", address).href
  await page.route(discovery, route => route.fulfill({ json: [] }))
  allowed.add("benchmark_advisor_preview")
  await button("Ask my agent").click()
  await heading("Review this sweep")
  const evidence = role("table", "Sweep evidence")
  await evidence.getByRole("row", { name: /Baseline · 4 8 \/ 8 2 0 255 ms 15\.81 11\.86/ }).waitFor()
  await evidence.getByRole("row", { name: /Candidate · 4 7 \/ 8 0 1 166 ms 24\.32/ }).waitFor()
  await dialog.getByText("Exact message").click()
  assert.doesNotMatch(await dialog.locator("pre").innerText(), /RF-001|settled|pending|Receipt 8B|INT4|BF16/)
  assert.equal(await button("Analyze sweep").isDisabled(), true)
  await button("Close").click()
  await dialog.waitFor({ state: "hidden" })
  allowed.delete("benchmark_advisor_preview")
  await page.unroute(discovery)
  assert.equal(calls.filter(name => name === "benchmark_advisor_preview").length, 1)

  await button("Explore metrics").click()
  await dialog.getByText("Baseline · 8/8 measured", {exact:true}).waitFor()
  await dialog.getByText("165 ms", {exact:true}).first().waitFor()
  assert.equal(await button("Time per output token").count(),0)
  await shot("metrics")
  await button("Input tokens").click()
  await dialog.getByText("Input tokens · tokens per request", {exact:true}).waitFor()
  await page.keyboard.press("Escape")
  await button("Inspect Baseline at concurrency 4").click()
  await heading("Concurrency 4 · Paired results")
  await role("radio", "Goodput").click()
  await role("region", "Load curve").getByText("Baseline · 11.86 / s", { exact: true }).waitFor()
  await main.getByText(/2 correct but late/).waitFor()
  await button("Case 1 · RF-001 · Regression").click()
  await heading("Candidate · failed")
  await main.getByText("pending", { exact: true }).waitFor()
  assert.equal(await main.getByText("settled", { exact: true }).count(), 2)
  await shot("regression")
  await button("Try concurrency 3").click()
  await heading("Baseline at concurrency 3")
  await heading("Concurrency 3 · Paired results")
  await role("region", "Load curve").getByText("Baseline · 14.29 / s", { exact: true }).waitFor()
  await shot("refined")
  await button("Adjust limits").click()
  await role("combobox", "Optimization goal").click()
  await role("option", "Highest goodput").click()
  await role("spinbutton", "Maximum P95 (ms)").fill("100")
  await button("Recalculate").click()
  await heading("No recommendation")
  await button("Restore original").click()
  await heading("Baseline at concurrency 2")
  await button("Try concurrency 3").waitFor()
  await shot("example-narrow", 390)
  await page.setViewportSize({ width: 1250, height: 850 })
  await link("Back to inference").click()
  await heading("Inference")
  await link("Analyze vLLM report").click()
  const exampleCalls = calls.filter(name => name === "benchmark_example").length
  assert.ok(exampleCalls >= 4)
  const report = {
    ...JSON.parse(readFileSync(join(root, "examples/inference/vllm-simulated.json"), "utf8")),
    errors: ["", "", "PRIVATE_provider_error", ""],
    prompts: ["PRIVATE_prompt", "", "", ""], generated_texts: ["PRIVATE_generation", "", "", ""],
  }
  await page.getByLabel("vLLM report JSON", { exact: true }).setInputFiles({
    name: "offline.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(report))
  })
  await heading("Request timings")
  assert.doesNotMatch(await main.textContent(), /PRIVATE_/)
  await button("View flow").click()
  await role("group", "Inference pipeline").waitFor()
  await main.getByText("Request #2", { exact: true }).waitFor()
  await role("combobox", "Completed request").click()
  await page.getByRole("option", { name: /Request #4 / }).click()
  await main.getByText("Request #4", { exact: true }).waitFor()
  await button("Hide flow").click()
  await role("spinbutton", "Total time limit (ms)").fill("400")
  await main.getByText("2 of 4 requests met all selected limits · 1 confirmed/s").waitFor()
  await role("spinbutton", "Time per output token limit (ms)").fill("70")
  await main.getByText("1 of 4 requests met all selected limits · 0.5 confirmed/s").waitFor()
  await main.getByText("1 over limit · 1 missing timing · 1 failed").waitFor()
  await role("radio", "TTFT").click()
  await main.getByText(/Request 4 · 350 ms first token/).waitFor()
  await main.getByText("Server queue P95 280 ms · 2/3 measured").waitFor()
  await role("radio", "Client queue").click()
  await main.getByText(/Request 2 · 200 ms load generator queue/).waitFor()
  await role("radio", "Server queue").click()
  await main.getByText(/Request 4 · 280 ms server queue/).waitFor()
  await shot("vllm")
  await shot("vllm-narrow", 390)
  await button("Explore metrics").click()
  await button("Time per output token").click()
  await dialog.getByText("Report · 2/4 measured", {exact:true}).waitFor()
  await dialog.getByText("100 ms", {exact:true}).first().waitFor()
  assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
  await shot("metrics-narrow", 390)
  await page.keyboard.press("Escape")
  await page.getByLabel("vLLM report JSON", { exact: true }).setInputFiles({
    name: "invalid.json", mimeType: "application/json", buffer: Buffer.from("PRIVATE_invalid")
  })
  await main.getByText(/Choose a single JSON result/).waitFor()
  assert.doesNotMatch(await main.textContent(), /Request timings|confirmed\/s|PRIVATE_/)
  await link("Back to inference").click()
  await link("Explore inference flow").click()
  await heading("Inference flow")
  await (await import("./inference-flow-check.mjs")).checkFlow({ page, main, button, role, shot, report })
  assert.equal(calls.filter(name => name === "benchmark_example").length, exampleCalls)
  assert.ok(!existsSync(join(env.BLUEFOLD_HOME, "projects.json")))
  assert.deepEqual(errors, [])
  console.log("Offline inference passed. Checked investigation playback, agent preview, goodput, a regression, a refined load, limits and local vLLM timings.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1400))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
