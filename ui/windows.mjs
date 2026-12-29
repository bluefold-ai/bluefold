// Run from ui/ with the dependencies of clicks.mjs: node windows.mjs
// A real isolated server and local files. Only the platform reply is simulated, so both layouts can be checked on one host.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-ui-")))
const root = fileURLToPath(new URL("../", import.meta.url))
const cli = join(root, ".venv", process.platform === "win32" ? "Scripts/loopomi.exe" : "bin/loopomi")
const env = { ...process.env, HOME: place, USERPROFILE: place, BLUEFOLD_HOME: join(place, ".bluefold"), HF_HOME: join(place, ".hf") }
const server = spawn(cli, ["open", "--no-browser", "--port", "0"], { cwd: place, env })
let browser
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    server.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    server.on("error", reject)
    server.on("exit", () => reject(new Error("The test server could not open")))
  })
  browser = await chromium.launch()
  const page = await browser.newPage({ userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BluefoldDesktop/0.3.0" })
  const errors = []
  let platform = "windows"
  page.setDefaultTimeout(10_000)
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", response => { if (response.status() >= 400) errors.push(new URL(response.url()).pathname) })
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) return route.abort()
    if (url.pathname === "/api/platform") return route.fulfill({ json: platform })
    if (platform === "windows" && /^\/api\/(tasks|improvements|agents|models|install|download|begin|computers)$/.test(url.pathname)) errors.push(url.pathname)
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const nav = name => page.locator("aside").getByRole("link", { name })
  const heading = name => page.getByRole("heading", { name, level: 1, exact: true }).waitFor()
  await page.goto(address)
  await heading("Loopomi for Windows")
  await page.getByText(/Restart with WSL 2/).waitFor()
  await page.keyboard.press("Control+Comma")
  const settings = page.getByRole("dialog", { name: "Settings" })
  await settings.getByRole("tab", { name: "Agents" }).click()
  await settings.getByText("Loopomi → Restart with WSL 2").waitFor()
  assert.equal(await settings.getByLabel("Default agent").count(), 0)
  await settings.getByRole("tab", { name: "Workflows" }).click()
  assert.equal(await settings.getByLabel("Workflow attempts").count(), 0)
  assert.equal(await settings.getByLabel("Training method").count(), 0)
  await page.keyboard.press("Escape")
  await settings.waitFor({ state: "detached" })
  await nav("Improve").waitFor()
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Post-training", exact: true }).click()
  assert.equal(await nav("Plan runs").count(), 0)
  await nav("Research").click()
  await heading("Research")
  await page.getByText(/Use WSL 2 for agent reviews/).waitFor()
  assert.equal(await button("Use agent").count(), 0)
  await page.getByRole("tab", { name: "Library · 0" }).click()
  await page.getByText("Nothing saved").waitFor()
  await page.keyboard.press("Control+Backslash")
  await page.waitForSelector("aside[data-collapsed]")
  await page.keyboard.press("Control+1")
  await heading("Agent monitor")
  await page.keyboard.press("Control+2")
  await heading("Loopomi for Windows")
  await page.keyboard.press("Control+Backslash")
  await page.waitForSelector("aside:not([data-collapsed])")
  await nav("Runs").waitFor()
  await nav("Compare").click()
  await button("New project").click()
  await page.getByLabel("Name", { exact: true }).fill("Scores")
  await button("Create").click()
  await heading("Compare")
  for (const [side, correct] of [["Before", 0], ["After", 1]]) {
    const rows = Array.from({ length: 40 }, (_, id) => JSON.stringify({ id, correct }))
    await page.getByLabel(side + " results", { exact: true }).setInputFiles({ name: side + ".jsonl", mimeType: "application/json", buffer: Buffer.from(rows.join("\n")) })
  }
  await button("Compare").click()
  await page.getByText("Better", { exact: true }).first().waitFor()
  await nav("Prepare data").click()
  await button("Combine files").click()
  await page.getByLabel("Source paths").fill(join(root, "bluefold/engine/samples/train.jsonl"))
  await button("Inspect files").click()
  await button("Preview cleanup").waitFor()
  assert.equal(await button("Ask my agent").count(), 0)
  await page.keyboard.press("Escape")
  await page.getByRole("dialog").waitFor({state:"hidden"})
  const method = page.getByRole("radiogroup", { name: "Training method", exact: true })
  await method.getByRole("radio", { name: "Auto-detect", checked: true }).waitFor()
  await method.getByRole("radio", { name: "DPO", exact: true }).click()
  await method.getByRole("radio", { name: "DPO", checked: true }).waitFor()
  await method.getByRole("radio", { name: "SFT", exact: true }).click()
  await page.getByLabel("File with examples", { exact: true }).setInputFiles(join(root, "bluefold/engine/samples/train.jsonl"))
  await button("Copy training path").waitFor()
  assert.equal(await button("Start training").count(), 0)
  await button("Resources").click()
  await nav("Tools").click()
  await page.getByRole("heading", { name: "TRL", exact: true }).waitFor()
  assert.equal(await page.getByRole("button", { name: /^Install|^Remove/ }).count(), 0)
  await nav("Watch").click()
  const log = join(place, "metrics.jsonl")
  writeFileSync(log, '{"step":1,"loss":3}\n{"step":2,"loss":0.5}\n')
  await page.getByLabel("Folder or file with logs").fill(log)
  await button("Open").click()
  await button("Keep as a run").click()
  await heading("run-0001")
  await page.getByRole("region", { name: "Loss" }).waitFor()
  await nav("Runs").click()
  await heading("Runs")
  assert.equal(await page.getByRole("link", { name: "New run" }).count(), 0)
  await page.goto(new URL("/#/agents", address).href)
  await heading("Runs")
  assert.equal(await nav("Agents").count(), 0)
  platform = "linux"
  await page.goto(new URL("/#/runs", address).href)
  await page.reload()
  await nav("Plan runs").waitFor()
  await page.getByRole("link", { name: "New run" }).waitFor()
  assert.deepEqual(errors, [])
  console.log("Windows projects, comparisons, tools, logs and Linux training navigation passed")
} finally {
  await browser?.close()
  if (server.exitCode === null && server.pid) {
    const exit = new Promise(resolve => server.once("exit", resolve))
    server.kill("SIGINT")
    await exit
  }
  rmSync(place, { recursive: true, force: true })
}
