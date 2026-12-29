// Check the real connection form, preference and test request against a private loopback fixture.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdtempSync, readFileSync, rmSync } from "node:fs"
import { createServer } from "node:http"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = mkdtempSync(join(tmpdir(), "bluefold-gpu-"))
const calls = []
const endpoint = createServer(async (request, reply) => {
  let text = ""
  for await (const part of request) text += part
  calls.push([request.url, request.headers.authorization, JSON.parse(text).model])
  reply.end(JSON.stringify({ choices: [{ message: { content: '{"ready":true}' } }] }))
})
await new Promise(resolve => endpoint.listen(0, "127.0.0.1", resolve))
const env = { HOME: home, BLUEFOLD_HOME: home, PATH: "/usr/bin:/bin", LOOPOMI_GPU_KEY: "test-only" }
const server = spawn(join(root, ".venv/bin/python"), ["-c", `
from bluefold import agents, server
agents.builtins_and_custom = lambda: {agents.FIXED: {"name": "Fixed plan", "maker": "Loopomi"}}
server.serve(None, 0, False)
`], { env, cwd: home })
let browser
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    server.stdout.on("data", chunk => {
      text += chunk
      const match = text.match(/open at (http:\S+)/)
      if (match) resolve(match[1])
    })
    server.on("error", reject)
    server.once("exit", () => reject(Error("Could not start Loopomi")))
  })
  browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1280, height: 850 } })
  page.setDefaultTimeout(8000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.goto(address)
  await page.locator("aside").getByRole("button", { name: "Resources" }).click()
  await page.locator("aside").getByRole("link", { name: "Agents", exact: true }).click()
  const gpu = page.getByRole("region", { name: "Remote GPU" })
  const button = name => gpu.getByRole("button", { name, exact: true })
  const fill = (name, text) => gpu.getByLabel(name, { exact: true }).fill(text)
  await button("Add model server").click()
  await fill("Server name", "Research cluster")
  await fill("Base URL", `http://127.0.0.1:${endpoint.address().port}/v1`)
  await fill("Model ID", "lab/model")
  await fill("Key environment variable", "LOOPOMI_GPU_KEY")
  for (const width of [390, 1280]) {
    await page.setViewportSize({ width, height: 850 })
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0)
    if (process.argv[2]) await page.screenshot({ path: join(process.argv[2], `gpu-${width}.png`) })
  }
  await button("Save server").click()
  await gpu.getByText("Research cluster", { exact: true }).waitFor()
  assert.deepEqual(calls, [])
  assert.ok(!readFileSync(join(home, "model-servers.json"), "utf8").includes(env.LOOPOMI_GPU_KEY))
  await button("Test it").click()
  await gpu.getByText(/Server answered/).waitFor()
  assert.deepEqual(calls, [["/v1/chat/completions", "Bearer test-only", "lab/model"]])
  const changeSelection = async name => {
    const saved = page.waitForResponse(response => response.url().endsWith("/api/set_agent_preference"))
    await button(name).click()
    assert.ok((await saved).ok())
  }
  await changeSelection("Select")
  await button("Deselect").waitFor()
  assert.ok(await button("Forget Research cluster").isDisabled())
  await page.waitForFunction(() => document.body.innerText.includes("Selected"))
  await page.reload()
  await changeSelection("Deselect")
  const confirm = page.getByRole("alertdialog", { name: "Forget Research cluster?" })
  await button("Forget Research cluster").click()
  await confirm.getByRole("button", { name: "Cancel" }).click()
  await button("Forget Research cluster").click()
  await confirm.getByRole("button", { name: "Forget", exact: true }).click()
  await gpu.getByText("Research cluster", { exact: true }).waitFor({ state: "detached" })
  assert.equal(calls.length, 1)
  assert.deepEqual(errors, [])
  console.log("Remote GPU setup, test, persistence and removal passed")
} finally {
  await browser?.close()
  endpoint.close()
  if (server.exitCode === null && server.pid) {
    const exit = new Promise(resolve => server.once("exit", resolve))
    server.kill("SIGINT")
    await exit
  }
  rmSync(home, { recursive: true, force: true })
}
