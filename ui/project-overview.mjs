// End-to-end import with an isolated project and a local stand-in for a vLLM endpoint.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { createServer } from "node:http"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "yoomi-import-")))
const screens = process.argv[2]
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const source = join(place, "Atlas")
const calls = []
const service = createServer((req, res) => {
  calls.push([req.url, req.headers.authorization])
  if (req.url === "/metrics") res.end('vllm:num_requests_waiting{model_name="PRIVATE"} 3\n')
  else { res.writeHead(404); res.end() }
})
let backend, browser, page
try {
  if (screens) mkdirSync(screens, { recursive: true })
  mkdirSync(source)
  mkdirSync(env.BLUEFOLD_HOME)
  const responder = join(place, "reviewer.py")
  writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({
    overview_test: { name: "Local reviewer", command: [join(root, ".venv/bin/python"), "-I", responder] },
  }))
  writeFileSync(responder, [
    "import sys, json", "message = sys.stdin.read()",
    'assert "vLLM" in message and "PRIVATE" not in message and "serve.sh" not in message',
    'print(json.dumps(dict(observation="Tensor parallel size is two.", experiment="Replay the same requests.", verification="Compare queue delay.")))',
  ].join("\n"))
  const reviews = []
  writeFileSync(join(source, "assistant.py"), 'from langgraph.graph import StateGraph\nimport tools\nif __name__ == "__main__":\n    raise RuntimeError("PRIVATE")\n')
  writeFileSync(join(source, "tools.py"), "import torch\n")
  writeFileSync(join(source, "serve.sh"), "vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2 --dtype bfloat16 --api-key PRIVATE")
  writeFileSync(join(source, "train.yaml"), "stage: dpo\nmodel_name_or_path: Qwen/Qwen3-8B\nfinetuning_type: lora\nlora_rank: 8\n")
  writeFileSync(join(source, ".env"), "KEY=PRIVATE")
  const files = readdirSync(source)
  await new Promise(resolve => service.listen(0, "127.0.0.1", resolve))
  backend = spawn(join(root, ".venv/bin/python"), ["-I", "-u", "-c",
    "from bluefold import server; from pathlib import Path; import sys; server.WEB=Path(sys.argv[1]); server.serve(port=0,browser=False)",
    process.env.YOOMI_TEST_WINDOW || join(root, "bluefold/web")], { cwd: place, env })
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.stderr.on("data", chunk => process.stderr.write(chunk))
    backend.on("error", reject)
    backend.on("exit", () => reject(Error("Backend exited")))
  })
  const errors = []
  const desktop = { width: 1360, height: 930 }
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: desktop })
  page.setDefaultTimeout(9000)
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => { if (r.status() >= 400) errors.push(new URL(r.url()).pathname) })
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || /\/(run_agent_capture|start_inference_live)$/.test(url.pathname)) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    if (url.pathname === "/api/agents") return route.fulfill({ json: [
      { name: "Local reviewer", id: "overview_test", installed: true, signedIn: true, kind: "program", models: null },
    ] })
    if (url.pathname === "/api/agent_preference") return route.fulfill({ json: { agent: "overview_test", model: null, effort: null } })
    if (url.pathname === "/api/agent_choices") return route.fulfill({ json: null })
    if (url.pathname === "/api/review_project") reviews.push(route.request().postDataJSON())
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const shot = async name => {
    await page.evaluate(() => document.fonts.ready)
    assert.doesNotMatch(await page.locator("body").innerText(), /PRIVATE/)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled", fullPage: true })
    await page.setViewportSize({ width: 390, height: 810 })
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name + " should fit narrow windows")
    await page.setViewportSize(desktop)
  }
  await page.addInitScript(path => { window.bluefoldChooseAgentFolder = async () => path }, source)
  await page.goto(address + "#/home/agent")
  await link("Import project").click()
  await button("Choose folder").waitFor()
  await shot("import")
  await page.getByRole("button", { name: /GitHub repository/ }).click()
  await page.getByLabel("Repository URL or owner/repo").fill("example/repo")
  await button("Review import").click()
  await page.getByText("https://codeload.github.com/example/repo/zip/HEAD", { exact: true }).waitFor()
  await button("Cancel").click()
  await page.getByRole("button", { name: /Local folder/ }).click()
  await button("Choose folder").click()
  const map = page.getByRole("region", { name: "Project architecture" })
  await map.getByRole("button", { name: "vLLM", exact: true }).click()
  const panel = page.getByRole("region", { name: "Component details" })
  assert.match(await panel.innerText(), /Tensor parallel\s*2/)
  assert.match(await panel.innerText(), /serve.sh/)
  await shot("architecture")
  await button("Zoom in").click()
  await button("Fit to view").click()
  await button("Review summary").click()
  const preview = await page.locator("main pre").innerText()
  assert.match(preview, /vLLM/)
  assert.doesNotMatch(preview, /Atlas|PRIVATE|serve\.sh|assistant\.py/)
  const request = button("Ask for an experiment")
  assert.ok(await request.isDisabled() && reviews.length === 0)
  await page.getByRole("checkbox", { name: /Send this summary to Local reviewer/ }).check()
  await request.click()
  await page.getByText("Compare queue delay.", { exact: true }).waitFor()
  assert.equal(reviews.length, 1)
  assert.equal(reviews[0].preview, preview)
  assert.equal(reviews[0].approved, true)
  await button("Open in Code").click()
  await button("Attach").waitFor()
  assert.ok(!page.url().includes("serve.sh"))
  await link("Project overview").click()
  const log = page.waitForResponse(r => r.url().endsWith("/api/training_log"))
  await button("Inspect training").click()
  const recipe = await log
  assert.equal(recipe.request().postDataJSON().path, join(source, "train.yaml"))
  assert.ok(!page.url().includes("train.yaml"))
  await link("Project overview").click()
  await button("Connect an agent").click()
  assert.equal(await page.getByLabel("Source folder or Python script").inputValue(), source)
  assert.ok(!page.url().includes("Atlas"))
  await link("Project overview").click()
  await map.waitFor()
  assert.deepEqual(readdirSync(source), files)
  writeFileSync(join(source, "worker.py"), "import ray\n")
  await button("Rescan").click()
  await map.getByRole("button", { name: "Ray", exact: true }).waitFor()
  await page.reload()
  await map.getByRole("button", { name: "Ray", exact: true }).waitFor()
  await link("Import project").click()
  await page.getByRole("button", { name: /Running service/ }).click()
  await page.getByLabel("Port", { exact: true }).fill(String(service.address().port))
  await button("Review import").click()
  await button("Approve and analyze").waitFor()
  assert.deepEqual(calls, [])
  await button("Approve and analyze").click()
  await map.getByRole("button", { name: "vLLM", exact: true }).waitFor()
  assert.match(await panel.innerText(), /Queued requests\s*3/)
  assert.ok(calls.every(([, auth]) => auth === undefined))
  assert.equal(calls.filter(([url]) => url === "/metrics").length, 1)
  await shot("service")
  await button("Live monitor").click()
  assert.equal(await page.getByLabel("Server port", { exact: true }).inputValue(), String(service.address().port))
  await link("Project overview").click()
  await map.waitFor()
  assert.equal(calls.filter(([url]) => url === "/metrics").length, 1)
  assert.deepEqual(errors, [])
  console.log("Project import, architecture, evidence, refresh, agent preview and service handoffs passed.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1000))
  throw error
} finally {
  await browser?.close()
  backend?.kill()
  service.close()
  rmSync(place, { force: true, recursive: true })
}
