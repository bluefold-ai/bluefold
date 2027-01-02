// From ui/ after npm run build. Real project, upload, split and audit. No training or downloads.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { copyFileSync, mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-training-start-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), HF_HOME: join(place, "hf"), UV_OFFLINE: "1" }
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
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1300, height: 840 } })
  page.setDefaultTimeout(10000)
  const errors = [], calls = [], starts = []
  const tool = { id: "mlx-lm", name: "MLX-LM", kind: "train", installed: false, installable: true, needs: 510000000, methods: ["sft"], runs: { sft: { canRun: true } } }
  const api = { tools: [tool], models: [], traces: [{ id: "holdout", name: "Reserved", version: "v1", use: "regression", outcome: "pass" }] }
  let sample, task
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", async route => {
    const request = route.request()
    const url = new URL(request.url())
    const name = url.pathname.replace(/^\/api\//, "")
    if (url.origin !== new URL(address).origin || ["install", "download", "model_info", "start", "create_run"].includes(name)) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    calls.push(name)
    if (Object.hasOwn(api, name)) return route.fulfill({ json: api[name] })
    if (name === "sample") {
      sample = await (await route.fetch()).json()
      return route.fulfill({ json: sample })
    }
    if (name === "begin") {
      starts.push(request.postDataJSON())
      task = { id: "begin-" + starts.length, kind: "begin", state: "running", reason: "Preparing sample", done: null, total: null }
      return route.fulfill({ json: { id: task.id } })
    }
    if (name === "task") return route.fulfill({ json: task })
    if (name === "cancel") {
      task.state = "cancelled"
      return route.fulfill({ json: {} })
    }
    return route.continue()
  })
  const main = page.locator("main")
  const button = name => main.getByRole("button", { name, exact: true })
  const link = name => main.getByRole("link", { name, exact: true })
  const radio = name => main.getByRole("radio", { name, exact: true })
  const heading = name => main.getByRole("heading", { name, level: 1, exact: true }).waitFor()
  const visit = async () => {
    await page.goto(new URL("/#/runs", address).href)
    await heading("Train a model")
  }
  // Test each first-run path with no selected project, using only this temporary home.
  const reset = async () => {
    const request = (name, data) => page.request.post(new URL("/api/" + name, address).href, { data })
    const projects = await (await request("projects", {})).json()
    assert.equal(projects.length, 1)
    assert.ok((await request("forget_project", { folder: projects[0].folder })).ok())
    calls.length = 0
    await page.reload()
    await heading("Train a model")
    await page.getByRole("button", { name: "Projects", exact: true }).waitFor()
  }
  const shot = async name => {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    for (const width of [320, 390, 768, 1024, 1300, 1440]) {
      const colorScheme = width === 390 || width === 1024 ? "light" : "dark"
      await page.setViewportSize({ width, height: 840 })
      await page.emulateMedia({ colorScheme })
      await page.waitForSelector(colorScheme === "dark" ? "html.dark" : "html:not(.dark)")
      assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth && document.documentElement.scrollWidth <= innerWidth), name + " at " + width)
      if (screens) await page.screenshot({ path: join(screens, name + "-" + width + ".png"), fullPage: true, animations: "disabled" })
    }
  }

  await page.goto(address)
  await heading("Ask Yoomi")
  await shot("workbench")
  await button("Post-training").click()
  await link("Set up training").click()
  await heading("Train a model")
  assert.ok(await main.getByRole("radiogroup", { name: "Data source" }).getByRole("radio", { name: "Dataset files" }).isChecked())
  assert.equal(await link("Watch logs").getAttribute("href"), "#/watch")
  assert.ok(await radio("SFT").isChecked())
  assert.match(await main.locator("code").innerText(), /"response"/)
  await shot("files")
  await radio("Dataset files").focus()
  await page.keyboard.down("ArrowRight")
  assert.equal(await link("Open Monitor").getAttribute("href"), "#/eval")
  await page.keyboard.up("ArrowRight")
  await radio("Sample dataset").click()
  await main.getByText(/272 MB/).first().waitFor()
  await main.getByText(/510 MB/).first().waitFor()
  await shot("sample")
  assert.ok(!calls.includes("make_project"), "previewing sources must not create a project")

  await radio("Dataset files").click()
  // A two-file drop must not silently upload and split the first file.
  await main.locator("[data-slot=dropzone]").evaluate(el => {
    const dataTransfer = new DataTransfer()
    for (const file of ["train.jsonl", "practice.jsonl"]) dataTransfer.items.add(new File(["{}"], file))
    el.dispatchEvent(new DragEvent("drop", { dataTransfer, bubbles: true, cancelable: true }))
  })
  await main.getByRole("alert").waitFor()
  assert.ok(!calls.includes("make_project"))
  await main.getByLabel("Training dataset", { exact: true }).setInputFiles({ name: "short.jsonl", mimeType: "application/json", buffer: Buffer.from('{"prompt":"Hello","response":"Hi"}') })
  await page.getByRole("button", { name: /^Training / }).waitFor()
  await main.getByText(/at least 8/).waitFor()
  const path = join(place, "support tickets.jsonl")
  copyFileSync(join(root, "bluefold/engine/samples/train.jsonl"), path)
  await button("Type its path instead").click()
  await main.getByLabel("Training dataset, as a path").fill(path)
  await button("Read").click()
  await heading("New run")
  await main.getByText("support tickets.jsonl", { exact: true }).waitFor()
  assert.equal(calls.filter(n => n === "make_project").length, 1)
  await link("Back to runs").click()
  await heading("Train a model")
  await reset()
  await radio("DPO").click()
  assert.match(await main.locator("code").innerText(), /"chosen".*"rejected"/s)
  const records = Array.from({ length: 120 }, (_, i) => JSON.stringify({ prompt: "Receipt " + i, chosen: "Paid " + i, rejected: "Pending" }))
  // Return the split just after the new project is drawn, before React runs the effects of that render.
  await page.evaluate(() => {
    const send = window.fetch
    const split = Promise.withResolvers(), drawn = Promise.withResolvers()
    const watcher = new MutationObserver(() => { watcher.disconnect(); drawn.resolve() })
    window.fetch = async (url, options) => {
      const answer = await send(url, options)
      if (url !== "/api/projects" && url !== "/api/split") return answer
      const data = await answer.json()
      if (url === "/api/split") {
        split.resolve()
        await drawn.promise
      } else {
        await split.promise
        watcher.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true })
      }
      return { ok: answer.ok, json: async () => data }
    }
  })
  const [picker] = await Promise.all([page.waitForEvent("filechooser"), button("Choose file").click()])
  await picker.setFiles({ name: "preferences.jsonl", mimeType: "application/json", buffer: Buffer.from(records.join("\n")) })
  await heading("New run")
  await main.getByText("preferences.jsonl", { exact: true }).waitFor()
  await main.getByText(/Data ready/).first().waitFor()
  assert.ok(await radio("DPO").isChecked())
  await link("Back to runs").click()
  await button("Use separate files").click()
  await heading("New run")
  for (const split of ["Training", "Practice", "Test"]) await main.getByLabel(split + " file", { exact: true }).waitFor({ state: "attached" })
  assert.deepEqual(calls.filter(n => ["make_project", "/upload", "split"].includes(n)), ["make_project", "/upload", "split"])

  await visit()
  await radio("Reviewed cases").click()
  await link("Open Monitor").waitFor()
  api.traces.push({ id: "train", name: "Receipt", version: "v2", use: "train", outcome: "fail" })
  await radio("Dataset files").click()
  await radio("Reviewed cases").click()
  await link("Select examples").waitFor()
  await shot("reviewed")
  await link("Select examples").click()
  await heading("Training examples")
  await main.getByRole("checkbox", { name: "Select Receipt · v2" }).waitFor()
  assert.equal(await main.getByText(/Reserved/).count(), 0)

  api.tools = []
  await visit()
  await radio("Sample dataset").click()
  assert.equal(await link("View example logs").getAttribute("href"), "#/watch/example/sft")
  assert.equal(await button("Start training").count(), 0)
  api.tools = [{ ...tool, installed: true }]
  api.models = [{ name: sample.model, revision: sample.revision }]
  await reset()
  await radio("Sample dataset").click()
  await button("Start training").waitFor()
  assert.equal(await main.getByText(/272 MB|510 MB/).count(), 0)
  await shot("ready")
  assert.equal(starts.length, 0)
  await button("Start training").click()
  await page.getByRole("button", { name: /^Sample / }).waitFor()
  await button("Stop").waitFor()
  assert.ok(await radio("Dataset files").isDisabled())
  assert.equal(starts.length, 1)
  assert.equal(starts[0].tool, tool.id)
  assert.equal(starts[0].revision, sample.revision)
  assert.deepEqual(starts[0].files, sample.files)
  task = { ...task, state: "failed", reason: "Sample setup failed" }
  await main.getByText(task.reason).waitFor()
  await button("Start training").click()
  await button("Stop").waitFor()
  assert.equal(starts.length, 2)
  assert.equal(starts[0].project, starts[1].project)
  await button("Stop").click()
  await button("Start training").waitFor()
  assert.ok(calls.includes("cancel"))
  assert.deepEqual(errors, [])
  console.log("Training setup passed: first-upload errors, DPO import, separate files, reviewed cases, local sample preview, retry and stop")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1250))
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
