// Check local tool discovery and report handoffs without launching tools or contacting a host.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkProfiles } from "./profile-checks.mjs"
import { checkServing } from "./serving-checks.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-tools-")))
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: join(home, "bin") + ":/usr/bin:/bin", UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/loopomi"), ["open", "--no-browser", "--port", "0"], { cwd: home, env })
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
  const venv = join(home, "project/.venv")
  mkdirSync(join(venv, "lib/python3.12/site-packages/torch-2.5.0.dist-info"), { recursive: true })
  mkdirSync(join(home, "bin"))
  for (const name of ["ncu", "ssh"]) {
    writeFileSync(join(home, "bin", name), "#!/bin/sh\necho ran > unexpected.txt\n", { mode: 0o700 })
  }
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1280, height: 880 } })
  page.setDefaultTimeout(10000)
  const errors = []
  const checks = []
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.origin !== new URL(address).origin || /^\/api\/(install|remove|start|begin|code_preview|add_computer|check_computer)$/.test(url.pathname) ||
        request.postData()?.includes("PRIVATE_")) {
      errors.push("Unexpected call to " + url.pathname)
      return route.abort()
    }
    if (url.pathname === "/api/computers") return route.fulfill({ json: [{ name: "cluster", host: "demo@gpu.invalid" }] })
    if (url.pathname === "/api/tool_inventory") {
      const args = request.postDataJSON()
      checks.push(args)
      if (args.computer) return route.fulfill({ json: { commands: ["nvidia-smi"], packages: [], scannedPackages: false, partial: false } })
    }
    return route.continue()
  })
  const main = page.getByRole("main")
  const button = name => main.getByRole("button", { name, exact: true })
  const link = name => main.getByRole("link", { name, exact: true })
  const tool = name => main.getByRole("listitem").filter({ has: page.getByRole("heading", { name, exact: true }) })
  const target = page.getByLabel("Environment", { exact: true })
  const search = page.getByLabel("Find tools or methods", { exact: true })
  const screenshot = async (name, width) => {
    await page.setViewportSize({ width, height: 880 })
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1 && document.documentElement.scrollWidth <= innerWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await page.goto(address + "#/tools")
  await tool("TRL").waitFor()
  await tool("DeepSpeed").waitFor()
  for (const name of ["SGLang", "Nsight Systems", "PyTorch Profiler", "NCCL Tests", "Compute Sanitizer", "OpenTelemetry", "Triton", "CUDA Toolkit"]) {
    assert.ok(await tool(name).getByRole("link").count() || await tool(name).getByRole("button").count(), name)
  }
  assert.ok((await tool("vLLM").getByRole("link", { name: "Inspect requests" }).getAttribute("href")).endsWith("/benchmark/vllm"))
  assert.deepEqual(checks, [])
  await button("Check environment").click()
  await tool("Nsight Compute").getByText("Detected · ncu").waitFor()
  await button("Detected only").click()
  assert.equal(await tool("TRL").count(), 0)
  await target.selectOption("environment")
  await page.getByLabel("Python environment folder").fill(venv)
  await button("Check environment").click()
  await tool("PyTorch Profiler").getByText("Detected · torch").waitFor()
  assert.doesNotMatch(await tool("Nsight Compute").innerText(), /Detected/)
  await target.selectOption({ label: "cluster · demo@gpu.invalid" })
  await button("Check over SSH").waitFor()
  assert.equal(checks.length, 2)
  await button("Check over SSH").click()
  await tool("NVIDIA SMI").getByText("Detected · nvidia-smi").waitFor()
  assert.match(await tool("PyTorch Profiler").innerText(), /Unchecked/)
  assert.deepEqual(checks, [{ approved: true }, { environment: venv, approved: true },
    { computer: "cluster", host: "demo@gpu.invalid", approved: true }])
  await target.selectOption("local")
  await main.getByRole("radio", { name: "Profile", exact: true }).click()
  await screenshot("tools-narrow", 390)
  await screenshot("tools", 1280)
  await search.fill("nvcc")
  await tool("CUDA Toolkit").getByRole("button", { name: "Review kernel code" }).click()
  await page.waitForURL("**/#/code/inference")
  await page.waitForFunction(() => document.querySelector('textarea[aria-label="Describe a change"]')?.value.includes("coalescing"))
  await page.goto(address + "#/tools")
  await link("PyTorch Profiler").click()
  await button("Explore trace example").click()
  await main.getByRole("radio", { name: "Post-training", exact: true }).click()
  await page.waitForURL("**/#/tools/torch/training")
  await main.getByText(/Simulated trace/).waitFor()
  await link("Nsight").click()
  await button("Explore kernel example").click()
  await button("Edit kernel").waitFor()
  for (const [name, row] of [
    ["Megatron-LM", "iteration 12/100 | elapsed time per iteration (ms): 250.0 | throughput per GPU (TFLOP/s/GPU): 142.3 | global batch size: 8 | learning rate: 2.0E-5 | lm loss: 1.45 | grad norm: 0.8 |"],
    ["DeepSpeed", "steps: 12 loss: 1.5000 iter time (s): 0.250 samples/sec: 32.000"],
  ]) {
    const path = join(home, name + ".log")
    writeFileSync(path, row + "\n")
    await page.goto(address + "#/tools")
    await tool(name).getByRole("link", { name: "Open logs" }).click()
    await main.getByLabel("Folder or file with logs").fill(path)
    await button("Open").click()
    await main.getByText(name, { exact: true }).first().waitFor()
  }
  const detect = (content, type) => page.getByLabel("Detect report type", { exact: true }).setInputFiles({
    name: "PRIVATE_capture." + type, mimeType: "text/plain", buffer: Buffer.from(content),
  })
  await page.goto(address + "#/tools")
  await detect("PRIVATE_bad", "json")
  await main.getByRole("alert").waitFor()
  assert.doesNotMatch(await main.innerText(), /PRIVATE_/)
  for (const [format, type, content, buttonName] of [
    ["torch", "json", '[{"ph":"X","cat":"kernel","name":"op","ts":1,"dur":2}]', "Edit from trace"],
    ["sanitizer", "log", "========= ERROR SUMMARY: 0 errors", "Clear log"],
    ["nsight", "csv", "Kernel Name,gpu__time_duration.sum\n,nsecond\ngemm,4000\n", "Edit kernel"],
    ["nccl", "txt", "# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n1048576 262144 float sum -1 50 20.97 31.46 0 40 26.21 39.32 0", "Edit collective test"],
  ]) {
    await detect(content, type)
    await page.waitForURL("**/#/tools/" + format + "/*")
    await button(buttonName).waitFor()
    await link("Catalog").click()
  }
  const llama = JSON.stringify([
    { n_prompt: 512, n_gen: 0, avg_ts: 988.25, stddev_ts: 12, n_threads: 4, n_gpu_layers: -1, n_batch: 512, n_ubatch: 128, model_filename: "PRIVATE_model.gguf" },
    { n_prompt: 0, n_gen: 128, avg_ts: 42.5, stddev_ts: 1.5, n_threads: 8, n_gpu_layers: 0 },
  ])
  await detect(llama, "json")
  await button("Select run 2").click()
  await screenshot("llama-bench-narrow", 390)
  await screenshot("llama-bench", 1280)
  await button("Clear sweep").click()
  await page.getByLabel("llama-bench results", { exact: true }).setInputFiles({
    name: "PRIVATE.jsonl", mimeType: "text/plain", buffer: Buffer.from(JSON.parse(llama).map(row => JSON.stringify(row)).join("\n")),
  })
  await button("Select run 2").click()
  await button("Edit inference code").click()
  await page.waitForURL("**/#/code/inference")
  await main.getByRole("heading", { name: "llama.cpp experiment" }).waitFor()
  const instruction = await main.getByLabel("Describe a change").inputValue()
  assert.match(instruction, /Generation/)
  assert.match(instruction, /42\.5/)
  assert.match(instruction, /Threads = 8/)
  assert.doesNotMatch(instruction, /PRIVATE_/)
  await checkServing(page, address, screens)
  await checkProfiles(page, address, screens)
  assert.equal(existsSync(join(home, "unexpected.txt")), false)
  assert.deepEqual(errors, [])
  console.log("Tools passed. Local and simulated remote discovery, reports, console logs, Code handoffs and narrow layouts.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(-2000))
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
