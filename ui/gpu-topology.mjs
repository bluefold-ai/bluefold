// Exercise the reviewed topology query, matrix navigation and a two-endpoint TP draft offline.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-fabric-")))
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/python"), ["-I", "-c", `
import json
from bluefold import api, inference_devices, inference_live, server

api.make_project("Tensor parallel experiments")
api.add_model_server("Original", "http://127.0.0.1:8000/v1", "tiny")
api.add_model_server("Narrow", "http://127.0.0.1:8100/v1", "tiny")
ids = [f"GPU-{i:08x}-aaaa-4321-bbbb-987654321abc" for i in range(4)]

def query(command):
    if command == inference_devices.QUERY.split():
        return "".join(f"{i}, {uid}, NVIDIA H100 80GB HBM3, 570.86.10, 40100, 81559, 86, 57, 390, 71, 1830, 2619\\n" for i,uid in enumerate(ids)).encode()
    assert command == ["nvidia-smi","topo","-m"]
    return b""" GPU0 GPU1 GPU2 GPU3 CPU Affinity NUMA Affinity
GPU0 X SYS NV18 SYS 0-23 0
GPU1 SYS X SYS NV18 24-47 1
GPU2 NV18 SYS X SYS 0-23 0
GPU3 SYS NV18 SYS X 24-47 1
"""

def get(url, tunnel, path, key, timeout, limit):
    if url.port == 9400:
        return "".join(f'DCGM_FI_PROF_{name}{{UUID="{uid}"}} {value * (i+1)}\\n'
                       for i,uid in enumerate(ids)
                       for name,value in [("NVLINK_TX_BYTES", 20500000000),("NVLINK_RX_BYTES",20100000000),
                                          ("PCIE_TX_BYTES",12000000),("PCIE_RX_BYTES",15000000),("SM_OCCUPANCY",.16)])
    if path == "/metrics":
        return 'vllm:num_requests_running{model_name="tiny"} 4\\n'
    if path.startswith("/server_info"):
        return json.dumps(dict(vllm_config=dict(parallel_config=dict(tensor_parallel_size=4,pipeline_parallel_size=1))))
    return "{}"

inference_devices._query = query
inference_live._get = get
server.serve(None, 0, False)
`], { cwd: home, env })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    const timeout = setTimeout(() => reject(Error("Service did not start")), 15000)
    backend.stdout.on("data", chunk => {
      text += chunk
      const match = text.match(/open at (http:\S+)/)
      if (match) { clearTimeout(timeout); resolve(match[1]) }
    })
    backend.on("error", reject)
    backend.once("exit", () => { clearTimeout(timeout); reject(Error("Service stopped")) })
  })
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 850 } })
  page.setDefaultTimeout(10000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || url.pathname === "/api/run_benchmark") {
      errors.push("Unexpected request")
      return route.abort()
    }
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const click = name => role("button", name).click()
  const shot = async (name, width, area) => {
    await page.setViewportSize({ width, height: 850 })
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await area.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await page.goto(address)
  await click("Switch workspace")
  await role("menuitemradio", "Inference").click()
  await page.locator("main").getByRole("button", { name: "Inference", exact: true }).click()
  await role("link", "Open live monitor").click()
  await role("combobox", "Connection").click()
  await role("option", "Original · Saved server").click()
  await role("checkbox", "GPU metrics").check()
  assert.equal(await role("checkbox", "GPU topology").isChecked(), false)
  await role("checkbox", "GPU topology").check()
  await role("checkbox", "DCGM profiling").check()
  await click("Review connection")
  await page.getByText("nvidia-smi topo -m", { exact: true }).waitFor()
  await click("Start monitoring")
  const region = role("region", "GPU topology")
  await region.getByText(/Test TP 4 → 2 · Candidate GPU 0, 2/).waitFor()
  await click("GPU 0 to GPU 2 via NV18")
  await region.getByText(/18 bonded links/).waitFor()
  await role("table", "Communication rates").getByText("20.5", { exact: true }).waitFor()
  await shot("gpu-topology", 1250, region)
  await shot("gpu-topology-narrow", 390, region)
  await page.setViewportSize({ width: 1250, height: 850 })
  await click("Co-design")
  const design = role("dialog", "Inference co-design")
  await design.getByRole("button", { name: /^Parallelism/ }).click()
  await click("GPU 0 to GPU 2 via NV18")
  await design.getByText(/18 bonded links/).waitFor()
  await role("radio", "Experiment").click()
  await design.getByText(/Test TP 4 → 2 · Candidate GPU 0, 2/).waitFor()
  await page.waitForResponse(r => r.url().endsWith("/api/inference_live_sample"))
  await role("button", "Review TP comparison").waitFor()
  await page.keyboard.press("Escape")
  await design.waitFor({ state: "hidden" })
  const stopped = page.waitForResponse(r => r.url().endsWith("/api/stop_inference_live"))
  await click("Compare TP endpoints")
  assert.ok((await stopped).ok())
  await role("region", "Experiment from Live monitor").getByText(/Tensor parallel experiment/).waitFor()
  await role("combobox", "Baseline endpoint").waitFor()
  assert.match(await role("combobox", "Baseline endpoint").innerText(), /Original/)
  assert.ok(await role("button", "Preview requests").isDisabled())
  await role("combobox", "Candidate endpoint").click()
  await role("option", "Original · tiny").click()
  assert.ok(await role("button", "Preview requests").isDisabled())
  await role("combobox", "Candidate endpoint").click()
  await role("option", "Narrow · tiny").click()
  await role("spinbutton", "Candidate output limit").fill("128")
  assert.equal(await role("spinbutton", "Baseline output limit").inputValue(), "128")
  assert.equal(await role("checkbox", "Sample NVIDIA GPUs").isChecked(), false)
  await shot("tp-comparison", 1250, page.locator("main"))
  const preview = page.waitForResponse(r => r.url().endsWith("/api/benchmark_preview"))
  await click("Preview requests")
  const { config } = (await preview).request().postDataJSON()
  assert.match(config.before.servingNote, /Planned TP 4/)
  assert.match(config.after.servingNote, /Planned TP 2/)
  assert.notDeepEqual(config.before.target, config.after.target)
  assert.equal(config.gpuReference, undefined)
  assert.equal(config.optimization.gpu, false)
  await role("heading", "Review requests").waitFor()
  assert.ok(await role("button", "Run optimization").isDisabled())
  assert.deepEqual(errors, [])
  console.log("GPU topology, DCGM traffic, tensor parallel placement and separate endpoint review passed.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(0, 3200))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const stopped = once(backend, "exit")
    backend.kill("SIGINT")
    await stopped
  }
  rmSync(home, { recursive: true, force: true })
}
