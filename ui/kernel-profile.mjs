// Run after npm run build. This checks both offline examples and user-supplied files.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-kernels-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/python"), ["-I", "-c", `
from pathlib import Path
import sys
from bluefold import server
if sys.argv[1]:
    server.WEB = Path(sys.argv[1])
server.serve(None, 0, False)
`, process.env.BLUEFOLD_TEST_WEB || ""], { cwd: home, env })
let browser
try {
  const address = await new Promise((resolve, reject) => {
    let output = ""
    backend.stdout.on("data", chunk => {
      output += chunk
      const found = output.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.once("exit", () => reject(Error("Test service did not start")))
  })
  browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1250, height: 880 } })
  page.setDefaultTimeout(7000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const request = route.request()
    if (new URL(request.url()).origin !== new URL(address).origin || request.postData()?.includes("PRIVATE")) {
      errors.push("Unexpected upload or external request")
      return route.abort()
    }
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const upload = csv => page.getByLabel("Nsight profile CSV").setInputFiles({
    name: "PRIVATE.csv", mimeType: "text/csv", buffer: Buffer.from(csv),
  })
  const panel = role("region", "Kernel analysis")
  const snap = async (name, width) => {
    await page.setViewportSize({ width, height: 880 })
    await page.evaluate(() => document.fonts.ready)
    for (const el of [page.locator("main"), panel]) assert.ok(await el.evaluate(e => e.scrollWidth <= e.clientWidth + 1), name)
    if (screens) await panel.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }

  await page.goto(address)
  await button("Switch workspace").click()
  await role("menuitemradio", "Inference").click()
  await page.locator("main").getByRole("button", { name: "Inference", exact: true }).click()
  await role("link", "Open live monitor").click()
  await button("Explore kernel example").click()
  await panel.getByText("Near the DRAM bandwidth ceiling").waitFor()
  assert.match(await panel.innerText(), /2 FLOP\/B/)
  assert.match(await panel.innerText(), /2\.4 TFLOP\/s/)
  await panel.getByRole("img", { name: /DRAM roofline/ }).waitFor()
  await snap("kernel-roofline", 1250)
  await button("L2 traffic").click()
  await panel.getByText("Below the modeled roof").waitFor()
  await panel.getByText("1.25 FLOP/B").waitFor()
  await button("L1/TEX traffic").click()
  await panel.getByText("0.8333 FLOP/B").waitFor()
  await button("DRAM traffic").click()
  await button("prefill_matmul").click()
  await panel.getByText("Near the compute ceiling").waitFor()
  await panel.getByText("150 TFLOP/s").waitFor()
  await snap("kernel-matrix", 1250)
  await snap("kernel-narrow", 390)
  await role("combobox", "Operation path").click()
  await role("option", "FP32").click()
  await panel.getByText("0.06 TFLOP/s").waitFor()
  const header = "Kernel Name,gpu__time_duration.sum,dram__bytes.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum\n,nsecond,byte,op\n"
  await upload(header + Array.from({ length: 12 }, (_, i) => "PRIVATE-" + i + ",1000,100000,500000").join("\n"))
  await panel.getByText("PRIVATE-0").waitFor()
  const compute = role("spinbutton", "Compute ceiling in TFLOP per second")
  const memory = role("spinbutton", "DRAM ceiling in GB per second")
  assert.equal(await compute.inputValue(), "")
  assert.equal(await memory.inputValue(), "")
  assert.equal(await panel.getByRole("img").count(), 0)
  await compute.fill("20")
  await memory.fill("50")
  await panel.getByText("Check the reference").waitFor()
  await memory.fill("110")
  await panel.getByText("Near the DRAM bandwidth ceiling").waitFor()
  await button("L2 traffic").click()
  assert.equal(await panel.getByRole("img").count(), 0)
  await panel.getByText(/positive L2 traffic/).waitFor()
  await button("Next").click()
  await button("PRIVATE-11").click()
  await panel.getByText("PRIVATE-11").waitFor()
  await role("textbox", "Filter kernel names").fill("PRIVATE-8")
  await panel.getByText("PRIVATE-8").waitFor()
  await button("Clear profile").click()
  await panel.waitFor({ state: "detached" })
  assert.deepEqual(errors, [])
  console.log("Kernel analysis passed. Checked interactive rooflines, precision, hierarchy, units, missing data, privacy and narrow layout.")
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const stopped = once(backend, "exit")
    backend.kill("SIGINT")
    await stopped
  }
  rmSync(home, { recursive: true, force: true })
}
