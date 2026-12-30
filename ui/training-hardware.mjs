// Exercise hardware summaries, paired timers and a controlled batch suggestion with offline logs.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-training-hardware-")))
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: home, env })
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
  const logs = join(home, "fixture")
  mkdirSync(logs)
  writeFileSync(join(logs, "train.py"), "from trl import SFTConfig\nSFTConfig(per_device_train_batch_size=4, max_steps=12)\n")
  const rows = Array.from({ length: 12 }, (_, i) => JSON.stringify({
    step: i + 1, loss: 2 - i / 10, "gpu/memory_total_gib": 24,
    "gpu/memory_gib": [13, 14, 15, 13, 15, 18, 23, 22.5, 23.3, 22.8, 23.5, 23.8][i],
    "gpu/utilization_pct": i < 6 ? 75 : 61, step_time: 0.5, "timing_s/communication": 0.08,
    "gpu/power_w": 180, tokens_per_second: i < 6 ? 3100 : 2300, test_loss: 654321,
  }))
  writeFileSync(join(logs, "metrics.jsonl"), rows.join("\n") + "\n")
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1240, height: 850 } })
  page.setDefaultTimeout(12000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || /^\/api\/(start|begin|review_training|draft_training_trial)$/.test(url.pathname)) {
      errors.push("Unexpected call to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: typeof name === "string" })
  await page.goto(address)
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Post-training", exact: true }).click()
  await page.locator("main").getByRole("button", { name: "Post-training", exact: true }).click()
  await page.getByRole("link", { name: /^Analyze training/ }).click()
  await page.getByLabel("Folder or file with logs").fill(logs)
  await button("Open").click()
  const region = page.getByRole("region", { name: "Training hardware" })
  await region.getByText("Limited GPU memory headroom").waitFor()
  await button("Pause updates").click()
  await region.getByRole("button", { name: /Communication \/ step/ }).click()
  await region.getByText("Communication / step (%)", { exact: true }).waitFor()
  await region.getByRole("button", { name: /VRAM used/ }).click()
  await region.getByText("VRAM used (%)", { exact: true }).waitFor()
  const recommendation = page.getByRole("region", { name: "Recommended trial" })
  assert.match(await recommendation.innerText(), /4 → 2/)
  assert.doesNotMatch(await region.innerText(), /654321/)
  for (const width of [1240, 390]) {
    await page.setViewportSize({ width, height: 850 })
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await region.evaluate(el => el.scrollWidth <= el.clientWidth + 1))
    if (screens) await region.screenshot({ path: join(screens, width === 1240 ? "training-hardware.png" : "training-hardware-narrow.png"), animations: "disabled" })
  }
  assert.deepEqual(errors, [])
  console.log("Training hardware passed. Offline memory pressure, phase timers, charts, batch plan and mobile layout.")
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
