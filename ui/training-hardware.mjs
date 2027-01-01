// Exercise hardware summaries, paired timers and a controlled batch suggestion with offline logs.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, readFileSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-training-hardware-")))
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
// Exercise the same draft, syntax, apply and undo paths with an offline answer.
const backend = spawn(join(root, ".venv/bin/python"), ["-B", "-c", `
from pathlib import Path
import sys
from bluefold import agents, api, server
server.WEB = Path(sys.argv[1])

def ask(agent, prompt, *args, **kwargs):
    Path("request.json").write_text(prompt)
    return {"answer": {"summary": "Test a smaller batch on the same workload.",
                       "edits": [{"path": "train.py", "old": "train_batch_size=4", "new": "train_batch_size=2"}]}}

agents.ask = ask
agents.listing = lambda: [agents.shown("codex", agents.known("codex"), "program", offline=False)]
api.agent_choices = lambda **kwargs: None
api.set_agent_preference("codex")
server.serve(port=0, browser=False)
`, process.env.YOOMI_TEST_WINDOW || join(root, "bluefold/web")], { cwd: home, env: { ...env, PYTHONPATH: root } })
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
  await page.setViewportSize({ width: 1240, height: 850 })
  await button("Resume updates").click()
  const lab = page.getByRole("dialog", { name: "Training investigation" })
  const tab = name => lab.getByRole("radio", { name, exact: true }).click()
  const save = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await button("Inspect training").click()
  await lab.getByText(/Pinned · Step 12/).waitFor()
  await save("training-diagnosis")
  await tab("Source")
  const file = lab.getByRole("button", { name: /train\.py/ }).last()
  await file.waitFor()
  await save("training-sources")
  await file.click()
  const reader = lab.getByRole("region", { name: "Source reader" })
  await reader.getByText(/SFTConfig/).first().waitFor()
  await save("training-reader")
  const sample = (step, value) => rows.push(JSON.stringify({ step, loss: value }))
  sample(13, .9)
  writeFileSync(join(logs, "metrics.jsonl"), rows.join("\n") + "\n")
  await lab.getByText(/Monitoring · Step 13/).waitFor()
  assert.match(await lab.innerText(), /Pinned · Step 12/)
  assert.equal(await reader.isVisible(), true)
  await page.keyboard.press("Escape")
  await reader.waitFor({ state: "hidden" })
  await tab("Experiment")
  await save("training-experiment")
  await button("Open team workspace").click()
  const workspace = page.getByRole("dialog", { name: "Team workspace" })
  await workspace.getByLabel("Project name").fill("Training experiments")
  await workspace.getByRole("button", { name: "Create project" }).click()
  const goal = workspace.getByRole("textbox", { name: "Goal", exact: true })
  await goal.waitFor()
  assert.match(await goal.inputValue(), /Post-training experiment/)
  assert.match(await goal.inputValue(), /Keep model, data splits and seed fixed/)
  assert.doesNotMatch(await goal.inputValue(), /654321/)
  assert.equal(await workspace.getByLabel("Source folder", { exact: true }).inputValue(), logs)
  await save("training-team")
  await page.keyboard.press("Escape")
  await workspace.waitFor({ state: "hidden" })
  await lab.getByText(/Pinned · Step 12/).waitFor()
  await button("Preview patch request").click()
  const review = page.getByRole("dialog", { name: "Review patch request" })
  const consent = review.getByRole("checkbox")
  await consent.waitFor()
  assert.equal(await button("Generate patch").isDisabled(), true)
  await consent.check()
  await button("Generate patch").click()
  await page.getByText(/Syntax passed/).waitFor()
  const prompt = JSON.parse(readFileSync(join(home, "request.json"), "utf8"))
  assert.deepEqual(Object.keys(prompt.files), ["train.py"])
  assert.match(prompt.requests[0], /Limited GPU memory headroom/)
  assert.doesNotMatch(prompt.requests[0], /654321|metrics\.jsonl/)
  const original = readFileSync(join(logs, "train.py"), "utf8")
  assert.equal(original, prompt.files["train.py"])
  await save("training-patch")
  await button("Apply patch locally").click()
  await button("Undo patch").waitFor()
  assert.match(readFileSync(join(logs, "train.py"), "utf8"), /train_batch_size=2/)
  await button("Undo patch").click()
  await button("Undo patch").waitFor({ state: "hidden" })
  assert.equal(readFileSync(join(logs, "train.py"), "utf8"), original)
  await tab("Verify")
  const candidate = join(home, "candidate")
  mkdirSync(candidate)
  writeFileSync(join(candidate, "train.py"), original.replace("train_batch_size=4", "train_batch_size=2"))
  writeFileSync(join(candidate, "metrics.jsonl"), rows.slice(0, 12).map(row =>
    JSON.stringify({ ...JSON.parse(row), "gpu/memory_gib": 15 })).join("\n") + "\n")
  await lab.getByLabel("Minimum improvement (%)").fill("45")
  await lab.getByLabel("Candidate log file or folder").fill(candidate)
  await button("Compare logs").click()
  await lab.getByText(/Saved paired observation/).waitFor()
  await lab.getByText(/Paired logs · steps 10, 11, 12/).waitFor()
  await lab.getByText(/Below minimum improvement.*Target ≥ 45%/).waitFor()
  await tab("Experiment")
  const preview = page.waitForRequest(r => r.url().endsWith("/api/code_preview"))
  await button("Preview patch request").click()
  const instruction = (await preview).postDataJSON().instruction
  assert.match(instruction, /Matched steps.*Below minimum improvement.*Minimum gain 45%/)
  assert.doesNotMatch(instruction, /654321|metrics\.jsonl/)
  await consent.waitFor()
  await page.keyboard.press("Escape")
  await review.waitFor({ state: "hidden" })
  await tab("Verify")
  await lab.getByLabel("Verification metric").click()
  await page.getByRole("option", { name: "Training loss", exact: true }).click()
  assert.equal(await lab.getByLabel("Minimum improvement (%)").inputValue(), "0")
  await button("Start verification").click()
  await lab.getByText(/0 of 3 new readings/).waitFor()
  await tab("Source")
  await file.click()
  const saved = page.waitForResponse(r => r.url().endsWith("/api/observation_history") && !!r.request().postDataJSON()?.record)
  sample(14, .85)
  sample(15, .8)
  sample(16, .75)
  writeFileSync(join(logs, "metrics.jsonl"), rows.join("\n") + "\n")
  assert.equal((await (await saved).json())[0].outcome, "improved")
  assert.equal(await reader.isVisible(), true)
  await tab("Verify")
  await lab.getByText(/Window · train/).waitFor()
  await save("training-verify")
  await page.keyboard.press("Escape")
  await button("Inspect training").click()
  await tab("Verify")
  await lab.getByText(/Observation history · 2/).waitFor()
  await page.setViewportSize({ width: 390, height: 850 })
  await save("training-narrow")
  assert.ok(await lab.locator(".cd-inspector").evaluate(el => el.scrollWidth <= el.clientWidth + 1))
  await page.setViewportSize({ width: 1240, height: 850 })
  await lab.getByLabel("Verification metric").click()
  await page.getByRole("option", { name: "Training loss", exact: true }).click()
  await lab.getByLabel("Minimum improvement (%)").fill("15")
  await button("Save baseline").click()
  await lab.getByText("Baseline saved", { exact: true }).waitFor()
  await page.keyboard.press("Escape")
  await button("Verify · Baseline saved").waitFor()
  await page.reload()
  await button("Verify · Baseline saved").click()
  await button("Start candidate").click()
  await lab.getByText(/0 of 3 new readings/).waitFor()
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  const result = page.waitForResponse(r => r.url().endsWith("/api/observation_history") && !!r.request().postDataJSON()?.record)
  sample(17, .74)
  sample(18, .73)
  sample(19, .72)
  writeFileSync(join(logs, "metrics.jsonl"), rows.join("\n") + "\n")
  const [outcome] = await (await result).json()
  assert.equal(outcome.outcome, "below")
  assert.deepEqual(outcome.samples, [[.85, .8, .75], [.74, .73, .72]])
  await button("Verify · Below minimum improvement").click()
  await lab.getByText(/Observation history · 3/).waitFor()
  await lab.getByText("Readings and checks").first().click()
  await lab.getByText("Step 19", { exact: true }).last().waitFor()
  await save("training-window")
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
