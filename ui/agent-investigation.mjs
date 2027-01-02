// Run with the bundled window, or --preview after checks/preview.py. All turns use the real local API.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "yoomi-investigation-")))
const env = { HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
const program = join(place, "review.py")
const log = join(place, "turns.jsonl")
const turns = () => existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").map(line => JSON.parse(line)) : []
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "agent-preference.json"), JSON.stringify({ agent: "reviewer" }))
writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({
  reviewer: { name: "Local reviewer", command: [python, "-I", program] },
}))
// Choose the next action from the evidence actually returned to the model.
writeFileSync(program, `import json, sys, time
from pathlib import Path
request = sys.stdin.read().split("\\n\\nReply with one JSON object")[0]
observation = json.loads(request.split("\\n\\n")[-1])
evidence = observation["evidence"]
assert observation["simulated"] is True
with Path(__file__).with_name("turns.jsonl").open("a") as f:
    print(json.dumps(observation), file=f)
if "Stop after quality" in observation["question"] and "quality" in evidence:
    time.sleep(30)
if "quality" not in evidence:
    action = dict(action="quality", purpose="Check for lost correct answers.", nextStep="")
elif "performance" not in evidence:
    action = dict(action="performance", purpose="Compare latency.", nextStep="")
else:
    action = dict(action="keep_baseline", purpose="", nextStep="Measure the same load again.")
print(json.dumps(action))
`)

const backend = process.argv.includes("--preview")
  ? spawn(python, ["-c", "from bluefold import server; from pathlib import Path; import sys; server.WEB = Path(sys.argv[1]); server.serve(browser=False, port=0)",
      join(root, "dist/merge-cache/window")], { cwd: place, env })
  : spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: place, env })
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
  page = await browser.newPage({ viewport: { width: 1160, height: 850 }, reducedMotion: "reduce" })
  page.setDefaultTimeout(15000)
  const errors = [], starts = []
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request(), url = new URL(request.url())
    const method = url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || ["ask_home_agent", "run_benchmark", "start", "start_team"].includes(method)) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    // Limit discovery to our fixture so it cannot probe other programs or local servers.
    if (method === "agents") return route.continue({ postData: JSON.stringify({ agent: "reviewer" }) })
    if (method === "start_agent_run") starts.push(request.postDataJSON())
    return route.continue()
  })
  const home = page.getByRole("region", { name: "Ask Yoomi" })
  const compose = home.getByRole("textbox", { name: "Message for Yoomi" })
  const dialog = page.getByRole("dialog", { name: "Benchmark investigation" })
  const button = (scope, name) => scope.getByRole("button", { name, exact: true })
  const open = () => button(home, "Investigate").click()
  const start = button(dialog, "Start investigation")
  const consent = dialog.getByRole("checkbox")
  const result = dialog.getByText("Keep the baseline", { exact: true })
  const quality = dialog.getByText("Check for lost correct answers.", { exact: true })
  async function selectExample() {
    await button(home, "Choose context").click()
    await page.getByRole("menuitem", { name: "Inference example" }).click()
  }
  async function preview(question) {
    await compose.fill(question)
    const [response] = await Promise.all([page.waitForResponse("**/api/preview_agent_run"), open()])
    assert.ok(response.ok(), "Local preview failed")
    await consent.waitFor()
    assert.ok(!await consent.isChecked() && await start.isDisabled())
    assert.match(await dialog.innerText(), /simulated/i)
    return response.json()
  }
  async function approve() {
    await consent.check()
    await start.click()
  }

  await page.goto(address)
  await selectExample()
  await preview("I want to revise this question.")
  await consent.check()
  await button(dialog, "Back to editing").click()
  const question = "Is the faster candidate worth switching to?"
  const packet = await preview(question)
  await dialog.getByText("All shareable fields and available checks").click()
  assert.deepEqual(JSON.parse(await dialog.locator("pre").innerText()), { metrics: packet.snapshot, checks: packet.tools })
  assert.deepEqual([starts.length, turns().length], [0, 0])
  await approve()
  await result.waitFor()
  await dialog.getByText("Verified by Yoomi against E1, E2", { exact: true }).waitFor()
  assert.match(await dialog.innerText(), /Suggested next step · Not run\s+Measure the same load again\./)
  await quality.waitFor()
  await dialog.getByText("Compare latency.", { exact: true }).waitFor()
  assert.equal(starts.length, 1)
  assert.equal(starts[0].stamp, packet.stamp)
  assert.equal(starts[0].id, packet.id)
  assert.ok(starts[0].approved && starts[0].agent === "reviewer" && starts[0].run === "example")
  const observations = turns()
  assert.deepEqual(observations.map(t => Object.keys(t.evidence).sort()), [[], ["quality"], ["performance", "quality"]])
  assert.ok(observations.every(t => t.question === question))
  const checks = dialog.getByRole("list", { name: "Investigation checks" }).getByRole("listitem")
  for (const [i, tool] of ["quality", "performance"].entries()) {
    const check = checks.nth(i)
    assert.ok((await check.innerText()).includes("E" + (i + 1) + " · " + (i ? "Performance" : "Quality") + " · Request " + (i + 1)))
    await check.getByText("View evidence", { exact: true }).click()
    assert.deepEqual(JSON.parse(await check.locator("pre").innerText()), observations[i + 1].evidence[tool].data)
  }

  // Reopening a completed investigation must not send another request.
  await page.reload()
  await selectExample()
  await button(home, "Latest investigation").click()
  await result.waitFor()
  await quality.waitFor()
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth))
  await button(dialog, "Done").click()
  assert.deepEqual([starts.length, turns().length], [1, 3])

  await preview("Stop after quality.")
  await approve()
  await quality.waitFor()
  await button(dialog, "Close").click()
  await home.getByRole("button", { name: /View investigation/ }).click()
  await quality.waitFor()
  // The quality checkpoint can appear before the next provider process has started.
  await page.exposeFunction("providerWaiting", () => turns().length >= 5)
  await page.waitForFunction(() => window.providerWaiting())
  // Wait until the second turn really is in flight, even on a slow CI runner.
  const deadline = Date.now() + 10000
  while (turns().length < 5 && Date.now() < deadline) await new Promise(resolve => setTimeout(resolve, 50))
  assert.equal(turns().length, 5)
  await button(dialog, "Stop investigation").click()
  await dialog.getByText("Investigation stopped", { exact: true }).waitFor()
  assert.equal(await result.count(), 0)
  await button(dialog, "Delete investigation").click()
  await button(dialog, "Delete").click()
  await dialog.waitFor({ state: "hidden" })

  // Temporary chats must neither save new investigations nor display local results.
  await button(home, "Remove context").click()
  await compose.fill("Temporary question.")
  await home.getByRole("switch", { name: "Save chat on this device" }).click()
  await selectExample()
  await button(home, "Remove context").waitFor()
  assert.equal(await home.getByRole("button", { name: /investigat/i }).count(), 0)
  await page.reload()
  await selectExample()
  await button(home, "Latest investigation").click()
  await result.waitFor()
  assert.equal(starts.length, 2)
  assert.deepEqual(turns().slice(3).map(t => Object.keys(t.evidence)), [[], ["quality"]])
  assert.deepEqual(errors, [])
  console.log("Investigation consent, evidence feedback, verified result, reopening, stop and delete passed.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1200))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
