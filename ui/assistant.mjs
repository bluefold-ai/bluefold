// From ui after npm run build. The store and sample traces are real. Only a synthetic JSON responder runs.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, writeFileSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-assistant-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const mock = join(place, "responder.py")
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({ example: {
  name: "Example agent", command: [join(root, ".venv/bin/python"), "-I", mock]
} }))
writeFileSync(join(env.BLUEFOLD_HOME, "agent-preference.json"), JSON.stringify({ agent: "example", model: null }))
writeFileSync(mock, `import json, sys
text = sys.stdin.read()
if "Investigate the user's goal" in text:
    data = json.loads(text.split("\\n\\n")[-2])
    assert "RF-018" not in text and len(data["observations"]) == 8
    print(json.dumps(dict(evidence=[1], kind="prompt", metric="correctness",
          finding="Two tool failures preceded an incorrect answer.", hypothesis="The fallback may be missing.",
          proposal="Return unknown when both refund lookups fail.", target="Avoid unsupported confirmations.")))
elif "Simulate each case" in text:
    data = json.loads(text.split("\\n\\n")[-2])
    assert len(data["inputs"]) == 8
    assert "expected" not in text.lower() and "Avoid unsupported confirmations" not in text
    print(json.dumps(dict(answers=[dict(row=r["row"], response="unknown") for r in data["inputs"]])))
else:
    raise ValueError("Unexpected agent request")
`)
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
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  const calls = []
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    calls.push(url.pathname)
    if (url.origin !== new URL(address).origin || /\/(search_papers|recommend_papers|paper_query|lookup_paper)$/.test(url.pathname)) {
      errors.push(url.pathname)
      return route.abort()
    }
    if (url.pathname === "/api/agents") return route.fulfill({ json: [{ id: "example", name: "Example agent",
      kind: "program", installed: true, signedIn: true, offline: true, models: null }] })
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const link = name => role("link", name)
  const side = name => page.locator("aside").getByRole("link", {name,exact:true}).click()
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true })
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").click()
  await role("heading", "RF-018").waitFor()
  await side("Home")
  await button("Agent").click()
  await role("radio", "Agent").click()
  await role("combobox", "Analysis version").selectOption("1.7")
  await button("Preview analysis").click()
  await page.getByText(/^8 traces · 6 passed/).waitFor()
  assert.ok(!calls.includes("/api/diagnose_traces"))
  await button("Send for analysis").click()
  await button("Review proposal").waitFor()
  await shot("analysis")
  const cited = page.getByRole("button", {name: /^Row 1 ·/})
  await cited.click()
  await role("region", "Trace evidence").waitFor()
  await cited.click()
  await button("Review proposal").click()
  assert.match(await page.getByLabel("Proposed change").inputValue(), /both refund/)
  assert.ok(!(await page.getByLabel("Set a suite goal").isChecked()))
  await page.getByLabel("Set a suite goal").check()
  await page.getByLabel("Minimum pass rate (%)").fill("90")
  await button("Save change").click()
  await link("Verify change").click()
  await link("Test prompt").click()
  await role("combobox", "Inputs").selectOption("suite")
  await page.getByLabel("Candidate version").fill("prompt / B")
  await page.getByText(/Send the instruction and 8 inputs/).waitFor()
  assert.ok(!(await button("Run prompt trial").isEnabled()))
  await page.getByRole("checkbox").check()
  assert.ok(!calls.includes("/api/run_prompt_trial"))
  await shot("trial")
  await button("Run prompt trial").click()
  await page.getByText("Text-only trial", { exact: true }).first().waitFor()
  await page.getByRole("region", {name:"Verify change"}).getByText(/prompt \/ B/).first().waitFor()
  await page.getByText("Suite goal missed", { exact: true }).waitFor()
  await side("Home")
  await button("Agent").click()
  await role("radio", "Agent").click()
  await button("Find research").click()
  await button("Continue to Research").click()
  await button("Suggest keywords").waitFor()
  assert.match(await page.getByLabel("Research question").inputValue(), /reduce token usage/)
  await button("Use agent").click()
  await button("Evidence").click()
  await side("Observe")
  await role("heading", "Observe").waitFor()
  await side("Diagnose")
  await role("heading", "Local checks").waitFor()
  await side("Improve")
  await role("radio", "Model").click()
  await page.getByText("Choose a training approach").waitFor()
  await role("radio", "Agent").click()
  await page.setViewportSize({width:390,height:790})
  const milestones = {
    observe: "Recent cases", evaluate: "Diagnose selected case", diagnose: "Local checks",
    improve: "Compare two prompts", verify: "Check for regressions", repeat: "Decision history",
  }
  for (const [stage, milestone] of Object.entries(milestones)) {
    await page.goto(new URL("/#/cycle/" + stage, address).href)
    await role("heading", stage[0].toUpperCase() + stage.slice(1)).waitFor()
    await role(stage === "evaluate" ? "link" : "heading", milestone).waitFor()
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),stage)
  }
  // A project switch must discard suggestions and consent from a previous handoff.
  await page.setViewportSize({width:1250,height:820})
  await side("Research")
  await button("Use agent").click()
  await button("Suggest keywords").waitFor()
  await page.getByLabel("Research question").fill("PRIVATE A handoff")
  await page.getByLabel("Paper search").fill("private keywords")
  await page.getByTitle("Switch project").click()
  await role("menuitem", "New project").click()
  await page.getByLabel("Name", { exact:true }).fill("Separate review")
  await button("Create").click()
  await page.getByTitle("Switch project").filter({ hasText:"Separate review" }).waitFor()
  await page.getByRole("button", {name:"Use agent", pressed:false}).waitFor()
  await button("Use agent").click()
  assert.equal(await page.getByLabel("Research question").inputValue(), "")
  assert.equal(await page.getByLabel("Paper search").inputValue(), "")
  assert.equal(calls.filter(path=>path === "/api/diagnose_traces").length, 1)
  assert.equal(calls.filter(path=>path === "/api/run_prompt_trial").length, 1)
  assert.deepEqual(errors, [])
  console.log("Passed agent consent, synthetic adapter, editable proposal, 8-case prompt simulation, selected candidate, research handoff, project isolation and six narrow views.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1100))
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
