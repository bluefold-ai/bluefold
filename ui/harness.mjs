// Exercise the real local import, diagnostics, evidence links and plan editor without an external agent.
import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-harness-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const options = { cwd: place, env }
let backend, browser, page
try {
  // A successful retry is followed by the same call after success. All three results arrive in order.
  execFileSync(join(root, ".venv/bin/python"), ["-I", "-c", `
import json
from pathlib import Path
from bluefold import api

project = api.make_project("Harness")["folder"]
rows = []
for i, tokens in enumerate((90, 110, 150)):
    key = f"SENSITIVE_call_{i}"
    tool = dict(type="tool_use", id=key, name="SENSITIVE_lookup", input=dict(order="SENSITIVE_order"))
    result = dict(type="tool_result", tool_use_id=key, is_error=i == 0, content="SENSITIVE_payload")
    usage = dict(input_tokens=tokens, output_tokens=10, cache_read_input_tokens=10 if i == 0 else 20)
    rows.extend([
        dict(type="assistant", parent_tool_use_id=None, message=dict(id=f"SENSITIVE_msg_{i}", content=[tool], usage=usage)),
        dict(type="user", parent_tool_use_id=None, message=dict(content=[result])),
    ])
rows.append(dict(type="assistant", parent_tool_use_id=None,
                 message=dict(id="SENSITIVE_reply", content=[dict(type="text", text="SENSITIVE_final")],
                              usage=dict(input_tokens=1270, output_tokens=10, cache_read_input_tokens=30))))
rows.append(dict(type="result", subtype="success", is_error=False, duration_ms=1200,
                 result="SENSITIVE_final", usage=dict(input_tokens=1620, output_tokens=40, cache_read_input_tokens=80)))
short = rows[:4] + [dict(type="result", subtype="success", is_error=False, duration_ms=1000,
                         usage=dict(input_tokens=200, output_tokens=20, cache_read_input_tokens=30))]
other = api.import_trace(project, "\\n".join(map(json.dumps, short)), "Order lookup", "short")
api.label_trace(project, other["id"], other["revision"], "Find the order", "sent", "sent", "regression")
trace = api.import_trace(project, "\\n".join(map(json.dumps, rows)), "Order lookup", "base")
saved = api.label_trace(project, trace["id"], trace["revision"], "Find the order", "sent", "sent", "regression")
assert saved["outcome"] == "pass" and saved["toolCalls"] == 3 and saved["toolErrors"] == 1
assert (saved["inputTokens"], saved["outputTokens"]) == (1700, 40)
assert "SENSITIVE_" not in json.dumps([trace, saved, api.traces(project), api.trace(project, saved["id"])])
assert b"SENSITIVE_" not in (Path(project) / "eval" / "traces.sqlite3").read_bytes()
`], options)
  backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], options)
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
  const desktop = { width: 1250, height: 820 }
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: desktop })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => { if (r.status() >= 400) errors.push(new URL(r.url()).pathname) })
  const local = new Set(["automatic_diagnosis", "platform", "projects", "tasks", "runs", "project_experiments", "agent_preference", "agent_routing",
    "list_agent_sessions", "notification_inbox", "client_preferences",
    "traces", "trace", "monitor_insights", "agent_scorecard", "plan_trace_change", "prompt_experiments"])
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || (url.pathname.startsWith("/api/") && !local.has(url.pathname.slice(5)))) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    if (route.request().postData()?.includes("SENSITIVE_")) errors.push("Private field in a request")
    return route.continue()
  })
  const field = name => page.getByLabel(name, { exact: true })
  const button = name => page.getByRole("button", { name, exact: true })
  const shot = async name => {
    assert.doesNotMatch(await page.locator("body").innerText(), /SENSITIVE_/)
    await page.setViewportSize({ width: 390, height: 810 })
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name + " at 390px")
    await page.setViewportSize(desktop)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }

  const diagnose = () => page.locator("aside").getByRole("link", { name: "Diagnose", exact: true }).click()
  await page.goto(address + "#/home/agent")
  await diagnose()
  const harness = page.getByRole("region", { name: "Harness diagnostics" })
  await harness.getByText("Repeated after success", { exact: true }).waitFor()
  await harness.getByText("Retry after failure", { exact: true }).waitFor()
  await harness.getByText("Input growth", { exact: true }).waitFor()
  assert.match(await harness.innerText(), /Peak input 1,300 tokens/)
  assert.match(await harness.innerText(), /Cache reads 80 tokens/)
  await shot("diagnose")
  await harness.getByRole("link", { name: "Step 3", exact: true }).click()
  await page.waitForURL("**/#/eval/*/harness/3")
  await page.getByText("Step 3 of 5", { exact: true }).waitFor()
  await button("View event").click()
  await page.getByText(/"kind": "tool"/).waitFor()
  await shot("step")
  await page.goBack()
  await harness.getByRole("button", { name: "Review experiment", exact: true }).first().click()
  assert.equal(await field("What to change").innerText(), "Tools")
  assert.equal(await field("Metric").innerText(), "Tokens")
  const proposal = await field("Proposed change").inputValue()
  assert.ok(proposal.trim() && (await field("Target").inputValue()).trim())
  if (!await field("Set a suite goal").isChecked()) await field("Set a suite goal").check()
  await field("Minimum reduction in tokens per pass (%)").fill("15")
  await shot("experiment")
  await button("Save change").click()
  await page.waitForURL("**/#/cycle/improve/*")
  await page.getByRole("link", { name: "Verify change", exact: true }).waitFor()
  await page.reload()
  await page.getByText(proposal, { exact: true }).waitFor()
  await page.getByText(/Reduce tokens per pass by at least 15%/).waitFor()
  await shot("improve")

  // Revisiting the same case must preserve the approved draft and suppress replacement proposals.
  await diagnose()
  const existing = harness.getByRole("link", { name: "Open existing plan", exact: true })
  await existing.waitFor()
  assert.equal(await harness.getByRole("button", { name: "Review experiment", exact: true }).count(), 0)
  await existing.click()
  await page.getByText(proposal, { exact: true }).waitFor()
  await page.getByRole("link", { name: "Verify change", exact: true }).click()
  const comparison = page.getByRole("region", { name: "Harness comparison" })
  await comparison.getByText("1 → 0", { exact: true }).waitFor()
  await comparison.getByText("1,300 → 130", { exact: true }).waitFor()
  await shot("verification")
  await page.locator("aside").getByRole("link", { name: "Monitor", exact: true }).click()
  await page.getByText(/Harness diagnostics · 3 patterns/).click()
  await page.getByText("Repeated after success · 1 trace", { exact: true }).click()
  await page.getByRole("link", { name: /Order lookup · base.*Same tool/ }).click()
  await harness.getByText("Repeated after success", { exact: true }).waitFor()
  assert.deepEqual(errors, [])
  console.log("Harness diagnostics, redaction, evidence link, experiment, saved goal and narrow layout passed.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1900))
  throw e
} finally {
  await browser?.close()
  if (backend?.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
