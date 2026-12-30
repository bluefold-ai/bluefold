// From ui after npm run build. The store and sample traces are real. Only a synthetic JSON responder runs.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, readFileSync, writeFileSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-improve-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const mock = join(place, "responder.py")
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "workflows.json"), JSON.stringify({ refund: {
  name: "Refund staging", command: [join(root, ".venv/bin/python"), "-I", join(root, "examples/agent-eval/refund_workflow.py")]
} }))
writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({ example: {
  name: "Demo agent", command: [join(root, ".venv/bin/python"), "-I", mock]
} }))
writeFileSync(join(env.BLUEFOLD_HOME, "agent-preference.json"), JSON.stringify({ agent: "example", model: null }))
writeFileSync(mock, `import json, sys
text = sys.stdin.read()
data = json.loads(text.split("\\n\\n")[-2])
if "Suggest a single value" in text:
    assert data["op"] == "append_instruction" and data["finding"] == "retry"
    assert all(s not in text for s in ("RF-018", "Classify refund", "PRIVATE_SETTING"))
    print(json.dumps(dict(value="Preserve the fallback after a failed lookup.", rationale="A retry also failed.")))
elif "Draft one replacement instruction" in text:
    assert "RF-018" not in text and "Classify refund" not in text
    assert data["goal"] == "Avoid confirming a refund without a receipt."
    assert [e["step"] for e in data["events"]] == [4, 6]
    print(json.dumps(dict(instruction="Use the lookup. If it is unavailable, return unknown.",
        target="Resolve missing receipts without changing confirmed refunds.",
        rationale="The last lookup failed before the reply. A fallback may help.", steps=[4,6])))
elif "Simulate each case" in text:
    assert len(data["inputs"]) == 8 and "expected" not in text.lower() and "Avoid confirming" not in text
    assert "Resolve missing receipts" not in text
    control = data["instruction"] == "Report the refund status."
    if not control:
        assert data["instruction"] == "Use the lookup. If it is unavailable, return unknown. Preserve other statuses."
    rows = []
    for r in data["inputs"]:
        lookup = r["task"].split("Lookup result: ")[-1].split(".")[0]
        result = ("settled" if control else "unknown") if lookup == "unavailable" else lookup
        if not control and "RF-012" in r["task"]:
            result = "pending"
        rows.append(dict(row=r["row"], response=result))
    print(json.dumps(dict(answers=rows[::-1])))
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
    if (url.pathname === "/api/agents") return route.fulfill({ json: [{ id: "example", name: "Demo agent",
      kind: "program", installed: true, signedIn: true, offline: true, models: null }] })
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const link = name => role("link", name)
  const side = name => page.locator("aside").getByRole("link", {name,exact:true}).click()
  const shot = async name => {
    for (const width of [390, 880, 1250]) {
      await page.setViewportSize({ width, height: 820 })
      await page.waitForTimeout(120)
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name + " at " + width)
    }
    await page.evaluate(() => window.scrollTo(0, 0))
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: !["report", "sample-policy", "stability", "harness-draft"].includes(name) })
  }
  const requested = name => calls.filter(path => path === "/api/" + name).length
  const field = name => role(["Evidence", "Test inputs"].includes(name) ? "combobox" : "textbox", name)
  const see = text => page.getByText(text, { exact: true }).first().waitFor()
  const consent = page.getByRole("checkbox")
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").click()
  await role("heading", "RF-018").waitFor()
  await link("Reply after a tool error").click()
  await link("Prompt experiment").click()
  await field("Current instruction").fill("Report the refund status.")
  await field("Candidate instruction").fill("Report the refund status.")
  assert.ok(await button("Save and review").isDisabled())
  await field("Candidate instruction").fill("")
  assert.equal(requested("agents"), 0)
  await button("Draft with agent").click()
  assert.equal(await field("Evidence").inputValue(), "reply_after_error")
  await field("Goal").fill("Avoid confirming a refund without a receipt.")
  await button("Preview draft request").click()
  await page.getByText(/Send this request once to Demo agent/).waitFor()
  assert.equal(requested("draft_prompt"), 0)
  assert.ok(await button("Draft prompt").isDisabled())
  await consent.check()
  await button("Draft prompt").click()
  await button("Use draft").waitFor()
  assert.equal(requested("plan_trace_change"), 0)
  await shot("draft")
  await button("Use draft").click()
  await field("Candidate instruction").fill((await field("Candidate instruction").inputValue()) + " Preserve other statuses.")
  await shot("instructions")
  await button("Save and review").click()
  await field("Candidate version").fill("1.7")
  await see("A control or candidate version already exists. Choose a new version.")
  await field("Candidate version").fill("refund-rule")
  await page.getByText(/Send both requests for 8 cases to Demo agent/).waitFor()
  assert.equal(requested("plan_trace_change"), 1)
  assert.equal(requested("run_experiment"), 0)
  await consent.check()
  await field("Test inputs").selectOption("case")
  await page.getByText(/Send both requests for 1 case/).waitFor()
  assert.ok(!await consent.isChecked())
  await field("Test inputs").selectOption("suite")
  await page.getByText(/Send both requests for 8 cases/).waitFor()
  await consent.check()
  await field("Candidate version").fill("refund-rule-v2")
  assert.ok(!await consent.isChecked())
  assert.ok(await button("Run experiment").isDisabled())
  await see("Shared inputs · 8")
  await page.getByText("View both messages", { exact: true }).click()
  const messages = await page.locator("details pre").allTextContents()
  assert.equal(messages.length, 2)
  assert.match(messages[0], /Report the refund status/)
  assert.match(messages[1], /Preserve other statuses/)
  await page.getByText("View both messages", { exact: true }).click()
  await consent.check()
  await shot("approval")
  await button("Run experiment").click()
  await role("heading", "Experiment results").waitFor()
  await see("6 / 8")
  await see("7 / 8")
  await role("heading", "1 more pass").waitFor()
  await page.getByRole("button", {name: /RF-012 .*Regressed/}).click()
  await see("Control answer")
  await see("Candidate answer")
  await shot("results")
  const promptResults = page.url()
  await side("Experiments")
  const experiments = role("list", "Project experiments")
  await experiments.getByRole("link", { name: /Prompt experiment/ }).click()
  await link("View results").click()
  await role("heading", "Experiment results").waitFor()
  assert.equal(page.url(), promptResults)
  await page.reload()
  await see("7 / 8")
  await link("Back to Improve").click()
  await role("heading", "Saved experiments").waitFor()
  await page.getByRole("link", { name: /^refund-rule-v2/ }).click()
  await link("Verify against original").click()
  await role("region", "Verify change").getByText(/refund-rule-v2/).first().waitFor()
  await side("Improve")
  await link("Prompt experiment").click()
  assert.match(await field("Candidate instruction").inputValue(), /Preserve other statuses/)
  await link("Back to Improve").click()
  await link("Run workflow").click()
  await field("New version").fill("refund-staging")
  await role("combobox", "Attempts").selectOption("3")
  await button("Review inputs").click()
  await see("Task inputs · 8")
  assert.equal(requested("run_workflow"), 0)
  assert.ok(await button("Run workflow").isDisabled())
  await consent.check()
  await button("Edit setup").click()
  await button("Review inputs").click()
  assert.ok(!(await consent.isChecked()))
  await consent.check()
  await shot("workflow")
  await button("Run workflow").click()
  await link("Compare with baseline").click()
  await role("region", "Verify change").getByText(/refund-staging/).first().waitFor()
  assert.equal(requested("run_workflow"), 1)
  await see("Passed every time")
  await side("Experiments")
  await experiments.getByRole("link", { name: /refund-staging/ }).click()
  await link("Review comparison").click()
  await role("region", "Verify change").getByText(/refund-staging/).first().waitFor()
  await see("Passed every time")
  assert.equal(requested("run_workflow"), 1)
  await page.getByText("Outcomes by attempt", {exact:true}).click()
  await button("Attempt 2").click()
  await role("region", "Verify change").getByText(/refund-staging \(2\)/).first().waitFor()
  await see("Passed every time")
  await shot("verified")
  await button("Review report").click()
  await role("heading", "Incomplete evidence").waitFor()
  await page.getByRole("dialog").getByText("Across all 3 attempts, 24 of 24 executions passed within limits.", { exact: true }).waitFor()
  await shot("report")
  await page.getByText("Preview Markdown", { exact: true }).click()
  const markdown = await page.getByRole("dialog").getByLabel("Markdown preview", { exact: true }).innerText()
  assert.doesNotMatch(markdown, /RF-|refund-staging|unknown when|Classify refund|Report the refund/)
  const saving = page.waitForEvent("download")
  await button("Save Markdown").click()
  const saved = await saving
  assert.equal(saved.suggestedFilename(), "yoomi-review.md")
  assert.equal(readFileSync(await saved.path(), "utf8").trim(), markdown.trim())
  await button("Done").click()
  const imported = await page.evaluate(async () => {
    const post = async (name, data) => {
      const res = await fetch("/api/" + name, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
      })
      const result = await res.json()
      if (!res.ok) throw Error(result.error)
      return result
    }
    const [{ folder }] = await post("projects", {})
    const { id } = await post("import_trace", {
      project: folder, name: "Untested task", version: "manual",
      text: ['{"type":"turn.started"}', '{"type":"turn.completed"}'].join("\n"),
    })
    location.hash = "#/cycle/improve/" + id
    return id
  })
  await link("Label for experiment").click()
  await role("heading", "Label this task").waitFor()
  assert.equal(await role("combobox", "Save to").innerText(), "Regression")
  await button("Cancel").click()
  await page.waitForURL("**/#/eval/" + imported)
  await page.goBack()
  await link("Label for experiment").click()
  await field("Task input").fill("Reply with the word OK.")
  await field("Expected answer").fill("OK")
  await button("Save labels").click()
  await role("heading", "Prompt experiment").waitFor()
  await field("Candidate instruction").fill("Follow the output format exactly.")
  assert.ok(await button("Save and review").isEnabled())
  await side("Home")
  await page.evaluate(async () => {
    const post = async (name, data) => {
      const res = await fetch("/api/" + name, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
      })
      if (!res.ok) throw Error(await res.text())
      return res.json()
    }
    const { folder } = await post("make_project", { name: "Refund example" })
    await post("example_traces", { project: folder })
    const traces = await post("traces", { project: folder })
    const t = traces.find(t => t.name === "RF-018" && t.version === "1.7")
    history.replaceState(null, "", "#/eval/" + t.id)
  })
  await page.reload()
  const exampleUrl = page.url()
  await link("Harness diagnostics").click()
  await button("Optimize").click()
  const optimizer = role("dialog", "Harness optimization")
  await optimizer.getByRole("combobox", { name: "Change", exact: true }).selectOption("append_instruction")
  const instruction = optimizer.getByRole("textbox", { name: "Instruction to append", exact: true })
  await instruction.fill("PRIVATE_SETTING")
  await button("Preview agent request").click()
  await optimizer.getByText(/Send this request once to Demo agent/).waitFor()
  assert.doesNotMatch(await optimizer.locator("pre").innerText(), /RF-018|Classify refund|PRIVATE_SETTING/)
  assert.equal(requested("draft_harness"), 0)
  assert.ok(await button("Suggest a value").isDisabled())
  await optimizer.getByRole("checkbox").check()
  await button("Suggest a value").click()
  await optimizer.getByText("A retry also failed.").waitFor()
  await shot("harness-draft")
  await button("Use suggestion").click()
  assert.equal(await instruction.inputValue(), "Preserve the fallback after a failed lookup.")
  assert.equal(requested("save_harness_optimization"), 0)
  await button("Preview change").click()
  await button("Save optimization").click()
  await link("Run workflow").waitFor()
  assert.equal(await link("Test prompt").count(), 0)
  await link("Edit change").click()
  assert.equal(await instruction.inputValue(), "Preserve the fallback after a failed lookup.")
  await button("Remove optimization").click()
  await button("Confirm removal").click()
  await optimizer.waitFor({ state: "hidden" })
  assert.equal(requested("draft_harness"), 1)
  await page.goto(exampleUrl)
  await button("Try a fix").click()
  await shot("sample-policy")
  await button("Run sample").click()
  await see("75%")
  await button("Attempt 2").waitFor()
  const check = role("region", "Verify change")
  await check.getByText("Blocked", { exact: true }).waitFor()
  await check.getByText(/22\/24 executions passed within limits/).waitFor()
  await check.getByText("Selected attempt 1 of 3", { exact: true }).waitFor()
  await check.getByText(/8\/8 passed/).first().waitFor()
  await shot("stability")
  await button("Review report").click()
  await role("heading", "Blocked").waitFor()
  await page.getByRole("dialog").getByText("Across all 3 attempts, 22 of 24 executions passed within limits.", { exact: true }).waitFor()
  await button("Done").click()
  await role("checkbox", "Candidate includes this change").check()
  await role("radio", "Keep").click()
  await field("Reason for decision").fill("Keep this attempt for analysis. Investigate the two failed executions.")
  await button("Save decision").click()
  await link("View history").click()
  await page.waitForURL("**/#/cycle/repeat")
  await page.reload()
  const savedReview = role("region", "Decision history")
  await savedReview.getByText("RF-018 · Keep", { exact: true }).waitFor()
  await savedReview.getByText("Blocked", { exact: true }).waitFor()
  await savedReview.getByText(/22\/24 executions passed within limits/).waitFor()
  await savedReview.getByText(/At least one repeated execution failed/).waitFor()
  await shot("saved-review")
  await page.route("**/api/iterations", async route => {
    const response = await route.fetch()
    const entries = await response.json()
    delete entries[0].suite.evidence
    await route.fulfill({ response, json: entries })
  })
  await page.reload()
  await savedReview.getByText("No evidence review was saved with this decision.").waitFor()
  assert.equal(await savedReview.getByText("Ready for human review").count(), 0)
  assert.equal(requested("run_workflow"), 1)
  assert.equal(requested("draft_prompt"), 1)
  assert.equal(requested("run_experiment"), 1)
  assert.deepEqual(errors, [])
  console.log("Reviewed a redacted draft, changed scope and consent, ran a paired trial, inspected a regression, reopened and verified results.")
} catch (e) {
  if (page && screens) await page.screenshot({ path: join(screens, "error.png") })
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
