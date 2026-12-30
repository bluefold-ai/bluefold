// From a failed task to reading, reviewable code and paired prompt trials. Synthetic agent and feed, real local projects.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkReadingExperiments } from "./reading-experiments-check.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2] === "--docker" ? null : process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-research-workflow-")))
const docker = process.argv.includes("--docker")
const folder = join(place, "refund-agent"), source = join(folder, "agent.py")
const original = `def refund_status(receipt):
    if receipt is None:
        return "settled"
    return receipt["status"]
`
const edit = { path: "agent.py", old: '        return "settled"', new: '        return "unknown"' }
const answer = { summary: "Report an unknown refund status when the receipt is missing.", edits: [edit] }
const read = () => readFileSync(source, "utf8")
const log = join(place, "requests.jsonl")
const requests = () => readFileSync(log, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
mkdirSync(folder)
writeFileSync(source, original)
const test = `import unittest
from agent import refund_status

class RefundTest(unittest.TestCase):
    def test_unknown(self):
        self.assertEqual(refund_status(None), "unknown")
    def test_settled(self):
        self.assertEqual(refund_status({"status": "settled"}), "settled")
`
if (docker) writeFileSync(join(folder,"test_agent.py"),test)
writeFileSync(join(folder, "notes.py"), '# Not selected\nexample = "unselected-marker"\n')
writeFileSync(log, "")

// Exercise the real loopback server, approval checks and filesystem in a temporary home.
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1", PYTHONPATH: root }
const backend = spawn(join(root, ".venv/bin/python"), ["-B", "-c", `
import json
from bluefold import agents, api, server, blogs, paper_sources
paper_sources.daily = lambda: []
blogs.fetch = lambda: ([dict(title=title, url=f"https://lab.example/{i}", source="Systems", published="2026-01-01", summary=title + " in production.", topics=["agents"])
    for i, title in enumerate(["Recovering from tool failures", "Managing tool failures", "Agent evaluation"])], [])
blogs.page = lambda *args: """<html><body><article><h1>Recovering from tool failures</h1>
<p>When an agent calls an external service, a successful response may confirm only that the request arrived. It does not always mean the action has finished.</p>
<h2>Confirm the outcome</h2>
<p>Report the state shown on the latest receipt. If the receipt is missing, report the outcome as unknown.</p>
<p>For example, a refund can remain pending even after the service accepts a request. Include this case in regression tests alongside completed refunds and failed lookups.</p>
</article></body></html>"""

def ask(id, prompt, *args, **kwargs):
    with open("requests.jsonl", "a") as log:
        print(json.dumps([id, prompt]), file=log)
    if "Adapt one method" in prompt:
        return {"answer":dict(kind="prompt", metric="correctness", note="Report pending when the receipt says pending. If there is no receipt, answer unknown.",
                              target="On the same tasks, fix the pending case and keep all previous passes.")}
    if "Simulate each case" in prompt:
        message = json.loads(prompt.split("\\n\\n")[-1])
        if message["instruction"] == "Wait for cancellation":
            from pathlib import Path
            import time
            for _ in range(300):
                if Path("release").is_file():
                    break
                time.sleep(0.05)
        assert len(message["inputs"]) == 8 and "expected" not in prompt.lower()
        return {"answer": dict(answers=[dict(row=row["row"], response="unknown") for row in message["inputs"]])}
    return {"answer": ${JSON.stringify(answer)}}

agents.ask = ask
agents.listing = lambda: [agents.shown("codex", agents.known("codex"), "program", offline=False)]
api.agent_choices = lambda **kwargs: None
api.set_agent_preference("codex")
server.serve(port=0, browser=False)
`], { cwd: place, env, stdio: ["ignore", "pipe", "inherit"] })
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
  page = await browser.newPage({ viewport: { width: 1250, height: 850 }, colorScheme: "dark" })
  page.setDefaultTimeout(7000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin === new URL(address).origin) return route.continue()
    errors.push("Unexpected request to " + url.origin)
    return route.abort()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const sidebar = name => page.locator("aside").getByRole("link", { name, exact: true }).click()
  const shot = async name => {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    if (screens) await page.screenshot({path:join(screens,name + ".png"),fullPage:!name.startsWith("reading-"),animations:"disabled"})
  }
  const tab = name => page.getByRole("tab", { name }).click()
  const cases = page.getByRole("region", {name:"Project cases"})
  const trials = page.getByRole("region", {name:"Controlled experiments"})
  const history = trials.getByRole("region", {name:"Trial history"})
  const instruction = "Leave the refund status unknown when a lookup returns no receipt."
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Open sample project").click()
  await button("Research this failure").click()
  await page.getByLabel("Research question").fill("How can we recover from tool failures?")
  await button("Create and link").click()
  await cases.getByText("RF-018 · 1.7").waitFor()
  await cases.getByText(/8 regression cases · 6 previously passing/).waitFor()
  await button("Recommended reading").click()
  await button("Load latest").click()
  await button("Refresh one source").click()
  const updated = page.waitForResponse("**/api/refresh_reading_list")
  await page.getByRole("menuitem", {name:"Hugging Face Papers"}).click()
  assert.deepEqual((await updated).request().postDataJSON(), {source:"Hugging Face Papers"})
  await button("Useful").click()
  await button("Undo useful").waitFor()
  if (screens) await page.getByText("Updated Hugging Face Papers").waitFor({state:"hidden"})
  await shot("recommended")
  await button("Exclude").click()
  await button("Excluded · 1").click()
  await button("Restore recommendation").click()
  await button("Useful").waitFor()
  await page.keyboard.press("Control+k")
  const quick = page.getByRole("dialog", {name:"Quick open"})
  await quick.getByRole("button", {name:"Questions"}).click()
  await quick.getByRole("combobox").fill("tool failures")
  await quick.getByRole("option", {name:/recover from tool failures/}).click()
  await cases.getByText("RF-018 · 1.7").waitFor()
  assert.ok(!decodeURIComponent(page.url()).includes("tool failures"))
  await button("Plan a change").click()
  await page.getByLabel("Proposed change").fill(instruction)
  await button("Save change").click()
  await button("Edit code").click()
  await page.getByLabel("Source folder", { exact:true }).fill("~/refund-agent")
  await button("Open folder").click()
  assert.equal(await page.getByLabel("Describe a change").inputValue(),instruction)
  await page.getByRole("checkbox", {name:/agent\.py/}).first().check()
  if (docker) await page.getByRole("checkbox", {name:/test_agent\.py/}).check()
  await button("Preview request").click()
  await page.getByRole("checkbox", {name:/^Send .*Codex/}).check()
  assert.equal(requests().length,0)
  await button("Send to agent").click()
  await button("Apply changes").waitFor()
  assert.deepEqual(JSON.parse(requests()[0][1]), {requests:[instruction],files:{"agent.py":original,...docker ? {"test_agent.py":test} : {}}})
  assert.equal(read(),original)
  await button("Check draft").click()
  const checks = page.getByRole("region",{name:"Draft checks"})
  await checks.getByText(docker ? "2 files checked" : "1 file checked").waitFor()
  assert.equal(await checks.getByText("Syntax OK").count(), docker ? 4 : 2)
  if (docker) {
    assert.equal(await button("Run paired tests").isEnabled(), false)
    await checks.getByRole("checkbox").check()
    await button("Run paired tests").click()
    await checks.getByText(/1\/2 → 2\/2 passed/).waitFor({ timeout:60000 })
    await checks.getByText("Test results").click()
  }
  await shot("draft-checks")
  // Each project owns its tasks. Return to the same diff and checks without sending a second request.
  const project = page.getByTitle("Switch project")
  const firstProject = await project.innerText()
  await project.click()
  await page.getByRole("menuitem",{name:"New project"}).click()
  await page.getByLabel("Name",{exact:true}).fill("Separate code workspace")
  await button("Create").click()
  await project.filter({hasText:"Separate code workspace"}).waitFor()
  await page.getByRole("textbox", { name:"Source folder", exact:true }).waitFor()
  assert.equal(await page.getByRole("textbox", {name:"Describe a change"}).inputValue(), "")
  assert.doesNotMatch(await page.locator("main").innerText(), /RF-018|refund-agent|test_agent.py/)
  await project.click()
  await page.getByRole("menuitem", {name:firstProject,exact:true}).click()
  await button("Apply changes").waitFor()
  await checks.getByText(docker ? "2 files checked" : "1 file checked").waitFor()
  assert.equal(requests().length,1)
  assert.equal(read(),original)
  await button("Discard").click()
  await sidebar("Research")
  await button("Run experiments").click()
  await trials.getByLabel("Version prefix").fill("receipts")
  await button("Preview trials").click()
  const consent = trials.getByRole("checkbox", {name:/^Send up to 4 requests/})
  await consent.waitFor()
  assert.equal(requests().length,1)
  assert.equal(await button("Start trials").isEnabled(),false)
  await shot("trials-preview")
  await consent.check()
  await button("Start trials").click()
  await history.getByText("Stopped on regression").waitFor()
  assert.match(await history.innerText(),/1\/2 trials · 2\/4 requests/)
  assert.equal(requests().length,3)
  assert.equal(read(),original)
  await shot("trials")
  await page.setViewportSize({width:390,height:800})
  await shot("trials-390")
  await page.setViewportSize({width:1250,height:850})
  await history.getByRole("link",{name:"View results"}).click()
  await page.waitForURL(/cycle\/results/)
  await sidebar("Research")
  await page.reload()
  await tab("Questions")
  await button("Run experiments").click()
  await history.getByText("Stopped on regression").waitFor()
  // Stop while an agent request is in flight. Its partner must never start.
  await trials.getByLabel("Current instruction").fill("Wait for cancellation")
  await trials.getByLabel("Version prefix").fill("manual-stop")
  await button("Preview trials").click()
  await consent.check()
  const cancelled = page.waitForResponse("**/api/stop_research_trials")
  await button("Start trials").click()
  await button("Stop trials").click()
  assert.equal((await (await cancelled).json()).status, "stopping")
  writeFileSync(join(place,"release"),"")
  await history.getByText("Stopped", {exact:true}).waitFor()
  assert.match(await history.innerText(),/0\/2 trials · 1\/4 requests/)
  assert.equal(requests().length,4)
  await button("Hide experiments").click()
  await checkReadingExperiments(page, shot, requests)
  await page.getByTitle("Switch project").click()
  await page.getByRole("menuitem",{name:"New project"}).click()
  await page.getByLabel("Name",{exact:true}).fill("Separate review")
  await button("Create").click()
  await page.getByTitle("Switch project").filter({hasText:"Separate review"}).waitFor()
  await cases.getByText("RF-018 · 1.7").waitFor({state:"detached"})
  assert.doesNotMatch(await page.locator("main").innerText(),/RF-018|receipts #1|RF-014|Private reading draft/)
  assert.deepEqual(errors,[])
  console.log("Passed failure, question, recommendations, feedback, private plan, reviewed draft, trial budget, regression stop, manual stop, reading experiments, history and project isolation.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1250))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit",resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place,{recursive:true,force:true})
}
