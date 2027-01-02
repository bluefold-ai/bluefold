// Run against the bundled window, or --preview after checks/preview.py. No external providers.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "yoomi-sessions-")))
const env = { HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1", PYTHONPATH: place }
const python = join(root, ".venv/bin/python")
const program = join(place, "review.py")
const log = join(place, "turns.jsonl")
const turns = () => existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").map(line => JSON.parse(line)) : []
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "agent-preference.json"), JSON.stringify({ agent: "reviewer" }))
writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({
  reviewer: { name: "Local reviewer", command: [python, "-I", program] },
}))
writeFileSync(program, String.raw`import json, sys
from pathlib import Path
request = sys.stdin.read().split("\n\nReply with one JSON object")[0]
observation = json.loads(request.split("\n\n")[-1])
with Path(__file__).with_name("turns.jsonl").open("a") as f:
    print(json.dumps(observation), file=f)
assert observation["simulated"] is True
assert not set(observation["tools"]) & set(observation["evidence"])
checks = ["training_signals", "practice_scores", "case_outcomes", "tool_reliability"]
action = next((name for name in checks if name in observation["tools"]), "review")
purpose = "Check " + action.replace("_", " ") + "." if action != "review" else ""
print(json.dumps(dict(action=action, purpose=purpose, nextStep="")))
`)

// Exit only the first training worker after dispatch, before it can record the second reply.
// The normal task monitor detects the interruption and a new worker handles the resume.
mkdirSync(join(place, "session_fixture"))
writeFileSync(join(place, "session_fixture", "worker.py"), `import os
from bluefold import agent_runs, agents

def work(task, **args):
    if args["run"] == "training:example" and args["attempt"] == 1:
        ask = agents.ask
        def interrupted(*a, **kw):
            reply = ask(*a, **kw)
            if reply["answer"]["action"] == "practice_scores":
                os._exit(42)
            return reply
        agents.ask = interrupted
    return agent_runs.work(task, **args)
`)
const fixture = `import sys
from pathlib import Path
from bluefold import api, server
from bluefold.engine import tasks
tasks.WORK["investigation"] = "session_fixture.worker"
if sys.argv[1]:
    server.WEB = Path(sys.argv[1])
server.serve(browser=False, port=0)`
const windowPath = process.argv.includes("--preview") ? join(root, "dist/merge-cache/window") : ""
const backend = spawn(python, ["-c", fixture, windowPath], { cwd: place, env })
backend.stderr.pipe(process.stderr)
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
  page = await browser.newPage({ viewport: { width: 1250, height: 850 }, reducedMotion: "reduce" })
  page.setDefaultTimeout(15000)
  const errors = [], starts = [], resumes = []
  page.on("pageerror", error => errors.push(error.message))
  page.on("response", response => { if (response.status() >= 400) errors.push(new URL(response.url()).pathname) })
  await page.route("**/*", route => {
    const request = route.request(), url = new URL(request.url()), method = url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || ["ask_home_agent", "run_benchmark", "start", "start_team"].includes(method)) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    // Limit discovery to our fixture, including on the Regression page.
    if (method === "agents") return route.continue({ postData: JSON.stringify({ agent: "reviewer" }) })
    if (method === "start_agent_run") starts.push(request.postDataJSON())
    if (method === "resume_agent_run") resumes.push(request.postDataJSON())
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true })
  const nav = name => page.locator("aside").getByRole("link", { name, exact: true })
  const home = role("region", "Ask Yoomi")
  const training = role("dialog", "Training investigation")
  const evaluation = role("dialog", "Evaluation investigation")
  const trainingTools = ["training_signals", "practice_scores"]
  const evaluationTools = ["case_outcomes", "tool_reliability"]
  async function responseFor(method, trigger) {
    const [response] = await Promise.all([page.waitForResponse("**/api/" + method), trigger.click()])
    assert.ok(response.ok(), method)
    return response.json()
  }
  async function start(scope, dialog, run, tools) {
    const count = turns().length
    const packet = await responseFor("preview_agent_run", button("Investigate", scope))
    const consent = dialog.getByRole("checkbox")
    await consent.waitFor()
    const send = button("Start investigation", dialog)
    assert.ok(!await consent.isChecked() && await send.isDisabled())
    assert.equal(packet.recipient.name, "Local reviewer")
    assert.deepEqual(Object.keys(packet.tools).sort(), [...tools].sort())
    await dialog.getByText("All shareable fields and available checks").click()
    assert.deepEqual(JSON.parse(await dialog.locator("pre").innerText()), { metrics: packet.snapshot, checks: packet.tools })
    assert.equal(turns().length, count)
    await consent.check()
    const initial = await responseFor("start_agent_run", send)
    const request = starts.at(-1)
    assert.ok(request.approved && request.agent === "reviewer" && request.run === run)
    assert.equal(request.id, packet.id)
    assert.equal(request.stamp, packet.stamp)
    return { initial, packet }
  }
  async function verify(dialog, title, tools, requests) {
    await dialog.getByText(title, { exact: true }).waitFor()
    await dialog.getByText("Verified by Yoomi against E1, E2", { exact: true }).waitFor()
    const observations = turns()
    const checks = dialog.getByRole("list", { name: "Investigation checks" }).getByRole("listitem")
    assert.equal(await checks.count(), 2)
    for (const [i, tool] of tools.entries()) {
      const check = checks.nth(i)
      assert.ok((await check.innerText()).includes("Request " + requests[i] + " · Check " + tool.replace("_", " ") + "."))
      await check.getByText("View evidence", { exact: true }).click()
      assert.deepEqual(JSON.parse(await check.locator("pre").innerText()), observations.at(-1).evidence[tool].data)
    }
    return observations
  }

  await page.goto(address)
  await button("Choose context", home).click()
  await role("menuitem", "LoRA example").click()
  const question = "How do the training signals compare to practice scores?"
  await home.getByRole("textbox", { name: "Message for Yoomi" }).fill(question)
  await button("Home agent", home).click()
  const options = role("dialog", "Home options")
  await options.getByRole("combobox", { name: "Home agent" }).click()
  await role("option", "Local reviewer").click()
  await page.keyboard.press("Escape")
  await options.waitFor({ state: "hidden" })
  const { initial, packet } = await start(home, training, "training:example", trainingTools)
  await training.getByText("Investigation interrupted", { exact: true }).waitFor()
  assert.match(await training.innerText(), /2\/6 model requests · 1\/5 local checks/)
  assert.equal(turns().length, 2)

  // Preview is local. Neither the initial consent nor a dismissed resume can authorize another turn.
  const consent = training.getByRole("checkbox")
  const resume = button("Resume investigation", training)
  async function reviewResume() {
    const review = await responseFor("preview_agent_resume", button("Review resume", training))
    await consent.waitFor()
    assert.ok(!await consent.isChecked() && await resume.isDisabled())
    assert.match(await training.innerText(), /Remaining · 4 model requests · 4 local checks/)
    assert.match(await training.getByRole("alert").innerText(), /may be billed/)
    assert.equal(review.uncertain, true)
    assert.deepEqual(review.snapshot, packet.snapshot)
    assert.deepEqual(review.recipient, packet.recipient)
    assert.notEqual(review.stamp, packet.stamp)
    return review
  }
  await reviewResume()
  await consent.check()
  await button("Back to investigation", training).click()
  const review = await reviewResume()
  assert.deepEqual([starts.length, resumes.length, turns().length], [1, 0, 2])
  await consent.check()
  const resumed = await responseFor("resume_agent_run", resume)
  assert.deepEqual(resumes, [{ run: "training:example", id: initial.id, approved: true, stamp: review.stamp }])
  assert.equal(resumed.attempt, 2)
  assert.ok(initial.expiresAt > 0)
  assert.equal(resumed.expiresAt, initial.expiresAt)
  const observations = await verify(training, "Training review", trainingTools, [1, 3])
  assert.match(await training.innerText(), /4\/6 model requests · 2\/5 local checks/)
  assert.ok(observations.every(t => t.question === question))
  assert.deepEqual(observations.map(t => t.remaining.requests), [6, 5, 4, 3])
  assert.deepEqual(observations[2].evidence, observations[1].evidence)
  assert.deepEqual(Object.keys(observations[2].tools), ["practice_scores"])
  await training.getByText("Run activity").click()
  await training.getByText("Request 2 · interrupted", { exact: true }).waitFor()
  await training.getByText("Request 2 · resumed", { exact: true }).waitFor()
  await button("Done", training).click()
  await button("Latest investigation", home).click()
  await training.getByText("Training review", { exact: true }).waitFor()
  await button("Done", training).click()
  assert.equal(turns().length, observations.length)

  await button("Agent").click()
  await nav("Monitor").click()
  await button("Open sample project").click()
  await role("link", "RF-018 · 1.7 · fail").waitFor()
  if (await button("Evidence").getAttribute("aria-expanded") === "false") await button("Evidence").click()
  await nav("Regression").click()
  const region = role("region", "Review saved evaluation")
  const { packet: candidate } = await start(region, evaluation, "evaluation:1.8", evaluationTools)
  const cases = { simulated: true, cases: 8, passed: 7, failed: 1, unknown: 0 }
  const calls = { simulated: true, calls: 11, errors: 5, affected: 3 }
  assert.deepEqual(candidate.snapshot, { ...cases, ...calls })
  const all = await verify(evaluation, "Evaluation review", evaluationTools, [1, 2])
  await evaluation.getByText("Simulated evaluation totals", { exact: true }).waitFor()
  const assessments = all.slice(observations.length)
  assert.deepEqual(assessments.map(t => t.remaining.requests), [6, 5, 4])
  assert.deepEqual(assessments.map(t => Object.keys(t.evidence).sort()), [[], ["case_outcomes"], evaluationTools])
  assert.deepEqual(assessments.at(-1).evidence.case_outcomes.data, cases)
  assert.deepEqual(assessments.at(-1).evidence.tool_reliability.data, calls)
  assert.doesNotMatch(JSON.stringify(assessments), /RF-\d+|training_signals|practice_scores/)
  assert.deepEqual([starts.length, resumes.length], [2, 1])
  assert.deepEqual(errors, [])
  console.log("Training interruption, resume approval, retained budget, evidence and evaluation review passed.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(-1600))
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
