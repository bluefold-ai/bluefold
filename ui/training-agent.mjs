// Run after npm run build. Synthetic local run, real preview and draft APIs, no provider or trainer.
import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-training-agent-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const python = source => execFileSync(join(root, ".venv/bin/python"), ["-I", "-c", source, root], { cwd: home, env })
let backend, browser
const errors = [], reviews = [], drafts = []
try {
  python(`
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from bluefold import api
from bluefold.engine.files import write, lines
from bluefold.engine.project import Project
from tests.test_training_comparison import finish
model = Path("models--test--PRIVATE_model/snapshots") / ("a" * 40)
model.mkdir(parents=True)
(model / "config.json").write_text("{}")
(model / "model.safetensors").write_text("stub")
(model / "tokenizer_config.json").write_text('{"chat_template": "{{ messages }}"}')
for part in ("train", "practice", "test"):
    write(Path(part), lines([dict(prompt=f"PRIVATE_{part} {i}", response="yes") for i in range(40)]))
project = api.make_project("PRIVATE_project")["folder"]
write(Path("folder"), project)
p = Project(project)
run = api.create_run(project, "train", "practice", "test", model_dir=str(model.resolve()),
                     device="cpu", settings={"maxSteps":120}, note="PRIVATE_note")["run"]
finish(p, run, matches=range(23), step=120, loss=1.26)
write(p.folder(run) / "metrics.jsonl", lines([
    dict(step=i, evalLoss=v, loss=2-i/80, gradNorm=2-i/80, PRIVATE_counter=987654321)
    for i, v in [(0,2.3),(15,1.8),(30,1.45),(60,1.07),(90,1.12),(120,1.26)]
]))
`)
  backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: home, env })
  const address = await new Promise((resolve, reject) => {
    let text = ""
    const timeout = setTimeout(() => reject(Error("Test service failed to start")), 15000)
    backend.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) { clearTimeout(timeout); resolve(found[1]) }
    })
    backend.once("error", err => { clearTimeout(timeout); reject(err) })
    backend.once("exit", () => { clearTimeout(timeout); reject(Error("Test service exited")) })
  })
  const agents = [["codex", "Codex"], ["claude", "Claude Code"]].map(([id, name]) => ({
    id, name, installed: true, signedIn: true, kind: "program", offline: false, models: null,
    profile: { id: "fixture-" + id, name: "Fixture", count: 1 },
  }))
  const goal = "Should this run have stopped earlier?"
  const first = {
    observation: "Validation loss rose as training loss fell.",
    hypothesis: "Late steps may overfit.",
    alternative: "A small validation sample could be noisy.",
    experiment: "Check the paired training and validation readings.",
    verification: "Keep the same practice split.",
    reason: "Check whether the decline repeats over multiple steps.",
    evidence: [1], setting: "none", value: 0,
  }
  const second = {
    observation: "Validation loss rose from 1.07 to 1.26.",
    hypothesis: "A shorter schedule may improve generalization.",
    alternative: "Validation noise could explain the late increase.",
    experiment: "Try 75 steps with the same seed.",
    verification: "Compare the same practice answers and reject new failures.",
    reason: "The learning rate schedule changes with the step budget.",
    evidence: [4, 6], check: "done", setting: "maxSteps", value: 75,
  }
  const allowed = new Set(["platform", "version", "projects", "tasks", "agent_routing", "notification_inbox", "traces", "runs",
    "client_preferences", "set_client_preferences", "run", "metrics", "improvements", "training_workflow",
    "verification_plan", "training_optimization", "training_sweep", "merged", "endpoint", "verdicts", "reading_issues", "reading_suggestions",
    "reading_training_source", "flow_agent_preview", "training_comparison_example", "training_comparison"])
  browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1320, height: 880 }, serviceWorkers: "block", reducedMotion: "reduce" })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  let allowDraft = false
  let scoreChanged = false
  const refreshed = Promise.withResolvers()
  await page.route("**/*", async route => {
    const req = route.request()
    const url = new URL(req.url())
    if (url.origin === new URL(address).origin) {
      if (!url.pathname.startsWith("/api/") && req.method() === "GET") return route.continue()
      const api = url.pathname.slice(5)
      if (scoreChanged && api === "run" && req.postDataJSON().run === "run-0001") {
        const original = await route.fetch()
        const data = await original.json()
        data.answers.practice.matches = 24
        return route.fulfill({ json: data })
      }
      if (scoreChanged && api === "training_workflow") refreshed.resolve()
      if (allowed.has(api) || (api === "answers" && req.postDataJSON().part === "practice")) return route.continue()
      if (api === "agents") return route.fulfill({ json: agents })
      if (api === "agent_preference") return route.fulfill({ json: { agent: "codex", model: null, effort: null } })
      if (api === "agent_choices") return route.fulfill({ json: { agent: req.postDataJSON().agent, takesModel: false, models: [], usage: null } })
      if (api === "review_flow") {
        const args = req.postDataJSON()
        reviews.push(args)
        if (args.source === "training_example") return route.fulfill({ json: {
          ...first, observation: "A higher total can hide regressions.", check: reviews.length === 3 ? "paired_outcomes" : "answer_repetition",
        } })
        if (reviews.length === 1) {
          // A new practice score arrives during an in-flight agent request.
          scoreChanged = true
          await refreshed.promise
        }
        return route.fulfill({ json: reviews.length === 1 ? { ...first, check: "validation_curve" } : second })
      }
      if (api === "draft_training_trial" && allowDraft) {
        allowDraft = false
        drafts.push(req.postDataJSON())
        return route.continue()
      }
    }
    errors.push("Unexpected request to " + url.pathname)
    return route.abort()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const dialog = role("dialog", "Investigate post-training")
  const approve = dialog.getByRole("checkbox")
  const ask = button("Ask agent")
  async function preview(action) {
    const [response] = await Promise.all([
      page.waitForResponse("**/api/flow_agent_preview"),
      button(action).click(),
    ])
    assert.ok(response.ok(), "Local preview failed")
    const packet = await response.json()
    await approve.waitFor()
    assert.equal(await approve.isChecked(), false)
    assert.equal(await ask.isDisabled(), true)
    const exact = dialog.getByText("Exact message", { exact: true })
    await exact.click()
    assert.equal(await dialog.locator("pre").textContent(), packet.message)
    await exact.click()
    return packet
  }
  function verifySend(index, packet) {
    const sent = reviews[index]
    assert.equal(sent.agent, agents[index].id)
    assert.equal(sent._account, agents[index].profile.id)
    assert.equal(sent.approved, true)
    assert.equal(sent.source, "training")
    assert.equal(sent.stamp, packet.stamp)
    assert.equal(sent.preview, packet.message)
    assert.equal(sent.question, goal)
    assert.deepEqual(sent.settings, report.trialOptions.values)
    assert.doesNotMatch(JSON.stringify(sent), /PRIVATE_|987654321|run-0001|private mistake|private reasoning|testSet|testLoss/)
    assert.ok(!JSON.stringify(sent).includes(home))
    for (const row of sent.rows) assert.deepEqual(Object.keys(row).sort(), ["label", "metrics"])
    for (const check of sent.checks) assert.deepEqual(Object.keys(check).sort(), ["id", "label"])
    return sent
  }

  const workflow = page.waitForResponse("**/api/training_workflow")
  await page.goto(address + "#/runs/run-0001")
  const report = await (await workflow).json()
  assert.equal(report.trialOptions.values.maxSteps, 120)
  assert.equal(report.practice.practice.matches, 23)
  const stages = role("group", "Training stages")
  await stages.getByRole("button", { name: /^Recipe/ }).click()
  await button("Investigate with agent").click()
  await role("textbox", "Investigation goal").fill(goal)
  const initial = await preview("Review request")
  assert.equal(reviews.length, 0)
  await approve.check()
  await ask.click()
  await button("Review with agent").waitFor()
  const request = verifySend(0, initial)
  assert.equal(request.checked, 0)
  assert.ok(request.checks.some(c => c.id === "validation_curve"))
  assert.match(request.rows[0].label, /Recipe/)
  assert.equal(reviews.length, 1)
  const local = role("region", "Local check")
  await local.getByText(first.reason, { exact: true }).waitFor()
  const localLabels = await local.locator("li strong").allTextContents()
  assert.equal(localLabels.length, 6)
  assert.equal(await button("Review proposed trial").count(), 0)

  const followUp = await preview("Review with agent")
  await approve.check()
  await button("Investigation agent").click()
  await role("combobox", "Investigation agent").click()
  await role("option", "Claude Code").click()
  await page.getByRole("listbox").waitFor({ state: "hidden" })
  await page.keyboard.press("Escape")
  await role("dialog", "Investigation options").waitFor({ state: "hidden" })
  assert.equal(await approve.isChecked(), false, "Changing agents must clear approval")
  assert.equal(await ask.isDisabled(), true)
  assert.equal(reviews.length, 1)
  await approve.check()
  await ask.click()
  await dialog.getByText(second.experiment, { exact: true }).waitFor()
  const review = verifySend(1, followUp)
  const { hypothesis, experiment, verification, reason } = first
  assert.deepEqual(review.prior, { hypothesis, experiment, verification, reason })
  assert.deepEqual(review.checks, [])
  assert.equal(review.checked, localLabels.length)
  assert.deepEqual(review.rows.slice(0, review.checked).map(row => row.label), localLabels)
  assert.deepEqual(review.rows.slice(review.checked), request.rows)
  const cited = review.rows[3]
  assert.deepEqual(cited.metrics, { step: 60, validationLoss: 1.07, trainingLoss: 1.25 })
  assert.equal(review.rows[5].metrics.validationLoss, 1.26)
  await dialog.getByRole("button", { name: "Plan with team" }).waitFor()
  await dialog.getByRole("button", { name: "Draft code change" }).waitFor()
  if (screens) await page.screenshot({ path: join(screens, "training-agent.png"), animations: "disabled" })

  await button("Locate row 4").click()
  await dialog.waitFor({ state: "hidden" })
  const citedEvidence = role("region", "Cited training evidence")
  await citedEvidence.getByText("Snapshot · " + cited.label, { exact: true }).waitFor()
  assert.match(await citedEvidence.innerText(), /step 60 .*validation loss 1\.07/)
  assert.equal(await stages.getByRole("button", { name: /^Validate/ }).getAttribute("aria-pressed"), "true")
  await button("View investigation").click()
  await button("Review proposed trial").click()
  const trial = role("dialog", "Draft one change from run-0001")
  await trial.getByText("Steps 120 → 75", { exact: true }).waitFor()
  const input = trial.getByLabel("New value")
  await input.fill("90")
  await trial.getByText("Steps 120 → 90", { exact: true }).waitFor()
  assert.equal(drafts.length, 0)
  allowDraft = true
  await button("Create draft").click()
  await role("heading", "run-0002").waitFor()
  await button("Start training").waitFor()
  assert.equal(drafts.length, 1)
  assert.equal(drafts[0].approved, true)
  assert.equal(drafts[0].stamp, report.trialOptions.stamp)
  assert.deepEqual(drafts[0].change, { maxSteps: 90 })
  assert.equal(reviews.length, 2)
  assert.deepEqual(errors, [])
  python(`
from pathlib import Path
from bluefold.engine.project import Project
p = Project(Path("folder").read_text().strip())
a, b = p.runs()
assert a["state"] == "finished" and b["state"] == "ready"
assert b["settings"] == {**a["settings"], "maxSteps": 90}
assert all(a[k] == b[k] for k in ("model", "revision", "set", "testSet"))
assert not p.used()
from tests.test_training_comparison import finish
finish(p, b["run"], matches=range(1, 28), step=90, loss=1.07)
`)
  scoreChanged = false
  await page.reload()
  await role("link", "Review paired answers").waitFor()
  await button("Investigate with agent").click()
  await dialog.getByText(/previously correct answers regressed/).waitFor()
  const linked = await preview("Review request")
  assert.match(linked.message, /"baselineMaxSteps": 120, "candidateMaxSteps": 90/)
  assert.match(linked.message, /"pairedCases": 40/)
  assert.match(linked.message, /"hasRegression": true/)
  assert.match(linked.message, /"paired_outcomes"/)
  assert.match(linked.message, /"answer_repetition"/)
  assert.doesNotMatch(linked.message, /"mostFrequentNonempty"/)
  assert.doesNotMatch(linked.message, /PRIVATE_|run-000|private mistake|private reasoning|settings object|practice_scores/)
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
  await page.goto(new URL("/#/training-compare/example", address).href)
  await button("Inspect regressions").click()
  assert.equal(await button("Regressed").getAttribute("aria-pressed"), "true")
  await button("All cases").click()
  await button("Investigate with agent").click()
  const comparison = await preview("Review request")
  assert.doesNotMatch(comparison.message, /PRIVATE_|RF-030|the bank is still processing|settings object/)
  await approve.check()
  await ask.click()
  await local.getByText("Previously correct", { exact: true }).waitFor()
  assert.equal(reviews.length, 3)
  assert.equal(reviews[2].source, "training_example")
  assert.equal(reviews[2].settings, undefined)
  assert.ok(reviews[2].checks.some(c => c.id === "paired_outcomes"))
  assert.doesNotMatch(JSON.stringify(reviews[2].rows), /"regressed"|RF-030/)
  assert.equal(await button("Review proposed trial").count(), 0)
  await button("Locate check row 1").click()
  await dialog.waitFor({ state: "hidden" })
  await button("Case RF-030 · Regressed").waitFor()
  assert.equal(await button("Regressed").getAttribute("aria-pressed"), "true")
  assert.equal(await role("region", "Practice cases").locator("li").count(), 1)
  await button("View investigation").click()
  await button("Investigate current selection").click()
  await preview("Review request")
  await approve.check()
  await ask.click()
  await local.getByText("Answer counts - candidate", { exact: true }).waitFor()
  await button("Locate check row 3").click()
  await dialog.waitFor({ state: "hidden" })
  await page.getByText(/Each bar counts the most common/).waitFor()
  assert.equal(reviews.length, 4)
  assert.deepEqual(errors, [])
  console.log("Training investigation passed. Two simulated agents, live refresh, local checks, reviewed draft and regression navigation.")
} catch (error) {
  throw Error([error.message, ...errors].join("\n").replace(/https?:\S+/g, "[address]"))
} finally {
  await browser?.close()
  if (backend && backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
